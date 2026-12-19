import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import io
import json
from pathlib import Path
import shutil
import time
import uuid
import zipfile

import cv2
from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
from PIL import Image, UnidentifiedImageError
from sqlalchemy import delete, select, update
from starlette.datastructures import UploadFile
import torch

from . import auth
from .config import AGE_MODEL, DATASETS, FACE_MODEL, MODELS, ORIGINS, RUNS, SECURE_COOKIE, TRACKS, UPLOAD_LIMIT, YOLO_MODEL
from .datasets import content_root, prepare, safe_member, summary, unpack
from .db import Base, Dataset, DetectionEvent, DetectionSession, Model, Session, TrainingJob, engine, utc
from .job_manager import Manager
from .live import Pipeline
from .reports import csv_report, pdf_report
from .schema import JobSpec, Login, Settings

manager=Manager(); limits=auth.Limiter(); sockets=set(); active_sessions=set(); upload_lock=asyncio.Lock()
FRAME_LIMIT=1024**2

def builtin(name,kind,ver,path,source):
    if path.is_file():
        with Session.begin() as s:
            if not s.scalar(select(Model.id).where(Model.file_path==str(path))):
                s.add(Model(name=name,model_type=kind,version=ver,file_path=str(path),source=source))

def registered_path(value):
    key=safe_member(value)
    if len(key.parts)!=1: raise ValueError('Configured model name must be a basename in data/models')
    return MODELS/key

@asynccontextmanager
async def lifespan(_):
    Base.metadata.create_all(engine); auth.bootstrap(); manager.recover()
    builtin('YOLO11n • COCO','yolo','v8.3.0',MODELS/'yolo11n.pt','Ultralytics weights, AGPL-3.0 or a separately licensed commercial deployment')
    builtin('FairFace • age-only','age','resnet34-fairface',MODELS/'fairface-age.pt','Karkkainen & Joo; age head derived from official weights')
    default=registered_path(YOLO_MODEL)
    if default!=MODELS/'yolo11n.pt': builtin(default.stem,'yolo','local',default,'Trusted local configuration')
    default_age=registered_path(AGE_MODEL)
    default_pt=default_age.with_suffix('.pt')
    if default_pt!=MODELS/'fairface-age.pt': builtin(default_pt.stem,'age','local',default_pt,'Trusted local configuration')
    with Session.begin() as s:
        s.execute(update(DetectionSession).where(DetectionSession.ended_at.is_(None)).values(ended_at=utc()))
    yield
    if manager.task and not manager.task.done():
        manager.task.cancel()
        await asyncio.gather(manager.task,return_exceptions=True)

app=FastAPI(title='Vision Age AI',version='1.0.0',lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

@app.middleware('http')
async def guard(req,call):
    if req.method not in {'GET','HEAD','OPTIONS'} and req.headers.get('origin') not in ORIGINS:
        return JSONResponse({'detail':'Origin not permitted'},403)
    if req.method in {'POST','PATCH','PUT'}:
        cap=UPLOAD_LIMIT+65536 if req.url.path=='/api/datasets' else 32768
        if req.headers.get('transfer-encoding'):
            return JSONResponse({'detail':'Transfer-Encoding not supported; send a fixed-length request'},411)
        n=req.headers.get('content-length','0')
        if not n.isdecimal() or len(n)>12: return JSONResponse({'detail':'Content-Length required'},411)
        if int(n)>cap: return JSONResponse({'detail':'Request too large'},413)
        if req.url.path=='/api/datasets' and int(n)==0:
            return JSONResponse({'detail':'A fixed-length multipart upload is required'},411)
    res=await call(req)
    res.headers['Cache-Control']='no-store'; res.headers['X-Content-Type-Options']='nosniff'
    res.headers['Referrer-Policy']='no-referrer'
    return res

async def user(req:Request):
    u=await asyncio.to_thread(auth.current,req.cookies.get(auth.COOKIE))
    if not u: raise HTTPException(401,'Sign in to Vision Age AI')
    if not limits.allow(('api',u.id),240,60): raise HTTPException(429,'Request limit reached')
    return u

async def admin(u=Depends(user)):
    if u.role!='admin': raise HTTPException(403,'Administrator access required')
    return u

def fields(x,*names): return {k:getattr(x,k) for k in names}

def model_item(m):
    return {**fields(m,'id','name','model_type','version','metrics','source','created_at'), 'filename':Path(m.file_path).name,
            'ready':Path(m.file_path).is_file()}

def dataset_item(d): return fields(d,'id','name','dataset_type','source','license','status','image_count','details','created_at')

def job_item(j):
    return {**fields(j,'id','model_id','dataset_id','configuration','status','progress','metrics','logs','created_at'),
            'checkpoint':(RUNS/str(j.id)/'last.pt').is_file(), 'onnx':(RUNS/str(j.id)/'model.onnx').is_file() and j.status=='completed'}

@app.get('/api/health')
def health(): return {'status':'ok'}

@app.post('/api/login')
async def sign_in(spec:Login,req:Request,res:Response):
    ip=req.client.host if req.client else 'unknown'; name=spec.username.casefold()
    if not limits.allow(('login-ip',ip),16,300) or not limits.allow(('login-user',name),8,300):
        raise HTTPException(429,'Too many attempts. Try again in five minutes.')
    u,token=await asyncio.to_thread(auth.login,spec.username,spec.password)
    res.set_cookie(auth.COOKIE,token,max_age=auth.HOURS*3600,httponly=True,secure=SECURE_COOKIE,samesite='strict',path='/api')
    return fields(u,'id','username','role')

@app.post('/api/logout')
async def sign_out(req:Request,res:Response,u=Depends(user)):
    await asyncio.to_thread(auth.logout,req.cookies.get(auth.COOKIE)); res.delete_cookie(auth.COOKIE,path='/api'); return {'ok':True}

@app.get('/api/me')
async def me(u=Depends(user)): return fields(u,'id','username','role')

@app.get('/api/state')
def state(_=Depends(user)):
    gpu=torch.cuda.is_available()
    return {'device':{'cuda':gpu,'gpu':torch.cuda.get_device_name(0) if gpu else None,'cpu_threads':torch.get_num_threads()},
        'models':{'yolo':registered_path(YOLO_MODEL).is_file(),'face':(MODELS/FACE_MODEL).is_file(),'age':registered_path(AGE_MODEL).is_file()},
        'limits':{'streams':TRACKS,'upload_mib':UPLOAD_LIMIT//1024**2}}

@app.get('/api/models')
def models(_=Depends(user)):
    with Session() as s: return [model_item(m) for m in s.scalars(select(Model).order_by(Model.id.desc()).limit(100))]

@app.get('/api/models/{id}/checkpoint')
def model_file(id:int,_=Depends(admin)):
    with Session() as s:
        m=s.get(Model,id)
        if not m or not Path(m.file_path).is_file(): raise HTTPException(404,'Checkpoint not found')
        return FileResponse(m.file_path,filename=f'vision-{m.model_type}-{m.id}.pt',media_type='application/octet-stream')

@app.get('/api/datasets')
def datasets(_=Depends(admin)):
    with Session() as s: return [dataset_item(d) for d in s.scalars(select(Dataset).order_by(Dataset.id.desc()).limit(100))]

def register_zip(dest,archive,kind,name,license_,source):
    unpack(archive,dest/'unpacked'); root=content_root(dest/'unpacked')
    meta=prepare(root,kind); archive.unlink()
    with Session.begin() as s:
        d=Dataset(name=name,dataset_type=kind,path=str(root),source=source,license=license_,
                  image_count=meta['images'],status='validated',details={**summary(meta),'download_status':'uploaded'})
        s.add(d); s.flush(); return dataset_item(d)

@app.post('/api/datasets',status_code=201)
async def add_dataset(req:Request,u=Depends(admin)):
    if not limits.allow(('upload',u.id),6,300): raise HTTPException(429,'Upload limit reached')
    if upload_lock.locked(): raise HTTPException(409,'Another upload is being validated')
    async with upload_lock:
        dest=DATASETS/uuid.uuid4().hex; dest.mkdir(mode=0o700)
        archive=dest/'input.zip'
        try:
            async with req.form(max_files=1,max_fields=6,max_part_size=8192) as form:
                item=form.get('archive'); kind=str(form.get('kind','')); name=str(form.get('name','')).strip()
                license_=str(form.get('license','')).strip(); source=str(form.get('source','')).strip()
                if (kind not in {'age','yolo'} or not 1<=len(name)<=100 or not 1<=len(license_)<=200 or not 1<=len(source)<=300 or
                    form.get('rights')!='yes' or not isinstance(item,UploadFile) or not (item.filename or '').lower().endswith('.zip')):
                    raise HTTPException(400,'ZIP, dataset type, name, source, license and rights confirmation are required')
                n=0
                with archive.open('xb') as f:
                    while chunk:=await item.read(1024**2):
                        n+=len(chunk)
                        if n>UPLOAD_LIMIT: raise HTTPException(413,'ZIP upload exceeds the size limit')
                        f.write(chunk)
            return await asyncio.to_thread(register_zip,dest,archive,kind,name,license_,source)
        except (ValueError,OSError,zipfile.BadZipFile,RuntimeError) as e:
            await asyncio.to_thread(shutil.rmtree,dest,True); raise HTTPException(400,str(e)) from e
        except BaseException:
            await asyncio.to_thread(shutil.rmtree,dest,True); raise

@app.get('/api/datasets/{id}/sample/{index}')
def sample(id:int,index:int,_=Depends(admin)):
    with Session() as s:
        d=s.get(Dataset,id); samples=d.details['samples'] if d else []
        if not 0<=index<len(samples): raise HTTPException(404,'Sample not found')
        root=Path(d.path).resolve(); path=(root/safe_member(samples[index])).resolve()
        if not path.is_relative_to(root) or not path.is_file(): raise HTTPException(404,'Sample not found')
        with Image.open(path) as im:
            im.thumbnail((480,480)); out=io.BytesIO(); im.convert('RGB').save(out,'JPEG',quality=82)
        return Response(out.getvalue(),media_type='image/jpeg')

@app.get('/api/jobs')
def jobs(_=Depends(admin)):
    with Session() as s: return [job_item(j) for j in s.scalars(select(TrainingJob).order_by(TrainingJob.id.desc()).limit(100))]

@app.post('/api/jobs',status_code=202)
async def submit(spec:JobSpec,u=Depends(admin)):
    if not limits.allow(('jobs',u.id),12,300): raise HTTPException(429,'Job request limit reached')
    if manager.task and not manager.task.done(): raise HTTPException(409,'Only one training, evaluation or export job can run at a time')
    if spec.device=='cuda' and not torch.cuda.is_available(): raise HTTPException(409,'CUDA is not available. Select CPU.')
    with Session.begin() as s:
        d=s.get(Dataset,spec.dataset_id) if spec.dataset_id else None
        if spec.action!='export' and (not d or d.dataset_type!=spec.kind or d.status!='validated'):
            raise HTTPException(400,'Select a validated dataset for this task')
        model=s.get(Model,spec.model_id) if spec.model_id else None
        if spec.resume_id:
            prev=s.get(TrainingJob,spec.resume_id)
            if (not prev or prev.dataset_id!=spec.dataset_id or prev.configuration.get('action')!='train' or
                prev.configuration.get('kind')!=spec.kind or prev.status not in {'cancelled','failed','interrupted','completed'} or
                not (RUNS/str(spec.resume_id)/'last.pt').is_file()):
                raise HTTPException(400,'Resume requires a compatible job, its dataset and a saved checkpoint')
            old=prev.configuration
            for key in ('optimizer','lr','batch','imgsz','augment'):
                if getattr(spec,key)!=old[key]: raise HTTPException(400,f'Resume must retain the original {key}')
        elif spec.kind=='yolo' and not spec.model_id:
            model=s.scalar(select(Model).where(Model.file_path==str(registered_path(YOLO_MODEL))))
            if not model: raise HTTPException(400,'Install default YOLO weights or select a checkpoint')
        if (spec.model_id and not model) or (model and (model.model_type!=spec.kind or not Path(model.file_path).is_file())):
            raise HTTPException(400,'Incompatible or missing checkpoint')
        j=TrainingJob(dataset_id=d.id if d else None,model_id=model.id if model else None,configuration=spec.model_dump())
        s.add(j); s.flush(); item=job_item(j)
    manager.task=asyncio.create_task(manager.execute(j.id)); return item

@app.post('/api/jobs/{id}/cancel')
async def cancel(id:int,_=Depends(admin)):
    with Session.begin() as s:
        j=s.get(TrainingJob,id)
        if not j: raise HTTPException(404,'Job not found')
        if j.status not in {'queued','running','cancelling'}: raise HTTPException(409,'Job is not running')
        manager.cancel(id); j.status='cancelling'; return job_item(j)

@app.get('/api/jobs/{id}/{file}')
def job_file(id:int,file:str,_=Depends(admin)):
    with Session() as s:
        j=s.get(TrainingJob,id)
        if not j: raise HTTPException(404,'Job not found')
        if file=='metrics':
            return JSONResponse(j.metrics,headers={'Content-Disposition':f'attachment; filename="vision-job-{id}.json"'})
        name={'checkpoint':'last.pt','onnx':'model.onnx'}.get(file)
        p=RUNS/str(id)/(name or 'missing')
        if not name or not p.is_file() or file=='onnx' and j.status!='completed': raise HTTPException(404,'Artifact not found')
        return FileResponse(p,filename=f'vision-{id}-{name}',media_type='application/octet-stream')

@app.get('/api/sessions')
def session_list(u=Depends(user)):
    with Session() as s:
        return [fields(x,'id','started_at','ended_at','total_person_detections','total_face_detections','summary') for x in s.scalars(
            select(DetectionSession).where(DetectionSession.owner_id==u.id).order_by(DetectionSession.id.desc()).limit(100))]

@app.delete('/api/sessions/{id}')
async def session_delete(id:int,u=Depends(user)):
    if id in active_sessions: raise HTTPException(409,'Stop the stream before deleting its data')
    with Session.begin() as s:
        n=s.execute(delete(DetectionSession).where(DetectionSession.id==id,DetectionSession.owner_id==u.id)).rowcount
        if not n: raise HTTPException(404,'Session not found')
    return {'deleted':id}

def export_report(value,format):
    if format=='csv': out,content=csv_report(value),'text/csv'
    elif format=='pdf': out,content=pdf_report(value),'application/pdf'
    else: raise HTTPException(404,'Unsupported export format')
    return Response(out,media_type=content,headers={'Content-Disposition':f'attachment; filename="vision-session.{format}"'})

@app.get('/api/sessions/{id}/{format}')
def session_export(id:int,format:str,u=Depends(user)):
    with Session() as s:
        x=s.get(DetectionSession,id)
        if not x or x.owner_id!=u.id: raise HTTPException(404,'Session not found')
        return export_report(x.summary,format)

@app.post('/api/session-report/{format}')
async def transient(req:Request,format:str,u=Depends(user)):
    if not limits.allow(('report',u.id),15,60): raise HTTPException(429,'Export limit reached')
    try:
        from pydantic import BaseModel, Field, ValidationError
        from .config import LABELS
        class Aggregate(BaseModel):
            unique_tracks:int=Field(ge=0,le=10**9); observations:int=Field(ge=0,le=10**9); faces:int=Field(ge=0,le=10**9)
            age_success:int=Field(ge=0,le=10**9); age_unavailable:int=Field(ge=0,le=10**9)
            average_yolo:float=Field(ge=0,le=1); average_age:float=Field(ge=0,le=1); average_latency_ms:float=Field(ge=0,le=10**6)
            distribution:dict[str,int]=Field(max_length=8)
        item=Aggregate.model_validate(await req.json()); value=item.model_dump()
        if any(k not in LABELS or not 0<=v<=10**9 for k,v in item.distribution.items()): raise ValueError
    except (ValueError,TypeError) as e: raise HTTPException(422,'Invalid session summary') from e
    return await asyncio.to_thread(export_report,value,format)

def requested(cfg):
    yolo=registered_path(YOLO_MODEL); age=registered_path(AGE_MODEL)
    with Session() as s:
        for id,kind in [(cfg.yolo_id,'yolo'),(cfg.age_id,'age')]:
            if id:
                m=s.get(Model,id)
                if not m or m.model_type!=kind: raise ValueError(f'Invalid {kind} model selection')
                if kind=='yolo': yolo=Path(m.file_path)
                else: age=Path(m.file_path)
    return yolo,MODELS/FACE_MODEL,age

def decode(blob):
    if len(blob)>FRAME_LIMIT: raise ValueError('Camera JPEG exceeds 1 MiB')
    try:
        with Image.open(io.BytesIO(blob)) as header:
            w,h=header.size
            if header.format!='JPEG' or min(w,h)<32 or max(w,h)>1280 or w*h>1280*960: raise ValueError('Invalid JPEG size or format')
        image=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    except (OSError,UnidentifiedImageError,Image.DecompressionBombError,cv2.error) as e: raise ValueError('Invalid camera JPEG') from e
    if image is None: raise ValueError('Invalid camera JPEG')
    return image

def save_snapshot(id,aggregate,pending,end=False):
    with Session.begin() as s:
        item=s.get(DetectionSession,id)
        if not item: return
        if aggregate:
            item.summary=aggregate; item.total_person_detections=aggregate['unique_tracks']; item.total_face_detections=aggregate['faces']
        for p in pending:
            # Keep one entry event per session-local track; never store per-track age or imagery.
            s.add(DetectionEvent(session_id=id,tracking_id=p['id'],yolo_confidence=p['yolo_confidence'],
                face_detection_status=p['face_status'],created_at=datetime.fromisoformat(p['first_seen'])))
        if end: item.ended_at=utc()

@app.websocket('/api/live')
async def live(ws:WebSocket):
    if ws.headers.get('origin') not in ORIGINS: await ws.close(code=1008); return
    token=ws.cookies.get(auth.COOKIE); u=await asyncio.to_thread(auth.current,token)
    client_ip=ws.client.host if ws.client else 'unknown'
    # Public visitors may use inference, but never receive an authenticated identity.
    # A per-IP stream key prevents multiple anonymous streams from one address.
    stream_key=f'user:{u.id}' if u else f'public:{client_ip}'
    await ws.accept()
    if len(sockets)>=TRACKS or stream_key in sockets:
        await ws.send_json({'type':'error','detail':'Stream limit reached; stop any other open stream and try again.'}); await ws.close(1013); return
    if u:
        if not limits.allow(('stream',u.id),25,300):
            await ws.send_json({'type':'error','detail':'Stream start limit reached. Try again later.'}); await ws.close(1013); return
    else:
        if not limits.allow(('public-stream',client_ip),3,300):
            await ws.send_json({'type':'error','detail':'Public camera limit reached for this network. Try again in a few minutes.'}); await ws.close(1013); return
    sockets.add(stream_key); id=None; result=None; pending=[]; recorded=set(); last_save=time.monotonic(); last_frame=0.; last_done=0.; last_auth=time.monotonic()
    try:
        start=await asyncio.wait_for(ws.receive_text(),12)
        if len(start)>4096: raise ValueError('Start configuration too large')
        cfg=Settings.model_validate_json(start)
        if not u:
            # Anonymous camera sessions are inference-only: no history, custom checkpoint
            # selection, or unbounded client-requested compute settings.
            cfg.persist=False
            cfg.yolo_id=None
            cfg.age_id=None
            cfg.fps=min(cfg.fps,5)
            cfg.imgsz=min(cfg.imgsz,480)
            cfg.max_det=min(cfg.max_det,15)
        pipeline=await asyncio.to_thread(lambda:Pipeline(cfg,*requested(cfg)))
        if u and cfg.persist:
            with Session.begin() as s:
                rec=DetectionSession(owner_id=u.id); s.add(rec); s.flush(); id=rec.id
            active_sessions.add(id)
        await ws.send_json({'type':'ready','session_id':id,'device':pipeline.device,'warning':pipeline.warning,'age_provider':pipeline.age.provider})
        began=time.monotonic()
        while time.monotonic()-began<(8*3600 if u else 30*60):
            msg=await asyncio.wait_for(ws.receive(),180)
            if msg['type']=='websocket.disconnect': break
            blob=msg.get('bytes')
            if msg.get('text') in {'ping','pause'}:
                if msg.get('text')=='pause': pipeline.break_continuity()
                await ws.send_json({'type':'pong'}); continue
            if blob is None: raise ValueError('Expected JPEG video frame')
            t=time.monotonic()
            if u and t-last_auth>30:
                if not await asyncio.to_thread(auth.current,token): raise ValueError('Your sign-in expired')
                last_auth=t
            if t-last_frame < .86/cfg.fps:
                await ws.send_json({'type':'skipped'}); continue
            if last_done and (t-last_done)>max(1.5, 3.5/cfg.fps): pipeline.break_continuity()
            last_frame=t
            result=await asyncio.to_thread(lambda:pipeline.process(decode(blob)))
            last_done=time.monotonic()
            if id:
                for p in result['people']:
                    if p['id'] not in recorded: recorded.add(p['id']); pending.append(p)
                if t-last_save>3:
                    await asyncio.to_thread(save_snapshot,id,result['summary'],pending); pending=[]; last_save=t
            await ws.send_json({'type':'result',**result})
    except (WebSocketDisconnect,asyncio.TimeoutError): pass
    except Exception as e:
        import logging
        logging.getLogger('uvicorn.error').exception('Live stream ended')
        try:
            await ws.send_json({'type':'error','detail':str(e)[:280] if isinstance(e,ValueError) else 'Model error. Check server logs and restart the stream.'})
        except (WebSocketDisconnect,RuntimeError): pass
    finally:
        sockets.discard(stream_key)
        if id:
            try: await asyncio.to_thread(save_snapshot,id,result.get('summary') if result else None,pending,True)
            finally: active_sessions.discard(id)
        try: await ws.close()
        except (RuntimeError,WebSocketDisconnect): pass
