import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time
from sqlalchemy import select
from .config import RUNS
from .db import Dataset,Model,Session,TrainingJob

ACTIVE={'running','queued','cancelling'}

def read_json(path):
    return json.loads(path.read_text('utf-8')) if path.exists() else {}

def read_tail(path, size=16000):
    if not path.exists(): return ''
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-size)); return f.read().decode('utf-8','replace')

class Manager:
    def __init__(self): self.task=None
    def recover(self):
        with Session.begin() as s:
            for job in s.scalars(select(TrainingJob).where(TrainingJob.status.in_(ACTIVE))):
                job.status='interrupted'; job.logs+='\nBackend restarted. Resume from the last completed checkpoint if available.'
    def cancel(self,jobid):
        path=RUNS/str(jobid); path.mkdir(parents=True,exist_ok=True); (path/'cancel').touch()
    async def execute(self,jid,requested_model=None):
        work=RUNS/str(jid); work.mkdir(parents=True,exist_ok=True)
        log=work/'worker.log'; proc=None; start_cancel=None
        try:
            with Session.begin() as s:
                job=s.get(TrainingJob,jid); spec=job.configuration.copy()
                if job.status=='cancelling': job.status='cancelled'; return
                job.status='running'; d=s.get(Dataset,job.dataset_id) if job.dataset_id else None
                m=s.get(Model,job.model_id) if job.model_id else None
            specfile=work/'spec.json'; specfile.write_text(json.dumps(spec),'utf-8')
            cmd=[sys.executable,'-u','-m','vision.jobs','--spec',str(specfile),'--work',str(work)]
            if d: cmd+=['--dataset',d.path]
            if m: cmd+=['--model',m.file_path]
            if spec.get('resume_id'): cmd+=['--resume',str(RUNS/str(spec['resume_id'])/'last.pt')]
            with log.open('wb') as f:
                proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    await asyncio.sleep(.8)
                    progress=read_json(work/'progress.json')
                    with Session.begin() as s:
                        j=s.get(TrainingJob,jid)
                        if progress: j.progress=progress['progress']; j.metrics=progress['metrics']
                        j.logs=read_tail(log)
                    if (work/'cancel').exists():
                        if start_cancel is None: start_cancel=time.monotonic()
                        elif time.monotonic()-start_cancel>15: proc.kill()
            result=read_json(work/'result.json')
            with Session.begin() as s:
                job=s.get(TrainingJob,jid); job.logs=read_tail(log)
                if (work/'cancel').exists() or proc.returncode==75: job.status='cancelled'
                elif proc.returncode!=0 or not result: job.status='failed'
                else:
                    job.status='completed'; job.progress=1.; job.metrics=result['metrics']
                    if spec['action']=='train':
                        artifact=Path(result['artifact']).resolve()
                        if not artifact.is_relative_to(work.resolve()) or not artifact.is_file(): raise ValueError('Missing model artifact')
                        published=Model(name=f'{spec["kind"].upper()} experiment {jid}',model_type=spec['kind'],version=f'job-{jid}',
                            file_path=str(artifact),metrics=result['metrics'],source=f'Training job #{jid}')
                        s.add(published); s.flush(); job.model_id=published.id
                    elif spec['action']=='evaluate' and m:
                        current=s.get(Model,m.id); current.metrics={**current.metrics,'latest_test':{'job_id':jid,**result['metrics']}}
        except asyncio.CancelledError:
            if proc and proc.poll() is None: proc.kill(); await asyncio.to_thread(proc.wait)
            with Session.begin() as s:
                job=s.get(TrainingJob,jid); job.status='interrupted'; job.logs=read_tail(log)+'\nBackend stopped.'
            raise
        except Exception as e:
            if proc and proc.poll() is None: proc.kill(); await asyncio.to_thread(proc.wait)
            with Session.begin() as s:
                job=s.get(TrainingJob,jid); job.status='failed'; job.logs=read_tail(log)+f'\nJob manager: {e}'
