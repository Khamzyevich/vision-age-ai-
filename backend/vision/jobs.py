"""One trusted background process per job, with checkpoints stored on the persistent volume."""
import argparse
import csv
import json
import math
import os
import random
import shutil
from pathlib import Path

from .config import THREADS, LABELS
from .datasets import atomic_json

class Cancelled(Exception): pass

def check_cancel(work):
    if (work/'cancel').exists(): raise Cancelled('Cancellation requested')

def report(work, fraction, metrics=None, message=None):
    if message: print(message,flush=True)
    atomic_json(work/'progress.json',{'progress':fraction, 'metrics':metrics or {}})

def seeds():
    import cv2, torch, numpy as np
    cv2.setNumThreads(1); torch.set_num_threads(THREADS)
    torch.manual_seed(42); np.random.seed(42); random.seed(42)

def age_loader(root,split,batch,augment=False,shuffle=False):
    import cv2, torch
    from .age import tensor_input
    rows=[r for r in json.loads((root/'vision-dataset.json').read_text('utf-8'))['records'] if r['split']==split]
    aug=None
    if augment:
        import albumentations as A
        aug=A.Compose([A.HorizontalFlip(p=.5),A.RandomBrightnessContrast(.12,.12,p=.4),A.GaussianBlur(blur_limit=(3,3),p=.13),
              A.Rotate(limit=8,border_mode=cv2.BORDER_REFLECT_101,p=.25),A.ImageCompression(quality_range=(75,100),p=.20)])
    class Faces(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self,k):
            record=rows[k]
            # imdecode preserves Unicode path support on Windows.
            import numpy as np
            im=cv2.imdecode(np.fromfile(root/record['file'],np.uint8),cv2.IMREAD_COLOR)
            if im is None: raise ValueError('Dataset image became unreadable')
            im=cv2.resize(im,(224,224))
            if aug: im=aug(image=im)['image']
            return torch.from_numpy(tensor_input(im)),record['label']
    return torch.utils.data.DataLoader(Faces(),batch_size=batch,shuffle=shuffle,num_workers=0)

def age_metrics(probs, truth):
    import numpy as np
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    pred=probs.argmax(1); correct=pred==truth; conf=probs.max(1)
    pp,rr,ff,nn=precision_recall_fscore_support(truth,pred,labels=list(range(8)),zero_division=0)
    bins=[]; ece=0.
    for i in range(10):
        mask=(conf>=i/10)&((conf<(i+1)/10) if i<9 else (conf<=1))
        n=int(mask.sum()); a=float(correct[mask].mean()) if n else None; c=float(conf[mask].mean()) if n else None
        if n: ece+=n/len(truth)*abs(a-c)
        bins.append({'from':i/10,'to':(i+1)/10,'count':n,'accuracy':a,'confidence':c})
    return {'samples':len(truth),'accuracy':float(correct.mean()),'macro_f1':float(ff[nn>0].mean()),
        'macro_f1_scope':'age groups with test support','confusion_matrix':confusion_matrix(truth,pred,labels=list(range(8))).tolist(),
        'labels':list(LABELS),'per_group':{label:{'precision':float(p) if int(n) else None,'recall':float(r) if int(n) else None,
            'f1':float(f) if int(n) else None,'support':int(n)} for label,p,r,f,n in zip(LABELS,pp,rr,ff,nn)},
        'calibration':{'expected_calibration_error':float(ece),'bins':bins},'mae':None,
        'mae_reason':'Binned labels and open-ended 70+ do not specify numeric ages.'}

def evaluate_age(model, root, spec, work, split='test'):
    import numpy as np
    from .age import AgeEngine
    engine=AgeEngine(model,spec['device']); ps=[]; ys=[]
    for x,y in age_loader(root,split,spec['batch']):
        check_cancel(work); ps.append(engine.probabilities(x.numpy())); ys.extend(y.tolist())
    return {'split':split,**age_metrics(np.concatenate(ps),np.asarray(ys)),
       'limitation':'Image-level split with exact duplicate check; no identity labels. Audit near-duplicate leakage and overlap with pretraining. Confidence is not calibrated for live use.'}

def save_torch(payload,path):
    import torch
    tmp=path.with_suffix('.partial.pt'); torch.save(payload,tmp); tmp.replace(path)

def train_age(work,root,model,spec,resume):
    import torch
    from .age import architecture
    device=spec['device']; emax=spec['epochs']; net=architecture('age8')
    ck=None
    if resume or model:
        ck=torch.load(resume or model,map_location='cpu',weights_only=True)
        state=ck['model']
        if ck['mode']=='fairface9': state={k:v for k,v in state.items() if not k.startswith('fc.')}
        net.load_state_dict(state,strict=ck['mode']=='age8')
    net.to(device)
    if spec['optimizer']=='AdamW': opt=torch.optim.AdamW(net.parameters(),lr=spec['lr'])
    else: opt=torch.optim.SGD(net.parameters(),lr=spec['lr'],momentum=.9)
    loss=torch.nn.CrossEntropyLoss(); start=0; best=float('inf'); history=[]
    if resume:
        opt.load_state_dict(ck['optimizer']); start=ck['epoch']; best=ck['best']; history=ck['history']
        if start>=emax: raise ValueError('Age resume requires a larger total epoch limit than the checkpoint epoch')
        if (resume.parent/'best.pt').is_file(): shutil.copyfile(resume.parent/'best.pt',work/'best.pt')
    train=age_loader(root,'train',spec['batch'],spec['augment'],True); val=age_loader(root,'val',spec['batch'])
    for epoch in range(start,emax):
        check_cancel(work); net.train(); train_sum=0.; count=0
        for i,(x,y) in enumerate(train,1):
            check_cancel(work); x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            l=loss(net(x),y); l.backward(); opt.step(); train_sum+=l.item()*len(y); count+=len(y)
            if i==1 or i%10==0 or i==len(train): report(work,(epoch+.90*i/len(train))/emax,{'epoch':epoch+1,'batch':i,'training_loss':train_sum/count,'history':history})
        net.eval(); total=0.; correct=0; val_n=0
        with torch.inference_mode():
            for x,y in val:
                check_cancel(work); x,y=x.to(device),y.to(device); z=net(x)
                total+=loss(z,y).item()*len(y); correct+=int((z.argmax(1)==y).sum().item()); val_n+=len(y)
        row={'epoch':epoch+1,'training_loss':train_sum/count,'validation_loss':total/val_n,'validation_accuracy':correct/val_n}
        history.append(row); update=row['validation_loss']<best; best=min(best,row['validation_loss'])
        payload={'mode':'age8','model':net.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'best':best,'history':history}
        save_torch(payload,work/'last.pt')
        if update: save_torch({'mode':'age8','model':net.state_dict()},work/'best.pt')
        report(work,(epoch+1)/emax,{'history':history},f"Epoch {epoch+1}/{emax}: train loss {row['training_loss']:.4f}, validation loss {row['validation_loss']:.4f}")
    return work/'best.pt',{'training_history':history}

def yolo_train(work,root,model,spec,resume):
    from ultralytics import YOLO
    import torch
    net=YOLO(str(resume or model),task='detect')
    ckpt=work/'last.pt'
    def stop(_): check_cancel(work)
    def save(trainer):
        check_cancel(work)
        if trainer.last.exists():
            copy=ckpt.with_suffix('.partial.pt'); shutil.copyfile(trainer.last,copy); copy.replace(ckpt)
    def epoch(trainer):
        n=trainer.epoch+1
        m={k:float(v) for k,v in (trainer.metrics or {}).items() if isinstance(v,(float,int)) and math.isfinite(float(v))}
        report(work,min(1,n/max(1,trainer.epochs)),{'epoch':n,'validation':m},f'YOLO epoch {n}/{trainer.epochs}')
    net.add_callback('on_train_batch_start',stop)
    net.add_callback('on_val_batch_start',stop)
    net.add_callback('on_model_save',save)
    net.add_callback('on_fit_epoch_end',epoch)
    opts=dict(project=str(work),name='yolo',exist_ok=True,device=spec['device'] if spec['device']=='cpu' else 0,
              workers=0,plots=False,verbose=False)
    data=str(root/'vision-data.yaml')
    if resume:
        raw=torch.load(resume,map_location='cpu',weights_only=False)
        n=int(raw.get('epoch',-1))+1
        if not 0<n<int(raw.get('train_args',{}).get('epochs',0)):
            raise ValueError('YOLO full resume is only for unfinished native checkpoints; use a model as warm start for new epochs')
        # Native resume restores most original options. Allocate new outputs, not the previous job's directory.
        raw['train_args'].update(project=str(work), name='yolo', exist_ok=True, save_dir=str(work/'yolo'), data=data,
                                 plots=False, workers=0, device=opts['device'])
        local=work/'resume-input.pt'; torch.save(raw,local)
        net=YOLO(str(local),task='detect'); net.add_callback('on_train_batch_start',stop); net.add_callback('on_val_batch_start',stop)
        net.add_callback('on_model_save',save); net.add_callback('on_fit_epoch_end',epoch)
        net.train(resume=True,device=opts['device'])
    else:
        aug=spec['augment']
        net.train(data=data,epochs=spec['epochs'],batch=spec['batch'],imgsz=spec['imgsz'],lr0=spec['lr'],optimizer=spec['optimizer'],
                  hsv_h=.015 if aug else 0,hsv_s=.5 if aug else 0,hsv_v=.25 if aug else 0,fliplr=.5 if aug else 0,
                  translate=.10 if aug else 0,scale=.35 if aug else 0,mosaic=.6 if aug else 0,close_mosaic=0,**opts)
    stage=Path(net.trainer.save_dir); artifact=stage/'weights'/'best.pt'
    if not artifact.is_file(): raise ValueError('YOLO did not produce best.pt')
    shutil.copyfile(artifact,work/'best.pt'); hist=[]
    path=stage/'results.csv'
    if path.exists():
        with path.open(newline='') as f:
            for row in csv.DictReader(f,skipinitialspace=True):
                hist.append({k.strip():float(v) for k,v in row.items() if v and math.isfinite(float(v))})
    return work/'best.pt',{'training_history':hist}

def evaluate_yolo(model,root,spec,work):
    from ultralytics import YOLO
    net=YOLO(str(model),task='detect')
    net.add_callback('on_val_batch_start',lambda _:check_cancel(work))
    result=net.val(data=str(root/'vision-data.yaml'),split='test',batch=spec['batch'],imgsz=spec['imgsz'],
        device=spec['device'] if spec['device']=='cpu' else 0,workers=0,plots=True,verbose=False,
        project=str(work),name='eval',exist_ok=True)
    matrix=result.confusion_matrix.matrix
    return {'split':'test','samples':int(json.loads((root/'vision-dataset.json').read_text())['counts']['test']),
            'precision':float(result.box.mp),'recall':float(result.box.mr),'mAP50':float(result.box.map50),'mAP50_95':float(result.box.map),
            'confusion_matrix':matrix.astype(int).tolist(),'matrix_axes':'predicted rows, actual columns',
            'labels':[v for _,v in sorted(result.names.items())]+['background'],
            'speed_ms_per_image':{k:float(v) for k,v in result.speed.items()},
            'limitation':'Verify this test set is independent of any upstream pretraining before using these values as a benchmark.'}

def export_yolo(model, spec, work):
    import onnx
    import numpy as np
    from ultralytics import YOLO
    from .age import ort_session
    tmp=work/'export-input.pt'; shutil.copyfile(model,tmp)
    try:
        exported=Path(YOLO(str(tmp),task='detect').export(format='onnx',opset=17,imgsz=spec['imgsz'],simplify=False,device='cpu'))
        onnx.checker.check_model(str(exported)); session=ort_session(exported); meta=session.get_inputs()[0]
        x=np.linspace(0,1,num=3*spec['imgsz']**2,dtype=np.float32).reshape(1,3,spec['imgsz'],spec['imgsz'])
        out=session.run(None,{meta.name:x})[0]
        if out.ndim!=3 or not np.isfinite(out).all(): raise ValueError('Invalid ONNX detection outputs')
        path=work/'model.onnx'; exported.replace(path)
    finally: tmp.unlink(missing_ok=True)
    return path,{'verified':'ONNX load and raw forward inference','output_shape':list(out.shape)}

def run(spec,work,root,model,resume):
    import torch
    if spec['device']=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA requested but unavailable; restart this job with CPU')
    seeds(); work.mkdir(parents=True,exist_ok=True); check_cancel(work)
    report(work,0.,message=f"Starting {spec['kind']} {spec['action']} on {spec['device'].upper()}")
    action=spec['action']; kind=spec['kind']; artifact=None
    if action=='train':
        artifact,metrics=(train_age if kind=='age' else yolo_train)(work,root,model,spec,resume)
    elif action=='evaluate': metrics=(evaluate_age if kind=='age' else evaluate_yolo)(model,root,spec,work)
    else:
        if kind=='age':
            from .age import export_age
            artifact=work/'model.onnx'; metrics=export_age(model,artifact); metrics.pop('path',None)
        else: artifact,metrics=export_yolo(model,spec,work)
    check_cancel(work)
    atomic_json(work/'result.json',{'artifact':str(artifact) if artifact else None,'metrics':metrics})
    report(work,1.,metrics,'Completed')

def main():
    p=argparse.ArgumentParser(description='Run an actual local training, evaluation or export job')
    p.add_argument('--spec',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--dataset',type=Path); p.add_argument('--model',type=Path); p.add_argument('--resume',type=Path)
    a=p.parse_args()
    from .schema import JobSpec
    spec=JobSpec.model_validate_json(a.spec.read_text('utf-8')).model_dump()
    try: run(spec,a.work,a.dataset,a.model,a.resume)
    except Cancelled: raise SystemExit(75)

if __name__=='__main__': main()
