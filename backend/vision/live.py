import math
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from .age import AgeEngine, tensor_input
from .config import DEVICE, LABELS, THREADS

cv2.setNumThreads(1)
torch.set_num_threads(THREADS)

def now(): return datetime.now(timezone.utc).isoformat()

def area(b): return max(0,b[2]-b[0])*max(0,b[3]-b[1])

def overlap(a,b): return area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))

def iou(a,b): return overlap(a,b)/max(1,area(a)+area(b)-overlap(a,b))

@dataclass
class Face:
    box: list[float]
    landmarks: list[list[float]]
    score: float

def associate(people, faces):
    """Independent face proposals; abstain on close margins and face conflicts."""
    proposals = {}
    for i, face in enumerate(faces):
        x,y,X,Y = face.box
        fx,fy = (x+X)/2,(y+Y)/2
        candidates = []
        for j, p in enumerate(people):
            a,b,c,d = p
            w,h = max(1,c-a),max(1,d-b)
            if not (a <= fx <= c and b <= fy <= b+.61*h): continue
            contained = overlap(p,face.box)/max(1,area(face.box))
            if contained < .8 or (X-x) > .95*w or (Y-y) > .65*h: continue
            dist = math.hypot((fx-(a+c)/2)/w,(fy-(b+.16*h))/h)
            score = contained - .80*dist
            if score >= .62: candidates.append((score,j))
        candidates.sort(reverse=True)
        if candidates and (len(candidates)==1 or candidates[0][0]-candidates[1][0] >= .12):
            score,j = candidates[0]
            proposals.setdefault(j, []).append((score,i))
    return {j: faces[rows[0][1]] for j,rows in proposals.items() if len(rows)==1}

# Five-point similarity target with margin for a full face rather than an eye crop.
CANONICAL = np.array([[75,92],[149,92],[112,129],[84,163],[140,163]], dtype=np.float32)

def align_face(frame, face, min_size=32, minimum_blur=30.):
    h,w = frame.shape[:2]
    x,y,X,Y = face.box
    if min(X-x,Y-y) < min_size: return None,'too small'
    if overlap([0,0,w,h],face.box) < .96*area(face.box): return None,'clipped'
    if face.score < .82: return None,'low face confidence'
    src = np.asarray(face.landmarks, dtype=np.float32)
    if src.shape != (5,2) or not np.isfinite(src).all(): return None,'landmarks unavailable'
    if not ((src[:,0] >= x) & (src[:,0] <= X) & (src[:,1] >= y) & (src[:,1] <= Y)).all():
        return None,'landmarks not visible'
    eyes = sorted(src[:2],key=lambda q:q[0]); mouth = sorted(src[3:],key=lambda q:q[0]); nose = src[2]
    src = np.asarray([*eyes,nose,*mouth],np.float32)
    eye_mid = (src[0]+src[1])/2
    span = np.linalg.norm(src[1]-src[0]); mouth_span = np.linalg.norm(src[4]-src[3]); mouth_y = src[3:,1].mean()
    if not (.22*(X-x) < span < .85*(X-x) and mouth_span>.30*span and
            abs(nose[0]-eye_mid[0]) < .44*span and eye_mid[1] < nose[1] < mouth_y and mouth_y-eye_mid[1] > .36*span):
        return None,'pose or occlusion'
    roi = frame[max(0,int(y)):min(h,math.ceil(Y)),max(0,int(x)):min(w,math.ceil(X))]
    if min(roi.shape[:2]) < 2: return None,'too small'
    gray = cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),(96,96),interpolation=cv2.INTER_AREA)
    if np.std(gray) < 14: return None,'low contrast'
    if cv2.Laplacian(gray,cv2.CV_32F).var() < minimum_blur: return None,'blurred'
    affine,_ = cv2.estimateAffinePartial2D(src,CANONICAL,method=cv2.LMEDS)
    if affine is None: return None,'cannot align'
    residual = np.linalg.norm(src @ affine[:,:2].T + affine[:,2] - CANONICAL,axis=1).mean()
    if residual > 15: return None,'pose or occlusion'
    return cv2.warpAffine(frame,affine,(224,224),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),'valid'

class FaceDetector:
    def __init__(self, path):
        self.engine = cv2.FaceDetectorYN.create(str(path),'',(320,320),.70,.30,200)
    def detect(self, frame):
        h,w = frame.shape[:2]
        ratio = min(1.,640/max(w,h))
        if ratio < 1:
            sample = cv2.resize(frame,(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA)
        else: sample = frame
        self.engine.setInputSize((sample.shape[1],sample.shape[0]))
        _, result = self.engine.detect(sample)
        faces = []
        if result is not None:
            sx,sy = w/sample.shape[1], h/sample.shape[0]
            for row in result[:75]:
                x,y,bw,bh = map(float,row[:4]); marks = [[float(px)*sx,float(py)*sy] for px,py in row[4:14].reshape(5,2)]
                faces.append(Face([x*sx,y*sy,(x+bw)*sx,(y+bh)*sy], marks,float(row[-1])))
        return faces

def resolve_device(choice):
    choice = DEVICE if choice == 'default' else choice
    if choice not in ('cpu','cuda','auto'): raise ValueError('Invalid hardware setting')
    if choice != 'cpu' and torch.cuda.is_available(): return 'cuda', None
    if choice == 'cuda': return 'cpu','CUDA is unavailable; inference is running on CPU.'
    return 'cpu', None

class StreamTracker(BYTETracker):
    @staticmethod
    def reset_id():
        # Let Ultralytics allocate globally unique internal IDs for this process.
        return None

class Pipeline:
    def __init__(self, settings, yolo:Path, face:Path, age:Path):
        self.cfg = settings
        self.device, self.warning = resolve_device(settings.device)
        # Prefer ONNX on CPU for the stock age model; use the age-only .pt sibling on CUDA.
        for p in (yolo, face, age):
            if not p.is_file(): raise ValueError(f'Model missing: {p.name}. Run the model installer.')
        self.det = YOLO(str(yolo),task='detect')
        self.person_classes = [int(i) for i,n in self.det.names.items() if n.strip().lower() == 'person']
        if not self.person_classes: raise ValueError('Live YOLO checkpoint must have a class named person')
        self.face = FaceDetector(face)
        self.age = AgeEngine(age,self.device)
        args = IterableSimpleNamespace(track_high_thresh=max(.25,settings.conf),track_low_thresh=.1,
                    new_track_thresh=max(.30,settings.conf),track_buffer=12,match_thresh=.8,fuse_score=True)
        self.tracker = StreamTracker(args,frame_rate=30)
        self.ids = {}
        self.frame=0; self.states={}; self.first=set(); self.fps=deque(maxlen=15); self.timeline=deque(maxlen=40)
        self.face_count=0; self.age_count=0; self.unavailable=0; self.od=0; self.yolo_sum=0.; self.age_sum=0.; self.lat_sum=0.
        self.hist=Counter()
    def break_continuity(self):
        self.tracker.reset()
        for k,state in self.states.items():
            if state['frame']==self.frame: self.timeline.append({'at':now(),'type':'inactive','id':k})
        self.states.clear(); self.fps.clear()

    def process(self, frame):
        t=time.perf_counter(); self.fps.append(t); self.frame+=1; at=now()
        opts=self.cfg
        pred = self.det.predict(frame, conf=min(.1,opts.conf), iou=opts.iou, imgsz=opts.imgsz,
               max_det=opts.max_det, classes=self.person_classes, device=self.device, verbose=False)[0]
        b = pred.boxes.cpu().numpy()
        tr = self.tracker.update(b, frame)
        faces = self.face.detect(frame) if len(tr) else []
        self.face_count += len(faces)
        chosen = associate([row[:4] for row in tr], faces)
        people, batch, refs = [], [], []
        visible = set()
        for j, row in enumerate(tr):
            x,y,X,Y,k,conf = map(float,row[:6]); internal=int(k)
            k=self.ids.setdefault(internal,len(self.ids)+1)
            if conf < opts.conf: continue
            visible.add(k)
            new = k not in self.first
            self.first.add(k)
            state = self.states.setdefault(k,{'id':k,'first_seen':at,'frame':-100,'probs':None,'samples':0,'face':None})
            continuous = self.frame-state['frame']==1
            state['frame']=self.frame; state['last_seen']=at
            if new: self.timeline.append({'at':at,'type':'entered','id':k})
            person={'id':k,'box':[x,y,X,Y],'yolo_confidence':conf,'face':None,'face_status':'not reliably associated',
                    'age_range':None,'age_confidence':None,'probabilities':None,'age_status':'unavailable',
                    'first_seen':state['first_seen'],'last_seen':at}
            if j in chosen:
                f=chosen[j]
                person['face']={'box':f.box,'landmarks':f.landmarks,'confidence':f.score}
                chip,status=align_face(frame,f)
                person['face_status']=status
                if chip is not None:
                    if not continuous or state['face'] is None or iou(state['face'],f.box)<.22:
                        state.update(probs=None,samples=0)
                    state['face']=f.box; batch.append(tensor_input(chip)); refs.append((state,person))
                else: state.update(probs=None,samples=0,face=None)
            else: state.update(probs=None,samples=0,face=None)
            people.append(person)
        for k,state in list(self.states.items()):
            if k not in visible and state['frame']==self.frame-1: self.timeline.append({'at':at,'type':'inactive','id':k})
            if self.frame-state['frame']>20: self.states.pop(k)
        if batch:
            for (state,p), v in zip(refs,self.age.probabilities(np.stack(batch))):
                state['probs'] = v if state['probs'] is None else .65*state['probs']+.35*v
                state['samples'] += 1
                probs=state['probs']; idx=int(np.argmax(probs)); confidence=float(probs[idx]); margin=float(np.sort(probs)[-1]-np.sort(probs)[-2])
                p['probabilities']={name:float(val) for name,val in zip(LABELS,probs)}
                if state['samples'] < 2: p['age_status']='stabilizing'
                elif confidence < opts.age_conf or margin < .10: p['age_status']='uncertain'
                else:
                    p.update(age_range=LABELS[idx],age_confidence=confidence,age_status='approximate prediction')
                    self.age_count+=1; self.age_sum+=confidence; self.hist[LABELS[idx]]+=1
        self.od+=len(people); self.yolo_sum+=sum(p['yolo_confidence'] for p in people)
        self.unavailable += sum(p['age_range'] is None for p in people)
        ms=(time.perf_counter()-t)*1000; self.lat_sum+=ms
        fps=(len(self.fps)-1)/(self.fps[-1]-self.fps[0]) if len(self.fps)>1 else None
        return {'width':frame.shape[1],'height':frame.shape[0],'at':at,'people':people,'timeline':list(self.timeline),
                'visible_faces':len(faces),'device':self.device,'age_provider':self.age.provider,'warning':self.warning,'fps':fps,'latency_ms':ms,
                'summary':{'unique_tracks':len(self.first),'visible':len(people),'observations':self.od,'faces':self.face_count,
                 'age_success':self.age_count,'age_unavailable':self.unavailable,'average_yolo':self.yolo_sum/max(1,self.od),
                 'average_age':self.age_sum/max(1,self.age_count),'average_latency_ms':self.lat_sum/self.frame,'distribution':dict(self.hist)}}
