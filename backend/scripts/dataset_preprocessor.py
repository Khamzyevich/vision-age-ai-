"""Prepare official face labels, align licensed custom portrait sets, or convert COCO boxes."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import random
import shutil
from vision.datasets import content_root, label_index, split_records, safe_member, prepare, summary

def fairface(images, train_csv, validation_csv, out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for official, labels in [('train',train_csv),('test',validation_csv)]:
        with Path(labels).open(encoding='utf-8-sig',newline='') as fh:
            for i,r in enumerate(csv.DictReader(fh)):
                age=r['age']; label=label_index(age); src=images/safe_member(r['file'])
                file=f'faces/{official}-{i:06d}{src.suffix.lower()}'
                (out/'faces').mkdir(exist_ok=True)
                shutil.copyfile(src,out/file)
                rows.append(dict(file=file,age=age,label=label,split=official))
    write_labels(out,split_records(rows,official_test=True))
    return prepare(out,'age')

def write_labels(out, rows):
    with (out/'labels.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['file','age','split'],extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)

def align_custom(source,out):
    import cv2
    from vision.config import MODELS,FACE_MODEL
    from vision.live import FaceDetector, align_face
    face=FaceDetector(MODELS/FACE_MODEL); out.mkdir(parents=True,exist_ok=False); (out/'faces').mkdir()
    rows=[]; rejects=[]
    with (source/'labels.csv').open(encoding='utf-8-sig',newline='') as f:
        for i,r in enumerate(csv.DictReader(f)):
            file=safe_member(r['file']); path=(source/file).resolve()
            if not path.is_relative_to(source.resolve()): raise ValueError('Unsafe source path')
            bgr=cv2.imread(str(path)); faces=face.detect(bgr) if bgr is not None else []
            chip,reason=align_face(bgr,faces[0]) if len(faces)==1 else (None,'expected one clear face')
            if chip is None:
                rejects.append({'file':str(file),'reason':reason}); continue
            relative=f'faces/{i:08d}.png'
            if not cv2.imwrite(str(out/relative),chip): raise ValueError('Face write failed')
            rows.append(dict(file=relative,age=r['age'],label=label_index(r['age']),split=r.get('split','')))
    (out/'rejected.json').write_text(json.dumps(rejects,indent=2),'utf-8')
    if rows and not any(r['split'] for r in rows): rows=split_records(rows)
    write_labels(out,rows)
    return prepare(out,'age')

def coco2017(train_dir, train_json, val_dir, val_json, out):
    out.mkdir(parents=True,exist_ok=False); (out/'classes.txt').write_text('person\n','utf-8')
    for origin, annotations, tag in [(train_dir,train_json,'train'),(val_dir,val_json,'val')]:
        doc=json.loads(annotations.read_text('utf-8'))
        person=next(x['id'] for x in doc['categories'] if x['name']=='person')
        boxes=defaultdict(list)
        for a in doc['annotations']:
            if a['category_id']==person and not a.get('iscrowd'): boxes[a['image_id']].append(a['bbox'])
        keys=sorted(x['id'] for x in doc['images']); random.Random(42).shuffle(keys)
        held=set(keys[:len(keys)//2]) if tag=='val' else set()
        for data in doc['images']:
            split='test' if data['id'] in held else tag
            imgpath=out/'images'/split; labelpath=out/'labels'/split
            imgpath.mkdir(parents=True,exist_ok=True); labelpath.mkdir(parents=True,exist_ok=True)
            name=safe_member(data['file_name'])
            if len(name.parts)!=1: raise ValueError('COCO image name must be a basename')
            shutil.copyfile(origin/name,imgpath/name)
            W,H=data['width'],data['height']; seen=set()
            for x,y,w,h in boxes[data['id']]:
                a,b=max(0,x),max(0,y); c,d=min(W,x+w),min(H,y+h)
                if c>a and d>b: seen.add('0 '+' '.join(f'{v:.8f}' for v in [(a+c)/2/W,(b+d)/2/H,(c-a)/W,(d-b)/H]))
            (labelpath/name.with_suffix('.txt')).write_text('\n'.join(sorted(seen)),'utf-8')
    return prepare(out,'yolo')

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='kind',required=True)
    a=sub.add_parser('fairface'); args=[('images',a),('train_csv',a),('validation_csv',a),('output',a)]
    b=sub.add_parser('align-age'); args += [('source',b),('output',b)]
    c=sub.add_parser('coco'); args += [(v,c) for v in ('train_dir','train_json','val_dir','val_json','output')]
    for key,parser in args: parser.add_argument(key,type=Path)
    v=p.parse_args()
    if v.kind=='fairface': result=fairface(v.images,v.train_csv,v.validation_csv,v.output)
    elif v.kind=='align-age': result=align_custom(v.source,v.output)
    else: result=coco2017(v.train_dir,v.train_json,v.val_dir,v.val_json,v.output)
    print(json.dumps(summary(result),indent=2,ensure_ascii=False))

if __name__=='__main__': main()
