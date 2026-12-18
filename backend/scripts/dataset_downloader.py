import argparse
import json
from pathlib import Path
import random
import shutil
import tempfile
import zipfile
from scripts.download_models import acquire
from scripts.dataset_preprocessor import fairface
from vision.datasets import unpack, content_root, prepare, summary, atomic_json, safe_member

CATALOG=Path(__file__).with_name('dataset_manifest.json')
FAIR_IDS={'images.zip':'1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86','train.csv':'1i1L3Yqwaio7YSOCj7ftgk8ZZchPG7dmH','val.csv':'1wOdja-ezstMEp81tX1a-EYkFebev4h7D'}
COCO_FILES={'train2017.zip':'https://images.cocodataset.org/zips/train2017.zip','val2017.zip':'https://images.cocodataset.org/zips/val2017.zip','annotations_trainval2017.zip':'https://images.cocodataset.org/annotations/annotations_trainval2017.zip'}

def coco128(work,out):
    archive=acquire(work/'coco128.zip','https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip')
    extracted=work/'extracted'; extracted.mkdir()
    with zipfile.ZipFile(archive) as z:
        infos=z.infolist()
        if len(infos)>5000: raise ValueError('Unexpected COCO128 archive file count')
        for entry in infos:
            member=safe_member(entry.filename)
            if entry.is_dir(): continue
            if member.suffix.lower() not in {'.jpg','.jpeg','.png','.txt'}: continue
            if entry.file_size>25*1024**2 or entry.file_size/max(1,entry.compress_size)>250: raise ValueError('COCO128 member exceeds size limit')
            dst=extracted.joinpath(*member.parts); dst.parent.mkdir(parents=True,exist_ok=True)
            with z.open(entry) as src,dst.open('xb') as target: shutil.copyfileobj(src,target,1024**2)
    root=content_root(extracted)
    imgs=sorted((root/'images'/'train2017').glob('*.jpg')); random.Random(42).shuffle(imgs)
    if len(imgs)<30: raise ValueError('Unexpected COCO128 archive')
    out.mkdir(parents=True,exist_ok=False)
    from ultralytics.utils import ROOT as ULTRA_ROOT
    import yaml
    names=yaml.safe_load((ULTRA_ROOT/'cfg'/'datasets'/'coco128.yaml').read_text('utf-8'))['names']
    (out/'classes.txt').write_text('\n'.join(names[i] for i in range(len(names)))+'\n','utf-8')
    for i,img in enumerate(imgs):
        split='test' if i<len(imgs)//10 else 'val' if i<len(imgs)//5 else 'train'
        a=out/'images'/split; b=out/'labels'/split; a.mkdir(parents=True,exist_ok=True); b.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(img,a/img.name); label=img.with_suffix('.txt').name; old=root/'labels'/'train2017'/label
        if old.exists(): shutil.copyfile(old,b/label)
        else: (b/label).touch()
    return prepare(out,'yolo')

def main():
    p=argparse.ArgumentParser(description='Download and prepare official datasets; terms acceptance required')
    p.add_argument('dataset',choices=['coco128','coco','fairface']); p.add_argument('output',type=Path)
    p.add_argument('--accept-terms',action='store_true'); a=p.parse_args()
    source=json.loads(CATALOG.read_text('utf-8'))[a.dataset]
    if not a.accept_terms: p.error(f'Review {source["source"]} and {source["license_url"]}; then add --accept-terms')
    out=a.output.resolve()
    if out.exists(): p.error('Choose a new output directory')
    if a.dataset=='coco':
        out.mkdir(parents=True)
        for name,url in COCO_FILES.items(): acquire(out/name,url,limit=24*1024**3)
        result=dict(source,download_status='downloaded',validation_status='not prepared',images=None,annotations=None,classes=None)
    else:
        with tempfile.TemporaryDirectory() as d:
            work=Path(d)
            if a.dataset=='coco128': meta=coco128(work,out)
            else:
                for name,id_ in FAIR_IDS.items(): acquire(work/name,f'https://drive.usercontent.google.com/download?id={id_}&export=download&confirm=t')
                images=work/'images'; unpack(work/'images.zip',images,max_bytes=6*1024**3)
                meta=fairface(images,work/'train.csv',work/'val.csv',out)
        result=dict(source,download_status='downloaded',validation_status='validated',**summary(meta))
    atomic_json(out/'source-manifest.json',result)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
