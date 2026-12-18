import csv
import hashlib
import json
import math
import os
import random
import shutil
import stat
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from PIL import Image, UnidentifiedImageError
import yaml
from .config import LABELS, RAW_AGES

IMG = {'.jpg','.jpeg','.png','.webp'}
EXTRA = {'.txt','.csv','.json','.yaml','.yml'}
Image.MAX_IMAGE_PIXELS = 25_000_000
SPLITS = ('train','val','test')

def label_index(value):
    n = value.strip().replace('–','-')
    if n in RAW_AGES: return max(0,RAW_AGES.index(n)-1)
    if n == '0-9': return 0
    if n.isdecimal() and len(n) <= 3 and 0 <= int(n) <= 120: return min(int(n)//10,7)
    raise ValueError(f'Unsupported age label: {value[:40]}')

def atomic_json(path, data):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),'utf-8'); tmp.replace(path)

def safe_member(name):
    path = PurePosixPath(name)
    if (path.is_absolute() or not path.parts or '..' in path.parts or '\\' in name or ':' in name or
        any(ord(c)<32 for c in name) or len(name)>240 or len(path.parts)>8 or any(
            p.rstrip(' .')!=p or p.split('.')[0].lower() in {'con','prn','aux','nul',*(f'com{i}' for i in range(1,10)),*(f'lpt{i}' for i in range(1,10))}
            or any(c in '<>"|?*' for c in p) for p in path.parts)):
        raise ValueError('Unsafe archive or data path')
    return path

def unpack(archive, dest, max_bytes=2*1024**3, max_files=120_000):
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if len(infos)>max_files: raise ValueError('Too many ZIP members')
        names=set(); total=0
        for entry in infos:
            name=safe_member(entry.filename); key=str(name).casefold()
            if key in names: raise ValueError('ZIP contains conflicting paths')
            names.add(key); mode = stat.S_IFMT(entry.external_attr>>16)
            if mode not in (0,stat.S_IFDIR,stat.S_IFREG) or entry.flag_bits & 1:
                raise ValueError('Special or encrypted ZIP member')
            if entry.is_dir(): continue
            if name.suffix.lower() not in IMG|EXTRA: raise ValueError(f'Unsupported file extension: {name.suffix[:12]}')
            cap=25*1024**2 if name.suffix.lower() in IMG else 12*1024**2
            if entry.file_size>cap or entry.file_size/max(1,entry.compress_size)>250:
                raise ValueError('ZIP member exceeds decompression limits')
            total+=entry.file_size
            if total>max_bytes: raise ValueError('ZIP exceeds uncompressed size limit')
        for entry in infos:
            if not entry.is_dir():
                path=dest.joinpath(*safe_member(entry.filename).parts)
                path.parent.mkdir(parents=True,exist_ok=True)
                with z.open(entry) as src,path.open('xb') as out:
                    shutil.copyfileobj(src,out,1024**2)

def content_root(path):
    ch=list(path.iterdir())
    return ch[0] if len(ch)==1 and ch[0].is_dir() else path

def inspect_image(root, relative, hashes):
    relative=str(safe_member(relative))
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file() or path.suffix.lower() not in IMG:
        raise ValueError(f'Missing image: {relative}')
    try:
        with Image.open(path) as im:
            if min(im.size)<16 or max(im.size)>8000 or im.width*im.height>25_000_000 or im.format not in {'JPEG','PNG','WEBP'}:
                raise ValueError('Unsupported image size or format')
            im.verify()
        with Image.open(path) as im:
            rgb=im.convert('RGB')
            fingerprint=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
    except (OSError,ValueError,Image.DecompressionBombError,UnidentifiedImageError) as e:
        raise ValueError(f'Corrupt or unsupported image: {relative}') from e
    if fingerprint in hashes: raise ValueError(f'Duplicate image pixels: {relative} and {hashes[fingerprint]}')
    hashes[fingerprint]=relative
    return relative,fingerprint

def split_records(records,seed=42,official_test=False):
    rng=random.Random(seed); out=[]; strat=defaultdict(list)
    for r in records:
        if official_test and r.get('split')=='test': out.append(r)
        else: strat[r['label']].append(r)
    for values in strat.values():
        values=sorted(values,key=lambda r:r['file']); rng.shuffle(values)
        n=len(values)
        test=max(1,round(n*.15)) if n>=3 and not official_test else 0
        val=max(1,round(n*.15)) if n-test>=2 else 0
        for i,r in enumerate(values):
            out.append({**r,'split':'test' if i<test else 'val' if i<test+val else 'train'})
    if set(x['split'] for x in out)!=set(SPLITS): raise ValueError('Cannot construct three nonempty splits; provide more face samples per age range')
    return out

def prepare_age(root, seed=42, allow_splits=True):
    rows=[]; hashes={}
    csv_path=root/'labels.csv'
    if not csv_path.is_file(): raise ValueError('Age datasets require labels.csv with file,age columns')
    with csv_path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'file','age'} <= set(reader.fieldnames or []): raise ValueError('Age labels require file and age columns')
        allow_splits = allow_splits and 'split' in reader.fieldnames
        for r in reader:
            if not r.get('file') or not r.get('age'): raise ValueError('Missing age or image path in CSV')
            file,sha=inspect_image(root,r['file'],hashes)
            label=label_index(r['age']); split=(r.get('split') or '').strip()
            if allow_splits and split not in SPLITS: raise ValueError('Invalid split entry in age CSV')
            rows.append({'file':file,'label':label,'split':split,'pixel_sha256':sha})
    if not allow_splits: rows=split_records(rows,seed)
    if set(r['split'] for r in rows)!=set(SPLITS): raise ValueError('Age dataset needs nonempty train, val and test splits')
    if not {r['label'] for r in rows} <= {r['label'] for r in rows if r['split']=='train'}:
        raise ValueError('Every labelled age range must have a training example')
    counts=Counter(r['split'] for r in rows)
    return dict(records=rows, counts=dict(counts), images=len(rows), annotations=len(rows),classes=list(LABELS),
                class_counts=dict(Counter(LABELS[r['label']] for r in rows)),samples=[r['file'] for r in rows[:12]],
                split_protocol='Supplied split; exact decoded duplicate check' if allow_splits else f'Stratified image split (seed {seed}); no identity metadata')

def prepare_yolo(root):
    class_path=root/'classes.txt'
    if not class_path.is_file(): raise ValueError('YOLO datasets require classes.txt, one class per line')
    classes=[s.strip() for s in class_path.read_text('utf-8-sig').splitlines()]
    if not classes or len(classes)>100 or any(not v or len(v)>64 or not v.isprintable() for v in classes) or len({v.casefold() for v in classes})!=len(classes):
        raise ValueError('YOLO class names are empty, invalid, or repeated')
    counts={}; counters=Counter(); samples=[]; hashes={}; ann=0
    for split in SPLITS:
        img_dir=root/'images'/split; lbl=root/'labels'/split
        images=sorted(x for x in img_dir.rglob('*') if x.is_file() and x.suffix.lower() in IMG)
        if not images: raise ValueError(f'Empty YOLO image split: {split}')
        counts[split]=len(images); expected=set(); nlabels=0
        for p in images:
            rel=p.relative_to(root).as_posix()
            inspect_image(root,rel,hashes)
            label=lbl/p.relative_to(img_dir).with_suffix('.txt')
            if label in expected or not label.is_file() or label.stat().st_size>256000:
                raise ValueError(f'Missing, duplicate or oversized YOLO annotation for {rel}; use empty TXT for negatives')
            expected.add(label); seen=set()
            for i,line in enumerate(label.read_text('utf-8-sig').splitlines(),1):
                if not line.strip(): continue
                if i>500: raise ValueError(f'Too many annotations: {rel}')
                parts=line.split()
                try:
                    c=int(parts[0]); x,y,w,h=map(float,parts[1:]); row=(c,x,y,w,h)
                    eps=1e-5
                    if (not 0<=c<len(classes) or not all(math.isfinite(v) for v in row) or w<=0 or h<=0 or
                        min(x-w/2,y-h/2)<-eps or max(x+w/2,y+h/2)>1+eps or row in seen): raise ValueError
                except (ValueError,IndexError) as e:
                    raise ValueError(f'Invalid YOLO annotation at {label.relative_to(root)}:{i}') from e
                seen.add(row); counters[classes[c]]+=1; ann+=1; nlabels+=1
            if len(samples)<12: samples.append(rel)
        if set(lbl.rglob('*.txt'))!=expected or not nlabels:
            raise ValueError(f'Orphaned label file or no annotations in YOLO {split} split')
    names=dict(enumerate(classes)); spec={'path':str(root.absolute()), 'names':names,**{s:f'images/{s}' for s in SPLITS}}
    (root/'vision-data.yaml').write_text(yaml.safe_dump(spec,allow_unicode=True,sort_keys=False),'utf-8')
    return dict(images=sum(counts.values()),annotations=ann,classes=classes,class_counts=dict(counters),counts=counts,samples=samples,
                split_protocol='Supplied test split; checked decoded-pixel duplicates across all splits')

def prepare(root,kind):
    root=Path(root).resolve()
    result=prepare_age(root) if kind=='age' else prepare_yolo(root)
    atomic_json(root/'vision-dataset.json', result)
    return result

def summary(meta): return {k:v for k,v in meta.items() if k!='records'}
