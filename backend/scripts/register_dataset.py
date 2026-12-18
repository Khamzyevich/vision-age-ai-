"""Register a validated local folder that already lives under VISION_DATA/datasets."""
import argparse
import json
from pathlib import Path
from sqlalchemy import select
from vision.config import DATASETS
from vision.datasets import prepare, summary
from vision.db import Base,Dataset,Session,engine

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('kind',choices=['age','yolo']);p.add_argument('path',type=Path);p.add_argument('--name')
    p.add_argument('--license'); p.add_argument('--source'); a=p.parse_args(); root=a.path.resolve()
    if root==DATASETS or not root.is_relative_to(DATASETS) or not root.is_dir(): p.error(f'Folder must be a prepared dataset under {DATASETS}')
    if any(v.is_symlink() for v in root.rglob('*')): p.error('Symbolic links are not allowed in registered datasets')
    manifest=root/'source-manifest.json'; data=json.loads(manifest.read_text('utf-8')) if manifest.is_file() else {}
    name=a.name or data.get('name') or root.name; source=a.source or data.get('source'); license_=a.license or data.get('license')
    if not source or not license_ or len(name)>100 or len(license_)>200: p.error('Actual source, name and license are required')
    Base.metadata.create_all(engine)
    with Session.begin() as s:
        if s.scalar(select(Dataset.id).where(Dataset.path==str(root))): p.error('Dataset already registered')
        meta=prepare(root,a.kind)
        d=Dataset(name=name,dataset_type=a.kind,path=str(root),source=source,license=license_,image_count=meta['images'],status='validated',
                  details={**summary(meta),'download_status':data.get('download_status','local import')})
        s.add(d); s.flush(); print(f'Dataset #{d.id}: {d.name}; {d.image_count} validated images')

if __name__=='__main__':main()
