"""Run actual CPU experiments on a very small subset (not an accuracy benchmark)."""
import argparse
import json
from pathlib import Path
import shutil
from vision.config import MODELS
from vision.datasets import prepare
from vision.jobs import run
from vision.schema import JobSpec

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('kind',choices=['age','yolo']);p.add_argument('dataset',type=Path);p.add_argument('work',type=Path)
    a=p.parse_args(); work=a.work.resolve(); work.mkdir(parents=True,exist_ok=False); data=a.dataset.resolve()
    if a.kind=='yolo':
        source=data; data=work/'subset'; data.mkdir(); shutil.copyfile(source/'classes.txt',data/'classes.txt')
        for split,n in [('train',6),('val',3),('test',3)]:
            images=source/'images'/split
            for image in sorted(images.glob('*.jpg')):
                label=source/'labels'/split/image.with_suffix('.txt').name
                if not label.is_file() or not label.read_text().strip(): continue
                for dest,copy in [(data/'images'/split,image),(data/'labels'/split,label)]:
                    dest.mkdir(parents=True,exist_ok=True);shutil.copyfile(copy,dest/copy.name)
                n-=1
                if n<=0:break
    model=MODELS/('yolo11n.pt' if a.kind=='yolo' else 'fairface-age.pt')
    spec=JobSpec(kind=a.kind,epochs=1,batch=2,imgsz=320,dataset_id=1,model_id=1,augment=False).model_dump()
    print('Validated splits:',prepare(data,a.kind)['counts']); train=work/'train'
    run(spec,train,data,model,None)
    assert (train/'best.pt').is_file() and (train/'last.pt').is_file()
    if a.kind=='age':
        run({**spec,'epochs':2},work/'resume',data,None,train/'last.pt')
        assert len(json.loads((work/'resume'/'result.json').read_text())['metrics']['training_history'])==2
    for action in ('evaluate','export'):
        dest=work/action
        run({**spec,'action':action},dest,data,train/'best.pt',None)
        result=json.loads((dest/'result.json').read_text())
        if action=='evaluate': assert result['metrics']['split']=='test' and sum(map(sum,result['metrics']['confusion_matrix']))>0
        else: assert Path(result['artifact']).is_file()
    print('PASS: actual CPU training, native checkpoints, held-out evaluation and verified ONNX export.')

if __name__=='__main__':main()
