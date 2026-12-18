import argparse,json
from pathlib import Path
from vision.datasets import prepare, summary

def main():
    p=argparse.ArgumentParser(description='Validate and index an unpacked dataset')
    p.add_argument('kind',choices=['age','yolo']); p.add_argument('root',type=Path)
    a=p.parse_args(); print(json.dumps(summary(prepare(a.root,a.kind)),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
