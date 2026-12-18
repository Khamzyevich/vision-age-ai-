import argparse,csv
from pathlib import Path
from vision.datasets import split_records, label_index, SPLITS

def main():
    p=argparse.ArgumentParser(description='Stratify an age CSV with file,age columns; validate files separately.')
    p.add_argument('input',type=Path); p.add_argument('output',type=Path); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    with a.input.open(encoding='utf-8-sig') as f:
        rows=[dict(file=r['file'], age=r['age'], label=label_index(r['age'])) for r in csv.DictReader(f)]
    with a.output.open('x',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=['file','age','split'],extrasaction='ignore'); out.writeheader(); out.writerows(split_records(rows,a.seed))

if __name__=='__main__': main()
