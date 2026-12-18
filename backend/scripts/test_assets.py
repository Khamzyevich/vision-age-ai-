"""Download unmodified upstream photos for the automated inference tests."""
import argparse
from pathlib import Path
from scripts.download_models import acquire

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dir',type=Path,default=Path('test-assets'),nargs='?');a=p.parse_args()
    for name,url,hash_ in [
        ('bus.jpg','https://ultralytics.com/images/bus.jpg','c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63'),
        ('zidane.jpg','https://ultralytics.com/images/zidane.jpg','16d73869e3267a7d4ed00de8e860833bd1657c1b252e94c0c348277adc7b6edb')]:
        print(acquire(a.dir/name,url,hash_))
if __name__=='__main__':main()
