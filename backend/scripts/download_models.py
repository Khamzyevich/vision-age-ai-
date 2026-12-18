"""Download pinned upstream weights. Run as: python -m scripts.download_models."""
import argparse
import hashlib
from pathlib import Path
import requests
from vision.config import MODELS

YOLO = ('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt', '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1')
YUNET = ('https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4')
FAIR = ('https://drive.usercontent.google.com/download?id=11y0Wi3YQf21a_VcspUV4FwqzhMcfaVAB&export=download&confirm=t','37f2e74c0e7da196f8edd7dae0c88cffdbef7923beebebcc27381f0ad0fdb2c1')

def acquire(path, url, sha=None, limit=2*1024**3):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha:
            with path.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() == sha:
                    return path
        else:
            return path
    temp = path.with_suffix(path.suffix + '.part')
    digest = hashlib.sha256()
    count = 0
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as r, temp.open('wb') as f:
            r.raise_for_status()
            for b in r.iter_content(1024**2):
                count += len(b)
                if count > limit: raise ValueError('Download exceeds configured limit')
                digest.update(b)
                f.write(b)
        if sha and digest.hexdigest() != sha:
            raise ValueError(f'SHA-256 check failed for {path.name}')
        temp.replace(path)
        return path
    finally:
        temp.unlink(missing_ok=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=MODELS)
    p.add_argument('--skip-age', action='store_true')
    p.add_argument('--rebuild-age', action='store_true')
    p.add_argument('--discard-source', action='store_true')
    a = p.parse_args()
    for name, spec in [('yolo11n.pt', YOLO), ('yunet.onnx', YUNET)]:
        print(acquire(a.dir/name, *spec))
    if not a.skip_age and (a.rebuild_age or not (a.dir/'fairface-age.onnx').exists() or not (a.dir/'fairface-age.pt').exists()):
        from vision.age import derive_age, export_age
        source = acquire(a.dir/'fairface-source.pt', *FAIR)
        derive_age(source, a.dir/'fairface-age.pt')
        print(export_age(a.dir/'fairface-age.pt', a.dir/'fairface-age.onnx'))
        if a.discard_source: source.unlink()

if __name__ == '__main__': main()
