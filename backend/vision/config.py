import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')
DATA = Path(os.getenv('VISION_DATA', str(ROOT / 'data'))).resolve()
MODELS = DATA / 'models'
DATASETS = DATA / 'datasets'
RUNS = DATA / 'runs'
for directory in (DATA, MODELS, DATASETS, RUNS):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
DB_URL = os.getenv('DATABASE_URL', f'sqlite:///{(DATA / "vision.db").as_posix()}')
ORIGINS = {x.strip() for x in os.getenv('VISION_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000').split(',') if x.strip()}
SECURE_COOKIE = os.getenv('VISION_SECURE_COOKIE', '0') == '1'
DEVICE = os.getenv('VISION_DEVICE', 'cpu')
YOLO_MODEL = os.getenv('VISION_YOLO_MODEL', 'yolo11n.pt')
AGE_MODEL = os.getenv('VISION_AGE_MODEL', 'fairface-age.onnx')
FACE_MODEL = 'yunet.onnx'
THREADS = max(1, min(8, int(os.getenv('VISION_THREADS', '2'))))
TRACKS = max(1, min(8, int(os.getenv('VISION_STREAMS', '2'))))
UPLOAD_LIMIT = max(1, int(os.getenv('VISION_UPLOAD_MIB', '512'))) * 1024**2
LABELS = ('0–9', '10–19', '20–29', '30–39', '40–49', '50–59', '60–69', '70+')
RAW_AGES = ('0-2','3-9','10-19','20-29','30-39','40-49','50-59','60-69','70+')
