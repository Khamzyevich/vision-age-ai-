import io
import os
import time
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from vision.config import MODELS
from vision.datasets import prepare, unpack, inspect_image
from vision.live import Pipeline, associate, align_face
from vision.schema import Settings
from vision.reports import csv_report, pdf_report

TEST_FILES=Path(os.getenv('VISION_TEST_FILES','test-assets'))
BUS=TEST_FILES/'bus.jpg'
ZIDANE=TEST_FILES/'zidane.jpg'

def img(path):
    if not path.is_file(): pytest.skip(f'Fetch test fixture {path}')
    return cv2.imread(str(path))

@pytest.fixture(scope='module')
def pipeline():
    paths=[MODELS/v for v in ('yolo11n.pt','yunet.onnx','fairface-age.onnx')]
    if not all(p.is_file() for p in paths): pytest.skip('Fetch upstream pretrained weights')
    return Pipeline(Settings(fps=15),*paths)

def test_real_multi_person_detection_and_tracking(pipeline):
    pipeline.break_continuity()
    im=img(BUS); a=pipeline.process(im); b=pipeline.process(im)
    assert len(a['people'])>=3
    assert {p['id'] for p in a['people']}=={p['id'] for p in b['people']}
    assert all(0<=p['yolo_confidence']<=1 for p in a['people'])
    old={p['id'] for p in b['people']}; pipeline.break_continuity()
    assert old.isdisjoint(p['id'] for p in pipeline.process(im)['people'])

def test_real_yunet_landmarks_and_reject_blur(pipeline):
    im=img(BUS); faces=pipeline.face.detect(im)
    assert len(faces)>=2 and all(len(f.landmarks)==5 for f in faces)
    f=next(f for f in faces if align_face(im,f)[0] is not None)
    uniform=np.full_like(im,120)
    assert align_face(uniform,f)[0] is None

def test_real_face_to_person_and_age_stabilization(pipeline):
    pipeline.break_continuity(); im=img(BUS)
    a=pipeline.process(im); b=pipeline.process(im); people=b['people']
    assert all(p['age_range'] is None for p in a['people'])
    assert any(p['age_range'] is not None for p in people)
    assert all(p['face'] and p['face_status']=='valid' and abs(sum(p['probabilities'].values())-1)<1e-4 for p in people if p['age_range'])
    faces=pipeline.face.detect(im); real=[p['box'] for p in people]
    assert len(associate(real,faces))>=2
    for p in people:
        if p['face']:
            matched=[f for f in faces if f.box==p['face']['box']]
            assert len(matched)==1 and not associate([p['box'],p['box']],matched)
    blank=pipeline.process(np.zeros_like(im))
    assert not blank['people'] and any(e['type']=='inactive' for e in blank['timeline'])

def test_zip_validation_refuses_unsafe_members(tmp_path):
    path=tmp_path/'bad.zip'
    with zipfile.ZipFile(path,'w') as z: z.writestr('../outside.jpg',b'no')
    with pytest.raises(ValueError): unpack(path,tmp_path/'out')
    assert not (tmp_path/'outside.jpg').exists()

def test_image_corruption_and_dup(tmp_path):
    import shutil
    img(BUS)
    shutil.copyfile(BUS,tmp_path/'one.jpg'); shutil.copyfile(BUS,tmp_path/'two.jpg')
    hashes={}; inspect_image(tmp_path,'one.jpg',hashes)
    with pytest.raises(ValueError,match='Duplicate'): inspect_image(tmp_path,'two.jpg',hashes)
    (tmp_path/'three.jpg').write_bytes(b'invalid')
    with pytest.raises(ValueError,match='Corrupt'): inspect_image(tmp_path,'three.jpg',hashes)

def test_authenticated_socket_and_reports(pipeline,monkeypatch):
    from vision.main import app
    monkeypatch.setenv('VISION_ADMIN_PASSWORD','vision-test-admin-pass')
    monkeypatch.setenv('VISION_ADMIN_USER','admin')
    origin={'origin':'http://localhost:3000'}
    with TestClient(app) as c:
        assert c.get('/api/state').status_code==401
        assert c.post('/api/login',json={'username':'admin','password':'wrong'},headers={'Origin':'https://example.net'}).status_code==403
        r=c.post('/api/login',json={'username':'admin','password':os.getenv('VISION_TEST_PASSWORD','vision-test-admin-pass')},headers=origin)
        assert r.status_code==200,r.text
        image=img(ZIDANE); jpeg=cv2.imencode('.jpg',image)[1].tobytes()
        with c.websocket_connect('/api/live',headers=origin) as ws:
            ws.send_json({'persist':True,'fps':15}); ready=ws.receive_json(); assert ready['type']=='ready',ready
            assert ready['device'] in {'cpu','cuda'}; sid=ready['session_id']; res=None
            for _ in range(3):
                ws.send_bytes(jpeg);res=ws.receive_json();assert res['type']=='result',res;time.sleep(.07)
            assert len(res['people'])>=2 and any(p['face'] for p in res['people'])
            v=res['summary']; assert c.post('/api/session-report/csv',json=v,headers=origin).status_code==200
            assert c.delete(f'/api/sessions/{sid}',headers=origin).status_code==409
        assert c.get(f'/api/sessions/{sid}/csv').content.startswith(b'metric,value')
        assert c.get(f'/api/sessions/{sid}/pdf').content.startswith(b'%PDF-')
        assert c.delete(f'/api/sessions/{sid}',headers=origin).status_code==200
        assert c.get(f'/api/sessions/{sid}/csv').status_code==404

def test_report_data_not_raw(pipeline):
    result=pipeline.process(img(BUS))['summary']
    assert b'Unique session tracks' in csv_report(result)
    assert b'Approximate age bin' in csv_report(result)
    assert pdf_report(result).startswith(b'%PDF-')
