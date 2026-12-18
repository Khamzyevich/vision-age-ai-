"""The live classifier has only age outputs, with the original child bins merged after softmax."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet34
from .config import THREADS

def architecture(mode):
    if mode not in ('fairface9','age8'):
        raise ValueError('Unknown age classifier schema')
    model = resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 9 if mode == 'fairface9' else 8)
    return model

def derive_age(source, target):
    torch.set_num_threads(THREADS)
    state = torch.load(source, map_location='cpu', weights_only=True)
    state['fc.weight'] = state['fc.weight'][9:18].clone()
    state['fc.bias'] = state['fc.bias'][9:18].clone()
    architecture('fairface9').load_state_dict(state)
    torch.save({'mode':'fairface9','model':state}, target)

def load_age(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = architecture(ck['mode'])
    model.load_state_dict(ck['model'], strict=True)
    return model.to(device).eval(), ck['mode']

def tensor_input(bgr):
    rgb = cv2.cvtColor(cv2.resize(bgr, (224,224), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = rgb.astype('float32') / 255
    return np.ascontiguousarray(((x-np.array([.485,.456,.406], np.float32))/np.array([.229,.224,.225], np.float32)).transpose(2,0,1))

class AgeOutput(nn.Module):
    def __init__(self, model, mode):
        super().__init__(); self.model = model; self.fair = mode == 'fairface9'
    def forward(self, x):
        p = self.model(x).softmax(1)
        return torch.cat((p[:,:2].sum(1,keepdim=True), p[:,2:]), dim=1) if self.fair else p

def ort_session(path):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = THREADS
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opt, providers=['CPUExecutionProvider'])

class AgeEngine:
    def __init__(self, path, device='cpu'):
        if path.suffix == '.onnx' and device == 'cpu':
            self.session = ort_session(path); self.model = None; self.provider = 'ONNX Runtime / CPU'
        else:
            if path.suffix == '.onnx': path = path.with_suffix('.pt')
            model, mode = load_age(path, device)
            self.session = None; self.model = AgeOutput(model,mode).eval(); self.device = device
            self.provider = f'PyTorch / {device.upper()}'
    def probabilities(self, inputs):
        if self.session:
            p = self.session.run(None, {self.session.get_inputs()[0].name: inputs})[0]
        else:
            with torch.inference_mode(): p = self.model(torch.from_numpy(inputs).to(self.device)).cpu().numpy()
        if p.shape != (len(inputs), 8) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-4):
            raise ValueError('Invalid age model probabilities')
        return p

def export_age(source, target):
    import onnx
    source, target = Path(source), Path(target)
    torch.set_num_threads(THREADS)
    model, mode = load_age(source)
    model = AgeOutput(model, mode).eval()
    # Deterministic numerical input for model-format parity, not an accuracy test.
    x = torch.linspace(-2,2,2*3*224*224).reshape(2,3,224,224)
    tmp = target.with_suffix('.partial.onnx')
    try:
        torch.onnx.export(model,x[:1],tmp,input_names=['face'],output_names=['age_probabilities'],opset_version=17,
                          dynamic_axes={'face':{0:'batch'},'age_probabilities':{0:'batch'}},dynamo=False)
        onnx.checker.check_model(str(tmp))
        ort = AgeEngine(tmp)
        with torch.inference_mode(): ref = model(x).numpy()
        np.testing.assert_allclose(ort.probabilities(x.numpy()),ref,rtol=1e-3,atol=2e-5)
        tmp.replace(target)
    finally: tmp.unlink(missing_ok=True)
    return {'path':str(target), 'verified':'ONNX load, batch inference and PyTorch parity'}
