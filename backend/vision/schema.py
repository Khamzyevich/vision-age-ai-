from pydantic import BaseModel, Field, model_validator
from typing import Literal

class Settings(BaseModel):
    conf: float = Field(.35, ge=.05, le=.95)
    iou: float = Field(.55, ge=.1, le=.95)
    imgsz: Literal[320, 480, 640, 960] = 640
    max_det: int = Field(25, ge=1, le=50)
    fps: int = Field(8, ge=1, le=15)
    device: Literal['cpu', 'cuda', 'default'] = 'default'
    age_conf: float = Field(.55, ge=.40, le=.98)
    persist: bool = False
    yolo_id: int | None = Field(None, gt=0)
    age_id: int | None = Field(None, gt=0)

class Login(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=256)

class JobSpec(BaseModel):
    kind: Literal['age', 'yolo']
    action: Literal['train', 'evaluate', 'export'] = 'train'
    dataset_id: int | None = Field(None, gt=0)
    model_id: int | None = Field(None, gt=0)
    resume_id: int | None = Field(None, gt=0)
    epochs: int = Field(10, ge=1, le=300)
    batch: int = Field(8, ge=2, le=64)
    imgsz: Literal[320, 480, 640, 960] = 640
    lr: float = Field(.001, gt=0, le=.1)
    optimizer: Literal['AdamW','SGD'] = 'AdamW'
    device: Literal['cpu','cuda'] = 'cpu'
    augment: bool = True
    @model_validator(mode='after')
    def requirements(self):
        if self.action != 'export' and not self.dataset_id:
            raise ValueError('Choose a dataset')
        if self.action != 'train' and (not self.model_id or self.resume_id):
            raise ValueError('Choose a model, without a resume job')
        if self.resume_id and self.model_id:
            raise ValueError('Choose either a checkpoint model or a resume job')
        return self
