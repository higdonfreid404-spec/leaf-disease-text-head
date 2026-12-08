"""python src/train_detector.py {yolo11n,yolo11x,yolov8s,yolov10s,rtdetr-l}  -- YOLO11n is the Leaf Detector."""
import sys
import torch
from ultralytics import YOLO, RTDETR
from ultralytics.utils.downloads import attempt_download_asset
from common import PLANTDOC, RUNS

AUG = dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.5, mosaic=1.0, mixup=0.0,
           copy_paste=0.3, erasing=0.4, degrees=0.0, shear=0.0, perspective=0.0, close_mosaic=10)
SGD = dict(epochs=300, optimizer='SGD', lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, cos_lr=True, box=7.5, cls=0.5, dfl=1.5)
CFG = {'yolo11n': dict(batch=16, workers=4, cache=True, **SGD),
       'yolo11x': dict(batch=4, workers=0, cache=False, **SGD),
       'yolov8s': dict(batch=16, workers=4, cache=True, **SGD),
       'yolov10s': dict(batch=16, workers=4, cache=True, **SGD),
       'rtdetr-l': dict(batch=8, workers=2, cache=True, epochs=72, optimizer='AdamW', lr0=1e-4, lrf=0.01, weight_decay=1e-4, warmup_epochs=3.0, cos_lr=True)}

name = sys.argv[1]
if name == 'rtdetr-l':
    model = RTDETR('rtdetr-l.yaml').load('rtdetr-l.pt')
elif name.startswith('yolo11'):
    model = YOLO(f'{name}.yaml')
    old = torch.load(attempt_download_asset(f'{name}.pt'), map_location='cpu', weights_only=False)['model'].float().state_dict()
    new = model.model.state_dict()
    model.model.load_state_dict({k: v for k, v in old.items() if k in new and new[k].shape == v.shape}, strict=False)
    model.ckpt = {'pretrained': f'{name}.pt'}
else:
    model = YOLO(f'{name}.yaml').load(f'{name}.pt')
model.train(data=str(PLANTDOC / 'data.yaml'), imgsz=640, patience=0, amp=False, deterministic=True, seed=0, label_smoothing=0.0,
            project=str(RUNS / 'detectors'), name=name, **AUG, **CFG[name])
