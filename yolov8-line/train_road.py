# train_road.py — 训练道路车道线分割模型（YOLOv8n-seg，CPU）
# 注意：排除项目自带旧版 ultralytics 源码包，强制使用系统安装的版本
import sys, os

_proj_root = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if p and os.path.abspath(p) != _proj_root]

import ultralytics
print(f"Using ultralytics {ultralytics.__version__} from {ultralytics.__file__}")

from ultralytics import YOLO

MODEL = os.path.join(_proj_root, "yolov8n-seg.pt")
DATA = os.path.join(_proj_root, "myseg.yaml")

model = YOLO(MODEL)
model.train(
    data=DATA,
    epochs=50,
    imgsz=640,
    batch=8,
    device="cpu",
    workers=2,
    project=os.path.join(_proj_root, "runs"),
    name="road_seg",
    patience=20,
)
