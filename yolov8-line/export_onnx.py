# export_onnx.py — 导出 ONNX（imgsz=640, opset=12），供 RKNN-Toolkit2 转换
import sys, os

_proj_root = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if p and os.path.abspath(p) != _proj_root]

from ultralytics import YOLO

model = YOLO(os.path.join(_proj_root, "runs", "road_seg", "weights", "best.pt"))
out = model.export(
    format="onnx",
    imgsz=640,
    opset=12,
    simplify=True,
)
print("EXPORT_DONE:", out)
