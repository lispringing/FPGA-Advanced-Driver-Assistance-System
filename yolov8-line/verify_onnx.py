# verify_onnx.py — 验证 best.onnx 与 best.pt 推理结果一致性
import sys, os

_proj_root = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if p and os.path.abspath(p) != _proj_root]

from ultralytics import YOLO
import onnx

ONNX_PATH = os.path.join(_proj_root, "runs", "road_seg", "weights", "best.onnx")
PT_PATH = os.path.join(_proj_root, "runs", "road_seg", "weights", "best.pt")
IMG = os.path.join(_proj_root, "data", "split", "images", "val", "000013.jpg")

# 1) ONNX 结构合法性检查
m = onnx.load(ONNX_PATH)
onnx.checker.check_model(m)
print("CHECK_OK  onnx structure valid, opset:", m.opset_import[0].version)
print("INPUT:", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print("OUTPUT:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])

# 2) pt vs onnx 推理对比
pt = YOLO(PT_PATH)
onn = YOLO(ONNX_PATH)

r_pt = pt(IMG, imgsz=640, conf=0.25)
r_onn = onn(IMG, imgsz=640, conf=0.25)

b_pt, b_onn = r_pt[0].boxes, r_onn[0].boxes
n_pt = len(b_pt) if b_pt is not None else 0
n_onn = len(b_onn) if b_onn is not None else 0
print(f"pt   boxes: {n_pt}")
print(f"onnx boxes: {n_onn}")
if n_pt and n_onn:
    print("pt   top3 conf:", [round(c, 4) for c in b_pt.conf[:3].tolist()])
    print("onnx top3 conf:", [round(c, 4) for c in b_onn.conf[:3].tolist()])
    print("pt   box0:", [round(v, 1) for v in b_pt.xyxy[0].tolist()])
    print("onnx box0:", [round(v, 1) for v in b_onn.xyxy[0].tolist()])
m_pt = r_pt[0].masks
m_onn = r_onn[0].masks
print("pt   masks:", len(m_pt.data) if m_pt is not None else 0)
print("onnx masks:", len(m_onn.data) if m_onn is not None else 0)
