# 交叉验证: ONNX(手写后处理) vs PyTorch(ultralytics) 推理结果
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
from lane_classifier import OnnxEngine, PtEngine

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, "weights", "best.onnx")
PT = os.path.join(HERE, "weights", "best.pt")
VAL = r"C:\Users\26385\Desktop\YOLOv8-RoadSegmentation-master\data\split\images\val"

onn = OnnxEngine(ONNX, conf=0.25)
pt = PtEngine(PT, conf=0.25)

imgs = ["000013.jpg", "000085.jpg", "0001615.jpg", "0001562.jpg", "0001283.jpg"]
print(f"{'img':14s} {'onnx_boxes':>10s} {'pt_boxes':>8s}  {'onnx_conf':>24s}  {'pt_conf':>24s}")
for f in imgs:
    frame = cv2.imread(os.path.join(VAL, f))
    r1 = onn.infer(frame)
    r2 = pt.infer(frame)
    c1 = np.round(r1.confs, 3)
    c2 = np.round(r2.confs, 3)
    print(f"{f:14s} {len(r1):>10d} {len(r2):>8d}  {str(c1.tolist()):>24s}  {str(c2.tolist()):>24s}")
    # 逐框对比(按 conf 排序对齐)
    if len(r1) and len(r2):
        i1 = np.argsort(-c1)
        i2 = np.argsort(-c2)
        for a, b in zip(i1[:3], i2[:3]):
            d = np.abs(r1.boxes_xyxy[a] - r2.boxes_xyxy[b]).max()
            print(f"    box conf {c1[a]:.3f} vs {c2[b]:.3f}, 最大坐标差 {d:.1f}px")
