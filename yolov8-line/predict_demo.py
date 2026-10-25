# predict_demo.py — 在验证集抽样推理，生成可视化结果
import sys, os, random

_proj_root = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if p and os.path.abspath(p) != _proj_root]

from ultralytics import YOLO

val_dir = os.path.join(_proj_root, "data", "split", "images", "val")
imgs = sorted(os.listdir(val_dir))
random.seed(42)
sample = random.sample(imgs, 6)
paths = [os.path.join(val_dir, f) for f in sample]

model = YOLO(os.path.join(_proj_root, "runs", "road_seg", "weights", "best.pt"))
out_dir = os.path.join(_proj_root, "runs", "road_seg", "demo")
os.makedirs(out_dir, exist_ok=True)

for p in paths:
    r = model(p, imgsz=640, conf=0.25)[0]
    n = len(r.boxes) if r.boxes is not None else 0
    save = os.path.join(out_dir, os.path.basename(p))
    r.save(save)
    confs = [round(c, 2) for c in r.boxes.conf.tolist()] if n else []
    print(f"{os.path.basename(p)}: {n} sloid_line, conf={confs}")
print("DEMO_DONE:", out_dir)
