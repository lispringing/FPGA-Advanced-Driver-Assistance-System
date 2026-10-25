#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
road-yolo / lane_classifier.py
车道线 实线/虚线 识别 + 变道规则判定 + 强制实线变道报警

推理后端(两种可选):
  - ONNX: 默认。onnxruntime 直接推理 best.onnx, 后处理(YOLOv8-seg 解码 + NMS +
         掩码生成)全部手写, 不依赖 ultralytics 推理链路, 便于对照移植到板端 C 代码
  - PyTorch: 传 .pt 权重时走 ultralytics (用于交叉验证)

功能
----
1. 分割出每条车道线掩码
2. 连通域分析判定 实线 SOLID / 虚线 DASHED
3. 检测框中心判定车道线相对自车位置(左/右)
4. 变道规则: 虚线放行 / 实线直行 / 强制实线变道 -> 红色报警

用法
----
  python lane_classifier.py --source 图片.jpg
  python lane_classifier.py --source 图片目录 --cmd right
  python lane_classifier.py --source 视频.mp4 --cmd left --model weights/best.onnx
  python lane_classifier.py --source 图片.jpg --model weights/best.pt   # 对比用

依赖
----
  pip install onnxruntime opencv-python numpy
  (仅当用 .pt 时才需要 ultralytics)
"""

import argparse
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "weights", "best.onnx")

IMGSZ = 640          # 模型输入尺寸
MASK_H = 160         # 原型掩码分辨率
NC = 1               # 类别数(本模型只有 sloid_line 一类)
NM = 32              # 掩码系数个数

try:
    import onnxruntime as ort
except ImportError:
    ort = None

# ============================================================
# 推理引擎
# ============================================================

class InferenceResult:
    """统一的推理结果。"""
    def __init__(self, boxes_xyxy, confs, masks_bin):
        self.boxes_xyxy = boxes_xyxy  # (N,4) 原图坐标 xyxy
        self.confs = confs            # (N,)
        self.masks_bin = masks_bin    # (N,160,160) 0/1 二值掩码

    def __len__(self):
        return len(self.boxes_xyxy)


def letterbox(img, new=IMGSZ, color=(114, 114, 114)):
    """YOLOv8 风格的 letterbox, 返回 (填充后图, scale, pad_top, pad_left)。"""
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = round(h * r), round(w * r)
    img2 = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = round((new - nh) / 2 - 0.1)
    left = round((new - nw) / 2 - 0.1)
    bottom = new - nh - top
    right = new - nw - left
    img2 = cv2.copyMakeBorder(img2, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=color)
    return img2, r, top, left


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _crop_mask(masks, boxes):
    """把掩码裁剪到各自检测框(160 坐标系)内。masks:(N,160,160), boxes:(N,4) xyxy。"""
    h, w = masks.shape[1], masks.shape[2]
    out = np.zeros_like(masks)
    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    for i in range(len(boxes)):
        xx0 = max(int(x0[i]), 0)
        yy0 = max(int(y0[i]), 0)
        xx1 = min(int(x1[i]), w)
        yy1 = min(int(y1[i]), h)
        if xx1 > xx0 and yy1 > yy0:
            out[i, yy0:yy1, xx0:xx1] = masks[i, yy0:yy1, xx0:xx1]
    return out


class OnnxEngine:
    """纯 onnxruntime 推理 + 手写 YOLOv8-seg 后处理。"""

    def __init__(self, model_path, conf=0.25, iou=0.45):
        if ort is None:
            raise RuntimeError("未安装 onnxruntime, 请执行: pip install onnxruntime")
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])
        self.conf = conf
        self.iou = iou

    def infer(self, frame):
        """输入 BGR 帧, 返回 InferenceResult(原图坐标)。"""
        img, r, top, left = letterbox(frame, IMGSZ)
        blob = img[:, :, ::-1].astype(np.float32) / 255.0     # BGR->RGB, 0-1
        blob = blob.transpose(2, 0, 1)[None]                  # (1,3,640,640)

        out0, out1 = self.session.run(None, {self.session.get_inputs()[0].name: blob})
        # out0: (1,37,8400); out1: (1,32,160,160)
        pred = out0[0].T.astype(np.float32)                   # (8400,37)
        proto = out1[0].astype(np.float32)                    # (32,160,160)

        scores = pred[:, 4]                                   # 单类直接当置信度
        keep = scores >= self.conf
        if not keep.any():
            return InferenceResult(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, MASK_H, MASK_H), dtype=np.uint8))

        pred = pred[keep]
        scores = scores[keep]

        # cxcywh(640 坐标) -> xyxy
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        xyxy640 = np.stack([x1, y1, x2, y2], axis=1)
        np.clip(xyxy640, 0, IMGSZ, out=xyxy640)

        # NMS
        boxes_xywh = np.stack([x1, y1, w, h], axis=1).tolist()
        idx = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), self.conf, self.iou)
        if len(idx) == 0:
            return InferenceResult(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, MASK_H, MASK_H), dtype=np.uint8))
        idx = np.asarray(idx).reshape(-1)

        xyxy640 = xyxy640[idx]
        scores = scores[idx]
        coeff = pred[:, 5:][idx]                              # (N,32)

        # 掩码: sigmoid(coeff @ proto) -> crop 到框(160 坐标) -> 上采样到 640 对齐
        # ultralytics 后处理(160 太低, 虚线间隙会糊成一团) -> 二值化
        masks = _sigmoid(coeff @ proto.reshape(NM, MASK_H * MASK_H))
        masks = masks.reshape(-1, MASK_H, MASK_H)
        box160 = xyxy640 * (MASK_H / IMGSZ)
        masks = _crop_mask(masks, box160)
        masks = np.stack([cv2.resize(mm, (IMGSZ, IMGSZ),
                                     interpolation=cv2.INTER_LINEAR) for mm in masks])
        masks_bin = (masks > 0.5).astype(np.uint8)

        # 还原到原图坐标
        xyxy_orig = (xyxy640 - np.array([left, top, left, top])) / r
        return InferenceResult(xyxy_orig, scores, masks_bin)


class PtEngine:
    """PyTorch(ultralytics) 推理, 用于交叉验证。"""

    def __init__(self, model_path, conf=0.25):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf = conf

    def infer(self, frame):
        r = self.model.predict(source=frame, imgsz=IMGSZ, conf=self.conf,
                               verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return InferenceResult(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, MASK_H, MASK_H), dtype=np.uint8))
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = r.boxes.conf.cpu().numpy().astype(np.float32)
        masks = (r.masks.data.cpu().numpy() > 0.5).astype(np.uint8)
        return InferenceResult(boxes, confs, masks)


def load_engine(model_path, conf=0.25):
    """根据权重后缀自动选择引擎。"""
    if model_path.lower().endswith(".onnx"):
        return OnnxEngine(model_path, conf=conf)
    if model_path.lower().endswith(".pt"):
        return PtEngine(model_path, conf=conf)
    raise ValueError("不支持的模型格式, 请用 .onnx 或 .pt")

# ============================================================
# 实线/虚线分类
# ============================================================

def classify_line(mask_bin):
    """连通域分析: 实线 = 单一主导大块; 虚线 = 多个面积相当的分段。"""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    areas = [s[cv2.CC_STAT_AREA] for s in stats[1:]]
    areas = [a for a in areas if a >= 8]  # 滤掉微小噪声块
    if not areas:
        return "unknown"
    total = sum(areas)
    max_ratio = max(areas) / total
    if len(areas) == 1:
        return "solid"
    if max_ratio > 0.6:  # 一个主导大块(>60%), 断裂/噪声 -> 实线
        return "solid"
    return "dashed"


def is_solid_qualified(mask_bin, conf, min_conf=0.5, min_pix=200, min_ratio=2.0):
    """实线标注资格判定(高精度): 置信度 + 掩码面积 + 细长条形状, 三项都满足才标红。
    - min_conf: 置信度门槛(滤低置信度误检框)
    - min_pix: 640 空间最小掩码像素(滤小碎块)
    - min_ratio: 最小外接矩形长边/短边(滤水渍/树影等块状物)
    """
    if conf < min_conf:
        return False
    ys, xs = np.where(mask_bin > 0)
    n = len(xs)
    if n < min_pix:
        return False
    pts = np.column_stack([xs, ys]).astype(np.float32)
    if len(pts) < 5:
        return False
    (_, _), (w1, h1), _ = cv2.minAreaRect(pts)
    long_side = max(w1, h1)
    short_side = min(w1, h1)
    if short_side < 8 or long_side / max(short_side, 1.0) < min_ratio:
        return False  # 块状/点状, 不是细长车道线
    return True


def lane_position(box_xyxy, img_w):
    """检测框中心(原图坐标)相对图像中央 -> left / right / center。"""
    cx = (box_xyxy[0] + box_xyxy[2]) / 2.0 / img_w
    if cx < 0.45:
        return "left"
    if cx > 0.55:
        return "right"
    return "center"


def in_roi(box_xyxy, img_w, roi=(0.30, 0.70)):
    """行车记录仪视角: 只关心画面中线周围(自车所在车道)的线,
    最左/最右(旁边车道)的线忽略。返回检测框中心 X 比例是否在 roi 内。"""
    cx = (box_xyxy[0] + box_xyxy[2]) / 2.0 / img_w
    return roi[0] <= cx <= roi[1]


def draw_line_mask(img, mask_bin, color):
    """160x160 掩码放大到原图并叠加半透明颜色。"""
    h, w = img.shape[:2]
    mask_up = cv2.resize(mask_bin.astype(np.uint8), (w, h),
                         interpolation=cv2.INTER_NEAREST)
    overlay = img.copy()
    color = np.array(color)
    overlay[mask_up > 0] = (overlay[mask_up > 0] * 0.35 + color * 0.65).astype(np.uint8)
    return cv2.addWeighted(img, 0.55, overlay, 0.45, 0)


def process_frame(frame, engine, cmd_lane, solid_conf=0.5, roi=(0.30, 0.70)):
    """单帧: 推理 -> ROI过滤 -> 分类 -> 标注 -> 变道规则/报警。
    roi: 中央关注区(图像宽度的比例区间), 区间外的线(旁边车道)忽略。"""
    img_h, img_w = frame.shape[:2]
    res = engine.infer(frame)
    annotated = frame.copy()
    alarms = []

    if len(res) == 0:
        alarms.append("未检测到车道线")
        return annotated, alarms, []

    lines_info = []
    for i in range(len(res)):
        # 行车记录仪视角: 只关心中线周围(自车车道)的线, 画面边缘的线忽略
        if not in_roi(res.boxes_xyxy[i], img_w, roi):
            continue
        kind = classify_line(res.masks_bin[i])
        if kind == "unknown":
            continue
        pos = lane_position(res.boxes_xyxy[i], img_w)
        lines_info.append((kind, pos))   # 虚线也参与变道判定
        if kind == "dashed":
            continue                     # 只标注实线, 虚线不画出来
        # 高精度实线资格: 置信度 + 面积 + 细长条, 不满足的实线不标(避免误检/碎片)
        if not is_solid_qualified(res.masks_bin[i], float(res.confs[i]),
                                  min_conf=solid_conf):
            continue
        color = (0, 0, 220)              # 实线红
        annotated = draw_line_mask(annotated, res.masks_bin[i], color)

        ys, xs = np.where(res.masks_bin[i] > 0)
        if len(xs):
            m_size = res.masks_bin[i].shape[0]  # 掩码边长(640)
            ty = int((ys.min() + ys.max()) / 2 / m_size * img_h)
            tx = int((xs.min() + xs.max()) / 2 / m_size * img_w)
            label = f"SOLID[{pos}]"
            cv2.putText(annotated, label, (max(10, tx - 60), max(25, ty)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(annotated, label, (max(10, tx - 60), max(25, ty)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    # 变道规则
    if cmd_lane == "left":
        blockers = [k for k, p in lines_info if p == "left" and k == "solid"]
        if blockers:
            alarms.append("ALERT: 强制左变道，但左侧车道线为实线！禁止变道")
        else:
            alarms.append("OK: 左变道（左侧虚线/无阻挡）")
    elif cmd_lane == "right":
        blockers = [k for k, p in lines_info if p == "right" and k == "solid"]
        if blockers:
            alarms.append("ALERT: 强制右变道，但右侧车道线为实线！禁止变道")
        else:
            alarms.append("OK: 右变道（右侧虚线/无阻挡）")
    else:
        alarms.append("巡航中（无变道指令）")

    cv2.rectangle(annotated, (0, img_h - 40), (img_w, img_h), (20, 20, 20), -1)
    txt = " | ".join(alarms)
    cv2.putText(annotated, txt, (10, img_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0) if "ALERT" not in txt else (0, 0, 255), 2, cv2.LINE_AA)
    return annotated, alarms, lines_info


def main():
    ap = argparse.ArgumentParser(description="车道线实线/虚线识别(ONNX/PyTorch) + 变道报警")
    ap.add_argument("--source", required=True, help="输入: 图片 / 图片目录 / 视频文件")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"模型权重(默认 {DEFAULT_MODEL})")
    ap.add_argument("--cmd", default=None, choices=["left", "right", "none"],
                    help="变道指令: left / right / none")
    ap.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值")
    ap.add_argument("--solid-conf", type=float, default=0.5,
                    help="实线标注置信度门槛(高精度, 默认0.5)")
    ap.add_argument("--roi", type=float, nargs=2, default=[0.30, 0.70],
                    metavar=("ROI_LEFT", "ROI_RIGHT"),
                    help="中央关注区(图像宽度比例), 区间外的线忽略, 默认 0.30 0.70")
    ap.add_argument("--out", default=os.path.join(HERE, "output"), help="输出目录")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f"[错误] 模型文件不存在: {args.model}")
        return 1
    os.makedirs(args.out, exist_ok=True)

    print(f"加载模型: {args.model}")
    engine = load_engine(args.model, conf=args.conf)
    cmd = None if args.cmd == "none" else args.cmd
    src = args.source

    if os.path.isdir(src):
        files = [os.path.join(src, f) for f in sorted(os.listdir(src))
                 if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp"))]
        if not files:
            print(f"[错误] 目录中没有图片: {src}")
            return 1
        for f in files:
            frame = cv2.imread(f)
            if frame is None:
                continue
            anno, alarms, _ = process_frame(frame, engine, cmd, args.solid_conf,
                                            tuple(args.roi))
            cv2.imwrite(os.path.join(args.out, os.path.basename(f)), anno)
            print(f"{os.path.basename(f)}: {' | '.join(alarms)}")
        print(f"完成: {len(files)} 张图 -> {args.out}")

    elif src.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"[错误] 无法打开视频: {src}")
            return 1
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_video = os.path.join(args.out, os.path.basename(src) + "_labeled.mp4")
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            anno, _, _ = process_frame(frame, engine, cmd, args.solid_conf,
                                       tuple(args.roi))
            writer.write(anno)
            n += 1
        cap.release()
        writer.release()
        print(f"视频处理完成: {n} 帧 -> {out_video}")

    else:
        frame = cv2.imread(src)
        if frame is None:
            print(f"[错误] 无法读取图片: {src}")
            return 1
        anno, alarms, _ = process_frame(frame, engine, cmd, args.solid_conf,
                                        tuple(args.roi))
        out_path = os.path.join(args.out, os.path.basename(src))
        cv2.imwrite(out_path, anno)
        print(f"{os.path.basename(src)}: {' | '.join(alarms)}")
        print(f"结果 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
