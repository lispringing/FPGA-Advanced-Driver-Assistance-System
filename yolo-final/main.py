# -*- coding: utf-8 -*-
"""
yolo-final / main.py —— 红绿灯 + 行人 + 车道线 一体化识别
============================================================
同时加载两个 ONNX 模型，对同一帧分别推理后合并绘制到一张图上：
  - traffic_best.onnx : YOLOv5s 检测（红灯/绿灯/黄灯/行人，可选斑马线/黑灯）
  - lane_best.onnx    : YOLOv8-seg 分割（车道线 实线/虚线 + 变道规则）

推理后端统一为 onnxruntime（CPU），不依赖 ultralytics / torch。
后处理为手写 YOLOv5 解码 + 手写 YOLOv8-seg 解码，便于对照移植到
RK3568 板端 C 代码 / RKNN。

用法示例：
    python main.py --source 图片.jpg
    python main.py --source 图片目录 --view
    python main.py --source 视频.mp4 --cmd right
    python main.py --source 0                 # 摄像头（默认实时显示）

依赖：
    pip install numpy opencv-python onnxruntime
"""

import argparse
import os
import sys
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRAFFIC_W = os.path.join(HERE, "weights", "traffic_best.onnx")
DEFAULT_LANE_W = os.path.join(HERE, "weights", "lane_best.onnx")

# ============================================================
# 配置：红绿灯/行人（YOLOv5，6 类）
# ============================================================
TRAFFIC_NAMES = {0: 'zebra', 1: 'person', 2: 'red', 3: 'green',
                 4: 'black', 5: 'yellow'}
TRAFFIC_CN = {'zebra': '斑马线', 'person': '行人', 'red': '红灯',
              'green': '绿灯', 'black': '黑灯', 'yellow': '黄灯'}
# BGR 颜色：person 橙 / red 红 / green 绿 / yellow 黄
TRAFFIC_COLORS = {0: (200, 200, 200), 1: (0, 165, 255), 2: (0, 0, 255),
                  3: (0, 255, 0), 4: (60, 60, 60), 5: (0, 255, 255)}
# 锚框（来自 yolov5s_model1.yaml）与对应下采样倍率
TRAFFIC_ANCHORS = {
    8:  np.array([[10, 13], [16, 30], [33, 23]], dtype=np.float32),   # P3/8  -> 80x80
    16: np.array([[30, 61], [62, 45], [59, 119]], dtype=np.float32),  # P4/16 -> 40x40
    32: np.array([[116, 90], [156, 198], [373, 326]], dtype=np.float32),  # P5/32 -> 20x20
}
DEFAULT_TRAFFIC_CLASSES = [0, 1, 2, 3, 5]  # zebra, person, red, green, yellow

# ============================================================
# 配置：车道线（YOLOv8-seg，1 类）
# ============================================================
LANE_IMGSZ = 640    # 模型输入尺寸
LANE_MASK_H = 160   # 原型掩码分辨率
LANE_NC = 1         # 类别数（本模型只有 sloid_line 一类）
LANE_NM = 32        # 掩码系数个数


# ----------------------------------------------------------------
# 工具函数：红绿灯引擎（YOLOv5 手写解码）
# ----------------------------------------------------------------
def letterbox_v5(im, new_shape=(640, 640), color=(114, 114, 114)):
    """等比缩放 + 灰边填充到精确 new_shape（best.onnx 固定 640x640 输入）。

    注意：不做 stride 取模（auto），否则 padding 为 32 的整数倍时会被
    归零导致输出不是 640x640，模型输入会报维度错误。
    """
    shape = im.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    r = min(r, 1.0)
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw / 2, dh / 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right,
                            cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def decode_v5_output(out, anchors, stride, imgsz):
    """解码单个检测头输出 (1, 33, H, W) -> xyxy, scores(H*W*3, nc)。

    输出节点已 sigmoid、未加 grid/anchor，按 YOLOv5 v6 导出惯例解码：
        xy = (sigmoid_out * 2 - 0.5 + grid) * stride
        wh = (sigmoid_out * 2) ** 2 * anchor
        obj / cls 直接取 sigmoid 后的值
    """
    H, W = out.shape[2], out.shape[3]
    out = out.reshape(1, 3, 11, H, W).transpose(0, 3, 4, 1, 2)  # (1,H,W,3,11)

    xy = out[..., 0:2]
    wh = out[..., 2:4]
    obj = out[..., 4:5]
    cls = out[..., 5:]

    gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    grid = np.stack((gx, gy), axis=-1).astype(np.float32)[None, :, :, None, :]
    xy = (xy * 2.0 - 0.5 + grid) * stride
    wh = (wh * 2.0) ** 2 * anchors.reshape(1, 1, 1, 3, 2)

    boxes = np.concatenate((xy, wh), axis=-1).reshape(-1, 4)  # cx,cy,w,h
    scores = (obj * cls).reshape(-1, 6)  # H*W*3, nc

    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    boxes_xyxy = np.stack((x1, y1, x2, y2), axis=-1)
    boxes_xyxy = np.clip(boxes_xyxy, 0, imgsz)
    return boxes_xyxy, scores


def box_iou_np(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def nms_np(boxes, scores, iou_thres):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        iou = box_iou_np(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][iou <= iou_thres]
    return keep


def scale_coords(xyxy, r, dw, dh):
    out = xyxy.copy().astype(np.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] - dw) / r
    out[:, [1, 3]] = (out[:, [1, 3]] - dh) / r
    return out


class TrafficEngine:
    """YOLOv5 ONNX 检测引擎：返回 [(x1,y1,x2,y2,conf,cls_id), ...]（原图坐标）。"""

    def __init__(self, weights, imgsz=640, conf_thres=0.25, iou_thres=0.35,
                 class_ids=None, conf_light=0.08):
        self.weights = weights
        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.class_ids = class_ids or DEFAULT_TRAFFIC_CLASSES
        # 灯色类(red/green/yellow)用更低阈值：灯是远处小目标，置信度天然偏低
        self.conf_map = {c: conf_thres for c in self.class_ids}
        if conf_light is not None:
            for c in self.class_ids:
                if TRAFFIC_NAMES[c] in ('red', 'green', 'yellow'):
                    self.conf_map[c] = conf_light

        self.session = ort.InferenceSession(
            str(weights), providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        # 按特征图尺寸从大到小排序输出头（80 -> 40 -> 20）
        self.outputs = sorted(self.session.get_outputs(),
                              key=lambda o: np.prod(o.shape[2:]), reverse=True)
        print(f"[traffic] 加载模型: {weights}")
        print(f"[traffic] 输入: {self.input_name} 输出头: "
              f"{[o.shape for o in self.outputs]}")

    def preprocess(self, img_bgr):
        img, r, (dw, dh) = letterbox_v5(img_bgr, (self.imgsz, self.imgsz))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.ascontiguousarray(img.transpose(2, 0, 1))[None]
        return img, r, (dw, dh)

    def infer(self, img_bgr):
        tensor, r, (dw, dh) = self.preprocess(img_bgr)
        raw = self.session.run(None, {self.input_name: tensor})

        boxes_list, scores_list = [], []
        for out, (stride, anchors) in zip(raw, sorted(TRAFFIC_ANCHORS.items())):
            boxes, scores = decode_v5_output(out, anchors, stride, self.imgsz)
            boxes_list.append(boxes)
            scores_list.append(scores)

        boxes_all = np.concatenate(boxes_list, axis=0)
        scores_all = np.concatenate(scores_list, axis=0)

        results = []
        for cls_id in self.class_ids:
            thr = self.conf_map[cls_id]
            mask = scores_all[:, cls_id] >= thr
            if not mask.any():
                continue
            boxes_c = boxes_all[mask]
            scores_c = scores_all[mask, cls_id]
            keep = nms_np(boxes_c, scores_c, self.iou_thres)
            if not keep:
                continue
            boxes_c = scale_coords(boxes_c[keep], r, dw, dh)
            for box, sc in zip(boxes_c, scores_c[keep]):
                # 灯色类(red/green/yellow)额外约束：信号灯在画面上方、框为紧凑小方块
                # （剔除路灯杆、护栏反光、长条误检；刹车灯/尾灯在画面下方也会被滤掉）
                if TRAFFIC_NAMES[cls_id] in ('red', 'green', 'yellow'):
                    bx1, by1, bx2, by2 = box
                    bw, bh = bx2 - bx1, by2 - by1
                    if bh < 4 or bw < 4:
                        continue
                    cy_ratio = (by1 + by2) * 0.5 / img_bgr.shape[0]
                    ar = bw / bh
                    if cy_ratio > 0.62 or not (0.4 <= ar <= 2.6):
                        continue
                results.append((float(box[0]), float(box[1]),
                                float(box[2]), float(box[3]),
                                float(sc), int(cls_id)))
        return results

    def draw(self, img_bgr, results):
        """画红绿灯/行人框标注，返回新图。"""
        for x1, y1, x2, y2, conf, cls_id in results:
            name = TRAFFIC_NAMES[cls_id]
            label = f'{TRAFFIC_CN[name]} {conf:.2f}'
            color = TRAFFIC_COLORS[cls_id]
            cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)),
                          color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.6, 2)
            ty = int(y1) - th - 6 if y1 - th - 6 > 0 else int(y1) + 6
            cv2.rectangle(img_bgr, (int(x1), ty),
                          (int(x1) + tw + 8, ty + th + 8), color, -1)
            cv2.putText(img_bgr, label, (int(x1) + 4, ty + th + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return img_bgr


# ----------------------------------------------------------------
# 工具函数：车道线引擎（YOLOv8-seg 手写解码）
# ----------------------------------------------------------------
def letterbox_v8(img, new=LANE_IMGSZ, color=(114, 114, 114)):
    """YOLOv8 风格 letterbox，返回 (填充后图, scale, pad_top, pad_left)。"""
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


class LaneInferenceResult:
    def __init__(self, boxes_xyxy, confs, masks_bin):
        self.boxes_xyxy = boxes_xyxy  # (N,4) 原图坐标 xyxy
        self.confs = confs            # (N,)
        self.masks_bin = masks_bin    # (N,640,640) 0/1 二值掩码

    def __len__(self):
        return len(self.boxes_xyxy)


class LaneEngine:
    """YOLOv8-seg ONNX 分割引擎：返回 LaneInferenceResult（原图坐标 + 640 掩码）。"""

    def __init__(self, model_path, conf=0.25, iou=0.45):
        self.session = ort.InferenceSession(
            model_path, providers=['CPUExecutionProvider'])
        self.conf = conf
        self.iou = iou
        print(f"[lane] 加载模型: {model_path}")

    def infer(self, frame):
        img, r, top, left = letterbox_v8(frame)
        blob = img[:, :, ::-1].astype(np.float32) / 255.0     # BGR->RGB, 0-1
        blob = blob.transpose(2, 0, 1)[None]                  # (1,3,640,640)

        out0, out1 = self.session.run(None, {self.session.get_inputs()[0].name: blob})
        # out0: (1,37,8400); out1: (1,32,160,160)
        pred = out0[0].T.astype(np.float32)                   # (8400,37)
        proto = out1[0].astype(np.float32)                    # (32,160,160)

        scores = pred[:, 4]                                   # 单类直接当置信度
        keep = scores >= self.conf
        if not keep.any():
            return LaneInferenceResult(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, LANE_IMGSZ, LANE_IMGSZ), dtype=np.uint8))

        pred = pred[keep]
        scores = scores[keep]

        # cxcywh(640 坐标) -> xyxy
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        xyxy640 = np.stack([x1, y1, x2, y2], axis=1)
        np.clip(xyxy640, 0, LANE_IMGSZ, out=xyxy640)

        # NMS
        boxes_xywh = np.stack([x1, y1, w, h], axis=1).tolist()
        idx = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), self.conf, self.iou)
        if len(idx) == 0:
            return LaneInferenceResult(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, LANE_IMGSZ, LANE_IMGSZ), dtype=np.uint8))
        idx = np.asarray(idx).reshape(-1)

        xyxy640 = xyxy640[idx]
        scores = scores[idx]
        # 过滤矮短误检框：车道线应有一定高度（640 坐标系下约 >= 29px）
        hh = xyxy640[:, 3] - xyxy640[:, 1]
        keep_h = hh >= LANE_IMGSZ * 0.045
        if not keep_h.any():
            return LaneInferenceResult(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, LANE_IMGSZ, LANE_IMGSZ), dtype=np.uint8))
        xyxy640 = xyxy640[keep_h]
        scores = scores[keep_h]
        coeff = pred[:, 5:][idx][keep_h]                       # (N,32)

        # 掩码: sigmoid(coeff @ proto) -> crop 到框(160 坐标) -> 上采样到 640 对齐
        # -> 二值化。160 太低, 虚线间隙会糊成一团, 故在 640 空间做阈值。
        masks = _sigmoid(coeff @ proto.reshape(LANE_NM, LANE_MASK_H * LANE_MASK_H))
        masks = masks.reshape(-1, LANE_MASK_H, LANE_MASK_H)
        box160 = xyxy640 * (LANE_MASK_H / LANE_IMGSZ)
        masks = _crop_mask(masks, box160)
        masks = np.stack([cv2.resize(mm, (LANE_IMGSZ, LANE_IMGSZ),
                                     interpolation=cv2.INTER_LINEAR) for mm in masks])
        masks_bin = (masks > 0.5).astype(np.uint8)

        # 还原到原图坐标
        xyxy_orig = (xyxy640 - np.array([left, top, left, top])) / r
        return LaneInferenceResult(xyxy_orig, scores, masks_bin)


# ----------------------------------------------------------------
# 车道线后处理：实线/虚线分类 + 位置 + 变道规则
# ----------------------------------------------------------------
def classify_line(mask_bin):
    """连通域分析: 实线 = 单一主导大块; 虚线 = 多个面积相当的分段。"""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_bin, connectivity=8)
    areas = [s[cv2.CC_STAT_AREA] for s in stats[1:]]
    areas = [a for a in areas if a >= 8]
    if not areas:
        return "unknown"
    total = sum(areas)
    max_ratio = max(areas) / total
    if len(areas) == 1:
        return "solid"
    if max_ratio > 0.6:
        return "solid"
    return "dashed"


def is_solid_qualified(mask_bin, conf, min_conf=0.5, min_pix=200, min_ratio=2.0):
    """实线标注资格判定: 置信度 + 掩码面积 + 细长条形状, 三项都满足才标红。"""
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
        return False
    return True


def lane_position(box_xyxy, img_w):
    cx = (box_xyxy[0] + box_xyxy[2]) / 2.0 / img_w
    if cx < 0.45:
        return "left"
    if cx > 0.55:
        return "right"
    return "center"


def in_roi(box_xyxy, img_w, roi=(0.30, 0.70)):
    cx = (box_xyxy[0] + box_xyxy[2]) / 2.0 / img_w
    return roi[0] <= cx <= roi[1]


def draw_line_mask(img, mask_bin, color):
    """掩码放大到原图并叠加半透明颜色。"""
    h, w = img.shape[:2]
    mask_up = cv2.resize(mask_bin.astype(np.uint8), (w, h),
                         interpolation=cv2.INTER_NEAREST)
    overlay = img.copy()
    color = np.array(color)
    overlay[mask_up > 0] = (overlay[mask_up > 0] * 0.35 + color * 0.65).astype(np.uint8)
    return cv2.addWeighted(img, 0.55, overlay, 0.45, 0)


# ----------------------------------------------------------------
# 合并处理单帧
# ----------------------------------------------------------------
def draw_line_label(img, mask_bin, color, label, img_h, img_w):
    """画一条车道线：半透明掩码 + 居中标签（白底描边 + 彩色字）。"""
    img = draw_line_mask(img, mask_bin, color)
    ys, xs = np.where(mask_bin > 0)
    if len(xs):
        m_size = mask_bin.shape[0]
        ty = int((ys.min() + ys.max()) / 2 / m_size * img_h)
        tx = int((xs.min() + xs.max()) / 2 / m_size * img_w)
        cv2.putText(img, label, (max(10, tx - 60), max(25, ty)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(img, label, (max(10, tx - 60), max(25, ty)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img


def process_frame(frame, traffic_engine, lane_engine, roi=(0.05, 0.95)):
    """单帧: 红绿灯/行人/斑马线检测 + 车道线分割 -> 合并绘制 + 状态栏。

    车道线不区分实线/虚线：所有检测到且位于 ROI 内的车道线统一绘制
    （青色掩码 + LANE[left/right/center] 标签）。
    """
    img_h, img_w = frame.shape[:2]
    annotated = frame.copy()
    status = []          # 底部状态栏组件
    light = None         # 当前信号灯

    # ---------- 1) 红绿灯 + 行人 + 斑马线 ----------
    t_res = traffic_engine.infer(frame)
    if t_res:
        annotated = traffic_engine.draw(annotated, t_res)
        # 信号灯状态: red/green/yellow 中取置信度最高者
        lights = [r for r in t_res
                  if TRAFFIC_NAMES[int(r[5])] in ('red', 'green', 'yellow')]
        if lights:
            light = max(lights, key=lambda r: r[4])
            status.append(f"信号灯:{TRAFFIC_CN[TRAFFIC_NAMES[int(light[5])]]} "
                          f"{light[4]:.2f}")
        else:
            status.append("信号灯:无")
        persons = sum(1 for r in t_res
                      if TRAFFIC_NAMES[int(r[5])] == 'person')
        zebras = sum(1 for r in t_res
                     if TRAFFIC_NAMES[int(r[5])] == 'zebra')
        if persons:
            status.append(f"行人×{persons}")
        if zebras:
            status.append(f"斑马线×{zebras}")
    else:
        status.append("信号灯:无")

    # ---------- 2) 车道线（统一绘制，不分实线/虚线） ----------
    lane_res = lane_engine.infer(frame)
    lane_cnt = 0
    if len(lane_res):
        for i in range(len(lane_res)):
            if not in_roi(lane_res.boxes_xyxy[i], img_w, roi):
                continue
            lane_cnt += 1
            pos = lane_position(lane_res.boxes_xyxy[i], img_w)
            # 青色掩码 + LANE 标签
            annotated = draw_line_label(
                annotated, lane_res.masks_bin[i], (255, 255, 0),
                f"LANE[{pos}]", img_h, img_w)
        status.append(f"车道线×{lane_cnt}")
    else:
        status.append("未检测到车道线")

    # ---------- 底部状态栏 ----------
    txt = " | ".join(status)
    cv2.rectangle(annotated, (0, img_h - 40), (img_w, img_h), (20, 20, 20), -1)
    cv2.putText(annotated, txt, (10, img_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2, cv2.LINE_AA)
    return annotated, status, light


def summary_text(status):
    return " | ".join(status)


# ----------------------------------------------------------------
# 主流程：图片 / 目录 / 视频 / 摄像头
# ----------------------------------------------------------------
def ensure_dir(d):
    Path(d).mkdir(parents=True, exist_ok=True)
    return d


def infer_image(t_eng, l_eng, path, save_dir, view, roi):
    img = cv2.imread(str(path))
    if img is None:
        print(f"[warn] 无法读取图片: {path}")
        return
    anno, status, light = process_frame(img, t_eng, l_eng, roi)
    print(f"[img] {Path(path).name}: {summary_text(status)}")
    if save_dir:
        ensure_dir(save_dir)
        out = Path(save_dir) / f'{Path(path).stem}.jpg'
        cv2.imwrite(str(out), anno)
        print(f"[img] 结果已保存: {out}")
    if view:
        cv2.imshow('yolo-final', anno)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def infer_video(t_eng, l_eng, source, save_dir, view, is_camera, roi):
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if not cap.isOpened():
        print(f"[error] 无法打开视频源: {source}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if save_dir and not is_camera:
        ensure_dir(save_dir)
        name = f'{Path(source).stem}_out.avi'
        writer = cv2.VideoWriter(str(Path(save_dir) / name),
                                 cv2.VideoWriter_fourcc(*'MJPG'), fps,
                                 (width, height))
    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        anno, status, light = process_frame(frame, t_eng, l_eng, roi)
        if frame_id % 10 == 1:
            print(f"[video] 帧 {frame_id}: {summary_text(status)}")
        if writer is not None:
            writer.write(anno)
        if view:
            cv2.imshow('yolo-final', anno)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break
    cap.release()
    if writer is not None:
        writer.release()
    if view:
        cv2.destroyAllWindows()
    print(f"[video] 处理完成，共 {frame_id} 帧"
          + (f"，结果: {Path(save_dir) / name}" if writer else ""))


def main():
    ap = argparse.ArgumentParser(
        description='yolo-final: 红绿灯 + 行人 + 车道线 一体化识别（YOLOv5 + YOLOv8-seg ONNX）')
    ap.add_argument('--source', default='0',
                    help='图片路径 / 图片目录 / 视频路径 / 摄像头索引(0)')
    ap.add_argument('--traffic-weights', default=DEFAULT_TRAFFIC_W,
                    help=f'红绿灯/行人 ONNX 模型路径（默认 {DEFAULT_TRAFFIC_W}）')
    ap.add_argument('--lane-weights', default=DEFAULT_LANE_W,
                    help=f'车道线 ONNX 模型路径（默认 {DEFAULT_LANE_W}）')
    ap.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    ap.add_argument('--conf-light', type=float, default=0.08,
                    help='灯色类(red/green/yellow)独立阈值，默认 0.08，'
                         '可调到 0.1~0.15（更稳）或调低（更多召回）')
    ap.add_argument('--iou', type=float, default=0.35,
                    help='红绿灯 NMS IoU 阈值（默认 0.35）')
    ap.add_argument('--roi', type=float, nargs=2, default=[0.05, 0.95],
                    metavar=('ROI_LEFT', 'ROI_RIGHT'),
                    help='车道线关注区(图像宽度比例)，行车记录仪广角建议放宽到 0.05~0.95')
    ap.add_argument('--save-dir', default='output',
                    help='结果保存目录，传 none 不保存')
    ap.add_argument('--view', action='store_true', help='显示结果窗口')
    args = ap.parse_args()

    for w in (args.traffic_weights, args.lane_weights):
        if not os.path.exists(w):
            print(f"[error] 模型文件不存在: {w}")
            return 1

    save_dir = None if str(args.save_dir).lower() == 'none' else args.save_dir

    t_eng = TrafficEngine(args.traffic_weights, 640, args.conf,
                          args.iou, None, args.conf_light)
    l_eng = LaneEngine(args.lane_weights, conf=args.conf)
    print(f"[init] 红绿灯/行人/斑马线类别: "
          f"{[f'{i}:{TRAFFIC_NAMES[i]}' for i in t_eng.class_ids]}")
    print(f"[init] 车道线类别: {LANE_NC} 类")

    src = str(args.source)
    if src.isdigit():
        infer_video(t_eng, l_eng, src, save_dir, True, is_camera=True,
                    roi=tuple(args.roi))
        return 0
    p = Path(src)
    if p.is_dir():
        files = [f for f in sorted(p.iterdir())
                 if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}]
        if not files:
            print(f"[error] 目录中没有图片: {p}")
            return 1
        print(f"[img] 共 {len(files)} 张图片")
        for f in files:
            infer_image(t_eng, l_eng, f, save_dir, args.view,
                        roi=tuple(args.roi))
    elif p.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.webm'}:
        infer_video(t_eng, l_eng, src, save_dir, args.view, is_camera=False,
                    roi=tuple(args.roi))
    else:
        infer_image(t_eng, l_eng, p, save_dir, args.view,
                    roi=tuple(args.roi))
    return 0


if __name__ == '__main__':
    sys.exit(main())
