# -*- coding: utf-8 -*-
"""
race.py —— 赛题模拟版：以紫光同创 FPGA 为核心的高级辅助驾驶系统（软件侧演示）

功能构成：
  1) 红绿灯 / 行人 / 斑马线检测   —— YOLOv5 ONNX（weights/traffic_best.onnx）
  2) 车道线识别（实线/虚线）      —— 纯图像处理（HSV 颜色分割 + Canny + Hough + 沿线采样判型），
                                       不再依赖 YOLOv8-seg 模型
  3) 比赛行为逻辑                 —— 红灯停 / 绿灯行 / 红灯强制行驶报警、虚线变道 / 实线禁变报警、
                                       行人闯红灯刹车、超速提醒、转向灯 + LED 模拟
  4) 图形化界面（Tkinter）        —— 参数调节 + 按键模拟（车道切换/行驶停止/转向指令/强制行驶/车速）+ 实时画面

用法：
  python race.py                    # 启动 GUI（默认图片模式）
  python race.py --source 图片/视频  # 直接跑一次
  python race.py --smoke            # 冒烟自检（加载模型 + 处理一张图，不弹窗）

依赖：numpy opencv-python onnxruntime pillow（见 requirements.txt）
"""
import argparse
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TRAFFIC_W = str(BASE_DIR / 'weights' / 'traffic_best.onnx')

# ============================================================
# 一、红绿灯/行人/斑马线引擎（YOLOv5 ONNX 手写解码）
# ============================================================
TRAFFIC_NAMES = {0: 'zebra', 1: 'person', 2: 'red', 3: 'green',
                 4: 'black', 5: 'yellow'}
TRAFFIC_CN = {'zebra': '斑马线', 'person': '行人', 'red': '红灯',
              'green': '绿灯', 'black': '黑灯', 'yellow': '黄灯'}
TRAFFIC_COLORS = {0: (200, 200, 200), 1: (0, 165, 255), 2: (0, 0, 255),
                  3: (0, 255, 0), 4: (60, 60, 60), 5: (0, 255, 255)}
TRAFFIC_ANCHORS = {
    8:  np.array([[10, 13], [16, 30], [33, 23]], dtype=np.float32),
    16: np.array([[30, 61], [62, 45], [59, 119]], dtype=np.float32),
    32: np.array([[116, 90], [156, 198], [373, 326]], dtype=np.float32),
}
DEFAULT_TRAFFIC_CLASSES = [0, 1, 2, 3, 5]   # zebra, person, red, green, yellow


def letterbox_v5(img, new_shape=640, color=(114, 114, 114)):
    if isinstance(new_shape, (tuple, list)):
        new_shape = new_shape[0]
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nw, nh = round(w * r), round(h * r)
    img2 = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = new_shape - nw, new_shape - nh
    top, left = dh // 2, dw // 2
    bottom, right = dh - top, dw - left
    img2 = cv2.copyMakeBorder(img2, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=color)
    return img2, r, (dw / 2.0, dh / 2.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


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


def nms_np(boxes, scores, iou_thres):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return keep


def scale_coords(coords, r, dw, dh):
    coords = coords.astype(np.float32).copy()
    coords[:, [0, 2]] = (coords[:, [0, 2]] - dw) / r
    coords[:, [1, 3]] = (coords[:, [1, 3]] - dh) / r
    return coords


class TrafficEngine:
    """红绿灯/行人/斑马线检测引擎（含灯类位置+框形过滤，剔除路灯/刹车灯误检）。"""

    def __init__(self, model_path, imgsz=640, conf_thres=0.25,
                 iou_thres=0.35, class_ids=None, conf_light=0.08):
        self.session = ort.InferenceSession(model_path,
                                            providers=['CPUExecutionProvider'])
        self.imgsz = imgsz
        self.iou_thres = iou_thres
        self.class_ids = class_ids if class_ids is not None \
            else DEFAULT_TRAFFIC_CLASSES
        self.conf_map = {}
        for c in self.class_ids:
            self.conf_map[c] = conf_thres
        for c in (2, 3, 5):   # red/green/yellow 用独立低阈值（远处小灯）
            if c in self.conf_map:
                self.conf_map[c] = conf_light
        self.input_name = self.session.get_inputs()[0].name
        print(f"[traffic] 加载模型: {model_path}")

    def infer(self, img_bgr):
        img, r, (dw, dh) = letterbox_v5(img_bgr, (self.imgsz, self.imgsz))
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1))[None]
        raw = self.session.run(None, {self.input_name: blob})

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


# ============================================================
# 二、纯图像处理车道线检测（不用 YOLOv8-seg 模型）
#    HSV 颜色分割(白/黄) -> 梯形 ROI -> Canny -> HoughLinesP
#    -> 按斜率分左右 -> 拟合直线 -> 沿线采样判 实线/虚线
# ============================================================
LANE_PARAMS_DEFAULT = dict(
    canny_low=60, canny_high=150,
    hough_thresh=30, hough_min_len=20, hough_max_gap=30,
    roi_bottom=0.95, roi_top=0.55,      # ROI 梯形：底部从 95% 高度收到 55%
    roi_left=0.05, roi_right=0.95,
    solid_ratio=0.62,                   # 最长连续段占比 >= 此值 => 实线
    dashed_min_run=2, dashed_min_cov=0.30,
    sample_n=24,                        # 沿线采样点数
)


def _classify_style(mask, line, params):
    """沿线从近到远采样掩码，判定实线/虚线。line=(x0,y0,x1,y1) 近->远。"""
    h, w = mask.shape[:2]
    n = params['sample_n']
    ts = np.linspace(0, 1, n)
    px = line[0] + (line[2] - line[0]) * ts
    py = line[1] + (line[3] - line[1]) * ts
    win = 7
    hits = np.zeros(n, dtype=bool)
    for i in range(n):
        x, y = int(px[i]), int(py[i])
        if 0 <= x < w and 0 <= y < h:
            x0, x1 = max(0, x - win), min(w, x + win + 1)
            y0, y1 = max(0, y - win), min(h, y + win + 1)
            hits[i] = mask[y0:y1, x0:x1].sum() > 3
    # 最长连续段
    max_run, run, runs, prev = 0, 0, 0, False
    for hh in hits:
        if hh:
            run += 1
            if not prev:
                runs += 1
        else:
            run = 0
        prev = hh
        max_run = max(max_run, run)
    cov = hits.mean()
    if max_run >= n * params['solid_ratio']:
        return 'solid'
    if runs >= params['dashed_min_run'] and cov >= params['dashed_min_cov']:
        return 'dashed'
    return None


def detect_lane_lines(img, params=None):
    """纯图像处理车道线检测。
    返回 dict: {'left': 'solid'/'dashed'/None, 'right': ..., 'lines': [(x0,y0,x1,y1,side,style)], 'mask': 可视化掩码}
    """
    p = dict(LANE_PARAMS_DEFAULT)
    if params:
        p.update(params)
    h, w = img.shape[:2]

    # 1) HSV 颜色分割：白线(高V低S) + 黄线(H 15~40)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 170), (180, 70, 255))
    yellow = cv2.inRange(hsv, (15, 60, 100), (40, 255, 255))
    mask = cv2.bitwise_or(white, yellow)

    # 2) 梯形 ROI（行车记录仪/路面前方区域）
    roi = np.zeros_like(mask)
    yb = int(h * p['roi_bottom'])
    yt = int(h * p['roi_top'])
    pts = np.array([[
        (int(w * p['roi_left']), h),
        (int(w * (0.5 - (0.5 - p['roi_left']) * 0.8)), yt),
        (int(w * (0.5 + (p['roi_right'] - 0.5) * 0.8)), yt),
        (int(w * p['roi_right']), h),
    ]], dtype=np.int32)
    cv2.fillPoly(roi, pts, 255)
    mask = cv2.bitwise_and(mask, roi)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    # 3) 边缘 + Hough 直线检测
    edges = cv2.Canny(mask, p['canny_low'], p['canny_high'])
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=p['hough_thresh'],
                            minLineLength=p['hough_min_len'],
                            maxLineGap=p['hough_max_gap'])
    segs_l, segs_r = [], []     # 各侧线段端点集
    if lines is not None:
        arr = np.asarray(lines).reshape(-1, 4)
        for l in arr:
            x1, y1, x2, y2 = int(l[0]), int(l[1]), int(l[2]), int(l[3])
            dx, dy = x2 - x1, y2 - y1
            if dx == 0:
                continue
            k = dy / dx
            if abs(k) < 0.25:          # 剔除水平线（横条/减速带/斑马线残留）
                continue
            cx = (x1 + x2) / 2
            if cx < w / 2 and k < 0:
                segs_l.append((x1, y1, x2, y2))
            elif cx >= w / 2 and k > 0:
                segs_r.append((x1, y1, x2, y2))

    def _fit(segs):
        """把一侧线段拟合成一条直线，返回 (x0,y0,x1,y1) 近->远 或 None。"""
        if not segs:
            return None
        ys = np.array([y for s in segs for y in (s[1], s[3])], dtype=np.float32)
        xs = np.array([x for s in segs for x in (s[0], s[2])], dtype=np.float32)
        try:
            a, b = np.polyfit(ys, xs, 1)      # x = a*y + b
        except Exception:
            return None
        y0 = yb = int(h * p['roi_bottom'])
        y1 = yt = int(h * p['roi_top'])
        x0 = int(np.clip(a * y0 + b, 0, w - 1))
        x1 = int(np.clip(a * y1 + b, 0, w - 1))
        if abs(x1 - x0) < 3:
            return None
        return (x0, y0, x1, y1)

    line_l, line_r = _fit(segs_l), _fit(segs_r)
    out = {'left': None, 'right': None, 'lines': [], 'mask': mask, 'edges': edges}

    for side, line in (('left', line_l), ('right', line_r)):
        if line is None:
            continue
        style = _classify_style(mask, line, p)
        if style is None:
            continue
        out[side] = style
        out['lines'].append((line[0], line[1], line[2], line[3], side, style))
    return out


# ============================================================
# 三、比赛行为逻辑（对齐测评标准）
# ============================================================
def decide(light, persons, zebras, lane_l, lane_r,
           turn, forced, speed, speed_limit, person_in_road=False):
    """返回 (action, arrow, alerts, brief)。
    action: GO / SLOW / STOP / ALERT
    arrow:  left / straight / right
    person_in_road: 红灯时行人位于画面中央路口区域（疑似闯红灯/过街）
    """
    alerts = []
    action = 'GO'
    arrow = 'straight'

    # ---- 信号灯控制（十字路口场景）----
    if light == 'red':
        if forced:
            action = 'ALERT'
            alerts.append('红灯强制行驶 报警！')
        else:
            action = 'STOP'
            alerts.append('红灯停车')
    elif light == 'green':
        action = 'GO'
    elif light == 'yellow':
        action = 'SLOW'
        alerts.append('黄灯减速')

    # ---- 行人闯红灯 -> 刹车报警（行人位于路口中央才判）----
    if light == 'red' and persons > 0 and person_in_road:
        action = 'ALERT'
        alerts.append('行人闯红灯 刹车！')

    # ---- 变道规则（虚线可变道，实线禁变）----
    if turn == 'left':
        arrow = 'left'
        if lane_l == 'dashed':
            alerts.append('左侧虚线 允许变道')
        elif lane_l == 'solid':
            action = 'ALERT'
            alerts.append('左侧实线 禁止变道！')
        else:
            alerts.append('未检测到左侧车道线')
    elif turn == 'right':
        arrow = 'right'
        if lane_r == 'dashed':
            alerts.append('右侧虚线 允许变道')
        elif lane_r == 'solid':
            action = 'ALERT'
            alerts.append('右侧实线 禁止变道！')
        else:
            alerts.append('未检测到右侧车道线')

    # ---- 超速提醒 ----
    if speed > speed_limit:
        action = 'ALERT'
        alerts.append(f'超速 {speed:.0f}km/h！')

    # ---- 行人在场提示（非报警）----
    if persons > 0 and action != 'ALERT':
        alerts.append(f'注意行人×{persons}')

    # 动作优先级: ALERT > STOP > SLOW > GO
    return action, arrow, alerts


def action_zh(action):
    return {'GO': '行驶', 'SLOW': '减速', 'STOP': '停车', 'ALERT': '报警'}.get(action, action)


# ============================================================
# 四、画面叠加（行驶行为 + 箭头 + 车道线 + 报警）
# ============================================================
def draw_overlay(img, lane_res, action, arrow, alerts, speed):
    out = img.copy()
    h, w = out.shape[:2]

    # 1) 车道线绘制：实线红、虚线蓝
    for (x0, y0, x1, y1, side, style) in lane_res['lines']:
        color = (0, 0, 255) if style == 'solid' else (255, 0, 0)
        cv2.line(out, (x0, y0), (x1, y1), color, 4, cv2.LINE_AA)
        tag = f"{'L' if side == 'left' else 'R'}:{'实' if style == 'solid' else '虚'}"
        cv2.putText(out, tag, (x0, max(20, y0 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    # 2) 顶部行为大横幅
    ac_color = {'GO': (0, 200, 0), 'SLOW': (0, 255, 255),
                'STOP': (0, 0, 255), 'ALERT': (0, 0, 255)}[action]
    label = {'GO': 'GO 行驶', 'SLOW': 'SLOW 减速', 'STOP': 'STOP 停车',
             'ALERT': '!! ALERT 报警 !!'}[action]
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
    tx, ty = (w - tw) // 2, 60
    if action == 'ALERT' and int(time.time() * 3) % 2:
        ac_color = (0, 0, 200)
    cv2.rectangle(out, (tx - 12, ty - th - 10), (tx + tw + 12, ty + 10),
                  (0, 0, 0), -1)
    cv2.putText(out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                ac_color, 3, cv2.LINE_AA)

    # 3) 行驶方向箭头（左/直/右）
    cx = w // 2
    ay = h - 90
    if arrow == 'left':
        cv2.arrowedLine(out, (cx - 90, ay), (cx - 160, ay), (0, 255, 255), 6,
                        cv2.LINE_AA, tipLength=0.35)
        cv2.putText(out, '左转', (cx - 195, ay - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    elif arrow == 'right':
        cv2.arrowedLine(out, (cx + 90, ay), (cx + 160, ay), (0, 255, 255), 6,
                        cv2.LINE_AA, tipLength=0.35)
        cv2.putText(out, '右转', (cx + 165, ay - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    else:
        cv2.arrowedLine(out, (cx - 25, ay), (cx + 25, ay), (0, 255, 255), 6,
                        cv2.LINE_AA, tipLength=0.35)
        cv2.putText(out, '直行', (cx + 40, ay - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # 4) 车速显示
    cv2.putText(out, f'{speed:.0f} km/h', (w - 130, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # 5) 底部状态栏
    status = ' | '.join(alerts) if alerts else action_zh(action)
    cv2.rectangle(out, (0, h - 40), (w, h), (20, 20, 20), -1)
    bar_color = (0, 0, 255) if action == 'ALERT' else (0, 255, 0)
    cv2.putText(out, status, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                bar_color, 2, cv2.LINE_AA)
    return out


# ============================================================
# 五、GUI 主界面
# ============================================================
def _tk_img_to_tk(cv_img, max_w=960, max_h=640):
    h, w = cv_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        cv_img = cv2.resize(cv_img, (int(w * scale), int(h * scale)))
    img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(img_rgb))


class RaceApp:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        root.title('紫光同创FPGA ADAS 赛题模拟 · 红绿灯/行人/斑马线 + 车道线(纯图像)')
        root.geometry('1360x760')
        root.configure(bg='#f0f2f5')

        # ---------- 模型 ----------
        self.engine_t = TrafficEngine(args.traffic_weights, 640,
                                      args.conf, args.iou, None, args.conf_light)

        # ---------- 控制变量 ----------
        self.conf_var = tk.StringVar(value=str(args.conf))
        self.conf_light_var = tk.StringVar(value=str(args.conf_light))
        self.iou_var = tk.StringVar(value=str(args.iou))
        self.skip_var = tk.StringVar(value="2")
        self.canny_low_var = tk.StringVar(value=str(LANE_PARAMS_DEFAULT['canny_low']))
        self.canny_high_var = tk.StringVar(value=str(LANE_PARAMS_DEFAULT['canny_high']))
        self.hough_min_var = tk.StringVar(value=str(LANE_PARAMS_DEFAULT['hough_min_len']))
        self.solid_ratio_var = tk.StringVar(value=str(LANE_PARAMS_DEFAULT['solid_ratio']))

        self.lane_pos_var = tk.StringVar(value="center")     # 模拟车道
        self.driving_var = tk.BooleanVar(value=True)          # 行驶/停止
        self.forced_var = tk.BooleanVar(value=False)          # 红灯强制行驶
        self.turn_var = tk.StringVar(value="none")            # 转向指令
        self.speed_var = tk.DoubleVar(value=40.0)             # 模拟车速
        self.speed_lim_var = tk.StringVar(value="60")

        self.source_var = tk.StringVar(value="img")
        self.input_path = None
        self.mode = "img"       # img / video / camera
        self.running = False
        self.stop_flag = threading.Event()
        self.q = queue.Queue()
        self.last_frame = None
        self.frame_count = 0

        self._build_ui()
        self._poll_queue()

    # ---------- UI ----------
    def _build_ui(self):
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(main, width=330)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left.pack_propagate(False)

        right = ttk.Frame(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ---- 左侧参数区 ----
        lf1 = ttk.LabelFrame(left, text='检测参数')
        lf1.pack(fill=tk.X, pady=(0, 6))
        self._add_param(lf1, '置信度 conf', self.conf_var, '通用检测阈值')
        self._add_param(lf1, '灯色阈值', self.conf_light_var, '红绿灯独立阈值')
        self._add_param(lf1, 'NMS IoU', self.iou_var, '0.3~0.45')
        self._add_param(lf1, '推理间隔', self.skip_var, '视频每N帧推理1次')

        lf2 = ttk.LabelFrame(left, text='车道线参数（纯图像处理）')
        lf2.pack(fill=tk.X, pady=(0, 6))
        self._add_param(lf2, 'Canny 低/高', None, '', two=('canny_low_var', 'canny_high_var'))
        self._add_param(lf2, '最小线段', self.hough_min_var, 'Hough minLineLength')
        self._add_param(lf2, '实线阈值', self.solid_ratio_var, '连续段占比>=此值为实线')

        lf3 = ttk.LabelFrame(left, text='比赛模拟控制')
        lf3.pack(fill=tk.X, pady=(0, 6))
        row = ttk.Frame(lf3); row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text='模拟车道', width=9).pack(side=tk.LEFT)
        ttk.Radiobutton(row, text='左', value='left', variable=self.lane_pos_var).pack(side=tk.LEFT)
        ttk.Radiobutton(row, text='直', value='center', variable=self.lane_pos_var).pack(side=tk.LEFT)
        ttk.Radiobutton(row, text='右', value='right', variable=self.lane_pos_var).pack(side=tk.LEFT)

        row = ttk.Frame(lf3); row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text='行驶状态', width=9).pack(side=tk.LEFT)
        ttk.Button(row, text='行驶', width=6,
                   command=lambda: self.driving_var.set(True)).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text='停止', width=6,
                   command=lambda: self.driving_var.set(False)).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(row, text='红灯强制行驶', variable=self.forced_var).pack(side=tk.LEFT, padx=6)

        row = ttk.Frame(lf3); row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text='转向指令', width=9).pack(side=tk.LEFT)
        ttk.Button(row, text='◀ 左转', width=6,
                   command=lambda: self.turn_var.set('left')).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text='直行', width=6,
                   command=lambda: self.turn_var.set('none')).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text='右转 ▶', width=6,
                   command=lambda: self.turn_var.set('right')).pack(side=tk.LEFT, padx=2)

        row = ttk.Frame(lf3); row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text='模拟车速', width=9).pack(side=tk.LEFT)
        ttk.Scale(row, from_=0, to=120, orient=tk.HORIZONTAL,
                  variable=self.speed_var, length=150).pack(side=tk.LEFT)
        ttk.Spinbox(row, from_=10, to=120, textvariable=self.speed_lim_var,
                    width=4).pack(side=tk.LEFT, padx=4)
        ttk.Label(row, text='限速').pack(side=tk.LEFT)

        row = ttk.Frame(lf3); row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text='LED 指示', width=9).pack(side=tk.LEFT)
        self.led_l = tk.Label(row, text='LED0左', width=8, bg='#444')
        self.led_l.pack(side=tk.LEFT, padx=2)
        self.led_s = tk.Label(row, text='LED1直', width=8, bg='#444')
        self.led_s.pack(side=tk.LEFT, padx=2)
        self.led_r = tk.Label(row, text='LED2右', width=8, bg='#444')
        self.led_r.pack(side=tk.LEFT, padx=2)

        lf4 = ttk.LabelFrame(left, text='输入源')
        lf4.pack(fill=tk.X, pady=(0, 6))
        row = ttk.Frame(lf4); row.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(row, text='图片', value='img', variable=self.source_var,
                        command=self._on_source_change).pack(side=tk.LEFT)
        ttk.Radiobutton(row, text='视频', value='video', variable=self.source_var,
                        command=self._on_source_change).pack(side=tk.LEFT)
        ttk.Radiobutton(row, text='摄像头', value='camera', variable=self.source_var,
                        command=self._on_source_change).pack(side=tk.LEFT)
        row = ttk.Frame(lf4); row.pack(fill=tk.X, pady=2)
        self.btn_pick = ttk.Button(row, text='选择图片/视频…', command=self._pick_file)
        self.btn_pick.pack(fill=tk.X)
        self.path_lbl = ttk.Label(lf4, text='未选择', foreground='#888', wraplength=300)
        self.path_lbl.pack(fill=tk.X, pady=2)

        row = ttk.Frame(left); row.pack(fill=tk.X, pady=(6, 2))
        self.btn_start = ttk.Button(row, text='▶ 开始推理', command=self._start)
        self.btn_start.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.btn_stop = ttk.Button(row, text='■ 停止', command=self._stop, state='disabled')
        self.btn_stop.pack(side=tk.LEFT, padx=4)
        ttk.Button(row, text='保存', command=self._save).pack(side=tk.LEFT)

        # ---- 右侧画面区 ----
        self.video_lbl = ttk.Label(right, text='选择输入源后点击开始推理',
                                   background='#222', foreground='#eee', anchor='center')
        self.video_lbl.pack(fill=tk.BOTH, expand=True)
        self.info_lbl = ttk.Label(right, text='', foreground='#335')
        self.info_lbl.pack(fill=tk.X)

    def _add_param(self, parent, label, var, hint, two=None):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, width=12).pack(side=tk.LEFT)
        if two:
            e1 = ttk.Entry(row, width=6, textvariable=getattr(self, two[0]))
            e1.pack(side=tk.LEFT, padx=2)
            ttk.Label(row, text='/').pack(side=tk.LEFT)
            e2 = ttk.Entry(row, width=6, textvariable=getattr(self, two[1]))
            e2.pack(side=tk.LEFT)
        else:
            ttk.Entry(row, width=8, textvariable=var).pack(side=tk.LEFT)
        ttk.Label(row, text=hint, foreground='#888').pack(side=tk.LEFT, padx=4)

    def _on_source_change(self):
        self.mode = self.source_var.get()
        if self.mode == 'camera':
            self.input_path = None
            self.path_lbl.configure(text='摄像头索引 0')

    def _pick_file(self):
        kinds = [('图片/视频', '*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv'),
                 ('所有文件', '*.*')]
        p = filedialog.askopenfilename(title='选择输入', filetypes=kinds)
        if p:
            self.input_path = p
            ext = Path(p).suffix.lower()
            if ext in ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'):
                self.mode = 'video'
                self.source_var.set('video')
            else:
                self.mode = 'img'
                self.source_var.set('img')
            self.path_lbl.configure(text=p)

    # ---------- 参数读取 ----------
    def _read_params(self):
        conf = float(self.conf_var.get())
        conf_light = float(self.conf_light_var.get())
        iou = float(self.iou_var.get())
        skip = int(self.skip_var.get())
        lane_p = dict(
            canny_low=int(self.canny_low_var.get()),
            canny_high=int(self.canny_high_var.get()),
            hough_min_len=int(self.hough_min_var.get()),
            solid_ratio=float(self.solid_ratio_var.get()),
        )
        if not (0 < conf < 1 and 0 < conf_light < 1 and 0 < iou < 1
                and lane_p['canny_low'] < lane_p['canny_high']):
            raise ValueError('参数不合法')
        return dict(conf=conf, conf_light=conf_light, iou=iou,
                    skip=skip, lane_p=lane_p,
                    speed_lim=float(self.speed_lim_var.get()))

    # ---------- 推理 ----------
    def _start(self):
        if self.running:
            return
        if self.mode != 'camera' and not self.input_path:
            self.q.put(('error', '请先选择图片或视频'))
            return
        try:
            params = self._read_params()
        except ValueError as e:
            self.q.put(('error', str(e)))
            return
        self.engine_t.conf_map = {}
        for c in self.engine_t.class_ids:
            self.engine_t.conf_map[c] = params['conf']
        for c in (2, 3, 5):
            if c in self.engine_t.conf_map:
                self.engine_t.conf_map[c] = params['conf_light']
        self.engine_t.iou_thres = params['iou']
        self.running = True
        self.stop_flag.clear()
        self.btn_start.configure(state='disabled')
        self.btn_stop.configure(state='normal')
        self.frame_count = 0
        th = threading.Thread(target=self._run, args=(params,), daemon=True)
        th.start()

    def _stop(self):
        self.stop_flag.set()

    def _save(self):
        if self.last_frame is not None:
            out_dir = BASE_DIR / 'output' / 'race_out'
            out_dir.mkdir(parents=True, exist_ok=True)
            p = out_dir / f'race_{time.strftime("%H%M%S")}.jpg'
            cv2.imwrite(str(p), self.last_frame)
            self.q.put(('info', f'已保存: {p}'))

    def _run(self, params):
        mode = self.mode
        if mode == 'img':
            self._process_one(cv2.imread(self.input_path), params, video=False)
        elif mode == 'camera':
            self._loop(cv2.VideoCapture(0), params, camera=True)
        else:
            cap = cv2.VideoCapture(self.input_path)
            if not cap.isOpened():
                self.q.put(('error', '无法打开视频'))
                self.running = False
                return
            self._loop(cap, params, camera=False)

    def _process_one(self, frame, params, video=False):
        if frame is None:
            self.q.put(('error', '无法读取输入'))
            return
        self.frame_count += 1
        anno = self._process_frame(frame, params)
        self.last_frame = anno
        self.q.put(('frame', anno))
        if not video:
            self.q.put(('done', None))

    def _loop(self, cap, params, camera):
        skip = max(1, params['skip'])
        last_anno = None
        try:
            n = 0
            while not self.stop_flag.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                if n % skip == 1:
                    last_anno = self._process_frame(frame, params)
                    self.q.put(('frame', last_anno))
                elif last_anno is not None:
                    self.q.put(('frame', last_anno))
                time.sleep(0.01)
        finally:
            cap.release()
            self.q.put(('done', None))

    def _process_frame(self, frame, params):
        # 1) 红绿灯/行人/斑马线
        t_res = self.engine_t.infer(frame)
        annotated = self.engine_t.draw(frame.copy(), t_res)
        light = None
        lights = [r for r in t_res
                  if TRAFFIC_NAMES[int(r[5])] in ('red', 'green', 'yellow')]
        if lights:
            light = max(lights, key=lambda r: r[4])[5]
            light = TRAFFIC_NAMES[int(light)]
        persons = sum(1 for r in t_res if TRAFFIC_NAMES[int(r[5])] == 'person')
        zebras = sum(1 for r in t_res if TRAFFIC_NAMES[int(r[5])] == 'zebra')

        # 2) 纯图像处理车道线
        lane_res = detect_lane_lines(frame, params['lane_p'])
        lane_l, lane_r = lane_res['left'], lane_res['right']

        # 行人是否位于路口中央区域（红灯时疑似闯红灯）
        h, w = frame.shape[:2]
        person_in_road = any(
            0.30 * w <= (r[0] + r[2]) / 2 <= 0.70 * w and r[3] > 0.35 * h
            for r in t_res if TRAFFIC_NAMES[int(r[5])] == 'person')

        # 3) 比赛决策
        action, arrow, alerts = decide(
            light, persons, zebras, lane_l, lane_r,
            self.turn_var.get(),
            self.forced_var.get() and light == 'red',
            self.speed_var.get(), params['speed_lim'], person_in_road)

        # 4) 叠加绘制
        annotated = draw_overlay(annotated, lane_res, action, arrow, alerts,
                                 self.speed_var.get())

        # 5) 状态信息
        lane_txt = f"左:{lane_l or '无'}|右:{lane_r or '无'}"
        self.q.put(('info', f'信号灯:{light or "无"} | 行人×{persons} | 斑马线×{zebras}'
                           f' | 车道线 {lane_txt} | 行为:{action_zh(action)}'
                           f' | 转向:{self.turn_var.get()}'))
        return annotated

    # ---------- 界面刷新 ----------
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == 'frame':
                    tk_img = _tk_img_to_tk(payload)
                    self.video_lbl.configure(image=tk_img)
                    self.video_lbl.image = tk_img
                    self._update_leds()
                elif kind == 'info':
                    self.info_lbl.configure(text=payload)
                elif kind == 'error':
                    self.info_lbl.configure(text=f'[错误] {payload}')
                elif kind == 'done':
                    self.running = False
                    self.btn_start.configure(state='normal')
                    self.btn_stop.configure(state='disabled')
        except queue.Empty:
            pass
        self.root.after(30, self._poll_queue)

    def _update_leds(self):
        turn = self.turn_var.get()
        led = {'#444': '灭', '#ffc000': '亮', '#ff2020': '报警'}
        self.led_l.configure(bg='#ffc000' if turn == 'left' else '#444')
        self.led_s.configure(bg='#3a3' if turn == 'none' else '#444')
        self.led_r.configure(bg='#ffc000' if turn == 'right' else '#444')


# ============================================================
# 六、命令行入口
# ============================================================
def main():
    ap = argparse.ArgumentParser(
        description='赛题模拟: 红绿灯/行人/斑马线(YOLOv5) + 车道线实虚线(纯图像) + 比赛行为逻辑 + GUI')
    ap.add_argument('--source', default='', help='图片/视频/摄像头(0)')
    ap.add_argument('--traffic-weights', default=DEFAULT_TRAFFIC_W)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--conf-light', type=float, default=0.08)
    ap.add_argument('--iou', type=float, default=0.35)
    ap.add_argument('--smoke', action='store_true', help='冒烟自检，不弹窗')
    args = ap.parse_args()

    if args.smoke:
        eng = TrafficEngine(args.traffic_weights, 640, args.conf, args.iou,
                            None, args.conf_light)
        test_imgs = sorted((BASE_DIR / 'test_images').glob('*.jpg'))[:3]
        if not test_imgs:
            print('[smoke] 无测试图'); return 0
        for p in test_imgs:
            frame = cv2.imread(str(p))
            t_res = eng.infer(frame)
            lane = detect_lane_lines(frame)
            light = None
            lights = [r for r in t_res
                      if TRAFFIC_NAMES[int(r[5])] in ('red', 'green', 'yellow')]
            if lights:
                light = TRAFFIC_NAMES[int(max(lights, key=lambda r: r[4])[5])]
            act, arrow, alerts = decide(light,
                sum(1 for r in t_res if TRAFFIC_NAMES[int(r[5])] == 'person'),
                sum(1 for r in t_res if TRAFFIC_NAMES[int(r[5])] == 'zebra'),
                lane['left'], lane['right'], 'none', False, 40, 60, False)
            print(f"[smoke] {p.name}: 灯={light or '无'} | 车道线 左:{lane['left'] or '无'} 右:{lane['right'] or '无'} | {action_zh(act)} | {arrow}")
        print('[smoke] OK')
        return 0

    if args.source:
        # 无 GUI 直接跑一次（简化：处理并保存，不弹窗）
        eng = TrafficEngine(args.traffic_weights, 640, args.conf, args.iou,
                            None, args.conf_light)
        src = str(args.source)
        if src.isdigit():
            cap = cv2.VideoCapture(int(src))
            lane_p = dict(LANE_PARAMS_DEFAULT)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t_res = eng.infer(frame)
                lane = detect_lane_lines(frame, lane_p)
                print(f"[cam] 车道线 左:{lane['left']} 右:{lane['right']}")
            cap.release()
            return 0
        p = Path(src)
        frame = cv2.imread(str(p))
        if frame is None:
            print(f'[error] 无法读取: {p}')
            return 1
        t_res = eng.infer(frame)
        lane = detect_lane_lines(frame)
        out_dir = BASE_DIR / 'output' / 'race_cli'
        out_dir.mkdir(parents=True, exist_ok=True)
        out_p = out_dir / f'{p.stem}_race.jpg'
        lights = [r for r in t_res
                  if TRAFFIC_NAMES[int(r[5])] in ('red', 'green', 'yellow')]
        light = TRAFFIC_NAMES[int(max(lights, key=lambda r: r[4])[5])] if lights else None
        act, arrow, alerts = decide(light,
            sum(1 for r in t_res if TRAFFIC_NAMES[int(r[5])] == 'person'),
            sum(1 for r in t_res if TRAFFIC_NAMES[int(r[5])] == 'zebra'),
            lane['left'], lane['right'], 'none', False, 40, 60)
        anno = eng.draw(frame.copy(), t_res)
        anno = draw_overlay(anno, lane, act, arrow, alerts, 40)
        cv2.imwrite(str(out_p), anno)
        print(f"[cli] {p.name}: 灯={light or '无'} | 车道线 左:{lane['left'] or '无'} 右:{lane['right'] or '无'} | {action_zh(act)}")
        print(f"[cli] 结果: {out_p}")
        return 0

    # 默认启动 GUI
    root = tk.Tk()
    RaceApp(root, args)
    root.mainloop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
