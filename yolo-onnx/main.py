# -*- coding: utf-8 -*-
"""
detect_traffic.py —— 纯 ONNX 推理：识别红灯 / 绿灯 / 黄灯 / 行人
============================================================
加载 yolov5-rk 的 best.onnx（YOLOv5s，6 类，输入 640x640），
用 onnxruntime 推理，默认只输出 4 类：person(1) / red(2) / green(3) / yellow(5)。
支持：图片、图片目录、视频文件、摄像头。

依赖：numpy, opencv-python, onnxruntime
用法示例：
    python detect_traffic.py --source 图片.jpg
    python detect_traffic.py --source 视频.mp4 --conf 0.3
    python detect_traffic.py --source 0                 # 摄像头
    python detect_traffic.py --source 图片目录 --view    # 显示结果窗口
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ---------------------------------------------------------------- 配置
# 类别表（来自 best.onnx 的 names 元数据）
NAMES = {0: 'zebra', 1: 'person', 2: 'red', 3: 'green', 4: 'black', 5: 'yellow'}
NAMES_CN = {'zebra': '斑马线', 'person': '行人', 'red': '红灯',
            'green': '绿灯', 'black': '黑灯', 'yellow': '黄灯'}
# BGR 颜色：person 橙 / red 红 / green 绿 / yellow 黄
COLORS = {0: (200, 200, 200), 1: (0, 165, 255), 2: (0, 0, 255),
          3: (0, 255, 0), 4: (60, 60, 60), 5: (0, 255, 255)}

# 锚框（来自 yolov5s_model1.yaml）与对应下采样倍率
ANCHORS = {
    8:  np.array([[10, 13], [16, 30], [33, 23]], dtype=np.float32),   # P3/8  -> 80x80
    16: np.array([[30, 61], [62, 45], [59, 119]], dtype=np.float32),  # P4/16 -> 40x40
    32: np.array([[116, 90], [156, 198], [373, 326]], dtype=np.float32),  # P5/32 -> 20x20
}

DEFAULT_CLASSES = [1, 2, 3, 5]  # person, red, green, yellow


# ---------------------------------------------------------------- 工具函数
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    """等比缩放 + 灰边填充到精确 new_shape（best.onnx 是固定 640x640 输入）。

    注意：不做 stride 取模（auto），否则 padding 为 32 的整数倍时会被
    归零导致输出不是 640x640，模型输入会报维度错误。
    """
    shape = im.shape[:2]  # h, w
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    r = min(r, 1.0)
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))  # w, h
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw / 2, dh / 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right,
                            cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def decode_output(out, anchors, stride, imgsz):
    """解码单个检测头输出 (1, 33, H, W) -> xyxy, scores(H*W*3, nc)。

    注意：best.onnx 的输出节点是 Sigmoid（已 sigmoid、未加 grid/anchor），
    因此按 YOLOv5 v6 导出惯例解码：
        xy = (sigmoid_out * 2 - 0.5 + grid) * stride
        wh = (sigmoid_out * 2) ** 2 * anchor
        obj / cls 直接取 sigmoid 后的值
    """
    H, W = out.shape[2], out.shape[3]
    out = out.reshape(1, 3, 11, H, W).transpose(0, 3, 4, 1, 2)  # (1,H,W,3,11)

    xy = out[..., 0:2]   # (1,H,W,3,2)
    wh = out[..., 2:4]
    obj = out[..., 4:5]
    cls = out[..., 5:]

    gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    grid = np.stack((gx, gy), axis=-1).astype(np.float32)[None, :, :, None, :]  # (1,H,W,1,2)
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
    """a: (M,4), b: (N,4) 的 xyxy 框 IoU -> (M,N)。"""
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
    """单类别 NMS，返回保留框的索引。"""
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
    """letterbox 坐标 -> 原图坐标。"""
    out = xyxy.copy().astype(np.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] - dw) / r
    out[:, [1, 3]] = (out[:, [1, 3]] - dh) / r
    return out


# ---------------------------------------------------------------- 推理类
class ONNXDetector:
    def __init__(self, weights, imgsz=640, conf_thres=0.25, iou_thres=0.45,
                 class_ids=None, conf_light=None):
        self.weights = weights
        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.class_ids = class_ids or DEFAULT_CLASSES
        # 每类独立阈值：默认全部用 conf_thres；若设置 conf_light，
        # 则灯色类（green/yellow/red）用更低阈值（灯是远处小目标，置信度天然偏低）
        self.conf_map = {c: conf_thres for c in self.class_ids}
        if conf_light is not None:
            for c in self.class_ids:
                if NAMES[c] in ('red', 'green', 'yellow'):
                    self.conf_map[c] = conf_light

        self.session = ort.InferenceSession(
            str(weights), providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        # 按特征图尺寸从大到小排序输出头（80 -> 40 -> 20）
        self.outputs = sorted(self.session.get_outputs(),
                              key=lambda o: np.prod(o.shape[2:]), reverse=True)
        print(f"[init] 加载模型: {weights}")
        print(f"[init] 输入: {self.input_name} 输出头: "
              f"{[o.shape for o in self.outputs]}")
        print(f"[init] 识别类别: "
              f"{[f'{i}:{NAMES[i]}' for i in self.class_ids]} | "
              f"每类阈值: { {NAMES[c]: v for c, v in self.conf_map.items()} } "
              f"iou={iou_thres}")

    def preprocess(self, img_bgr):
        img, r, (dw, dh) = letterbox(img_bgr, (self.imgsz, self.imgsz))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.ascontiguousarray(img.transpose(2, 0, 1))[None]
        return img, r, (dw, dh)

    def infer(self, img_bgr):
        """输入 BGR 图，返回 [(x1,y1,x2,y2,conf,cls_id), ...]（原图坐标）。"""
        tensor, r, (dw, dh) = self.preprocess(img_bgr)
        feeds = {self.input_name: tensor}
        raw = self.session.run(None, feeds)

        boxes_list, scores_list = [], []
        for out, (stride, anchors) in zip(raw, sorted(ANCHORS.items())):
            boxes, scores = decode_output(out, anchors, stride, self.imgsz)
            boxes_list.append(boxes)
            scores_list.append(scores)

        boxes_all = np.concatenate(boxes_list, axis=0)      # (N, 4)
        scores_all = np.concatenate(scores_list, axis=0)    # (N, nc)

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
                results.append((float(box[0]), float(box[1]),
                                float(box[2]), float(box[3]),
                                float(sc), int(cls_id)))
        return results

    def draw(self, img_bgr, results):
        """画框标注，返回新图。"""
        for x1, y1, x2, y2, conf, cls_id in results:
            name = NAMES[cls_id]
            label = f'{NAMES_CN[name]} {conf:.2f}'
            color = COLORS[cls_id]
            cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)),
                          color, 2)
            # 标签底条
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.6, 2)
            ty = int(y1) - th - 6 if y1 - th - 6 > 0 else int(y1) + 6
            cv2.rectangle(img_bgr, (int(x1), ty),
                          (int(x1) + tw + 8, ty + th + 8), color, -1)
            cv2.putText(img_bgr, label, (int(x1) + 4, ty + th + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return img_bgr

    def summary(self, results):
        """按类别统计本帧/本图检测结果。"""
        from collections import Counter
        cnt = Counter(NAMES[int(c)] for *_, c in results)
        return '、'.join(f'{NAMES_CN[k]}×{v}' for k, v in cnt.items()) or '无'


# ---------------------------------------------------------------- 主流程
def ensure_dir(d):
    Path(d).mkdir(parents=True, exist_ok=True)
    return d


def infer_image(det, path, save_dir, view):
    img = cv2.imread(str(path))
    if img is None:
        print(f"[warn] 无法读取图片: {path}")
        return
    results = det.infer(img)
    print(f"[img] {Path(path).name}: {det.summary(results)}"
          + (f" | 最高置信度 {max(r[4] for r in results):.3f}" if results else ""))
    if results:
        img = det.draw(img, results)
    if save_dir:
        ensure_dir(save_dir)
        out = Path(save_dir) / f'{Path(path).stem}.jpg'
        cv2.imwrite(str(out), img)
        print(f"[img] 结果已保存: {out}")
    if view:
        cv2.imshow('detect_traffic', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def infer_video(det, source, save_dir, view, is_camera=False):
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
        name = 'camera.avi' if is_camera else f'{Path(source).stem}_out.avi'
        writer = cv2.VideoWriter(str(Path(save_dir) / name),
                                 cv2.VideoWriter_fourcc(*'MJPG'), fps,
                                 (width, height))
    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        results = det.infer(frame)
        frame = det.draw(frame, results)
        if frame_id % 10 == 1:
            print(f"[video] 帧 {frame_id}: {det.summary(results)}")
        if writer is not None:
            writer.write(frame)
        if view:
            cv2.imshow('detect_traffic', frame)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):  # ESC / q 退出
                break
    cap.release()
    if writer is not None:
        writer.release()
    if view:
        cv2.destroyAllWindows()
    print(f"[video] 处理完成，共 {frame_id} 帧"
          + (f"，结果: {Path(save_dir) / name}" if writer else ""))


def main():
    ap = argparse.ArgumentParser(description='ONNX 推理：红灯/绿灯/黄灯/行人检测')
    ap.add_argument('--source', default='0',
                    help='图片路径 / 图片目录 / 视频路径 / 摄像头索引(0)')
    ap.add_argument('--weights', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'best.onnx'),
        help='ONNX 模型路径（默认与本脚本同目录下的 best.onnx）')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    ap.add_argument('--conf-light', type=float, default=0.08,
                    help='灯色类(red/green/yellow)独立阈值，默认已内置 0.08，'
                         '可覆盖调高到 0.1~0.15（更稳）或调低（更多召回，'
                         '不影响 person/zebra 的 --conf）')
    ap.add_argument('--iou', type=float, default=0.35,
                    help='NMS IoU 阈值（默认 0.35）。信号灯是密集小目标，重复框 '
                         'IoU 常在 0.4~0.5，用 0.45 会出现"一个灯出俩框"，'
                         '降到 0.3~0.35 可合并；想保留更多框可调高')
    ap.add_argument('--classes', default=None,
                    help='类别 id 白名单，逗号分隔，默认 person,red,green,yellow')
    ap.add_argument('--save-dir', default='runs/onnx_detect',
                    help='结果保存目录，传 none 不保存')
    ap.add_argument('--view', action='store_true', help='显示结果窗口')
    args = ap.parse_args()

    class_ids = None
    if args.classes is not None:
        class_ids = [int(c) for c in args.classes.split(',')]
    save_dir = None if str(args.save_dir).lower() == 'none' else args.save_dir

    det = ONNXDetector(args.weights, args.imgsz, args.conf, args.iou, class_ids,
                       args.conf_light)

    src = str(args.source)
    # 摄像头：纯数字字符串，默认实时显示画面
    if src.isdigit():
        infer_video(det, src, save_dir, True, is_camera=True)
        return
    p = Path(src)
    if p.is_dir():
        files = [f for f in sorted(p.iterdir())
                 if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}]
        if not files:
            print(f"[error] 目录中没有图片: {p}")
            return
        print(f"[img] 共 {len(files)} 张图片")
        for f in files:
            infer_image(det, f, save_dir, args.view)
    elif p.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.webm'}:
        infer_video(det, src, save_dir, args.view)
    else:
        infer_image(det, p, save_dir, args.view)


if __name__ == '__main__':
    sys.exit(main())
