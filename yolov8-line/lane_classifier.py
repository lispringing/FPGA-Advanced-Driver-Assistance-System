# lane_classifier.py — 车道线实/虚线分类 + 变道规则判定 + 强制实线变道报警
# 用法: py -3.12 lane_classifier.py --source <图片|目录|视频>
# 原理: 用 YOLOv8-seg 输出每条车道线 mask，沿水平方向做列投影，
#       连续无空隙 -> 实线(SOLID)，线段-空隙规律交替 -> 虚线(DASHED)。
import sys, os, argparse

_proj_root = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if p and os.path.abspath(p) != _proj_root]

import cv2
import numpy as np
from ultralytics import YOLO

MODEL = os.path.join(_proj_root, "runs", "road_seg", "weights", "best.pt")
MASK_H = 160  # ultralytics seg 的原型掩码分辨率


def classify_line(mask_bin):
    """输入: (H,W) 二值掩码(0/1)。输出: 'solid' / 'dashed' / 'unknown'。
    原理: 连通域分析——实线是一个整体(允许少量断裂/噪声)；
          虚线由多段等长线段组成，无主导大块。"""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    areas = [s[cv2.CC_STAT_AREA] for s in stats[1:]]
    areas = [a for a in areas if a >= 8]  # 滤掉微小噪声块
    if not areas:
        return "unknown"
    total = sum(areas)
    max_ratio = max(areas) / total
    if len(areas) == 1:
        return "solid"
    if max_ratio > 0.6:  # 一个主导大块(占比>60%)，断裂/噪声 -> 实线
        return "solid"
    return "dashed"


def lane_position(box_xyxy, img_w):
    """根据检测框中心 x(原图坐标)判断车道线相对自车(图像中央)的位置。"""
    cx = (box_xyxy[0] + box_xyxy[2]) / 2.0 / img_w
    if cx < 0.45:
        return "left"
    if cx > 0.55:
        return "right"
    return "center"


def draw_line_mask(img, mask_bin, color):
    """把掩码叠加到原图(把 160x160 掩码缩放到原图尺寸)。"""
    h, w = img.shape[:2]
    mask_up = cv2.resize(mask_bin.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    overlay = img.copy()
    overlay[mask_up > 0] = (overlay[mask_up > 0] * 0.35 + np.array(color) * 0.65).astype(np.uint8)
    return cv2.addWeighted(img, 0.55, overlay, 0.45, 0)


def process_frame(frame, model, cmd_lane, conf=0.25):
    """cmd_lane: None/'left'/'right' 用户给出的变道指令。返回 (标注图, 报警信息列表)。"""
    img_h, img_w = frame.shape[:2]
    results = model.predict(source=frame, imgsz=640, conf=conf, verbose=False)
    r = results[0]
    annotated = frame.copy()
    alarms = []

    if r.masks is None or len(r.masks.data) == 0:
        return annotated, alarms, []

    lines_info = []
    boxes = r.boxes
    for i, m in enumerate(r.masks.data):
        mask_bin = (m.cpu().numpy() > 0.5).astype(np.uint8)
        kind = classify_line(mask_bin)
        if kind == "unknown":
            continue
        # 位置用原图坐标的检测框中心判断（掩码坐标系受 letterbox 填充污染）
        if boxes is not None and i < len(boxes):
            pos = lane_position(boxes.xyxy[i], img_w)
        else:
            pos = "center"
        color = (0, 180, 0) if kind == "dashed" else (0, 0, 220)  # 虚线绿, 实线红
        annotated = draw_line_mask(annotated, mask_bin, color)
        # 在掩码质心附近标文字
        ys, xs = np.where(mask_bin > 0)
        if len(xs):
            ty = int((ys.min() + ys.max()) / 2 / MASK_H * img_h)
            tx = int((xs.min() + xs.max()) / 2 / MASK_H * img_w)
            label = f"{'DASHED' if kind=='dashed' else 'SOLID'}[{pos}]"
            cv2.putText(annotated, label, (max(10, tx - 60), max(25, ty)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(annotated, label, (max(10, tx - 60), max(25, ty)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        lines_info.append((kind, pos))

    # 变道规则: 虚线允许变道; 实线只能直行; 强制实线变道 -> 报警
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

    # 底部信息条
    cv2.rectangle(annotated, (0, img_h - 40), (img_w, img_h), (20, 20, 20), -1)
    txt = " | ".join(alarms)
    cv2.putText(annotated, txt, (10, img_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if "ALERT" not in txt else (0, 0, 255), 2, cv2.LINE_AA)
    return annotated, alarms, lines_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="图片 / 图片目录 / 视频文件")
    ap.add_argument("--cmd", default=None, choices=["left", "right", "none"],
                    help="变道指令: left / right / none(默认)")
    ap.add_argument("--out", default=os.path.join(_proj_root, "runs", "road_seg", "classifier_out"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(MODEL)

    src = args.source
    cmd = None if args.cmd == "none" else args.cmd
    if os.path.isdir(src):
        files = [os.path.join(src, f) for f in sorted(os.listdir(src))
                 if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        for f in files:
            frame = cv2.imread(f)
            if frame is None:
                continue
            anno, alarms, _ = process_frame(frame, model, cmd)
            out_path = os.path.join(args.out, os.path.basename(f))
            cv2.imwrite(out_path, anno)
            print(f"{os.path.basename(f)}: {' | '.join(alarms)}")
    elif src.lower().endswith((".mp4", ".avi", ".mov")):
        cap = cv2.VideoCapture(src)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(os.path.join(args.out, os.path.basename(src) + "_labeled.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            anno, alarms, _ = process_frame(frame, model, cmd)
            writer.write(anno)
        cap.release()
        writer.release()
        print("VIDEO_DONE ->", args.out)
    else:
        frame = cv2.imread(src)
        anno, alarms, _ = process_frame(frame, model, cmd)
        out_path = os.path.join(args.out, os.path.basename(src))
        cv2.imwrite(out_path, anno)
        print(f"{os.path.basename(src)}: {' | '.join(alarms)}")
    print("OUT_DIR:", args.out)


if __name__ == "__main__":
    main()
