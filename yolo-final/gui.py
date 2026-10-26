# -*- coding: utf-8 -*-
"""
yolo-final / gui.py —— 图形化界面（Tkinter 桌面版）
============================================================
红绿灯 + 行人 + 车道线一体化识别的桌面 GUI。
复用 main.py 的推理引擎（TrafficEngine / LaneEngine / process_frame），
零额外推理依赖，仅在 opencv / numpy / onnxruntime / pillow 之上运行。

功能：
  - 三种输入：图片 / 视频文件 / 摄像头（实时）
  - 参数面板：置信度、灯色阈值、IoU、实线门槛、ROI、变道指令
  - 右侧实时显示推理结果，底部状态栏显示信号灯/行人/车道线/报警
  - 图片结果一键保存

用法：
    python gui.py            # 打开图形界面
    python gui.py --smoke    # 冒烟测试：自动加载模型+推理一张图，几秒后自动关闭

依赖：
    pip install numpy opencv-python onnxruntime pillow
"""

import argparse
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from main import (TrafficEngine, LaneEngine, process_frame,
                  DEFAULT_TRAFFIC_W, DEFAULT_LANE_W, summary_text)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "output", "gui_out")
DISPLAY_MAX_W, DISPLAY_MAX_H = 920, 600
MODES = {'img': '图片', 'video': '视频文件', 'cam': '摄像头'}


class YoloFinalGUI:
    def __init__(self, root):
        self.root = root
        root.title("yolo-final 红绿灯 + 行人 + 车道线 一体化识别")
        root.geometry("1280x760")
        root.minsize(1120, 680)

        # 推理状态
        self.engine_t = None          # TrafficEngine
        self.engine_l = None          # LaneEngine
        self.worker = None            # 推理线程
        self.stop_evt = threading.Event()
        self.q = queue.Queue(maxsize=8)
        self.last_result = None       # 最近一次结果图 (BGR ndarray)
        self.last_photo = None        # 防止 PhotoImage 被 GC
        self.input_path = None        # 当前图片/视频路径

        self._build_style()
        self._build_layout()

        self.root.after(40, self._poll_queue)

    # ================================================================
    # UI 构建
    # ================================================================
    def _build_style(self):
        style = ttk.Style(self.root)
        try:
            if "clam" in style.theme_names():
                style.theme_use("clam")
        except tk.TclError:
            pass

    def _build_layout(self):
        root = self.root
        # ---- 主容器：左控制 + 右显示 ----
        main = ttk.Frame(root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        ctrl = ttk.Frame(main, width=330, relief=tk.GROOVE, borderwidth=1)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        ctrl.pack_propagate(False)

        disp = ttk.Frame(main, relief=tk.SUNKEN, borderwidth=1)
        disp.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ---- 显示区 ----
        self.canvas = tk.Label(disp, bg="#1e1e1e",
                               text="选择输入源后点击「开始推理」\n\n"
                                    "支持：图片 / 视频 / 摄像头",
                               fg="#aaaaaa", font=("Microsoft YaHei", 12),
                               compound=tk.CENTER)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # ---- 底部状态栏 ----
        self.status_var = tk.StringVar(value="就绪")
        status = ttk.Label(root, textvariable=self.status_var,
                           relief=tk.SUNKEN, anchor=tk.W, padding=(8, 4))
        status.pack(side=tk.BOTTOM, fill=tk.X)

        # ---- 左侧控制面板 ----
        self._build_ctrl(ctrl)

    def _build_ctrl(self, parent):
        pad = {'padx': 8, 'pady': 4}
        ttk.Label(parent, text="模型与参数", font=("Microsoft YaHei", 10, "bold")
                  ).pack(anchor=tk.W, **pad)

        # 红绿灯模型
        frm = ttk.Frame(parent)
        frm.pack(fill=tk.X, **pad)
        ttk.Label(frm, text="红绿灯模型", width=9).pack(side=tk.LEFT)
        self.traffic_path = tk.StringVar(value=DEFAULT_TRAFFIC_W)
        ttk.Entry(frm, textvariable=self.traffic_path).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(frm, text="…", width=3, command=self._pick_traffic_model
                   ).pack(side=tk.RIGHT)

        # 车道线模型
        frm = ttk.Frame(parent)
        frm.pack(fill=tk.X, **pad)
        ttk.Label(frm, text="车道线模型", width=9).pack(side=tk.LEFT)
        self.lane_path = tk.StringVar(value=DEFAULT_LANE_W)
        ttk.Entry(frm, textvariable=self.lane_path).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(frm, text="…", width=3, command=self._pick_lane_model
                   ).pack(side=tk.RIGHT)

        # 参数区
        pfrm = ttk.LabelFrame(parent, text="推理参数", padding=6)
        pfrm.pack(fill=tk.X, **pad)

        self.conf_var = tk.StringVar(value="0.25")
        self.conf_light_var = tk.StringVar(value="0.08")
        self.iou_var = tk.StringVar(value="0.35")
        self.skip_var = tk.StringVar(value="2")
        self.roi_l_var = tk.StringVar(value="0.05")
        self.roi_r_var = tk.StringVar(value="0.95")

        self._add_param(pfrm, "置信度 conf", self.conf_var, "通用检测阈值")
        self._add_param(pfrm, "灯色阈值", self.conf_light_var,
                        "red/green/yellow 独立阈值（远处小灯）")
        self._add_param(pfrm, "NMS IoU", self.iou_var, "红绿灯 NMS，0.3~0.45")
        self._add_param(pfrm, "推理间隔", self.skip_var,
                        "视频/摄像头每 N 帧推理 1 次（越大越流畅）")
        row = ttk.Frame(pfrm)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="ROI 区间", width=10).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.roi_l_var, width=6).pack(side=tk.LEFT)
        ttk.Label(row, text="~").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.roi_r_var, width=6).pack(side=tk.LEFT)
        ttk.Label(row, text="（车道线关注区，行车记录仪广角建议 0.05~0.95）",
                  foreground="#888888").pack(side=tk.LEFT, padx=4)

        # 输入源
        ifrm = ttk.LabelFrame(parent, text="输入源", padding=6)
        ifrm.pack(fill=tk.X, **pad)
        self.mode_var = tk.StringVar(value="img")
        for key, label in MODES.items():
            ttk.Radiobutton(ifrm, text=label, value=key,
                            variable=self.mode_var,
                            command=self._on_mode_change).pack(anchor=tk.W)
        self.input_label = ttk.Label(ifrm, text="未选择图片",
                                     foreground="#666666", wraplength=280)
        self.input_label.pack(anchor=tk.W, pady=(4, 0))
        self.pick_btn = ttk.Button(ifrm, text="选择图片…",
                                   command=self._pick_input)
        self.pick_btn.pack(anchor=tk.W, pady=(4, 0))

        # 按钮
        bfrm = ttk.Frame(parent)
        bfrm.pack(fill=tk.X, pady=10)
        self.start_btn = ttk.Button(bfrm, text="开始推理",
                                    command=self._start)
        self.start_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 4))
        self.stop_btn = ttk.Button(bfrm, text="停止", command=self._stop,
                                   state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4)
        self.save_btn = ttk.Button(bfrm, text="保存结果",
                                   command=self._save_result, state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, padx=(4, 8))

    def _add_param(self, parent, text, var, hint):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=text, width=10).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var, width=8).pack(side=tk.LEFT)
        ttk.Label(row, text=hint, foreground="#888888").pack(side=tk.LEFT, padx=4)

    # ================================================================
    # 控件动作
    # ================================================================
    def _pick_traffic_model(self):
        p = filedialog.askopenfilename(title="选择红绿灯/行人 ONNX 模型",
                                       filetypes=[("ONNX", "*.onnx")])
        if p:
            self.traffic_path.set(p)

    def _pick_lane_model(self):
        p = filedialog.askopenfilename(title="选择车道线 ONNX 模型",
                                       filetypes=[("ONNX", "*.onnx")])
        if p:
            self.lane_path.set(p)

    def _on_mode_change(self):
        mode = self.mode_var.get()
        if mode == "img":
            self.pick_btn.config(text="选择图片…")
            self.input_label.config(text="未选择图片")
        elif mode == "video":
            self.pick_btn.config(text="选择视频…")
            self.input_label.config(text="未选择视频")
        else:
            self.pick_btn.config(text="摄像头无需选择", state=tk.DISABLED)
            self.input_label.config(text="摄像头索引 0")
            return
        self.pick_btn.config(state=tk.NORMAL)

    def _pick_input(self):
        mode = self.mode_var.get()
        if mode == "img":
            p = filedialog.askopenfilename(
                title="选择图片",
                filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp")])
        else:
            p = filedialog.askopenfilename(
                title="选择视频",
                filetypes=[("视频", "*.mp4 *.avi *.mov *.mkv *.flv *.webm")])
        if p:
            self.input_path = p
            self.input_label.config(text=os.path.basename(p))

    def _read_params(self):
        """读取参数面板，非法输入抛 ValueError。"""
        conf = float(self.conf_var.get())
        conf_light = float(self.conf_light_var.get())
        iou = float(self.iou_var.get())
        skip = int(self.skip_var.get())
        roi = (float(self.roi_l_var.get()), float(self.roi_r_var.get()))
        if not (0 < conf < 1 and 0 < conf_light < 1 and 0 < iou < 1
                and 0 <= roi[0] < roi[1] <= 1):
            raise ValueError("参数范围不合法")
        if skip < 1:
            raise ValueError("推理间隔必须 >= 1")
        return dict(conf=conf, conf_light=conf_light, iou=iou,
                    roi=roi, skip=skip)

    def _load_engines(self, params):
        if self.engine_t is None:
            self._set_status("正在加载红绿灯模型…")
            self.engine_t = TrafficEngine(self.traffic_path.get(), 640,
                                          params['conf'], params['iou'],
                                          None, params['conf_light'])
        if self.engine_l is None:
            self._set_status("正在加载车道线模型…")
            self.engine_l = LaneEngine(self.lane_path.get(),
                                       conf=params['conf'])

    def _start(self):
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            params = self._read_params()
        except (ValueError, tk.TclError) as e:
            messagebox.showerror("参数错误", f"请检查参数：{e}")
            return
        for w in (self.traffic_path.get(), self.lane_path.get()):
            if not os.path.exists(w):
                messagebox.showerror("模型不存在", f"找不到模型：{w}")
                return
        mode = self.mode_var.get()
        if mode == "img" and not self.input_path:
            messagebox.showwarning("缺少输入", "请先选择一张图片")
            return
        if mode == "video" and not self.input_path:
            messagebox.showwarning("缺少输入", "请先选择一个视频文件")
            return

        self.stop_evt.clear()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.save_btn.config(state=tk.DISABLED)
        self.worker = threading.Thread(
            target=self._run, args=(mode, params), daemon=True)
        self.worker.start()

    def _stop(self):
        self.stop_evt.set()

    def _save_result(self):
        if self.last_result is None:
            return
        os.makedirs(DEFAULT_OUT, exist_ok=True)
        name = (os.path.splitext(os.path.basename(self.input_path or "result"))[0]
                + "_gui.jpg")
        out = os.path.join(DEFAULT_OUT, name)
        cv2.imwrite(out, self.last_result)
        self._set_status(f"结果已保存: {out}")
        messagebox.showinfo("保存成功", f"已保存到：\n{out}")

    # ================================================================
    # 推理线程
    # ================================================================
    def _run(self, mode, params):
        try:
            self._load_engines(params)
        except Exception as e:
            self.q.put(('error', f"模型加载失败：{e}"))
            return

        if mode == "img":
            img = cv2.imread(self.input_path)
            if img is None:
                self.q.put(('error', f"无法读取图片：{self.input_path}"))
                return
            anno, status, light = process_frame(
                img, self.engine_t, self.engine_l, tuple(params['roi']))
            self.q.put(('img', anno))
            self.q.put(('status', summary_text(status),
                        'ALERT' in summary_text(status)))
            self.q.put(('done', f"完成：{os.path.basename(self.input_path)}"))
            return

        # 视频 / 摄像头：跳帧推理。每 skip 帧推理一次，中间帧复用上一结果，
        # 画面连续流畅；skip=1 时逐帧推理（等同原行为）。
        cap = cv2.VideoCapture(0 if mode == "cam" else self.input_path)
        if not cap.isOpened():
            self.q.put(('error', f"无法打开{'摄像头' if mode == 'cam' else '视频'}"))
            return
        skip = int(params.get('skip', 2))
        last_anno = None
        n = 0
        while not self.stop_evt.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if n % skip == 1:
                anno, status, light = process_frame(
                    frame, self.engine_t, self.engine_l, tuple(params['roi']))
                last_anno = anno
                try:
                    self.q.put(('img', anno))
                    self.q.put(('status', summary_text(status),
                                'ALERT' in summary_text(status)))
                except queue.Full:
                    pass
            elif last_anno is not None:
                try:
                    self.q.put(('img', last_anno))
                except queue.Full:
                    pass
        cap.release()
        self.q.put(('done', f"停止（共处理 {n} 帧，推理间隔 {skip}）"))

    # ================================================================
    # 主线程轮询
    # ================================================================
    def _poll_queue(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == 'img':
                    self._show_img(item[1])
                    self.last_result = item[1]
                    self.save_btn.config(state=tk.NORMAL)
                elif kind == 'status':
                    self._set_status(item[1], alert=item[2])
                elif kind == 'done':
                    self._set_status(item[1])
                    self.start_btn.config(state=tk.NORMAL)
                    self.stop_btn.config(state=tk.DISABLED)
                elif kind == 'error':
                    self._set_status(item[1])
                    messagebox.showerror("错误", item[1])
                    self.start_btn.config(state=tk.NORMAL)
                    self.stop_btn.config(state=tk.DISABLED)
        except queue.Empty:
            pass
        self.root.after(40, self._poll_queue)

    def _show_img(self, bgr):
        """BGR 帧 -> 等比缩放 -> PIL -> 显示。"""
        h, w = bgr.shape[:2]
        scale = min(DISPLAY_MAX_W / w, DISPLAY_MAX_H / h, 1.0)
        if scale < 1.0:
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self.last_photo = ImageTk.PhotoImage(img)
        self.canvas.config(image=self.last_photo, text="")

    def _set_status(self, text, alert=False):
        self.status_var.set(text)
        self.status_label = self.status_var  # 保持引用（无实际作用，防优化）

    def on_close(self):
        self.stop_evt.set()
        try:
            if self.worker is not None:
                self.worker.join(timeout=2)
        except RuntimeError:
            pass
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="yolo-final 图形化界面")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟测试：自动加载模型并推理 test_images/cross_4.jpg，"
                         "数秒后自动关闭")
    args = ap.parse_args()

    root = tk.Tk()
    gui = YoloFinalGUI(root)
    root.protocol("WM_DELETE_WINDOW", gui.on_close)

    if args.smoke:
        # 冒烟：自动选一张测试图并开始，6 秒后自动关闭
        smoke_img = os.path.join(HERE, "test_images", "cross_4.jpg")
        if os.path.exists(smoke_img):
            gui.mode_var.set("img")
            gui.input_path = smoke_img
            gui.input_label.config(text=os.path.basename(smoke_img))
            root.after(400, gui._start)
        else:
            print(f"[smoke] 找不到 {smoke_img}，仅验证窗口构建")
        root.after(7000, gui.on_close)

    root.mainloop()


if __name__ == "__main__":
    main()
