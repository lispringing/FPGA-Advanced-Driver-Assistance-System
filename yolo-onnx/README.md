# onnx_detect —— 红绿灯 + 行人检测（纯 ONNX 推理，自包含）

这个文件夹是**完全独立的**：把整个 `onnx_detect` 文件夹复制到任何一台装有 Python 的
Windows/Linux/Mac 电脑上，安装依赖后即可运行，不需要原 yolov5 工程的其他任何文件。

识别 4 类目标：**行人 person、红灯 red、绿灯 green、黄灯 yellow**
（模型本身支持 6 类，其余类别见下方类别表）。

## 文件夹内容

```
onnx_detect/
├── best.onnx            # 模型权重（YOLOv5s，6 类，输入 640x640）★核心
├── main.py    # 推理脚本（入口）
├── requirements.txt     # 依赖清单
├── start_detect.bat     # Windows 一键启动（自动装依赖）
├── analyze_channels.py  # 可选：分析模型各类别权重（研究用）
├── test_images/         # 示例测试图（验证用，可删）
└── runs/                # 推理结果输出（自动创建）
```

## 快速开始（3 步）

### 第 1 步：安装 Python 依赖

```bash
# 方式一：一键（Windows）
pip install -r requirements.txt

# 方式二：手动
pip install numpy opencv-python onnxruntime
```

> 已安装过可跳过。三个依赖缺一不可（numpy / opencv-python / onnxruntime）。

### 第 2 步：运行

**Windows 双击** `start_detect.bat`：自动检查依赖 → 打开摄像头实时检测。
带参数启动：把图片/视频文件拖到 bat 图标上，或命令行：

```bash
# 摄像头（默认 0，实时窗口，按 ESC 或 q 退出）
python main.py --source 0

# 单张图片
python main.py --source 图片.jpg

# 图片目录（批量）
python main.py --source 某目录

# 视频文件
python main.py --source 视频.mp4
```

### 第 3 步：看结果

- 控制台会打印每张图/每帧检出的类别与数量
- 标注图自动保存到 `runs/onnx_detect/`（可用 `--save-dir` 改路径）

## 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--source` | 0（摄像头） | 图片 / 目录 / 视频 / 摄像头索引 |
| `--conf` | 0.25 | 行人/斑马线置信度阈值 |
| `--conf-light` | 0.08 | ★ 灯色类(red/green/yellow)独立低阈值，**已内置 0.08**，一般不用传；想更稳可覆盖 0.1~0.15（见下方说明） |
| `--iou` | 0.35 | NMS IoU 阈值。信号灯是密集小目标，重复框 IoU 常在 0.4~0.5，默认 0.35 可合并"一个灯出俩框"（见下方说明） |
| `--classes` | 1,2,3,5 | 类别白名单（person,red,green,yellow） |
| `--view` | 关 | 弹出窗口显示结果（图片模式） |
| `--save-dir` | runs/onnx_detect | 结果保存目录（传 none 不保存） |
| `--weights` | 本文件夹 best.onnx | 模型路径 |

**推荐命令（灯色 + 行人兼顾）：**

```bash
python main.py --source 图片或视频
```

## 类别表（best.onnx 的 names）

| 索引 | 英文 | 中文 | 说明 |
|---|---|---|---|
| 0 | zebra | 斑马线 | 默认不输出（`--classes 0` 开启） |
| 1 | person | 行人 | 默认输出 |
| 2 | red | 红灯 | 默认输出 |
| 3 | green | 绿灯 | 默认输出 |
| 4 | black | 黑灯（熄灭） | 默认不输出 |
| 5 | yellow | 黄灯 | 默认输出 |

## 为什么灯色要用低阈值 `--conf-light`（重要）

模型对信号灯（远处小目标）的置信度天然偏低：
- 绿灯在真实路口响应 0.8~0.9（够用），但黄灯只有 **0.09~0.10**，
  红灯远景也只有 0.39；
- 若用统一阈值 0.25，黄灯会被滤掉。

所以脚本支持**按类别独立阈值**：灯色类用 `--conf-light`，**默认已内置 0.08**（不用手动传），
行人/斑马线仍用 `--conf` 0.25，互不影响。若想更稳可显式传 `--conf-light 0.1`。

验证效果（真实路口图）：

| 测试图 | 场景 | 检出 |
|---|---|---|
| test_images/green_poland.jpg | 城镇路口绿灯 | 绿灯×4（最高 0.92） |
| test_images/yellow_intersection.jpg | 路口黄灯 | 黄灯×2、行人×2 |
| test_images/red_light_intersection.jpg | 路口红灯 | 红灯×2、行人×2 |
| （yolov5 官方）bus.jpg | 街景 | 行人×3（最高 0.72） |

## 已知局限

1. **场景泛化**：模型训练数据以真实城镇路口远景为主，对信号灯特写、
   郊外/商务区等差异大的场景响应弱——这是模型训练决定的，不是脚本问题。
   部署场景差异大时需补数据重训。
2. **CPU 推理**：本脚本用 onnxruntime CPU 推理，视频实时性取决于电脑性能；
   RK3568 端部署请使用原工程的 `best_rk3568.rknn`（RKNN Toolkit 流程，不在本文件夹）。
3. 摄像头实时模式默认弹出预览窗口；无需窗口可改 `--source 0` 前加 `--view` 配合（摄像头默认显示）。

## 常见问题

- **报错 `No module named 'onnxruntime'`** → 没装依赖，先 `pip install -r requirements.txt`
- **报错模型找不到** → best.onnx 必须与本文件夹内的 main.py 同级
- **检测不到任何目标** → 先看图片里目标大小/场景；信号灯远景小目标已默认用 0.08 低阈值
- **黄灯总检不出** → 正常已内置 `--conf-light 0.08`；若仍无结果，确认没显式覆盖
  成更高值，且图片是真实路口远景（特写/截图模型不响应）
- **同一个灯被画出两个框** → NMS IoU 阈值太宽松。信号灯是密集小目标，同一目标
  产生的重复框 IoU 常在 0.4~0.5（实测 0.448/0.444），默认 0.35 已能合并；
  若再出现，可调 `--iou 0.3`；若误合了并排的不同灯，再调回 `--iou 0.4`

## 技术说明（给开发者）

- 解码：best.onnx 输出 3 个检测头 `(1, 33, 80/40/20, ...)`，输出节点为 Sigmoid
  （已 sigmoid、未加 grid/anchor），按 YOLOv5 v6 导出惯例解码：
  `xy = (sigmoid*2 - 0.5 + grid) * stride`，`wh = (sigmoid*2)^2 * anchor`
- 锚框取自原工程 `yolov5s_model1.yaml`
- 预处理：letterbox 到精确 640x640（固定输入），BGR→RGB，归一化到 0~1
- 分析脚本 `analyze_channels.py`：打印检测头各类别通道的权重能量与余弦相似度，
  用于判断类别是否学充分/耦合（研究绿灯黄灯检不出时写的）
