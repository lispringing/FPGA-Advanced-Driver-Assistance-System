# YOLOv8 道路场景分割

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-blue) ![License](https://img.shields.io/badge/License-MIT-green)


> 基于 Ultralytics YOLOv8 的实时道路场景语义分割与目标检测系统

## 项目目的

自动驾驶和辅助驾驶系统需要实时理解道路环境。本项目基于 YOLOv8-seg 模型，实现对道路场景的像素级语义分割（可行驶区域、车道线、人行道等）和目标检测（车辆、行人、交通标志），为下游路径规划模块提供感知数据。

## 解决的痛点

- 传统语义分割模型推理速度难以满足实时性要求
- 白天训练的模型在夜间场景下性能显著下降
- 道路分割与目标检测通常需要独立模型，增加延迟
- 缺少针对中国道路场景的优化和训练

## 效果展示

### 城市道路语义分割

像素级分割结果：绿色为可行驶区域，蓝色为车道线，黄色为人行道，红色为路沿。

![语义分割效果](docs/segmentation_result.png)

### 夜间场景检测

模型在低光照条件下仍能准确检测车辆、行人及道路边界。

![夜间检测](docs/night_detection.png)

### 实时检测效果

单帧推理输出包含目标检测框和置信度评分。

![检测结果](docs/detection-result.png)

### 训练评估指标

mAP、loss 等核心指标的训练过程曲线。

![训练指标](docs/training-metrics.png)

## 技术架构

| 模块 | 技术方案 |
|------|---------|
| 骨干网络 | YOLOv8n/s/m 可选 |
| 分割头 | Proto Mask + Coefficient 解耦 |
| 数据增强 | Mosaic + MixUp + Copy-Paste |
| 训练策略 | 余弦退火 + 自动锚框 + EMA |
| 推理加速 | TensorRT FP16 / ONNX Runtime |
| 部署方式 | NVIDIA Jetson / x86 GPU |

## 性能指标

| 模型 | mAP@50 | mAP@50-95 | FPS (RTX 3060) | 参数量 |
|------|--------|-----------|----------------|--------|
| YOLOv8n-seg | 72.3 | 48.1 | 142 | 3.4M |
| YOLOv8s-seg | 76.8 | 52.4 | 98 | 11.8M |
| YOLOv8m-seg | 79.2 | 55.7 | 63 | 27.3M |

## 快速开始

```bash
git clone https://github.com/xiaofuqing13/YOLOv8-RoadSegmentation.git
cd YOLOv8-RoadSegmentation

pip install ultralytics

# 推理
yolo predict model=best.pt source=test_images/

# 训练
yolo train model=yolov8s-seg.pt data=road.yaml epochs=100
```

## 数据集

训练数据整体积较大，**未包含在本仓库中**（`.gitignore` 已排除 `data/`），克隆后请自行放置。目录结构需与 `myseg.yaml` 配置一致：

```
data/split/
├── images/
│   ├── train/    # 训练图片
│   ├── val/      # 验证图片
│   └── test/     # 测试图片
└── labels/
    ├── train/    # 对应的 YOLO 分割标签（txt）
    ├── val/
    └── test/
```

标签为 YOLO 分割格式（每张图片对应一个同名 txt，每行一个目标），类别定义见 `myseg.yaml`。标签文件很小（KB 级），如需公开数据供复现，可只上传 `labels/` 加少量示例图。

## 项目结构

```
YOLOv8-RoadSegmentation/
├── train.py            # 训练脚本
├── train_road.py       # 道路分割训练脚本（入口）
├── predict_demo.py     # 推理演示
├── lane_classifier.py  # 车道线分类/后处理
├── export_onnx.py      # 导出 ONNX 模型
├── verify_onnx.py      # ONNX 与 PyTorch 推理一致性验证
├── myseg.yaml          # 数据集配置文件
├── yolov8n-seg.pt      # 预训练权重
├── data/               # 训练数据集（未上传，请自行放置）
├── runs/               # 训练输出（未上传）
├── docs/               # 文档截图
├── Label/              # 数据集工具脚本
└── rear/               # 后视场景应用
```

## 开源协议

MIT License
