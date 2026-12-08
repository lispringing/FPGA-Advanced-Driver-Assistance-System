# FPGA-Advanced-Driver-Assistance-System
基于紫光同创盘古50K和RK3568(Arm)的高级辅助驾驶系统

>Made By 春子大王
## 前言
本项目实际上是计划参加2026年嵌赛地比赛项目，但是因为一些不可抗因素，没有按时完成，目前只完成了FPGA部分代码＋Yolo部分训练，故在此开源，给大家参考研究使用。
如果有相关的问题，可以在我主页获取联系方式，给我发邮件！我看见会回的。

>希望大家给这个仓库点个Star！
## 项目总体介绍

| 文件 | 用处 | 
| ---- | ---- | 
| img | 存放相关照片   |
| FPGA | FPGA的相关代码 | 
| yolov5-lights | 训练识别红绿灯＋行人用的文件夹 | 
| yolov8-line | 识别车道线用的训练文件 | 
| yolo-onnx | python版识别红绿灯＋行人 | 
| road-yolo | python版识别车道线 | 

## FPGA目录介绍


## yolo-onnx目录介绍

>这个是基于yolov5-onnx模型来推理行人，红绿黄灯的文件目录(源模型还可以推理车和斑马线，但是代码没有调用)

| 文件 | 用处 | 
| ---- | ---- | 
| runs | 跑输出结果   |
| best.onnx | 训练完的模型 | 
| main.py | 推理的脚本 | 
| requirements.txt | python依赖(如果需要安装) | 

首先安装依赖
```
pip install -r requirements.txt
```
运行
```
python main.py --source 1.png          :: 图片
python main.py --source 0              :: 摄像头
python main.py --source 视频.mp4       :: 视频
```
输入
![](/img/road.png)
输出
![](/img/road1.jpg)

注意这里的灯框的最低相似值定为默认0.08，有可能会出现误检,可以调高阈值
```
python main.py --source 1.png --conf-light 0.1 (阈值调成0.1)
```


## road-yolo目录介绍

>基于yolov8实现车道线识别推理

首先安装依赖
```
pip install -r requirements.txt
```
运行
```
python main.py --source 1.png          :: 图片
```

>需要注意的是这里使用了中央关注区（ROI）过滤，也就是只会关注视角最中央的，即行车记录仪视角的中线位置

有四条虚线，不进行识别，可自由变道
![](/img/1.jpg)
有四条实现，但是只识别中心左右两边的线，其余两条忽略
![](/img/2.jpg)
