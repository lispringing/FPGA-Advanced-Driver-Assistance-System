# YOLOv5 🚀 by Ultralytics, GPL-3.0 license
"""
Run YOLOv5 detection inference on images, videos, directories, globs, YouTube, webcam, streams, etc.
"""

import argparse
import os
import platform
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (LOGGER, Profile, check_file, check_img_size, check_imshow, check_requirements, colorstr, cv2,
                           increment_path, non_max_suppression, print_args, scale_boxes, strip_optimizer, xyxy2xywh)
from utils.plots import Annotator, colors, save_one_box
from utils.torch_utils import select_device, smart_inference_mode


@smart_inference_mode()
def run(
        weights=ROOT / 'yolov5s.pt',
        source=ROOT / 'my_video.mp4',
        data=ROOT / 'data/coco128.yaml',
        imgsz=(640, 640),
        conf_thres=0.25,
        iou_thres=0.45,
        max_det=1000,
        device='',
        view_img=False,
        save_txt=False,
        save_conf=False,
        save_crop=False,
        nosave=False,
        classes=None,
        agnostic_nms=False,
        augment=False,
        visualize=False,
        update=False,
        project=ROOT / 'runs/detect',
        name='exp',
        exist_ok=False,
        line_thickness=3,
        hide_labels=False,
        hide_conf=False,
        half=False,
        dnn=False,
        vid_stride=1,
):
    source = str(source)
    save_img = not nosave and not source.endswith('.txt')
    is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
    is_url = source.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))
    webcam = source.isnumeric() or source.endswith('.txt') or (is_url and not is_file)
    screenshot = source.lower().startswith('screen')
    if is_url and is_file:
        source = check_file(source)

    # Directories
    save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)
    (save_dir / 'labels' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)

    # Load model
    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data, fp16=half)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size(imgsz, s=stride)

    # Dataloader
    bs = 1  # batch_size
    if webcam:
        view_img = check_imshow(warn=True)
        dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
        bs = len(dataset)
    elif screenshot:
        dataset = LoadScreenshots(source, img_size=imgsz, stride=stride, auto=pt)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
    vid_path, vid_writer = [None] * bs, [None] * bs

    # 新增变量：斑马线区域和警告状态
    crosswalk_roi = None
    
    # Run inference
    model.warmup(imgsz=(1 if pt or model.triton else bs, 3, *imgsz))
    seen, windows, dt = 0, [], (Profile(), Profile(), Profile())
    for path, im, im0s, vid_cap, s in dataset:
        # 如果是视频且是第一帧，暂停并让用户选择斑马线区域
        if seen == 0 and dataset.mode == 'video' and not webcam:
            # 显示第一帧并等待用户选择
            temp_img = im0s.copy()
            cv2.imshow("Select Crosswalk Area", temp_img)
            print("请在窗口中框选斑马线区域，按空格键确认，按ESC取消")
            roi = cv2.selectROI("Select Crosswalk Area", temp_img, False, False)
            cv2.destroyWindow("Select Crosswalk Area")
            
            # 保存斑马线区域坐标 (x, y, w, h)
            if roi != (0, 0, 0, 0):  # 用户没有取消选择
                crosswalk_roi = roi
                print(f"斑马线区域已选定: {roi}")
            else:
                print("未选择斑马线区域，将使用检测到的斑马线")
                
            # 在图像上绘制选定的斑马线区域（如果已选择）
            if crosswalk_roi:
                x, y, w, h = crosswalk_roi
                cv2.rectangle(im0s, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(im0s, "Crosswalk Area", (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        with dt[0]:
            im = torch.from_numpy(im).to(model.device)
            im = im.half() if model.fp16 else im.float()
            im /= 255
            if len(im.shape) == 3:
                im = im[None]

        # Inference
        with dt[1]:
            visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
            pred = model(im, augment=augment, visualize=visualize)

        # NMS
        with dt[2]:
            pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)

        # Process predictions
        for i, det in enumerate(pred):  # per image
            seen += 1
            if webcam:
                p, im0, frame = path[i], im0s[i].copy(), dataset.count
                s += f'{i}: '
            else:
                p, im0, frame = path, im0s.copy(), getattr(dataset, 'frame', 0)

            p = Path(p)
            save_path = str(save_dir / p.name)
            txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')
            s += '%gx%g ' % im.shape[2:]
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]
            imc = im0.copy() if save_crop else im0
            annotator = Annotator(im0, line_width=line_thickness, example=str(names))
            
            # 新增：斑马线行人检测和红灯检测
            red_detected = False
            person_in_crosswalk = False
            current_zebra_bbox = None
            
            if len(det):
                # 检查红灯和斑马线
                for *xyxy, conf, cls in reversed(det):
                    c = int(cls)
                    
                    # 检测红灯
                    if names[c] == 'red' and conf > conf_thres:
                        red_detected = True
                        print(f"帧 {frame}: ✅ 检测到红灯 (置信度: {conf:.3f})")
                    
                    # 检测斑马线
                    if names[c] == 'zebra' and conf > conf_thres:
                        current_zebra_bbox = [int(coord) for coord in xyxy]
                        print(f"帧 {frame}: ✅ 检测到斑马线 (bbox: {current_zebra_bbox})")
                
                # 如果没有用户选择的斑马线区域，使用检测到的斑马线
                if crosswalk_roi is None and current_zebra_bbox is not None:
                    x1, y1, x2, y2 = current_zebra_bbox
                    crosswalk_roi = (x1, y1, x2-x1, y2-y1)
                    print(f"帧 {frame}: 🔧 使用检测到的斑马线作为区域: {crosswalk_roi}")
                
                # 如果有斑马线区域，检查行人位置
                if crosswalk_roi:
                    # 获取斑马线区域坐标
                    rx, ry, rw, rh = crosswalk_roi
                    
                    # 在帧上绘制斑马线区域（浅绿色半透明）
                    overlay = im0.copy()
                    cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), -1)
                    cv2.addWeighted(overlay, 0.2, im0, 0.8, 0, im0)
                    cv2.rectangle(im0, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
                    cv2.putText(im0, "Crosswalk", (rx, ry - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # 检查行人是否在斑马线区域内
                    person_count = 0
                    for *xyxy, conf, cls in reversed(det):
                        c = int(cls)
                        if names[c] == 'person':
                            person_count += 1
                            # 计算行人中心点
                            x_center = int((xyxy[0] + xyxy[2]) / 2)
                            y_center = int((xyxy[1] + xyxy[3]) / 2)
                            
                            # 检查是否在斑马线区域内
                            if (rx <= x_center <= rx + rw and 
                                ry <= y_center <= ry + rh):
                                person_in_crosswalk = True
                                print(f"帧 {frame}: ✅ 行人在斑马线内 (位置: ({x_center}, {y_center}))")
                                break  # 只要有一个行人在斑马线上就足够
                    
                    print(f"帧 {frame}: 👥 检测到 {person_count} 个行人")
                
                # 调试信息
                print(f"帧 {frame}: 红灯检测: {red_detected}, 斑马线行人: {person_in_crosswalk}")
            
            # 显示警告
            warning_active = red_detected and person_in_crosswalk
            if warning_active:
                print(f"🚨🚨🚨 帧 {frame}: 警告触发! 红灯 + 斑马线行人 🚨🚨🚨")
                
                # 在右上角添加红色警告标识
                warning_width = 350
                warning_height = 100
                start_x = im0.shape[1] - warning_width - 20
                start_y = 20
                
                # 绘制红色背景
                cv2.rectangle(im0, 
                            (start_x, start_y),
                            (start_x + warning_width, start_y + warning_height),
                            (0, 0, 255), -1)
                
                # 添加警告文字
                cv2.putText(im0, "WARNING!", 
                          (start_x + 10, start_y + 40), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1.2, 
                          (255, 255, 255), 3)
                cv2.putText(im0, "Person on crosswalk", 
                          (start_x + 10, start_y + 80), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, 
                          (255, 255, 255), 2)
                
                # 在状态信息中添加警告信息
                s += "*** RED LIGHT CROSSING WARNING! *** "

            # 原始的目标检测和标注代码
            if len(det):
                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, 5].unique():
                    n = (det[:, 5] == c).sum()
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    if save_txt:
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                        line = (cls, *xywh, conf) if save_conf else (cls, *xywh)
                        with open(f'{txt_path}.txt', 'a') as f:
                            f.write(('%g ' * len(line)).rstrip() % line + '\n')

                    if save_img or save_crop or view_img:
                        c = int(cls)
                        label = None if hide_labels else (names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                        annotator.box_label(xyxy, label, color=colors(c, True))
                    if save_crop:
                        save_one_box(xyxy, imc, file=save_dir / 'crops' / names[c] / f'{p.stem}.jpg', BGR=True)

            # Stream results
            im0 = annotator.result()
            if view_img:
                if platform.system() == 'Linux' and p not in windows:
                    windows.append(p)
                    cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    cv2.resizeWindow(str(p), im0.shape[1], im0.shape[0])
                cv2.imshow(str(p), im0)
                cv2.waitKey(1)

            # Save results
            if save_img:
                if dataset.mode == 'image':
                    cv2.imwrite(save_path, im0)
                else:
                    if vid_path[i] != save_path:
                        vid_path[i] = save_path
                        if isinstance(vid_writer[i], cv2.VideoWriter):
                            vid_writer[i].release()
                        if vid_cap:
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                        save_path = str(Path(save_path).with_suffix('.mp4'))
                        vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    vid_writer[i].write(im0)

        # Print time
        LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{dt[1].dt * 1E3:.1f}ms")

    # Print results
    t = tuple(x.t / seen * 1E3 for x in dt)
    LOGGER.info(f'Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {(1, 3, *imgsz)}' % t)
    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ''
        LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")
    if update:
        strip_optimizer(weights[0])


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='./best.pt', help='model path or triton URL')
    parser.add_argument('--source', type=str, default='./test.jpg', help='file/dir/URL/glob/screen/0(webcam)')
    parser.add_argument('--data', type=str, default='./data/coco128.yaml', help='(optional) dataset.yaml path')
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='inference size h,w')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=1000, help='maximum detections per image')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='show results')
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')
    parser.add_argument('--save-crop', action='store_true', help='save cropped prediction boxes')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --classes 0, or --classes 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--visualize', action='store_true', help='visualize features')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default=ROOT / 'runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='exp', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--line-thickness', default=3, type=int, help='bounding box thickness (pixels)')
    parser.add_argument('--hide-labels', default=False, action='store_true', help='hide labels')
    parser.add_argument('--hide-conf', default=False, action='store_true', help='hide confidences')
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
    parser.add_argument('--vid-stride', type=int, default=1, help='video frame-rate stride')
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1
    print_args(vars(opt))
    return opt


def main(opt):
    check_requirements(exclude=('tensorboard', 'thop'))
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
