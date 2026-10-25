import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
import os
import sys
from queue import Queue, Empty
import torch
from pathlib import Path

# 导入您的YOLOv5模块
try:
    FILE = Path(__file__).resolve()
    ROOT = FILE.parents[0]  # YOLOv5根目录
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative
    
    from models.common import DetectMultiBackend
    from utils.dataloaders import LoadImages
    from utils.general import (check_img_size, non_max_suppression, scale_boxes, 
                               increment_path, check_requirements)
    from utils.plots import Annotator, colors
    from utils.torch_utils import select_device
    YOLO_AVAILABLE = True
except ImportError as e:
    YOLO_AVAILABLE = False
    print(f"YOLO模块导入失败: {e}")

# 修复字体问题 - 使用简单的英文字体
def cv2_puttext_safe(img, text, position, font_scale=0.6, color=(255, 255, 255), thickness=2):
    """安全的文字绘制函数，避免中文乱码"""
    try:
        # 使用简单的英文字体
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, text, position, font, font_scale, color, thickness)
    except Exception as e:
        print(f"文字绘制错误: {e}")
        # 如果出错，尝试更简单的绘制
        try:
            cv2.putText(img, "TEXT_ERROR", position, font, 0.5, color, 1)
        except:
            pass

# 区域绘制类
class PolygonDrawer:
    """手动绘制多边形区域（斑马线和信号灯）和警告标识位置"""
    def __init__(self, window_name="Draw Regions"):
        self.window_name = window_name
        self.points = []
        self.drawing = False
        self.finished = False
        self.image = None
        self.original_size = None
        self.display_size = None
        self.scale_factor = 1.0
        self.region_type = "zebra"  # "zebra" 或 "traffic_light" 或 "warning"
        self.zebra_polygon = None
        self.traffic_light_polygon = None
        self.warning_position = None
        self.mouse_x = 0
        self.mouse_y = 0
    
    def mouse_callback(self, event, x, y, flags, param):
        self.mouse_x = x
        self.mouse_y = y
        
        if event == cv2.EVENT_LBUTTONDOWN:
            orig_x = int(x / self.scale_factor)
            orig_y = int(y / self.scale_factor)
            
            if self.region_type == "warning":
                self.warning_position = (orig_x, orig_y)
                print(f"设置警告位置: ({orig_x}, {orig_y})")
            else:
                self.points.append((orig_x, orig_y))
                self.drawing = True
                print(f"添加{self.region_type}点: ({orig_x}, {orig_y})")
    
    def draw_regions(self, image):
        """在图像上绘制斑马线和信号灯区域及警告标识位置"""
        self.original_size = (image.shape[1], image.shape[0])
        
        # 调整图像大小以适应屏幕
        h, w = image.shape[:2]
        max_display_size = 1200
        if max(w, h) > max_display_size:
            self.scale_factor = max_display_size / max(w, h)
            new_w, new_h = int(w * self.scale_factor), int(h * self.scale_factor)
            self.display_size = (new_w, new_h)
            display_image = cv2.resize(image, (new_w, new_h))
        else:
            self.scale_factor = 1.0
            self.display_size = (w, h)
            display_image = image.copy()
        
        self.image = display_image
        self.points = []
        self.finished = False
        self.region_type = "zebra"
        self.warning_position = None
        
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.display_size[0], self.display_size[1])
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        print("Region Drawing Instructions:")
        print("  - Mouse click to add points")
        print("  - Enter: Finish current region")
        print("  - T: Switch region type (zebra/traffic light/warning)")
        print("  - C: Clear current points")
        print("  - Q: Finish all drawing")
        
        while True:
            display_image_temp = self.image.copy()
            
            # 绘制当前多边形和警告位置
            self._draw_current_polygon(display_image_temp)
            
            # 显示提示信息 - 使用英文避免乱码
            info_y = 30
            current_type_name = "Zebra" if self.region_type == "zebra" else "Traffic Light" if self.region_type == "traffic_light" else "Warning"
            
            cv2.putText(display_image_temp, f"Current: {current_type_name} (Press T)", 
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            info_y += 30
            
            if self.zebra_polygon:
                cv2.putText(display_image_temp, f"Zebra: Drawn ({len(self.zebra_polygon)} points)", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            else:
                cv2.putText(display_image_temp, f"Zebra: Not drawn", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            info_y += 30
            
            if self.traffic_light_polygon:
                cv2.putText(display_image_temp, f"Traffic Light: Drawn ({len(self.traffic_light_polygon)} points)", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                cv2.putText(display_image_temp, f"Traffic Light: Not drawn", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            info_y += 30
            
            if self.warning_position:
                wx, wy = self.warning_position
                cv2.putText(display_image_temp, f"Warning: Set at ({wx},{wy})", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                cv2.putText(display_image_temp, f"Warning: Not set", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            info_y += 30
            
            cv2.putText(display_image_temp, "Enter:Finish, T:Switch, C:Clear, Q:Finish all", 
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow(self.window_name, display_image_temp)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 13:  # Enter键
                if self.region_type == "warning":
                    print(f"Warning position set: {self.warning_position}")
                elif len(self.points) >= 3:
                    if self.region_type == "zebra":
                        self.zebra_polygon = self.points.copy()
                        print(f"Zebra region saved with {len(self.points)} points")
                    else:
                        self.traffic_light_polygon = self.points.copy()
                        print(f"Traffic light region saved with {len(self.points)} points")
                    
                    self.points = []
                else:
                    print("Need at least 3 points to form a polygon")
            elif key == ord('t') or key == ord('T'):
                region_types = ["zebra", "traffic_light", "warning"]
                current_index = region_types.index(self.region_type)
                next_index = (current_index + 1) % len(region_types)
                self.region_type = region_types[next_index]
                self.points = []
                print(f"Switched to {self.region_type} drawing")
            elif key == ord('c') or key == ord('C'):
                if self.region_type == "warning":
                    self.warning_position = None
                    print("Warning position cleared")
                else:
                    self.points = []
                    print("Current points cleared")
            elif key == ord('q') or key == ord('Q'):
                if self.zebra_polygon or self.traffic_light_polygon or self.warning_position:
                    self.finished = True
                    break
                else:
                    print("Please draw at least one region or set warning position")
        
        cv2.destroyWindow(self.window_name)
        return self.zebra_polygon, self.traffic_light_polygon, self.warning_position
    
    def _draw_current_polygon(self, image):
        """绘制当前正在绘制的多边形和警告标识位置"""
        if len(self.points) > 0 and self.region_type != "warning":
            display_points = []
            for px, py in self.points:
                dx = int(px * self.scale_factor)
                dy = int(py * self.scale_factor)
                display_points.append((dx, dy))
            
            color = (255, 255, 0) if self.region_type == "zebra" else (0, 255, 255)
            cv2.polylines(image, [np.array(display_points)], False, color, 2)
            
            if len(self.points) > 0 and self.region_type != "warning":
                last_dx = int(self.points[-1][0] * self.scale_factor)
                last_dy = int(self.points[-1][1] * self.scale_factor)
                cv2.line(image, (last_dx, last_dy), (self.mouse_x, self.mouse_y), (255, 0, 0), 2)
        
        # 绘制已完成的区域
        if self.zebra_polygon:
            self._draw_polygon_on_display(image, self.zebra_polygon, (255, 255, 0), "Zebra")
        if self.traffic_light_polygon:
            self._draw_polygon_on_display(image, self.traffic_light_polygon, (0, 255, 255), "Traffic Light")
        
        # 绘制警告标识位置
        if self.warning_position:
            self._draw_warning_position(image, self.warning_position)
    
    def _draw_warning_position(self, image, position):
        """绘制警告标识位置"""
        px, py = position
        dx = int(px * self.scale_factor)
        dy = int(py * self.scale_factor)
        
        # 绘制中心点
        cv2.circle(image, (dx, dy), 8, (0, 0, 255), -1)
        cv2.circle(image, (dx, dy), 12, (255, 255, 255), 2)
        
        # 绘制十字线
        line_length = 20
        cv2.line(image, (dx - line_length, dy), (dx + line_length, dy), (0, 0, 255), 2)
        cv2.line(image, (dx, dy - line_length), (dx, dy + line_length), (0, 0, 255), 2)
        
        cv2.putText(image, "WARNING", (dx + 15, dy - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    def _draw_polygon_on_display(self, image, polygon, color, label):
        """在显示图像上绘制多边形"""
        if polygon and len(polygon) >= 3:
            display_points = []
            for px, py in polygon:
                dx = int(px * self.scale_factor)
                dy = int(py * self.scale_factor)
                display_points.append((dx, dy))
            
            cv2.polylines(image, [np.array(display_points)], True, color, 2)
            
            if len(display_points) > 0:
                label_x = display_points[0][0]
                label_y = display_points[0][1] - 10
                cv2.putText(image, label, (label_x, max(20, label_y)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# 其他必要函数
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, stride=32):
    """图像填充和缩放"""
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, (r, r), (dw, dh)

def create_person_region(person_bbox, method='foot_rectangle', scale_factor=0.8, width_multiplier=1.5, height_ratio=0.3, center_offset=0.7):
    """创建person检测区域"""
    x1, y1, x2, y2 = person_bbox
    width = int(x2 - x1)
    height = int(y2 - y1)
    
    if method == 'foot_rectangle':
        rect_width = int(width * scale_factor * width_multiplier)
        rect_height = int(height * scale_factor * height_ratio)
        
        x1_new = int((x1 + x2) // 2 - rect_width // 2)
        y1_new = int(y2 - rect_height)
        x2_new = int((x1 + x2) // 2 + rect_width // 2)
        y2_new = int(y2)
        
        return ('rectangle', (x1_new, y1_new, x2_new, y2_new))

def get_rectangle_vertices(rect_coords):
    """获取矩形的四个顶点坐标"""
    x1, y1, x2, y2 = map(int, rect_coords)
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

def check_point_in_polygon(point, polygon_points):
    """检查点是否在多边形内"""
    if polygon_points is None or len(polygon_points) < 3:
        return False
    polygon_contour = np.array(polygon_points, dtype=np.int32)
    return cv2.pointPolygonTest(polygon_contour, point, False) >= 0

def check_point_in_rectangle(point, rect_coords):
    """检查点是否在矩形内"""
    x, y = point
    x1, y1, x2, y2 = map(int, rect_coords)
    return x1 <= x <= x2 and y1 <= y <= y2

def check_vertices_in_regions(rect_coords, polygon_points, zebra_bboxes):
    """检查矩形顶点是否同时在自定义多边形和YOLO斑马线区域内"""
    vertices = get_rectangle_vertices(rect_coords)
    
    vertices_in_both = []
    for vertex in vertices:
        in_polygon = check_point_in_polygon(vertex, polygon_points) if polygon_points else False
        in_yolo = any(check_point_in_rectangle(vertex, zebra_bbox) for zebra_bbox in zebra_bboxes) if zebra_bboxes else False
        
        if in_polygon and in_yolo:
            vertices_in_both.append(vertex)
    
    if polygon_points:
        vertices_in_polygon = sum(1 for v in vertices if check_point_in_polygon(v, polygon_points))
    else:
        vertices_in_polygon = 0
    
    if zebra_bboxes:
        vertices_in_yolo = sum(1 for v in vertices if any(check_point_in_rectangle(v, bbox) for bbox in zebra_bboxes))
    else:
        vertices_in_yolo = 0
    
    has_vertex_in_both = len(vertices_in_both) > 0
    
    return has_vertex_in_both, vertices_in_polygon, vertices_in_yolo, vertices_in_both

def draw_person_region(image, region, color=(0, 255, 0), thickness=2, is_alert=False, label=None, vertices_in_both=None):
    """绘制矩形检测区域"""
    region_type, region_data = region
    draw_color = (0, 0, 255) if is_alert else (0, 255, 0)
    
    try:
        if region_type == 'rectangle':
            x1, y1, x2, y2 = map(int, region_data)
            cv2.rectangle(image, (x1, y1), (x2, y2), draw_color, thickness)
            
            vertices = get_rectangle_vertices(region_data)
            for i, vertex in enumerate(vertices):
                vertex_color = (255, 0, 255)
                if vertices_in_both and vertex in vertices_in_both:
                    vertex_color = (0, 255, 255)
                cv2.circle(image, vertex, 6, vertex_color, -1)
                cv2.putText(image, str(i+1), (vertex[0]+5, vertex[1]-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, vertex_color, 1)
            
            if label:
                cv2_puttext_safe(image, label, (x1, y1 - 10), 0.5, draw_color, 1)
    
    except Exception as e:
        print(f"绘制区域错误: {e}")
    
    return image

def draw_polygon_region(image, polygon_points, color=(255, 255, 0), thickness=2, label="Zebra Crossing"):
    """绘制多边形区域"""
    if polygon_points is not None and len(polygon_points) >= 3:
        safe_points = []
        for x, y in polygon_points:
            safe_x = max(0, min(x, image.shape[1] - 1))
            safe_y = max(0, min(y, image.shape[0] - 1))
            safe_points.append((safe_x, safe_y))
        
        cv2.polylines(image, [np.array(safe_points)], True, color, thickness)
        overlay = image.copy()
        cv2.fillPoly(overlay, [np.array(safe_points)], color)
        cv2.addWeighted(overlay, 0.2, image, 0.8, 0, image)
        
        if len(safe_points) > 0:
            label_x = safe_points[0][0]
            label_y = safe_points[0][1] - 10
            cv2_puttext_safe(image, label, (label_x, max(20, label_y)), 0.7, color, 2)
    
    return image

def draw_traffic_light_region(image, polygon_points, is_green, status_text, color=(0, 255, 255), thickness=2, label="Traffic Light"):
    """绘制信号灯区域"""
    if polygon_points is not None and len(polygon_points) >= 3:
        # 根据信号灯状态选择颜色：绿灯用绿色，红灯用红色
        status_color = (0, 255, 0) if is_green else (0, 0, 255)
        
        safe_points = []
        for x, y in polygon_points:
            safe_x = max(0, min(x, image.shape[1] - 1))
            safe_y = max(0, min(y, image.shape[0] - 1))
            safe_points.append((safe_x, safe_y))
        
        # 绘制多边形边框
        cv2.polylines(image, [np.array(safe_points)], True, status_color, thickness)
        
        # 添加半透明填充
        overlay = image.copy()
        cv2.fillPoly(overlay, [np.array(safe_points)], status_color)
        cv2.addWeighted(overlay, 0.2, image, 0.8, 0, image)
        
        if len(safe_points) > 0:
            label_x = safe_points[0][0]
            label_y = safe_points[0][1] - 10
            cv2_puttext_safe(image, f"{label} - {status_text}", (label_x, max(20, label_y)), 
                           0.7, status_color, 2)
    
    return image

def draw_warning_indicator(image, alert_count, is_green_light, warning_position=None, size_multiplier=1.5, color=(0, 0, 255)):
    """绘制警告标识"""
    if not is_green_light:
        return image
    
    h, w = image.shape[:2]
    
    if warning_position:
        position_x, position_y = warning_position
    else:
        position_x = w - 100
        position_y = 100
    
    indicator_size = int(min(w, h) // 10 * size_multiplier)
    center_x, center_y = position_x, position_y
    radius = indicator_size // 2
    
    for r in range(radius, radius + 5, 2):
        cv2.circle(image, (center_x, center_y), r, (0, 0, 255), 3)
    
    cv2.circle(image, (center_x, center_y), radius, color, -1)
    cv2.circle(image, (center_x, center_y), radius, (255, 255, 255), 3)
    
    dot_y = center_y - indicator_size // 6
    cv2.circle(image, (center_x, dot_y), 3, (255, 255, 255), -1)
    
    line_top = center_y - indicator_size // 4
    line_bottom = center_y + indicator_size // 8
    cv2.line(image, (center_x, line_top), (center_x, line_bottom), (255, 255, 255), 4)
    
    if alert_count > 0:
        count_text = f"{alert_count}"
        text_size = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        count_y = center_y + radius + 25
        cv2_puttext_safe(image, count_text, (center_x - text_size[0]//2, count_y), 0.8, (255, 255, 255), 3)
    
    return image

class CompleteYOLODetector:
    """完整的YOLO检测器"""
    def __init__(self, weights_path='./best.pt'):
        if not YOLO_AVAILABLE:
            self.model = None
            return
            
        try:
            self.device = select_device('')
            self.model = DetectMultiBackend(weights_path, device=self.device, dnn=False, 
                                          data=ROOT / 'data/coco128.yaml', fp16=False)
            self.imgsz = check_img_size([640, 640], s=self.model.stride)
            self.names = self.model.names
            self.model.warmup(imgsz=(1, 3, *self.imgsz))
            
            # 区域设置
            self.custom_zebra_polygon = None
            self.custom_traffic_light_polygon = None
            self.warning_position = None
            
            print("YOLO检测器初始化成功")
        except Exception as e:
            print(f"YOLO检测器初始化失败: {e}")
            self.model = None
    
    def check_traffic_light_green(self, traffic_light_polygon, detections):
        """检查信号灯区域是否有绿灯"""
        if traffic_light_polygon is None or len(traffic_light_polygon) < 3:
            return False, "No traffic light region", []
        
        green_lights = []
        
        if detections is not None and len(detections) > 0:
            for *xyxy, conf, cls in detections:
                class_name = self.names[int(cls)]
                
                if (class_name == 'traffic light' or class_name == 'red' or 
                    class_name == 'green' or class_name == 'yellow') and conf >= 0.3:
                    
                    x1, y1, x2, y2 = map(int, xyxy)
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    
                    is_in_region = check_point_in_polygon((center_x, center_y), traffic_light_polygon)
                    
                    if is_in_region and class_name == 'green':
                        green_lights.append((class_name, float(conf), (center_x, center_y)))
        
        has_green_light = len(green_lights) > 0
        status = f"Green({len(green_lights)})" if has_green_light else "Red"
        
        return has_green_light, status, green_lights
    
    def process_frame_with_regions(self, image, zebra_polygon=None, traffic_light_polygon=None, warning_position=None):
        """使用区域设置处理单帧图像"""
        if self.model is None:
            return image, [], 0, False
        
        # 关键修复：确保使用传入的区域设置
        current_zebra_polygon = zebra_polygon if zebra_polygon is not None else self.custom_zebra_polygon
        current_traffic_light_polygon = traffic_light_polygon if traffic_light_polygon is not None else self.custom_traffic_light_polygon
        current_warning_position = warning_position if warning_position is not None else self.warning_position
        
        print(f"处理帧 - 斑马线区域: {current_zebra_polygon is not None}")
        print(f"处理帧 - 信号灯区域: {current_traffic_light_polygon is not None}")
        print(f"处理帧 - 警告位置: {current_warning_position}")
        
        try:
            # 预处理
            im = letterbox(image, self.imgsz, stride=self.model.stride, auto=True)[0]
            im = im.transpose((2, 0, 1))[::-1]
            im = np.ascontiguousarray(im)
            
            im_tensor = torch.from_numpy(im).to(self.device)
            im_tensor = im_tensor.float()
            im_tensor /= 255
            if len(im_tensor.shape) == 3:
                im_tensor = im_tensor[None]

            # 推理
            with torch.no_grad():
                pred = self.model(im_tensor, augment=False, visualize=False)
                pred = non_max_suppression(pred, 0.25, 0.45, None, False, max_det=1000)

            # 处理结果
            detections = []
            im0 = image.copy()
            current_frame_alerts = 0
            
            # 先检查信号灯状态（需要在检测之前，因为后面要用到这个状态）
            is_green_light = False
            light_status = "Red"
            
            if len(pred[0]):
                det = pred[0]
                det[:, :4] = scale_boxes(im_tensor.shape[2:], det[:, :4], im0.shape).round()

                # 检查信号灯状态
                is_green_light, light_status, green_lights_info = self.check_traffic_light_green(
                    current_traffic_light_polygon, det
                )
            
            annotator = Annotator(im0, line_width=2, example=str(self.names))
            
            # 先绘制区域（在检测框之前绘制，这样区域不会遮挡检测框）
            # 绘制斑马线区域
            if current_zebra_polygon:
                im0 = draw_polygon_region(im0, current_zebra_polygon)
                print("已绘制斑马线区域")
            
            # 绘制信号灯区域
            if current_traffic_light_polygon:
                im0 = draw_traffic_light_region(im0, current_traffic_light_polygon, 
                                              is_green_light, light_status)
                print("已绘制信号灯区域")
            
            if len(pred[0]):
                person_coords = []
                zebra_coords = []
                
                # 处理检测结果
                for *xyxy, conf, cls in reversed(det):
                    class_name = self.names[int(cls)]
                    
                    if class_name == 'person' and conf < 0.5:
                        continue
                    if class_name == 'zebra' and conf < 0.4:
                        continue
                    
                    x1, y1, x2, y2 = map(int, xyxy)
                    
                    detections.append({
                        'class': class_name,
                        'confidence': float(conf),
                        'bbox': [x1, y1, x2, y2]
                    })
                    
                    coord_info = {'bbox': [x1, y1, x2, y2], 'confidence': float(conf)}
                    
                    if class_name == 'person':
                        person_coords.append(coord_info)
                    elif class_name == 'zebra':
                        zebra_coords.append(coord_info)
                    
                    label = f'{class_name} {conf:.2f}'
                    annotator.box_label(xyxy, label, color=colors(int(cls), True))
                
                # 处理行人检测和斑马线交叉检测
                if person_coords:
                    zebra_bboxes = [zebra['bbox'] for zebra in zebra_coords] if zebra_coords else []
                    
                    for i, person in enumerate(person_coords):
                        person_region = create_person_region(person['bbox'], 'foot_rectangle', 0.8, 1.5, 0.3, 0.7)
                        
                        has_vertex_in_both, vertices_in_polygon, vertices_in_yolo, vertices_in_both = check_vertices_in_regions(
                            person_region[1], current_zebra_polygon, zebra_bboxes
                        )
                        
                        is_alert = is_green_light and has_vertex_in_both
                        
                        if is_alert:
                            current_frame_alerts += 1
                        
                        region_label = f"P{i+1}"
                        if is_alert:
                            region_label += f" ALERT!"
                        
                        im0 = draw_person_region(im0, person_region, 
                                               is_alert=is_alert, 
                                               thickness=1 if not is_alert else 2,
                                               label=region_label,
                                               vertices_in_both=vertices_in_both)
                
                im0 = annotator.result()
            
            # 显示信号灯状态文本 - 移到图像顶部中央
            status_color = (0, 255, 0) if is_green_light else (0, 0, 255)
            text = f"Traffic Light: {light_status}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            text_x = (im0.shape[1] - text_size[0]) // 2  # 居中显示
            cv2_puttext_safe(im0, text, (text_x, 40), 1, status_color, 2)
            
            # 显示警告
            if is_green_light and current_frame_alerts > 0:
                im0 = draw_warning_indicator(im0, current_frame_alerts, is_green_light,
                                           current_warning_position, 1.5, (0, 0, 255))
                print(f"显示警告标识，警报数量: {current_frame_alerts}")
            
            return im0, detections, current_frame_alerts, is_green_light
            
        except Exception as e:
            print(f"YOLO检测错误: {e}")
            return image, [], 0, False

    def set_regions(self, zebra_polygon, traffic_light_polygon, warning_position):
        """设置区域配置"""
        self.custom_zebra_polygon = zebra_polygon
        self.custom_traffic_light_polygon = traffic_light_polygon
        self.warning_position = warning_position
        print("区域配置已更新")

# 视频播放器类 - 修改循环播放逻辑
class VideoPlayer:
    """视频播放器类"""
    def __init__(self, video_path, video_index, frame_queue, control_queue, status_queue, target_fps=30, loop_mode=True):
        self.video_path = video_path
        self.video_index = video_index
        self.frame_queue = frame_queue
        self.control_queue = control_queue
        self.status_queue = status_queue
        self.running = True
        self.paused = False
        self.capture = None
        self.target_fps = target_fps
        self.original_fps = 30
        self.duration = 0
        self.current_position = 0
        self.last_frame_time = 0
        self.frame_interval = 1.0 / target_fps
        self.loop = loop_mode  # 新增：控制是否循环播放的参数
        self.frame_skip = 1
        self.finished = False
        self.last_frame = None
        
    def start(self):
        self.thread = threading.Thread(target=self._play_loop, daemon=True)
        self.thread.start()
        
    def _play_loop(self):
        try:
            self.capture = cv2.VideoCapture(self.video_path)
            if not self.capture.isOpened():
                return
                
            self.original_fps = self.capture.get(cv2.CAP_PROP_FPS)
            frame_count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            self.duration = frame_count / self.original_fps if frame_count > 0 and self.original_fps > 0 else 0
            
            if self.original_fps > self.target_fps:
                self.frame_skip = int(self.original_fps / self.target_fps)
            else:
                self.frame_skip = 1
            
            self.last_frame_time = time.time()
            frame_counter = 0
            
            while self.running:
                self._process_commands()
                
                if not self.running:
                    break
                    
                if self.paused:
                    time.sleep(0.01)
                    continue
                
                current_time = time.time()
                elapsed = current_time - self.last_frame_time
                
                if elapsed < self.frame_interval:
                    time.sleep(max(0, self.frame_interval - elapsed - 0.001))
                    continue
                
                if self.frame_skip > 1:
                    for _ in range(self.frame_skip - 1):
                        self.capture.grab()
                
                ret, frame = self.capture.read()
                frame_counter += 1
                
                if ret:
                    self.current_position = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    self.last_frame = frame.copy()
                    
                    if self.frame_queue.qsize() > 1:
                        try:
                            self.frame_queue.get_nowait()
                        except Empty:
                            pass
                    
                    self.frame_queue.put((self.video_index, frame, self.current_position))
                    self.last_frame_time = current_time
                    
                else:
                    # 关键修改：根据loop_mode决定是否循环播放
                    if self.loop:  # Mode 2：循环播放
                        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        frame_counter = 0
                        self.last_frame_time = time.time()
                    else:  # Mode 1：播放完毕后暂停
                        self.finished = True
                        self.paused = True  # 播放完毕后自动暂停
                        print(f"视频 {self.video_index+1} 播放完毕，已暂停")
                        break
                    
        except Exception as e:
            print(f"视频播放错误: {e}")
        finally:
            if self.capture:
                self.capture.release()
    
    def _process_commands(self):
        try:
            while True:
                command = self.control_queue.get_nowait()
                if command == "pause":
                    self.paused = True
                elif command == "play":
                    self.paused = False
                    self.last_frame_time = time.time()
                elif command == "stop":
                    self.running = False
                    break
                elif command == "restart":
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.finished = False
                    self.paused = False  # 重新开始时取消暂停状态
                    self.last_frame_time = time.time()
                elif command == "capture_frame":
                    if self.last_frame is not None:
                        self.status_queue.put(("frame_captured", self.last_frame))
        except Empty:
            pass
                
    def pause(self):
        self.control_queue.put("pause")
        
    def play(self):
        self.control_queue.put("play")
        
    def stop(self):
        self.control_queue.put("stop")
        self.running = False
        
    def restart(self):
        self.control_queue.put("restart")
        
    def capture_frame(self):
        self.control_queue.put("capture_frame")
        
    def set_loop(self, loop):
        self.loop = loop

# 主应用程序类
class VideoPlayerApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Video Player")
        
        self.video_state = "STOPPED"
        self.video_players = []
        self.frame_queues = []
        self.control_queues = []
        self.status_queues = []
        self.in_playback_mode = False
        self.current_mode = None
        
        self.yolo_detector = CompleteYOLODetector('./best.pt')
        
        # 存储每个视频的区域配置
        self.video_regions = {}  # {video_path: (zebra_polygon, traffic_light_polygon, warning_position)}
        
        # 修改：模式1只显示2个视频
        self.mode1_videos = [
            r"E:\Desktop\my_video_5.mp4",
            r"E:\Desktop\my_video.mp4"
            # 移除后两个视频，只保留前两个
        ]
        
        self.mode2_left_videos = [
            r"E:\Desktop\IMG_6063.MP4",
            r"E:\Desktop\copy_A404A80F-E365-4043-B6B7-71AC81701ED7.MP4"
        ]
        
        self.mode2_captured_frames = [None, None]
        self.mode2_yolo_processed_frames = [None, None]
        self.mode2_detection_results = [None, None]
        
        self.grid_layouts = [
            [(0, 0, 1, 1)],
            [(0, 0, 1, 1), (0, 1, 1, 1)],
            [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 2)],
            [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 1)]
        ]
        
        self.mode2_layout = {
            'left': [(0, 0, 1, 1), (1, 0, 1, 1)],
            'right': [(0, 1, 1, 1), (1, 1, 1, 1)]
        }
        
        self.menu_items = ["Mode 1", "Mode 2", "Exit"]
        self.selected_index = 0
        
        self.last_update_time = 0
        self.update_interval = 33
        self.target_fps = 30
        self.container_sizes = {}
        
        self.setup_ui()
        self.bind_events()
        self.set_fixed_window_size()
        
    def _check_video_files(self):
        print("检查视频文件...")
        for i, video in enumerate(self.mode1_videos + self.mode2_left_videos):
            exists = os.path.exists(video)
            status = "存在" if exists else "不存在"
            print(f"  {i+1}. {video} - {status}")
    
    def set_fixed_window_size(self):
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width, window_height = 1200, 800
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")
        self.root.minsize(1000, 700)
        
    def setup_ui(self):
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        
        # 主框架 - 保持原有背景色和内边距
        self.main_frame = tk.Frame(self.root, bg='white', padx=50, pady=50)
        self.main_frame.grid(row=0, column=0, sticky='nsew')
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)
        
        # 标题标签 - 保持原有字体和大小
        self.title_label = tk.Label(self.main_frame, text="Video Player", 
                                   font=("Arial", 32, "bold"), bg='white', fg='black')
        self.title_label.grid(row=0, column=0, pady=(0, 40))
        
        # 菜单按钮框架
        self.menu_frame = tk.Frame(self.main_frame, bg='white')
        self.menu_frame.grid(row=1, column=0, sticky='nsew', pady=20)
        
        # 创建菜单按钮 - 保持原有样式
        self.menu_buttons = []
        button_font = ("Arial", 20)
        
        for i, item in enumerate(self.menu_items):
            btn_frame = tk.Frame(self.menu_frame, bg='white', bd=3, relief='ridge')
            btn_frame.grid(row=i, column=0, pady=15, sticky='ew')
            btn_frame.grid_columnconfigure(0, weight=1)
            
            btn = tk.Button(btn_frame, text=item, font=button_font, 
                          bg='#f0f0f0', fg='black', bd=0, 
                          width=20, height=2, cursor='hand2')
            btn.grid(row=0, column=0, padx=15, pady=10, sticky='ew')
            
            btn.configure(command=lambda x=item: self.activate_menu_item(x))
            self.menu_buttons.append({'frame': btn_frame, 'button': btn})
        
        # 视频区域框架
        self.video_frame = tk.Frame(self.main_frame)
        self.video_labels = []
        self.mode2_static_labels = []
        
        # 控制按钮框架
        self.control_frame = tk.Frame(self.main_frame, bg='white')
        
        self.update_selection()
        
    def setup_mode1_grid(self):
        print("设置Mode1布局")
        self.current_mode = "mode1"
        num_videos = len(self.mode1_videos)
        
        self._clear_video_labels()
        
        # 优化网格配置，确保2个视频完美适应窗口
        self.video_frame.grid_rowconfigure(0, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)
        self.video_frame.grid_columnconfigure(1, weight=1)
        
        container_width, container_height = self.calculate_container_size(num_videos)
        
        # 为2个视频创建并排布局
        for i in range(num_videos):
            container = self._create_video_container(0, i, 1, 1, container_width, container_height)
            label = self._create_video_label(container)
            self.video_labels.append(label)
            self.container_sizes[i] = (container_width, container_height)
        
        self.root.update_idletasks()
        
    def setup_mode2_grid(self):
        print("设置Mode2布局")
        self.current_mode = "mode2"
        num_left_videos = len(self.mode2_left_videos)
        
        self._clear_video_labels()
        
        self.mode2_captured_frames = [None] * num_left_videos
        self.mode2_yolo_processed_frames = [None] * num_left_videos
        self.mode2_detection_results = [None] * num_left_videos
        
        self.video_frame.grid_rowconfigure(0, weight=1)
        self.video_frame.grid_rowconfigure(1, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)
        self.video_frame.grid_columnconfigure(1, weight=1)
        
        container_width, container_height = 550, 325
        
        for i, (row, col, rowspan, colspan) in enumerate(self.mode2_layout['left']):
            if i >= num_left_videos:
                break
            container = self._create_video_container(row, col, rowspan, colspan, container_width, container_height)
            label = self._create_video_label(container)
            self.video_labels.append(label)
            self.container_sizes[i] = (container_width, container_height)
        
        for i, (row, col, rowspan, colspan) in enumerate(self.mode2_layout['right']):
            if i >= num_left_videos:
                break
            container = self._create_video_container(row, col, rowspan, colspan, container_width, container_height)
            label = tk.Label(container, bg='black', bd=0)
            label.grid(row=0, column=0, sticky='nsew')
            self.mode2_static_labels.append(label)
            self.container_sizes[i + num_left_videos] = (container_width, container_height)
        
        self.root.update_idletasks()
    
    def _clear_video_labels(self):
        for label in self.video_labels:
            try: label.destroy()
            except: pass
        self.video_labels.clear()
        
        for label in self.mode2_static_labels:
            try: label.destroy()
            except: pass
        self.mode2_static_labels.clear()
        self.container_sizes.clear()
    
    def _create_video_container(self, row, col, rowspan, colspan, width, height):
        container = tk.Frame(self.video_frame, bg='black', bd=1, relief='solid')
        container.grid(row=row, column=col, rowspan=rowspan, columnspan=colspan, 
                      sticky='nsew', padx=5, pady=5)  # 增加边距确保更好的视觉效果
        container.config(width=width, height=height)
        container.grid_propagate(False)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)
        return container
    
    def _create_video_label(self, container):
        label = tk.Label(container, bg='black', bd=0)
        label.grid(row=0, column=0, sticky='nsew')
        return label
        
    def calculate_container_size(self, num_videos):
        if num_videos == 1:
            return 1100, 650
        elif num_videos == 2:
            # 优化2个视频的容器大小，使其更好地适应窗口
            return 540, 650  # 稍微减小宽度以适应边距
        elif num_videos == 3:
            return 550, 325
        elif num_videos == 4:
            return 550, 325
        return 400, 300
        
    def draw_regions_for_video(self, video_index):
        """为指定视频绘制区域，并自动进行处理"""
        if video_index >= len(self.mode2_left_videos):
            return None, None, None
        
        video_path = self.mode2_left_videos[video_index]
        print(f"为视频 {video_index+1} 绘制区域: {video_path}")
        
        # 暂停视频以捕获当前帧
        if self.video_state == "PLAYING":
            self.pause_video()
        
        # 捕获当前帧
        if video_index < len(self.video_players):
            self.video_players[video_index].capture_frame()
            
            # 等待帧捕获
            start_time = time.time()
            frame_captured = False
            captured_frame = None
            
            while time.time() - start_time < 3:  # 最多等待3秒
                try:
                    status_type, frame = self.status_queues[video_index].get_nowait()
                    if status_type == "frame_captured" and frame is not None:
                        print(f"成功捕获视频 {video_index+1} 的帧用于区域绘制")
                        captured_frame = frame
                        frame_captured = True
                        break
                except Empty:
                    time.sleep(0.1)
            
            if frame_captured and captured_frame is not None:
                # 使用捕获的帧进行区域绘制
                drawer = PolygonDrawer(f"Draw Regions - Video {video_index+1}")
                zebra_polygon, traffic_light_polygon, warning_position = drawer.draw_regions(captured_frame)
                
                # 保存区域配置
                self.video_regions[video_path] = (zebra_polygon, traffic_light_polygon, warning_position)
                print(f"视频 {video_index+1} 区域绘制完成")
                
                # 立即更新YOLO检测器的区域设置
                if self.yolo_detector:
                    self.yolo_detector.set_regions(zebra_polygon, traffic_light_polygon, warning_position)
                
                # 自动触发处理
                self.process_single_video_with_regions(video_index, captured_frame)
                
                return zebra_polygon, traffic_light_polygon, warning_position
        return None, None, None
    
    def process_single_video_with_regions(self, video_index, frame):
        """处理单个视频的帧"""
        if self.yolo_detector.model is not None and frame is not None:
            try:
                # 获取该视频的区域配置
                video_path = self.mode2_left_videos[video_index]
                regions = self.video_regions.get(video_path, (None, None, None))
                zebra_polygon, traffic_light_polygon, warning_position = regions
                
                # 使用区域设置进行处理
                processed_frame, detections, alert_count, is_green_light = self.yolo_detector.process_frame_with_regions(
                    frame, zebra_polygon, traffic_light_polygon, warning_position
                )
                
                # 更新显示
                self.mode2_yolo_processed_frames[video_index] = processed_frame
                self.mode2_detection_results[video_index] = {
                    'detections': detections,
                    'alert_count': alert_count,
                    'is_green_light': is_green_light
                }
                
                # 立即更新显示
                self.root.after(0, lambda: self.update_single_video_display(video_index))
                
            except Exception as e:
                print(f"视频 {video_index+1} 处理错误: {e}")
    
    def update_single_video_display(self, video_index):
        """更新单个视频的处理结果显示"""
        if (self.current_mode == "mode2" and 
            video_index < len(self.mode2_static_labels) and 
            self.mode2_yolo_processed_frames[video_index] is not None):
            
            frame = self.mode2_yolo_processed_frames[video_index]
            container_width, container_height = self.container_sizes.get(
                video_index + len(self.mode2_left_videos), (400, 300)
            )
            display_frame = self.process_frame_for_display(frame, container_width, container_height)
            
            if display_frame is not None:
                self.mode2_static_labels[video_index].configure(image=display_frame)
                self.mode2_static_labels[video_index].image = display_frame
                
                if (video_index < len(self.mode2_detection_results) and 
                    self.mode2_detection_results[video_index] is not None):
                    result = self.mode2_detection_results[video_index]
                    print(f"视频 {video_index+1} 处理完成 - Alerts: {result['alert_count']}")
        
    def capture_and_process_with_regions(self):
        """捕获帧并使用区域设置进行处理"""
        if self.current_mode == "mode2" and self.video_state == "PLAYING":
            print("开始捕获帧并使用区域设置进行处理...")
            self.pause_video()
            
            # 检查是否已经设置过区域
            all_regions_set = True
            for i in range(len(self.mode2_left_videos)):
                video_path = self.mode2_left_videos[i]
                if video_path not in self.video_regions:
                    all_regions_set = False
                    break
            
            if not all_regions_set:
                # 如果有视频尚未绘制区域，先进行区域绘制
                print("检测到有视频尚未绘制区域，先进行区域绘制")
                for i in range(len(self.mode2_left_videos)):
                    video_path = self.mode2_left_videos[i]
                    if video_path not in self.video_regions:
                        print(f"视频 {i+1} 尚未绘制区域，先进行区域绘制")
                        self.draw_regions_for_video(i)
            else:
                # 所有区域都已设置，直接进行处理
                print("所有区域已设置，直接进行处理")
                # 捕获所有视频的当前帧
                for i, player in enumerate(self.video_players):
                    if i < len(self.mode2_left_videos):
                        player.capture_frame()
                
                threading.Thread(target=self.process_with_regions, daemon=True).start()
    
    def process_with_regions(self):
        """使用区域设置进行处理"""
        try:
            print("开始使用区域设置进行处理...")
            frames_captured = 0
            start_time = time.time()
            max_wait_time = 3
            
            # 等待帧捕获完成
            while frames_captured < len(self.mode2_left_videos) and time.time() - start_time < max_wait_time:
                for i, status_queue in enumerate(self.status_queues):
                    if i < len(self.mode2_left_videos) and self.mode2_captured_frames[i] is None:
                        try:
                            status_type, frame = status_queue.get_nowait()
                            if status_type == "frame_captured":
                                self.mode2_captured_frames[i] = frame
                                frames_captured += 1
                                print(f"视频 {i+1} 帧捕获成功")
                        except Empty:
                            pass
                time.sleep(0.1)
            
            print(f"成功捕获 {frames_captured} 个视频帧")
            
            # 使用区域设置进行处理
            for i, frame in enumerate(self.mode2_captured_frames):
                if frame is not None:
                    if self.yolo_detector.model is not None:
                        try:
                            print(f"对视频 {i+1} 使用区域设置进行处理...")
                            
                            # 获取该视频的区域配置（使用已保存的区域）
                            video_path = self.mode2_left_videos[i]
                            regions = self.video_regions.get(video_path, (None, None, None))
                            zebra_polygon, traffic_light_polygon, warning_position = regions
                            
                            print(f"视频 {i+1} 区域配置:")
                            print(f"  斑马线区域: {zebra_polygon is not None}")
                            print(f"  信号灯区域: {traffic_light_polygon is not None}")
                            print(f"  警告位置: {warning_position}")
                            
                            # 确保传入区域参数
                            processed_frame, detections, alert_count, is_green_light = self.yolo_detector.process_frame_with_regions(
                                frame, zebra_polygon, traffic_light_polygon, warning_position
                            )
                            
                            self.mode2_yolo_processed_frames[i] = processed_frame
                            self.mode2_detection_results[i] = {
                                'detections': detections,
                                'alert_count': alert_count,
                                'is_green_light': is_green_light,
                                'regions_used': {
                                    'has_zebra': zebra_polygon is not None,
                                    'has_traffic_light': traffic_light_polygon is not None,
                                    'has_warning': warning_position is not None
                                }
                            }
                            
                            # 打印结果
                            if detections:
                                person_count = len([d for d in detections if d['class'] == 'person'])
                                zebra_count = len([d for d in detections if d['class'] == 'zebra'])
                                red_count = len([d for d in detections if d['class'] == 'red'])
                                green_count = len([d for d in detections if d['class'] == 'green'])
                                
                                print(f"视频 {i+1} 处理结果:")
                                print(f"  Persons: {person_count}, Zebras: {zebra_count}")
                                print(f"  Red lights: {red_count}, Green lights: {green_count}")
                                print(f"  Alerts: {alert_count}, Traffic light: {'Green' if is_green_light else 'Red'}")
                                print(f"  Regions: Zebra{' Y' if zebra_polygon else ' N'}, "
                                      f"TrafficLight{' Y' if traffic_light_polygon else ' N'}, "
                                      f"Warning{' Y' if warning_position else ' N'}")
                                
                        except Exception as e:
                            print(f"视频 {i+1} 处理错误: {e}")
                            self.mode2_yolo_processed_frames[i] = frame
                    else:
                        self.mode2_yolo_processed_frames[i] = frame
            
            # 清空捕获的帧，为下一次处理做准备
            self.mode2_captured_frames = [None] * len(self.mode2_left_videos)
            
            self.root.after(0, self.update_mode2_yolo_display)
            
        except Exception as e:
            print(f"处理过程错误: {e}")
            # 清空捕获的帧，为下一次处理做准备
            self.mode2_captured_frames = [None] * len(self.mode2_left_videos)
    
    def update_mode2_yolo_display(self):
        """更新处理结果显示"""
        if self.current_mode == "mode2":
            for i, static_label in enumerate(self.mode2_static_labels):
                if i < len(self.mode2_yolo_processed_frames) and self.mode2_yolo_processed_frames[i] is not None:
                    frame = self.mode2_yolo_processed_frames[i]
                    container_width, container_height = self.container_sizes.get(i + len(self.mode2_left_videos), (400, 300))
                    display_frame = self.process_frame_for_display(frame, container_width, container_height)
                    
                    if display_frame is not None:
                        static_label.configure(image=display_frame)
                        static_label.image = display_frame
                        
                        if i < len(self.mode2_detection_results) and self.mode2_detection_results[i] is not None:
                            result = self.mode2_detection_results[i]
                            print(f"更新视频 {i+1} 显示 - Alerts: {result['alert_count']}")
    
    def toggle_play_pause(self):
        """切换播放/暂停状态"""
        if self.video_state == "PLAYING":
            self.pause_video()
        elif self.video_state == "PAUSED":
            self.play_video()
    
    def restart_all_videos(self):
        for player in self.video_players:
            player.restart()
        self.video_state = "PLAYING"
        
    def update_selection(self):
        for i, btn_data in enumerate(self.menu_buttons):
            if i == self.selected_index:
                btn_data['frame'].configure(bg='#1e3a8a', bd=4, relief='sunken')
                btn_data['button'].configure(bg='#1e3a8a', fg='white', font=("Arial", 20, "bold"))
            else:
                btn_data['frame'].configure(bg='#f0f0f0', bd=3, relief='ridge')
                btn_data['button'].configure(bg='#f0f0f0', fg='black', font=("Arial", 20))
    
    def bind_events(self):
        self.root.bind('<KeyPress>', self.on_key_press)
        self.root.focus_set()
    
    def on_key_press(self, event):
        if self.in_playback_mode:
            if event.keysym == "space":
                if self.current_mode == "mode2":
                    # Mode 2：空格键功能增强
                    if self.video_state == "PLAYING":
                        # 如果正在播放，暂停并处理
                        self.capture_and_process_with_regions()
                    else:
                        # 如果已暂停，切换为播放
                        self.play_video()
                else:
                    # Mode 1：空格键暂停播放
                    self.toggle_play_pause()
            elif event.keysym == "Escape":
                self.exit_playback_mode()
            elif event.keysym == "r" or event.keysym == "R":
                if self.current_mode == "mode1":
                    self.restart_all_videos()
            elif event.keysym == "p" or event.keysym == "P":
                self.toggle_play_pause()
            elif event.keysym == "d" or event.keysym == "D":
                if self.current_mode == "mode2":
                    # 修改：支持为两个视频分别绘制区域
                    if event.state & 0x1:  # 按住Shift键绘制第二个视频
                        self.draw_regions_for_video(1)
                    else:  # 默认绘制第一个视频
                        self.draw_regions_for_video(0)
            elif event.keysym == "1":
                if self.current_mode == "mode2":
                    self.draw_regions_for_video(0)
            elif event.keysym == "2":
                if self.current_mode == "mode2":
                    self.draw_regions_for_video(1)
            elif event.keysym == "c" or event.keysym == "C":
                if self.current_mode == "mode2":
                    # 处理所有视频
                    self.capture_and_process_with_regions()
            elif event.keysym == "f" or event.keysym == "F":
                self.toggle_fullscreen()
        else:
            if event.keysym in ["Down", "down"]:
                self.selected_index = min(self.selected_index + 1, len(self.menu_items) - 1)
                self.update_selection()
            elif event.keysym in ["Up", "up"]:
                self.selected_index = max(self.selected_index - 1, 0)
                self.update_selection()
            elif event.keysym in ["Return", "KP_Enter"]:
                self.activate_menu_item(self.menu_items[self.selected_index])
            elif event.keysym == "Escape":
                self.root.quit()
            elif event.keysym == "f" or event.keysym == "F":
                self.toggle_fullscreen()
    
    def toggle_fullscreen(self):
        self.root.attributes('-fullscreen', not self.root.attributes('-fullscreen'))
    
    def activate_menu_item(self, name):
        if name == "Mode 1":
            self.enter_playback_mode("mode1")
        elif name == "Mode 2":
            self.enter_playback_mode("mode2")
        elif name == "Exit":
            self.root.quit()
    
    def enter_playback_mode(self, mode):
        print(f"进入{mode}播放模式")
        self.current_mode = mode
        
        if mode == "mode1":
            self.setup_mode1_grid()
            videos_to_play = self.mode1_videos
            loop_mode = False  # Mode 1不循环播放
        elif mode == "mode2":
            self.setup_mode2_grid()
            videos_to_play = self.mode2_left_videos
            loop_mode = True   # Mode 2循环播放
        else:
            return
        
        # 隐藏菜单和标题
        self.menu_frame.grid_remove()
        self.title_label.grid_remove()
        
        # 显示视频区域
        self.video_frame.grid(row=0, column=0, sticky='nsew')
        self.main_frame.configure(padx=0, pady=0)
        
        self.start_video_playback(videos_to_play, loop_mode)
        self.in_playback_mode = True
        self.video_state = "PLAYING"
        self.root.focus_set()
        
        print(f"{mode}模式启动完成")
        print("快捷键说明:")
        if mode == "mode2":
            print("  SPACE - 暂停并处理/继续播放")
            print("  D - 为第一个视频绘制区域")
            print("  Shift+D - 为第二个视频绘制区域")
            print("  1 - 为第一个视频绘制区域")
            print("  2 - 为第二个视频绘制区域")
            print("  C - 处理所有视频")
        else:
            print("  SPACE - 暂停/播放切换")
            print("  R - 重新开始")
        print("  P - 暂停/播放")
        print("  F - 全屏切换")
        print("  ESC - 退出播放模式")
    
    def start_video_playback(self, video_paths, loop_mode=True):
        """启动视频播放，根据loop_mode参数决定是否循环播放"""
        print(f"准备播放 {len(video_paths)} 个视频")
        self.stop_video()
        
        self.video_players = []
        self.frame_queues = []
        self.control_queues = []
        self.status_queues = []
        
        if self.current_mode == "mode2":
            self.mode2_captured_frames = [None] * len(video_paths)
            self.mode2_yolo_processed_frames = [None] * len(video_paths)
            self.mode2_detection_results = [None] * len(video_paths)
        
        successful_starts = 0
        
        for i, video_path in enumerate(video_paths):
            if not os.path.exists(video_path):
                print(f"视频文件不存在: {video_path}")
                continue
                
            frame_queue = Queue(maxsize=2)
            control_queue = Queue()
            status_queue = Queue()
            
            # 关键修改：传入loop_mode参数
            player = VideoPlayer(video_path, i, frame_queue, control_queue, status_queue, self.target_fps, loop_mode)
            
            self.video_players.append(player)
            self.frame_queues.append(frame_queue)
            self.control_queues.append(control_queue)
            self.status_queues.append(status_queue)
            
            player.start()
            successful_starts += 1
            print(f"视频 {i+1} 启动成功 (循环播放: {'是' if loop_mode else '否'})")
        
        if successful_starts == 0:
            print("错误: 没有视频成功启动")
            return
        
        print(f"成功启动 {successful_starts} 个视频播放器")
        self.last_update_time = time.time()
        self.root.after(10, self.update_ui_loop)
    
    def update_ui_loop(self):
        if not self.in_playback_mode:
            return
        
        current_time = time.time()
        if current_time - self.last_update_time < self.update_interval / 1000:
            self.root.after(5, self.update_ui_loop)
            return
        
        self.last_update_time = current_time
        
        for i, status_queue in enumerate(self.status_queues):
            try:
                while True:
                    status_type, frame = status_queue.get_nowait()
                    if status_type == "frame_captured":
                        if self.current_mode == "mode2" and i < len(self.mode2_left_videos):
                            self.mode2_captured_frames[i] = frame
                    status_queue.task_done()
            except Empty:
                pass
        
        for i, (frame_queue, video_label) in enumerate(zip(self.frame_queues, self.video_labels)):
            try:
                latest_frame = None
                while not frame_queue.empty():
                    video_idx, frame, pos = frame_queue.get_nowait()
                    if frame is not None:
                        latest_frame = frame
                    frame_queue.task_done()
                
                if latest_frame is not None:
                    self.display_frame(i, latest_frame, video_label)
            except Empty:
                pass
        
        self.root.after(5, self.update_ui_loop)
    
    def display_frame(self, video_index, frame, video_label):
        try:
            if frame is None or frame.size == 0:
                return
            
            container_size = self.container_sizes.get(video_index, (400, 300))
            display_img = self.process_frame_for_display(frame, *container_size)
            
            if display_img is not None:
                video_label.configure(image=display_img)
                video_label.image = display_img
        except Exception as e:
            print(f"显示视频帧错误: {e}")
    
    def process_frame_for_display(self, frame, container_width, container_height):
        try:
            if frame is None or frame.size == 0:
                return None
                
            h, w = frame.shape[:2]
            
            # 使用填充而不是缩放，确保视频完全填充容器
            scale_x = container_width / w
            scale_y = container_height / h
            scale = max(scale_x, scale_y)  # 使用最大值确保完全填充
            
            new_w, new_h = int(w * scale), int(h * scale)
            
            # 如果缩放后尺寸超过容器，则使用最小缩放
            if new_w > container_width or new_h > container_height:
                scale = min(container_width / w, container_height / h)
                new_w, new_h = int(w * scale), int(h * scale)
            
            resized = cv2.resize(frame, (new_w, new_h))
            
            # 创建黑色背景
            display_frame = np.zeros((container_height, container_width, 3), dtype=np.uint8)
            
            # 居中放置缩放后的图像
            y_offset = (container_height - new_h) // 2
            x_offset = (container_width - new_w) // 2
            display_frame[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            
            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            return ImageTk.PhotoImage(pil_img)
            
        except Exception as e:
            print(f"处理显示帧错误: {e}")
            return None
    
    def pause_video(self):
        if self.video_state == "PLAYING":
            self.video_state = "PAUSED"
            for player in self.video_players:
                player.pause()
            print("视频已暂停")
    
    def play_video(self):
        if self.video_state == "PAUSED":
            self.video_state = "PLAYING"
            for player in self.video_players:
                player.play()
            print("视频开始播放")
    
    def stop_video(self):
        self.video_state = "STOPPED"
        for player in self.video_players:
            player.stop()
        self.video_players.clear()
    
    def exit_playback_mode(self):
        print("退出播放模式")
        self.stop_video()
        
        self.menu_frame.grid()
        self.title_label.grid()
        
        self.video_frame.grid_remove()
        self.main_frame.configure(padx=50, pady=50)
        
        self.root.attributes('-fullscreen', False)
        self.set_fixed_window_size()
        
        self.in_playback_mode = False
        self.current_mode = None
        self.update_selection()
        
        print("已退出播放模式")
    
    def run(self):
        print("应用程序启动")
        self.root.mainloop()

def main():
    try:
        import cv2
        from PIL import Image
        import numpy as np
        print("基本依赖检查通过")
    except ImportError as e:
        print(f"缺少必要的依赖包: {e}")
        return 1
    
    try:
        import torch
        print("PyTorch依赖检查通过")
    except ImportError:
        print("警告: 未找到torch，YOLO功能将不可用")
    
    app = VideoPlayerApp()
    app.run()
    return 0

if __name__ == "__main__":
    sys.exit(main())
