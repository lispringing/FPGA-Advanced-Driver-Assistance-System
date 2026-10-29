#include "yolo.h"

#include "opencv2/core/mat.hpp"
#include "opencv2/highgui.hpp"
#include "opencv2/imgproc.hpp"
#include "ztu/cv.hpp"
#include "ztu/nn/structures.hpp"
#include "ztu/nn/yolov5_ztopt_3out_postprocess.hpp"
#include "ztu/rk/ez_rknn.hpp"
#include <string>
#include <vector>

// zebra, person, red, green, black, yellow
static const std::vector<std::string> classes = {"zebra", "person", "red",
                                                 "green", "black",  "yellow"};

// 自定义颜色映射 (BGR格式)
static const std::vector<cv::Scalar> class_colors = {
    cv::Scalar(255, 0, 0),     // zebra - 蓝色
    cv::Scalar(0, 165, 255),   // person - 橙色
    cv::Scalar(0, 0, 255),     // red - 红色
    cv::Scalar(0, 255, 0),     // green - 绿色
    cv::Scalar(0, 0, 0),       // black - 黑色
    cv::Scalar(0, 255, 255)    // yellow - 黄色
};

static ztu::rk::EzRknn *rknn;

void yolo_init() {
  if (rknn) {
    return;
  }
  rknn = new ztu::rk::EzRknn("./best_rk3568.rknn",
                             ztu::rk::EzRknn::Layout::CHW2HWC);
}

// 快速检查矩形是否有重叠
inline bool rectangles_overlap(const cv::Rect& rect1, const cv::Rect& rect2) {
    return !(rect1.x > rect2.x + rect2.width ||
             rect1.x + rect1.width < rect2.x ||
             rect1.y > rect2.y + rect2.height ||
             rect1.y + rect1.height < rect2.y);
}

void yolo_run(const cv::Mat &frame) {
  if (!rknn) {
    yolo_init();
  }
  auto model_w = rknn->input_attrs[0].dims[2];
  auto model_h = rknn->input_attrs[0].dims[1];
  auto resize_param =
      ztu::cv::calculateResize(frame.cols, frame.rows, model_w, model_h);
  auto resized_frame = ztu::cv::resize(frame, resize_param);
  cv::cvtColor(resized_frame, resized_frame, cv::COLOR_BGR2RGB);
  auto res = rknn->inference(resized_frame.data);
  ztu::nn::object_detect_result_list detections;
  ztu::nn::yolov5_ztopt_3out_postprocess::postprocess(
      const_cast<const float **>(res.data()), 0.25, 0.4, &detections, model_w,
      model_h, classes.size());

  // 坐标反向映射
  for (auto &det : detections.results) {
    auto [left, top] =
        ztu::cv::reverseMapPoint(det.box.left, det.box.top, resize_param);
    auto [right, bottom] =
        ztu::cv::reverseMapPoint(det.box.right, det.box.bottom, resize_param);
    det.box.left = left;
    det.box.top = top;
    det.box.right = right;
    det.box.bottom = bottom;
  }

  auto drawn_frame = frame.clone();
  
  // 查找斑马线、绿灯和行人
  cv::Rect zebra_rect;
  bool has_zebra = false;
  bool has_green = false;
  std::vector<cv::Rect> person_rects;

  for (const auto &det : detections.results) {
    if (det.cls_id == 0) { // zebra
      zebra_rect = cv::Rect(det.box.left, det.box.top, 
                            det.box.right - det.box.left, 
                            det.box.bottom - det.box.top);
      has_zebra = true;
    } else if (det.cls_id == 3) { // green
      has_green = true;
    } else if (det.cls_id == 1) { // person
      person_rects.push_back(cv::Rect(det.box.left, det.box.top,
                                      det.box.right - det.box.left,
                                      det.box.bottom - det.box.top));
    }
  }

  // 检查是否有行人在斑马线上
  bool person_on_zebra = false;
  if (has_zebra && has_green) {
    for (const auto& person_rect : person_rects) {
      if (rectangles_overlap(person_rect, zebra_rect)) {
        person_on_zebra = true;
        break;
      }
    }
  }

  // 绘制所有检测框（使用自定义颜色）
  for (const auto &det : detections.results) {
    cv::Rect rect(det.box.left, det.box.top,
                  det.box.right - det.box.left,
                  det.box.bottom - det.box.top);
    
    // 使用自定义颜色
    cv::Scalar color = class_colors[det.cls_id];
    cv::rectangle(drawn_frame, rect, color, 2);
    
    // 绘制标签
    std::string label = classes[det.cls_id] + " " + 
                       std::to_string(static_cast<int>(det.prop * 100)) + "%";
    int baseline = 0;
    cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    cv::rectangle(drawn_frame, 
                  cv::Point(rect.x, rect.y - text_size.height - 5),
                  cv::Point(rect.x + text_size.width, rect.y),
                  color, -1);
    cv::putText(drawn_frame, label, cv::Point(rect.x, rect.y - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
  }

  // 绘制警告标志（绿灯+行人在斑马线上）
  if (person_on_zebra) {
    int center_x = zebra_rect.x + zebra_rect.width / 2;
    int center_y = zebra_rect.y + zebra_rect.height / 2;
    int radius = std::min(zebra_rect.width, zebra_rect.height) / 3;
    
    // 绘制红色圆形背景
    cv::circle(drawn_frame, cv::Point(center_x, center_y), radius, 
               cv::Scalar(0, 0, 255), -1);
    cv::circle(drawn_frame, cv::Point(center_x, center_y), radius, 
               cv::Scalar(255, 255, 255), 5);
    
    // 绘制白色感叹号
    cv::putText(drawn_frame, "!", 
                cv::Point(center_x - radius/2.5, center_y + radius/1.5),
                cv::FONT_HERSHEY_SIMPLEX, radius/12.0, 
                cv::Scalar(255, 255, 255), radius/6, cv::LINE_AA);
  }

  cv::imshow("yolo detection", drawn_frame);
  cv::waitKey(1);
}