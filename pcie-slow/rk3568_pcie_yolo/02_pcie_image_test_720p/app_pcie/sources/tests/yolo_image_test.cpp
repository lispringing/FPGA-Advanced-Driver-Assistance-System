#include <iostream>
#include <opencv2/opencv.hpp>
#include "yolo.h"

int main(int argc, char **argv) {
  std::string image_path = argc > 1 ? argv[1] : "1.png";
  cv::Mat img = cv::imread(image_path);
  if (img.empty()) {
    std::cerr << "Failed to read image: " << image_path << std::endl;
    return 1;
  }

  yolo_init();
  yolo_run(img);

  std::cout << "Press any key to exit..." << std::endl;
  cv::waitKey(0);
  return 0;
}
