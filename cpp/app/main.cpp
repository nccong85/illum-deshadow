#include <cstdio>
#include <exception>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "illum_deshadow/pipeline.h"

int main(int argc, char** argv) {
  const bool modelOnly = argc == 5 && std::string(argv[4]) == "--model-only";
  if (argc != 4 && !modelOnly) {
    std::fprintf(stderr, "usage: %s model.onnx input output [--model-only]\n", argv[0]);
    return 2;
  }
  try {
    const cv::Mat page = cv::imread(argv[2], cv::IMREAD_COLOR);
    if (page.empty()) {
      std::fprintf(stderr, "cannot read %s\n", argv[2]);
      return 1;
    }
    illum_deshadow::ShadingModel model(argv[1]);
    const cv::Mat shading = model.predict(page);
    const cv::Mat out =
        modelOnly ? illum_deshadow::divide_by_shading(page, shading) : illum_deshadow::remove_shadow(page, shading);
    if (!cv::imwrite(argv[3], out)) {
      std::fprintf(stderr, "cannot write %s\n", argv[3]);
      return 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
