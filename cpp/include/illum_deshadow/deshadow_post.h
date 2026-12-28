#ifndef ILLUM_DESHADOW_POST_H
#define ILLUM_DESHADOW_POST_H

#include <functional>

#include <opencv2/core.hpp>

namespace illum_deshadow {

struct Stages {
  bool shadeTint = true;
  bool paperFlatten = true;
  std::function<bool(cv::Mat&)> isWhitePage;
};

cv::Mat apply_shading(const cv::Mat& bgr, const cv::Mat& shading, const Stages& stages = Stages());

}  // namespace illum_deshadow

#endif  // ILLUM_DESHADOW_POST_H
