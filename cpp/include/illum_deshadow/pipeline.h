#ifndef ILLUM_DESHADOW_PIPELINE_H
#define ILLUM_DESHADOW_PIPELINE_H

#include <string>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

namespace illum_deshadow {

constexpr int kModelSide = 256;

class ShadingModel {
 public:
  explicit ShadingModel(const std::string& onnxPath);
  cv::Mat predict(const cv::Mat& bgr);

 private:
  cv::dnn::Net net_;
};

cv::Mat divide_by_shading(const cv::Mat& bgr, const cv::Mat& shading);
bool is_white_paper(const cv::Mat& bgr);
cv::Mat remove_shadow(const cv::Mat& bgr, const cv::Mat& shading);

}  // namespace illum_deshadow

#endif  // ILLUM_DESHADOW_PIPELINE_H
