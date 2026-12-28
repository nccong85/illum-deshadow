#ifndef ILLUM_DESHADOW_INTERNAL_H
#define ILLUM_DESHADOW_INTERNAL_H

#include <opencv2/core.hpp>

namespace illum_deshadow {

constexpr float kShadingFloor = 0.05F;

void require_valid_input(const cv::Mat& bgr, const cv::Mat& shading);
double percentile(const cv::Mat& values, double q);
double percentile_u8(const cv::Mat& values, double q);
cv::Mat paper_gain_small(const cv::Mat& channelMax);
bool shade_tint_planes(const cv::Mat& bgr, const cv::Mat& shading, cv::Mat* da, cv::Mat* db);

}  // namespace illum_deshadow

#endif  // ILLUM_DESHADOW_INTERNAL_H
