#ifndef ILLUM_AREA_SHRINK_H
#define ILLUM_AREA_SHRINK_H

#include <opencv2/core.hpp>

namespace illum_deshadow {

void area_shrink(const cv::Mat& from, cv::Mat& to, const cv::Size& size);

}  // namespace illum_deshadow

#endif  // ILLUM_AREA_SHRINK_H
