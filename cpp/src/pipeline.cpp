#include "illum_deshadow/pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deshadow_bands.h"
#include "deshadow_internal.h"
#include "illum_deshadow/deshadow_post.h"

namespace illum_deshadow {
namespace {

constexpr double kCastThumbLong = 512.0;
constexpr double kCastHighPct = 97.0;
constexpr double kCastLumaBand = 12.0;
constexpr double kCastMaxChroma = 45.0;
constexpr double kNeutralChroma = 9.0;
constexpr double kWarmHueLo = 45.0;
constexpr double kWarmHueHi = 120.0;
constexpr double kWarmMaxChroma = 45.0;
constexpr double kCoolHueLo = -150.0;
constexpr double kCoolHueHi = -75.0;
constexpr double kCoolMaxChroma = 30.0;

int histogram_median(const std::array<int64_t, 256>& h, int64_t count) {
  int64_t seen = 0;
  for (int v = 0; v < 256; ++v) {
    seen += h[static_cast<size_t>(v)];
    if (2 * seen >= count) return v - 128;
  }
  return 127;
}

}  // namespace

ShadingModel::ShadingModel(const std::string& onnxPath) : net_(cv::dnn::readNetFromONNX(onnxPath)) {}

cv::Mat ShadingModel::predict(const cv::Mat& bgr) {
  CV_Assert(bgr.type() == CV_8UC3 && !bgr.empty());
  cv::Mat small;
  cv::resize(bgr, small, cv::Size(kModelSide, kModelSide), 0, 0, cv::INTER_AREA);
  net_.setInput(cv::dnn::blobFromImage(small, 1.0 / 255.0));
  cv::Mat blob = net_.forward();
  CV_Assert(blob.dims == 4 && blob.size[1] == 3 && blob.type() == CV_32F);
  std::vector<cv::Mat> planes;
  for (int c = 0; c < 3; ++c) planes.emplace_back(blob.size[2], blob.size[3], CV_32FC1, blob.ptr<float>(0, c));
  cv::Mat shading;
  cv::merge(planes, shading);
  return shading;
}

cv::Mat divide_by_shading(const cv::Mat& bgr, const cv::Mat& shading) {
  require_valid_input(bgr, shading);
  cv::Mat light;
  cv::resize(shading, light, bgr.size(), 0, 0, cv::INTER_LINEAR);
  cv::Mat out(bgr.size(), CV_8UC3);
  parallel_bands(bgr.rows, [&](int y0, int y1) {
    cv::Mat lit = light.rowRange(y0, y1), page;
    cv::max(lit, cv::Scalar::all(kShadingFloor), lit);
    bgr.rowRange(y0, y1).convertTo(page, CV_32FC3);
    cv::divide(page, lit, page);
    page.convertTo(out.rowRange(y0, y1), CV_8UC3);
  });
  return out;
}

bool is_white_paper(const cv::Mat& bgr) {
  CV_Assert(bgr.type() == CV_8UC3 && !bgr.empty());
  const double scale = std::min(1.0, kCastThumbLong / static_cast<double>(std::max(bgr.cols, bgr.rows)));
  cv::Mat small, lab;
  cv::resize(bgr, small, cv::Size(std::max(1, cvRound(bgr.cols * scale)), std::max(1, cvRound(bgr.rows * scale))), 0, 0,
             cv::INTER_AREA);
  cv::cvtColor(small, lab, cv::COLOR_BGR2Lab);
  std::vector<cv::Mat> planes;
  cv::split(lab, planes);
  const double hi = percentile_u8(planes[0], kCastHighPct);
  const double lo = hi - kCastLumaBand;
  std::array<int64_t, 256> histA{};
  std::array<int64_t, 256> histB{};
  int64_t count = 0;
  for (int y = 0; y < lab.rows; ++y) {
    for (int x = 0; x < lab.cols; ++x) {
      const cv::Vec3b px = lab.at<cv::Vec3b>(y, x);
      if (px[0] < lo || px[0] > hi) continue;
      if (std::hypot(px[1] - 128.0, px[2] - 128.0) > kCastMaxChroma) continue;
      ++histA[px[1]];
      ++histB[px[2]];
      ++count;
    }
  }
  if (count == 0) return true;
  const double a = histogram_median(histA, count);
  const double b = histogram_median(histB, count);
  const double chroma = std::hypot(a, b);
  if (chroma <= kNeutralChroma) return true;
  const double hue = std::atan2(b, a) * 180.0 / CV_PI;
  if (hue >= kWarmHueLo && hue <= kWarmHueHi) return chroma <= kWarmMaxChroma;
  if (hue >= kCoolHueLo && hue <= kCoolHueHi) return chroma <= kCoolMaxChroma;
  return false;
}

cv::Mat remove_shadow(const cv::Mat& bgr, const cv::Mat& shading) {
  Stages stages;
  stages.isWhitePage = [](cv::Mat& page) { return is_white_paper(page); };
  return apply_shading(bgr, shading, stages);
}

}  // namespace illum_deshadow
