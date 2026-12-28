#ifndef ILLUM_DESHADOW_BANDS_H
#define ILLUM_DESHADOW_BANDS_H

#include <algorithm>
#include <atomic>
#include <cmath>

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>

namespace illum_deshadow {

constexpr int kBandRows = 256;
constexpr int kMaxConcurrentBands = 4;

inline cv::Size scaled_size(const cv::Size& s, int longSide) {
  const double k = static_cast<double>(longSide) / std::max(s.width, s.height);
  return {std::max(1, static_cast<int>(std::lround(s.width * k))), std::max(1, static_cast<int>(std::lround(s.height * k)))};
}

template <typename Fn>
void parallel_bands(int rows, Fn&& fn) {
  const int bands = (rows + kBandRows - 1) / kBandRows;
  const int workers = std::min(bands, kMaxConcurrentBands);
  std::atomic<int> next{0};
  cv::parallel_for_(
      cv::Range(0, workers),
      [&](const cv::Range& r) {
        for (int worker = r.start; worker < r.end; ++worker)
          for (int i = next++; i < bands; i = next++) fn(i * kBandRows, std::min(rows, (i + 1) * kBandRows));
      },
      workers);
}

}  // namespace illum_deshadow

#endif  // ILLUM_DESHADOW_BANDS_H
