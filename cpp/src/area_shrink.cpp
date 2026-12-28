#include "area_shrink.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

namespace illum_deshadow {
namespace {

struct Share {
  int source;
  float weight;
};

struct AreaTable {
  std::vector<Share> shares;
  std::vector<int> first;
};

double area_scale(int from, int to) { return 1.0 / (static_cast<double>(to) / from); }

bool is_whole(double scale) { return std::abs(scale - cv::saturate_cast<int>(scale)) < DBL_EPSILON; }

AreaTable area_table(int from, int to, double scale) {
  AreaTable table;
  table.shares.reserve(static_cast<size_t>(from) * 2);
  table.first.reserve(static_cast<size_t>(to) + 1);
  for (int d = 0; d < to; ++d) {
    table.first.push_back(static_cast<int>(table.shares.size()));
    const double begin = d * scale, end = begin + scale;
    const double cell = std::min(scale, from - begin);
    const int last = std::min(cvFloor(end), from - 1);
    const int start = std::min(cvCeil(begin), last);
    if (start - begin > 1e-3) table.shares.push_back({start - 1, static_cast<float>((start - begin) / cell)});
    for (int s = start; s < last; ++s) table.shares.push_back({s, static_cast<float>(1.0 / cell)});
    if (end - last > 1e-3) table.shares.push_back({last, static_cast<float>(std::min(std::min(end - last, 1.0), cell) / cell)});
  }
  table.first.push_back(static_cast<int>(table.shares.size()));
  return table;
}

void gather_grey(const uchar* source, const AreaTable& columns, int width, float* line) {
  const Share* shares = columns.shares.data();
  for (int x = 0; x < width; ++x) {
    float sum = 0.0F;
    for (int k = columns.first[static_cast<size_t>(x)]; k < columns.first[static_cast<size_t>(x) + 1]; ++k)
      sum = sum + source[shares[k].source] * shares[k].weight;
    line[x] = sum;
  }
}

void gather_colour(const uchar* source, const AreaTable& columns, int width, float* line) {
  const Share* shares = columns.shares.data();
  for (int x = 0; x < width; ++x) {
    float b = 0.0F, g = 0.0F, r = 0.0F;
    for (int k = columns.first[static_cast<size_t>(x)]; k < columns.first[static_cast<size_t>(x) + 1]; ++k) {
      const uchar* p = source + 3 * shares[k].source;
      const float weight = shares[k].weight;
      b = b + p[0] * weight;
      g = g + p[1] * weight;
      r = r + p[2] * weight;
    }
    line[3 * x] = b;
    line[3 * x + 1] = g;
    line[3 * x + 2] = r;
  }
}

void add_line(const float* line, int width, float weight, float* sum) {
  int x = 0;
#if CV_SIMD128
  const cv::v_float32x4 share = cv::v_setall_f32(weight);
  for (; x + 4 < width; x += 4)
    cv::v_store(sum + x, cv::v_add(cv::v_load(sum + x), cv::v_mul(share, cv::v_load(line + x))));
#endif
  for (; x < width; ++x) sum[x] += weight * line[x];
}

}  // namespace

void area_shrink(const cv::Mat& from, cv::Mat& to, const cv::Size& size) {
  const double scaleX = area_scale(from.cols, size.width), scaleY = area_scale(from.rows, size.height);
  const int channels = from.channels();
  const bool supported = from.depth() == CV_8U && (channels == 1 || channels == 3) && scaleX >= 1.0 && scaleY >= 1.0;
  if (!supported || (is_whole(scaleX) && is_whole(scaleY))) {
    cv::resize(from, to, size, 0, 0, cv::INTER_AREA);
    return;
  }
  const cv::Mat source = from;
  const AreaTable columns = area_table(source.cols, size.width, scaleX);
  const AreaTable rows = area_table(source.rows, size.height, scaleY);
  cv::Mat out(size, source.type());
  const int width = size.width * channels;
  cv::parallel_for_(cv::Range(0, size.height), [&](const cv::Range& range) {
    std::vector<float> line(static_cast<size_t>(width)), sum(static_cast<size_t>(width));
    int held = -1;
    for (int y = range.start; y < range.end; ++y) {
      std::fill(sum.begin(), sum.end(), 0.0F);
      for (int k = rows.first[static_cast<size_t>(y)]; k < rows.first[static_cast<size_t>(y) + 1]; ++k) {
        const Share& row = rows.shares[static_cast<size_t>(k)];
        if (row.source != held) {
          const uchar* p = source.ptr<uchar>(row.source);
          if (channels == 1) {
            gather_grey(p, columns, size.width, line.data());
          } else {
            gather_colour(p, columns, size.width, line.data());
          }
          held = row.source;
        }
        add_line(line.data(), width, row.weight, sum.data());
      }
      uchar* target = out.ptr<uchar>(y);
      for (int x = 0; x < width; ++x) target[x] = cv::saturate_cast<uchar>(sum[static_cast<size_t>(x)]);
    }
  });
  to = out;
}

}  // namespace illum_deshadow
