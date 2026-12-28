#include "illum_deshadow/deshadow_post.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <vector>

#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

#include "area_shrink.h"
#include "background_task.h"
#include "deshadow_bands.h"
#include "deshadow_internal.h"
#include "shadow_residual.h"

namespace illum_deshadow {
namespace {

constexpr size_t kPercentileMaxSamples = 600000;
constexpr double kPaperTarget = 200.0;
constexpr double kToneMaxStretch = 2.3;
constexpr int kTintLongSide = 128;
constexpr double kTintLumaDrop = 6.0;
constexpr double kTintSatMax = 18.0;
constexpr double kTintMinAmp = 1.5;
constexpr double kTintMinR2 = 0.15;
constexpr double kTintMinShadingSpread = 1e-3;
constexpr double kTintCapPct = 99.0;
constexpr int kGainLongSide = 512;
constexpr double kGainCloseFrac = 0.03;
constexpr double kGainMax = 1.15;
constexpr double kGainDarkGate = 0.75;
constexpr double kGainSmoothFrac = 0.02;

cv::Mat log_shading_luma(const cv::Mat& shading) {
  cv::Mat clipped = cv::max(cv::min(shading, 2.0), static_cast<double>(kShadingFloor));
  cv::Mat logS;
  cv::log(clipped, logS);
  std::vector<cv::Mat> ch;
  cv::split(logS, ch);
  return (ch[0] + ch[1] + ch[2]) / 3.0;
}

cv::Mat upsample_band(const cv::Mat& small, const cv::Size& full, int y0, int y1) {
  const double sx = static_cast<double>(small.cols) / full.width;
  const double sy = static_cast<double>(small.rows) / full.height;
  cv::Mat m(2, 3, CV_64F, cv::Scalar(0.0));
  m.at<double>(0, 0) = sx;
  m.at<double>(0, 2) = 0.5 * sx - 0.5;
  m.at<double>(1, 1) = sy;
  m.at<double>(1, 2) = (y0 + 0.5) * sy - 0.5;
  cv::Mat out;
  cv::warpAffine(small, out, m, {full.width, y1 - y0}, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE);
  return out;
}

int sample_step(size_t total) {
  return total > kPercentileMaxSamples
             ? static_cast<int>(std::ceil(std::sqrt(static_cast<double>(total) / kPercentileMaxSamples)))
             : 1;
}

void sample_channel_max(const cv::Mat& band32, int y0, int step, std::vector<float>* samples) {
  for (int y = 0; y < band32.rows; ++y) {
    if ((y0 + y) % step != 0) continue;
    const cv::Vec3f* p = band32.ptr<cv::Vec3f>(y);
    for (int x = 0; x < band32.cols; x += step) samples->push_back(std::max(p[x][0], std::max(p[x][1], p[x][2])));
  }
}

double percentile_samples(std::vector<float>* v, double q) {
  if (v->empty()) return 0.0;
  const double pos = q / 100.0 * (v->size() - 1);
  const auto lo = static_cast<size_t>(std::floor(pos));
  std::nth_element(v->begin(), v->begin() + static_cast<long>(lo), v->end());
  const double a = (*v)[lo];
  if (lo + 1 >= v->size()) return a;
  const double b = *std::min_element(v->begin() + static_cast<long>(lo) + 1, v->end());
  return a + (b - a) * (pos - static_cast<double>(lo));
}

template <typename ValueFn>
std::vector<float> sample_bands(const cv::Mat& small, const cv::Size& full, int step, ValueFn&& value) {
  const int bands = (full.height + kBandRows - 1) / kBandRows;
  std::vector<std::vector<float>> perBand(static_cast<size_t>(bands));
  parallel_bands(full.height, [&](int y0, int y1) {
    const cv::Mat grown = small.empty() ? cv::Mat() : upsample_band(small, full, y0, y1);
    std::vector<float>& samples = perBand[static_cast<size_t>(y0 / kBandRows)];
    for (int y = (y0 + step - 1) / step * step; y < y1; y += step) {
      const float* row = grown.empty() ? nullptr : grown.ptr<float>(y - y0);
      for (int x = 0; x < full.width; x += step) samples.push_back(value(row, y, x));
    }
  });
  std::vector<float> all;
  for (const auto& v : perBand) all.insert(all.end(), v.begin(), v.end());
  return all;
}

cv::Mat channel_max_u8(const cv::Mat& bgr) {
  cv::Mat m(bgr.size(), CV_8UC1);
  parallel_bands(bgr.rows, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const cv::Vec3b* p = bgr.ptr<cv::Vec3b>(y);
      uchar* mp = m.ptr<uchar>(y);
      for (int x = 0; x < bgr.cols; ++x) mp[x] = std::max(p[x][0], std::max(p[x][1], p[x][2]));
    }
  });
  return m;
}

using Histogram = std::array<int64_t, 256>;

Histogram histogram_u8(const cv::Mat& values) {
  Histogram hist{};
  for (int y = 0; y < values.rows; ++y) {
    const uchar* p = values.ptr<uchar>(y);
    for (int x = 0; x < values.cols * values.channels(); ++x) ++hist[p[x]];
  }
  return hist;
}

double percentile_from_hist(const Histogram& hist, double n, double q) {
  if (n <= 0.0) return 0.0;
  const double pos = q / 100.0 * (n - 1);
  const auto lo = static_cast<int64_t>(std::floor(pos));
  int64_t seen = 0;
  int a = 0;
  while (a < 255 && seen + hist[a] <= lo) seen += hist[a++];
  if (seen + hist[a] > lo + 1 || pos == static_cast<double>(lo)) return a;
  int b = a + 1;
  while (b < 255 && hist[b] == 0) ++b;
  return a + (b - a) * (pos - static_cast<double>(lo));
}

}  // namespace

void require_valid_input(const cv::Mat& bgr, const cv::Mat& shading) {
  CV_Assert(bgr.type() == CV_8UC3 && !bgr.empty());
  CV_Assert(shading.type() == CV_32FC3 && !shading.empty());
  if (!cv::checkRange(shading)) CV_Error(cv::Error::StsBadArg, "the shading map contains NaN or infinity");
}

double percentile_u8(const cv::Mat& values, double q) {
  return percentile_from_hist(histogram_u8(values), static_cast<double>(values.total()) * values.channels(), q);
}

double percentile(const cv::Mat& values, double q) {
  if (values.depth() == CV_8U) return percentile_u8(values, q);
  cv::Mat flat;
  if (values.total() > kPercentileMaxSamples) {
    const int step = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(values.total()) / kPercentileMaxSamples)));
    cv::Mat sampled(values.rows / step + 1, values.cols / step + 1, values.type());
    cv::resize(values, sampled, sampled.size(), 0, 0, cv::INTER_NEAREST);
    sampled.reshape(1, 1).convertTo(flat, CV_64F);
  } else {
    values.reshape(1, 1).convertTo(flat, CV_64F);
  }
  const int n = flat.cols;
  if (n == 0) return 0.0;
  std::vector<double> v(flat.ptr<double>(), flat.ptr<double>() + n);
  const double pos = q / 100.0 * (n - 1);
  const auto lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(lo + 1, static_cast<size_t>(n - 1));
  std::nth_element(v.begin(), v.begin() + static_cast<long>(lo), v.end());
  const double a = v[lo];
  if (hi == lo) return a;
  const double b = *std::min_element(v.begin() + static_cast<long>(lo) + 1, v.end());
  return a + (b - a) * (pos - static_cast<double>(lo));
}

bool shade_tint_planes(const cv::Mat& bgr, const cv::Mat& shading, cv::Mat* da, cv::Mat* db) {
  const cv::Size small = scaled_size(bgr.size(), kTintLongSide);
  cv::Mat sm, ys;
  area_shrink(bgr, sm, small);
  cv::Mat shadingSmall;
  cv::resize(shading, shadingSmall, small, 0, 0, cv::INTER_AREA);
  ys = log_shading_luma(shadingSmall);
  cv::Mat lab;
  cv::cvtColor(sm, lab, cv::COLOR_BGR2Lab);
  lab.convertTo(lab, CV_32FC3);
  std::vector<cv::Mat> ch;
  cv::split(lab, ch);
  cv::Mat L = ch[0] * (100.0 / 255.0);
  cv::Mat a = ch[1] - 128.0;
  cv::Mat b = ch[2] - 128.0;
  const int r = std::max(2, static_cast<int>(std::lround(kTintLongSide / 24.0)));
  cv::Mat bg;
  cv::dilate(L, bg, cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * r + 1, 2 * r + 1}));
  cv::GaussianBlur(bg, bg, {0, 0}, r);
  cv::Mat sat;
  cv::magnitude(a, b, sat);
  const double satCut = percentile(sat, 60.0) + kTintSatMax;
  cv::Mat mask = (L >= bg - kTintLumaDrop) & (sat <= satCut);
  const int n = cv::countNonZero(mask);
  if (n < 0.05 * mask.total()) return false;

  std::vector<float> yv, av, bv;
  yv.reserve(n); av.reserve(n); bv.reserve(n);
  for (int y = 0; y < mask.rows; ++y) {
    const uchar* mp = mask.ptr<uchar>(y);
    for (int x = 0; x < mask.cols; ++x) {
      if (mp[x] == 0) continue;
      yv.push_back(ys.at<float>(y, x));
      av.push_back(a.at<float>(y, x));
      bv.push_back(b.at<float>(y, x));
    }
  }
  cv::Mat ym(yv, false);
  cv::Scalar mean, sd;
  cv::meanStdDev(ym, mean, sd);
  if (sd[0] < kTintMinShadingSpread) return false;
  const double y0 = percentile(ym, 50.0);

  cv::Mat X(n, 3, CV_64F);
  for (int i = 0; i < n; ++i) {
    const double d = yv[i] - y0;
    X.at<double>(i, 0) = 1.0;
    X.at<double>(i, 1) = d;
    X.at<double>(i, 2) = d * d;
  }
  cv::Mat yy = ys - y0;
  cv::Mat yy2 = yy.mul(yy);
  cv::Mat planes[2];
  double maxR2 = -1e9;
  const std::vector<float>* vs[2] = {&av, &bv};
  for (int c = 0; c < 2; ++c) {
    cv::Mat v;
    cv::Mat(*vs[c], false).convertTo(v, CV_64F);
    cv::Mat coef;
    cv::solve(X, v, coef, cv::DECOMP_SVD);
    cv::Mat resid = v - X * coef;
    cv::Scalar vm, vsd, rm, rsd;
    cv::meanStdDev(v, vm, vsd);
    cv::meanStdDev(resid, rm, rsd);
    maxR2 = std::max(maxR2, 1.0 - (rsd[0] * rsd[0]) / std::max(vsd[0] * vsd[0], 1e-6));
    planes[c] = yy * coef.at<double>(1) + yy2 * coef.at<double>(2);
  }
  cv::Mat amp;
  cv::magnitude(planes[0], planes[1], amp);
  std::vector<float> ampv;
  ampv.reserve(n);
  for (int y = 0; y < mask.rows; ++y) {
    const uchar* mp = mask.ptr<uchar>(y);
    for (int x = 0; x < mask.cols; ++x) if (mp[x] != 0) ampv.push_back(amp.at<float>(y, x));
  }
  if (percentile(cv::Mat(ampv, false), 90.0) < kTintMinAmp || maxR2 < kTintMinR2) return false;
  const float cap = static_cast<float>(percentile(cv::Mat(ampv, false), kTintCapPct));
  for (int y = 0; y < amp.rows; ++y) {
    const float* ap = amp.ptr<float>(y);
    float* pa = planes[0].ptr<float>(y);
    float* pb = planes[1].ptr<float>(y);
    for (int x = 0; x < amp.cols; ++x) {
      if (ap[x] <= cap) continue;
      const float scale = cap / ap[x];
      pa[x] *= scale;
      pb[x] *= scale;
    }
  }
  cv::Mat* outs[2] = {da, db};
  for (int c = 0; c < 2; ++c) cv::GaussianBlur(planes[c], *outs[c], {0, 0}, 2);
  return true;
}

cv::Mat paper_gain_small(const cv::Mat& channelMax) {
  CV_Assert(channelMax.type() == CV_8UC1 && !channelMax.empty());
  const cv::Size small = scaled_size(channelMax.size(), kGainLongSide);
  cv::Mat sm;
  area_shrink(channelMax, sm, small);
  const int r = std::max(2, static_cast<int>(std::lround(kGainCloseFrac * kGainLongSide)));
  cv::Mat bg;
  cv::morphologyEx(sm, bg, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * r + 1, 2 * r + 1}));
  cv::medianBlur(bg, bg, 5);
  bg.convertTo(bg, CV_32F);
  const double p = percentile(bg, 90.0);
  cv::Mat gain;
  cv::divide(p, cv::max(bg, 1e-3), gain);
  gain = cv::min(cv::max(gain, 1.0), kGainMax);
  gain.setTo(1.0, bg < kGainDarkGate * p);
  cv::GaussianBlur(gain, gain, {0, 0}, std::max(1.0, kGainSmoothFrac * kGainLongSide));
  return gain;
}

namespace {

void scale_row_keep_hue(const cv::Vec3f* sp, int width, float k, float off, cv::Vec3b* dp) {
  for (int x = 0; x < width; ++x) {
    float v[3] = {sp[x][0] * k + off, sp[x][1] * k + off, sp[x][2] * k + off};
    const float top = std::max(v[0], std::max(v[1], v[2]));
    if (top > 255.0F) {
      const float luma = 0.114F * v[0] + 0.587F * v[1] + 0.299F * v[2];
      if (luma >= 255.0F) {
        v[0] = v[1] = v[2] = 255.0F;
      } else {
        const float t = (255.0F - luma) / (top - luma);
        for (float& c : v) c = luma + (c - luma) * t;
      }
    }
    dp[x] = cv::Vec3b(cv::saturate_cast<uchar>(v[0]), cv::saturate_cast<uchar>(v[1]), cv::saturate_cast<uchar>(v[2]));
  }
}

void gain_row(const cv::Vec3b* from, const float* gain, int width, cv::Vec3f* to) {
  for (int x = 0; x < width; ++x) {
    const float g = gain == nullptr ? 1.0F : gain[x];
    to[x] = cv::Vec3f(from[x][0] * g, from[x][1] * g, from[x][2] * g);
  }
}

void finish_tone(const Stages& stages, cv::Mat& page, const cv::Mat& reference, bool capStretch) {
  const cv::Size full = page.size();
  const cv::Mat& measured = reference.empty() ? page : reference;

  cv::Mat gain;
  if (stages.paperFlatten) gain = paper_gain_small(channel_max_u8(measured));
  std::vector<float> samples = sample_bands(gain, full, sample_step(page.total()), [&](const float* gains, int y, int x) {
    const cv::Vec3b& p = measured.ptr<cv::Vec3b>(y)[x];
    const float top = std::max(p[0], std::max(p[1], p[2]));
    return gains == nullptr ? top : top * gains[x];
  });
  const auto outScale = static_cast<float>(kPaperTarget / std::max(percentile_samples(&samples, 90.0), 1.0));

  std::vector<Histogram> perBand(static_cast<size_t>((full.height + kBandRows - 1) / kBandRows));
  parallel_bands(full.height, [&](int y0, int y1) {
    const cv::Mat grown = gain.empty() ? cv::Mat() : upsample_band(gain, full, y0, y1);
    std::vector<cv::Vec3f> line(static_cast<size_t>(full.width));
    cv::Mat other(1, full.width, CV_8UC3), gray(1, full.width, CV_8UC1);
    Histogram hist{};
    for (int y = y0; y < y1; ++y) {
      const float* gains = grown.empty() ? nullptr : grown.ptr<float>(y - y0);
      cv::Vec3b* row = page.ptr<cv::Vec3b>(y);
      const bool differs =
          !reference.empty() && std::memcmp(row, reference.ptr(y), static_cast<size_t>(full.width) * sizeof(cv::Vec3b)) != 0;
      if (differs) {
        gain_row(reference.ptr<cv::Vec3b>(y), gains, full.width, line.data());
        scale_row_keep_hue(line.data(), full.width, outScale, -0.5F, other.ptr<cv::Vec3b>());
      }
      gain_row(row, gains, full.width, line.data());
      scale_row_keep_hue(line.data(), full.width, outScale, -0.5F, row);
      cv::cvtColor(differs ? other : page.row(y), gray, cv::COLOR_BGR2GRAY);
      const uchar* g = gray.ptr<uchar>();
      for (int x = 0; x < full.width; ++x) ++hist[g[x]];
    }
    perBand[static_cast<size_t>(y0 / kBandRows)] = hist;
  });

  Histogram grayHist{};
  for (const Histogram& h : perBand) {
    for (size_t i = 0; i < h.size(); ++i) grayHist[i] += h[i];
  }
  double lo = percentile_from_hist(grayHist, static_cast<double>(page.total()), 1.0);
  const double hi = percentile_from_hist(grayHist, static_cast<double>(page.total()), 99.5);
  double g = 255.0 / std::max(hi - lo, 1.0);
  if (capStretch && g > kToneMaxStretch) {
    g = kToneMaxStretch;
    lo = hi - 255.0 / g;
  }
  cv::Mat lut(1, 256, CV_8U);
  for (int i = 0; i < 256; ++i) lut.at<uchar>(i) = cv::saturate_cast<uchar>(i * g - lo * g);
  cv::LUT(page, lut, page);
}

constexpr int kDivideRows = 16;

cv::Mat flat_rows(const cv::Mat& bgr, const cv::Mat& light, int y0, int from, int to) {
  cv::Mat lit, flat;
  cv::max(light.rowRange(from - y0, to - y0), static_cast<double>(kShadingFloor), lit);
  bgr.rowRange(from, to).convertTo(flat, CV_32FC3);
  cv::divide(flat, lit, flat);
  return flat;
}

template <typename RowsFn>
void for_flat_rows(const cv::Mat& bgr, const cv::Mat& shading, int y0, int y1, RowsFn&& use) {
  const cv::Mat light = upsample_band(shading, bgr.size(), y0, y1);
  for (int from = y0; from < y1; from += kDivideRows) {
    const int to = std::min(y1, from + kDivideRows);
    use(flat_rows(bgr, light, y0, from, to), from);
  }
}

void remove_tint(const cv::Mat& da, const cv::Mat& db, cv::Mat& paper) {
  const cv::Size full = paper.size();
  parallel_bands(full.height, [&](int y0, int y1) {
    cv::Mat band = paper.rowRange(y0, y1);
    cv::Mat lab;
    cv::cvtColor(band, lab, cv::COLOR_BGR2Lab);
    const cv::Mat a = upsample_band(da, full, y0, y1), b = upsample_band(db, full, y0, y1);
    for (int y = 0; y < lab.rows; ++y) {
      cv::Vec3b* p = lab.ptr<cv::Vec3b>(y);
      const float* ap = a.ptr<float>(y);
      const float* bp = b.ptr<float>(y);
      for (int x = 0; x < lab.cols; ++x)
        p[x] = cv::Vec3b(cv::saturate_cast<uchar>(p[x][0] - 0.5F), cv::saturate_cast<uchar>((p[x][1] - ap[x]) - 0.5F),
                         cv::saturate_cast<uchar>((p[x][2] - bp[x]) - 0.5F));
    }
    cv::cvtColor(lab, band, cv::COLOR_Lab2BGR);
  });
}

}  // namespace

cv::Mat apply_shading(const cv::Mat& bgr, const cv::Mat& shading, const Stages& stages) {
  require_valid_input(bgr, shading);
  const cv::Size full = bgr.size();

  const int step = sample_step(bgr.total());
  std::vector<std::vector<float>> perBand(static_cast<size_t>((full.height + kBandRows - 1) / kBandRows));
  parallel_bands(full.height, [&](int y0, int y1) {
    std::vector<float>& found = perBand[static_cast<size_t>(y0 / kBandRows)];
    for_flat_rows(bgr, shading, y0, y1, [&](const cv::Mat& flat, int from) { sample_channel_max(flat, from, step, &found); });
  });
  std::vector<float> samples;
  for (const auto& v : perBand) samples.insert(samples.end(), v.begin(), v.end());
  const auto paperScale = static_cast<float>(kPaperTarget / std::max(percentile_samples(&samples, 90.0), 1.0));

  cv::Mat paper(full, CV_8UC3);
  parallel_bands(full.height, [&](int y0, int y1) {
    for_flat_rows(bgr, shading, y0, y1, [&](const cv::Mat& flat, int from) {
      for (int y = 0; y < flat.rows; ++y)
        scale_row_keep_hue(flat.ptr<cv::Vec3f>(y), full.width, paperScale, -0.5F, paper.ptr<cv::Vec3b>(from + y));
    });
  });

  cv::Mat da, db;
  if (stages.shadeTint && shade_tint_planes(paper, shading, &da, &db)) remove_tint(da, db, paper);

  cv::Mat reference;
  ResidualSurvey survey;
  if (stages.isWhitePage && find_shadow(shading, full, &survey)) {
    std::future<bool> whitePage = run_in_background([&, shaded = paper] {
      cv::Mat plain = shaded.clone();
      finish_tone(stages, plain, cv::Mat(), false);
      return static_cast<bool>(stages.isWhitePage(plain));
    });
    clean_residual(bgr, survey, whitePage, paper, reference);
  }
  finish_tone(stages, paper, reference, true);
  return paper;
}

}  // namespace illum_deshadow
