#include "shadow_residual.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include <opencv2/imgproc.hpp>

#include "area_shrink.h"
#include "background_task.h"
#include "deshadow_bands.h"
#include "deshadow_internal.h"

namespace illum_deshadow {
namespace {

constexpr int kSurveyLongSide = 320;
constexpr int kInkLongSide = 1600;
constexpr double kDeepShadowRelax = 0.12;
constexpr float kWhitenFrom = 0.92F;
constexpr float kWhitenRange = 0.04F;
constexpr float kMinBlend = 0.004F;
constexpr float kSkipBelow = 0.0039F;
constexpr double kInkBlurSigma = 1.2;
constexpr double kInkNoiseSigmas = 5.0;
constexpr double kInkMinContrast = 0.10;
constexpr double kInkCapQuantile = 0.3;
constexpr double kInkCapSlack = 1.4;
constexpr int kInkMinArea = 12;
constexpr float kInkSoftSlope = 0.12F;
constexpr float kInkEdgeSlope = 0.18F;
constexpr float kInkDarkContrast = 0.42F;
constexpr float kInkThickPx = 9.0F;
constexpr int kRowMinGlyphs = 3;
constexpr double kEraseBandShare = 0.04;
constexpr double kErasePaleRatio = 0.90;
constexpr double kCastMinTint = 0.03;
constexpr double kCastMaxTint = 0.22;
constexpr double kCastMaxArea = 0.15;
constexpr double kStrayGapShare = 0.012;
constexpr double kStrayPaleShare = 0.5;
constexpr double kRuleDarkRatio = 0.55;
constexpr double kFillKeepRatio = 2.0;

cv::Mat reachable_paper(const cv::Mat& bg, bool chroma, float limit, const cv::Mat& seed) {
  cv::Mat lg;
  bg.convertTo(lg, CV_32FC3);
  lg += cv::Scalar::all(8);
  cv::log(lg, lg);
  std::vector<cv::Mat> c;
  cv::split(lg, c);
  if (chroma) {
    const cv::Mat mean = (c[0] + c[1] + c[2]) / 3.0;
    for (auto& m : c) m -= mean;
  }
  cv::Mat step = cv::Mat::zeros(bg.size(), CV_32F);
  const cv::Mat k3 = cv::Mat::ones(3, 3, CV_8U);
  for (const auto& m : c) {
    cv::Mat g;
    cv::morphologyEx(m, g, cv::MORPH_GRADIENT, k3);
    cv::max(step, g, step);
  }
  const cv::Mat open = step < limit;
  cv::Mat labels;
  const int n = cv::connectedComponents(open, labels, 4, CV_32S);
  std::vector<int> hits(static_cast<size_t>(n), 0);
  int seeds = 0;
  for (int y = 0; y < bg.rows; ++y)
    for (int x = 0; x < bg.cols; ++x)
      if (seed.at<uchar>(y, x)) {
        ++seeds;
        ++hits[static_cast<size_t>(labels.at<int>(y, x))];
      }
  cv::Mat ok(bg.size(), CV_8U, cv::Scalar(0));
  for (int y = 0; y < bg.rows; ++y)
    for (int x = 0; x < bg.cols; ++x) {
      const int l = labels.at<int>(y, x);
      if (l > 0 && hits[static_cast<size_t>(l)] > 0.02 * seeds) ok.at<uchar>(y, x) = 255;
    }
  cv::dilate(ok, ok, cv::Mat::ones(5, 5, CV_8U));
  return ok;
}

cv::Mat printed_blocks(const cv::Mat& photo) {
  const cv::Size small = photo.size();
  cv::Mat sm;
  cv::morphologyEx(photo, sm, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));
  cv::medianBlur(sm, sm, 5);
  cv::Mat lum(small, CV_32F), sat(small, CV_32F);
  for (int y = 0; y < small.height; ++y)
    for (int x = 0; x < small.width; ++x) {
      const cv::Vec3b& p = sm.at<cv::Vec3b>(y, x);
      const int hi = std::max({p[0], p[1], p[2]}), lo = std::min({p[0], p[1], p[2]});
      lum.at<float>(y, x) = (p[0] + p[1] + p[2]) / 3.0F;
      sat.at<float>(y, x) = static_cast<float>(hi - lo) / static_cast<float>(std::max(hi, 1));
    }
  const cv::Mat bright = lum > 0.85 * percentile(lum, 90.0);
  std::vector<float> v;
  for (int y = 0; y < small.height; ++y)
    for (int x = 0; x < small.width; ++x)
      if (bright.at<uchar>(y, x)) v.push_back(sat.at<float>(y, x));
  if (v.empty()) return cv::Mat::zeros(small, CV_8U);
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  const cv::Mat seed = bright & (sat < v[v.size() / 2] + 0.06);
  const cv::Mat reach = reachable_paper(sm, false, 0.20F, seed) & reachable_paper(sm, true, 0.06F, seed);
  return ~reach;
}

void drop_edge_components(cv::Mat& mask, double bandShare, double insideShare) {
  const int band = std::max(2, static_cast<int>(std::lround(bandShare * std::max(mask.cols, mask.rows))));
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
  std::vector<int> inside(static_cast<size_t>(n), 0), touch(static_cast<size_t>(n), 0);
  for (int y = 0; y < mask.rows; ++y)
    for (int x = 0; x < mask.cols; ++x) {
      const int d = std::min({x, y, mask.cols - 1 - x, mask.rows - 1 - y});
      const size_t l = static_cast<size_t>(labels.at<int>(y, x));
      if (d < band) ++inside[l];
      if (d < 2) ++touch[l];
    }
  for (int y = 0; y < mask.rows; ++y)
    for (int x = 0; x < mask.cols; ++x) {
      const int l = labels.at<int>(y, x);
      const size_t i = static_cast<size_t>(l);
      if (l > 0 && touch[i] > 0 && inside[i] >= insideShare * stats.at<int>(l, cv::CC_STAT_AREA)) mask.at<uchar>(y, x) = 0;
    }
}

}  // namespace

void drop_edge_strips(cv::Mat& keep, int band, int minRun) {
  const cv::Mat source = keep.clone();
  for (int side = 0; side < 4; ++side) {
    const bool vertical = side < 2;
    const int length = vertical ? keep.rows : keep.cols, across = vertical ? keep.cols : keep.rows;
    auto at = [&](int along, int depth) {
      const int x = side == 0 ? depth : side == 1 ? keep.cols - 1 - depth : along;
      const int y = side == 2 ? depth : side == 3 ? keep.rows - 1 - depth : along;
      return cv::Point(x, y);
    };
    std::vector<char> hug(static_cast<size_t>(length), 0);
    for (int i = 0; i < length; ++i) {
      bool touches = false;
      int inner = 0;
      for (int d = 0; d < std::min(3, across); ++d) touches = touches || source.at<uchar>(at(i, d)) > 0;
      for (int d = band; d < std::min(2 * band, across); ++d) inner += source.at<uchar>(at(i, d)) > 0 ? 1 : 0;
      hug[static_cast<size_t>(i)] = touches && inner * 4 < band ? 1 : 0;
    }
    int start = -1, last = -1;
    auto close_run = [&] {
      if (start >= 0 && last - start + 1 >= minRun)
        for (int i = start; i <= last; ++i)
          for (int d = 0; d < std::min(band, across); ++d) keep.at<uchar>(at(i, d)) = 0;
      start = -1;
    };
    for (int i = 0; i < length; ++i) {
      if (hug[static_cast<size_t>(i)]) {
        if (start < 0) start = i;
        last = i;
      } else if (start >= 0 && i - last > band) {
        close_run();
      }
    }
    close_run();
  }
}

namespace {

cv::Mat slope_of(const cv::Mat& contrast) {
  cv::Mat across, down, slope;
  cv::Sobel(contrast, across, CV_32F, 1, 0, 3, 0.125);
  cv::Sobel(contrast, down, CV_32F, 0, 1, 3, 0.125);
  cv::magnitude(across, down, slope);
  return slope;
}

cv::Mat depth_of(const cv::Mat& mask) {
  cv::Mat depth;
  cv::copyMakeBorder(mask, depth, 1, 1, 1, 1, cv::BORDER_REPLICATE);
  cv::distanceTransform(depth, depth, cv::DIST_L2, 3);
  return depth(cv::Rect(1, 1, mask.cols, mask.rows));
}

cv::Mat ink_mask(const cv::Mat& paperWork, const cv::Mat& rel) {
  const cv::Size work = paperWork.size();
  const cv::Size small = rel.size();
  cv::Mat p, sm;
  cv::GaussianBlur(paperWork, p, {0, 0}, kInkBlurSigma);
  area_shrink(p, sm, small);
  cv::morphologyEx(sm, sm, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {15, 15}), cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
  cv::medianBlur(sm, sm, 7);
  cv::GaussianBlur(sm, sm, {0, 0}, 2);
  cv::Mat bg;
  cv::resize(sm, bg, work, 0, 0, cv::INTER_LINEAR);
  cv::Mat contrast(work, CV_32F);
  for (int y = 0; y < work.height; ++y) {
    const cv::Vec3b* pp = p.ptr<cv::Vec3b>(y);
    const cv::Vec3b* bp = bg.ptr<cv::Vec3b>(y);
    float* cp = contrast.ptr<float>(y);
    for (int x = 0; x < work.width; ++x) {
      float c = 0.0F;
      for (int k = 0; k < 3; ++k) c = std::max(c, 1.0F - static_cast<float>(pp[x][k]) / std::max<float>(bp[x][k], 1.0F));
      cp[x] = c;
    }
  }
  const int bs = 32;
  const int gw = (work.width + bs - 1) / bs, gh = (work.height + bs - 1) / bs;
  cv::Mat limit(gh, gw, CV_32F);
  const float kSigma = (kInkNoiseSigmas), floor = (kInkMinContrast);
  for (int gy = 0; gy < gh; ++gy)
    for (int gx = 0; gx < gw; ++gx) {
      std::vector<float> v;
      for (int y = gy * bs; y < std::min(work.height, (gy + 1) * bs); y += 2)
        for (int x = gx * bs; x < std::min(work.width, (gx + 1) * bs); x += 2) v.push_back(contrast.at<float>(y, x));
      const auto lowAt = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 10);
      const auto midAt = v.begin() + static_cast<std::ptrdiff_t>(v.size() * 4 / 10);
      std::nth_element(v.begin(), midAt, v.end());
      const float mid = *midAt;
      std::nth_element(v.begin(), lowAt, midAt);
      const float low = *lowAt;
      limit.at<float>(gy, gx) = std::clamp(mid + kSigma * (mid - low) / 1.03F, floor, 0.35F);
    }
  cv::Mat shade;
  cv::resize(rel, shade, limit.size(), 0, 0, cv::INTER_AREA);
  const int bins = 12;
  std::vector<std::vector<float>> byShade(bins);
  auto bin_of = [&](float v) { return static_cast<int>(std::clamp(v * bins, 0.0F, bins - 1.0F)); };
  for (int gy = 0; gy < gh; ++gy)
    for (int gx = 0; gx < gw; ++gx) byShade[static_cast<size_t>(bin_of(shade.at<float>(gy, gx)))].push_back(limit.at<float>(gy, gx));
  std::vector<float> cap(bins, 0.35F);
  const double q = kInkCapQuantile, slack = kInkCapSlack;
  for (int b = 0; b < bins; ++b) {
    auto& v = byShade[static_cast<size_t>(b)];
    if (v.size() < 4) { cap[static_cast<size_t>(b)] = b > 0 ? cap[static_cast<size_t>(b - 1)] : 0.20F; continue; }
    std::sort(v.begin(), v.end());
    cap[static_cast<size_t>(b)] = static_cast<float>(v[static_cast<size_t>(q * static_cast<double>(v.size() - 1))] * slack);
  }
  for (int gy = 0; gy < gh; ++gy)
    for (int gx = 0; gx < gw; ++gx) {
      float& l = limit.at<float>(gy, gx);
      l = std::max(floor, std::min(l, cap[static_cast<size_t>(bin_of(shade.at<float>(gy, gx)))]));
    }
  cv::medianBlur(limit, limit, 3);
  cv::Mat lim;
  cv::resize(limit, lim, work, 0, 0, cv::INTER_LINEAR);
  const cv::Mat weak = contrast > 0.7 * lim, strong = contrast > lim;
  std::future<cv::Mat> slopeFound = run_in_background([&] { return slope_of(contrast); });
  std::future<cv::Mat> depthFound = run_in_background([&] { return depth_of(weak); });
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(weak, labels, stats, centroids, 8, CV_32S);
  std::vector<int> hits(static_cast<size_t>(n), 0);
  for (int y = 0; y < work.height; ++y)
    for (int x = 0; x < work.width; ++x)
      if (strong.at<uchar>(y, x)) ++hits[static_cast<size_t>(labels.at<int>(y, x))];
  const cv::Mat depth = depthFound.get(), slope = slopeFound.get();
  const size_t count = static_cast<size_t>(n);
  std::vector<float> thick(count, 0.0F), sharp(count, 1.0F), dark(count, 0.0F);
  std::vector<int> band(count, 0), touch(count, 0);
  std::vector<std::vector<float>> slopes(count), tones(count);
  const int bandWidth = std::max(2, static_cast<int>(std::lround(0.0125 * std::max(work.width, work.height))));
  for (int y = 0; y < work.height; ++y)
    for (int x = 0; x < work.width; ++x) {
      const size_t l = static_cast<size_t>(labels.at<int>(y, x));
      if (l == 0) continue;
      const int d = std::min({x, y, work.width - 1 - x, work.height - 1 - y});
      if (d < bandWidth) ++band[l];
      if (d < 2) ++touch[l];
      thick[l] = std::max(thick[l], depth.at<float>(y, x));
      if (stats.at<int>(static_cast<int>(l), cv::CC_STAT_AREA) < 40) continue;
      slopes[l].push_back(slope.at<float>(y, x));
      tones[l].push_back(contrast.at<float>(y, x));
    }
  auto pick = [](std::vector<float>& v, double share) {
    const auto at = v.begin() + static_cast<std::ptrdiff_t>(share * static_cast<double>(v.size() - 1));
    std::nth_element(v.begin(), at, v.end());
    return *at;
  };
  std::vector<std::pair<float, int>> order;
  int64_t total = 0;
  for (size_t l = 1; l < count; ++l) {
    if (slopes[l].empty()) continue;
    dark[l] = pick(tones[l], 0.9);
    sharp[l] = pick(slopes[l], 0.8) / std::max(dark[l], 0.01F);
    if (hits[l] < kInkMinArea) continue;
    order.emplace_back(sharp[l], static_cast<int>(slopes[l].size()));
    total += static_cast<int64_t>(slopes[l].size());
  }
  std::sort(order.begin(), order.end());
  float typical = 0.0F;
  int64_t seen = 0;
  for (const auto& o : order) {
    seen += o.second;
    typical = o.first;
    if (seen * 2 >= total) break;
  }
  const float softLimit = std::min((kInkSoftSlope), 0.6F * typical);
  const float edgeLimit = std::min((kInkEdgeSlope), 0.9F * typical);
  const float darkLimit = (kInkDarkContrast);
  const float thickLimit = (kInkThickPx);
  for (size_t l = 1; l < count; ++l) {
    const int size = stats.at<int>(static_cast<int>(l), cv::CC_STAT_AREA);
    if (dark[l] > darkLimit) continue;
    if (thick[l] > thickLimit && sharp[l] < softLimit) hits[l] = 0;
    if (thick[l] > 5.0F && sharp[l] < 0.068F && dark[l] < 0.20F) hits[l] = 0;
    if (touch[l] > 0 && band[l] >= 0.8 * size && sharp[l] < edgeLimit) hits[l] = 0;
  }
  cv::Mat keep = cv::Mat::zeros(work, CV_8U);
  for (int y = 0; y < work.height; ++y)
    for (int x = 0; x < work.width; ++x) {
      const int l = labels.at<int>(y, x);
      if (l > 0 && hits[static_cast<size_t>(l)] >= kInkMinArea) keep.at<uchar>(y, x) = 255;
    }
  drop_edge_strips(keep, bandWidth, 3 * bandWidth);
  cv::dilate(keep, keep, cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5}));
  return keep;
}

cv::Mat text_rows_at(const cv::Mat& dark) {
  const cv::Size work = dark.size();
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(dark, labels, stats, centroids, 8, CV_32S);
  struct Glyph { int id; cv::Rect box; };
  std::vector<Glyph> glyphs;
  for (int i = 1; i < n; ++i) {
    const cv::Rect b(stats.at<int>(i, 0), stats.at<int>(i, 1), stats.at<int>(i, 2), stats.at<int>(i, 3));
    const double fill = stats.at<int>(i, cv::CC_STAT_AREA) / static_cast<double>(b.area());
    const int size = std::max(b.width, b.height);
    if (size < 9 || size > 110 || fill < 0.16 || fill > 0.92 || b.width > 4 * b.height || b.height > 9 * b.width) continue;
    glyphs.push_back({i, b});
  }
  std::vector<int> parent(glyphs.size());
  for (size_t i = 0; i < parent.size(); ++i) parent[i] = static_cast<int>(i);
  auto root = [&](int i) {
    while (parent[static_cast<size_t>(i)] != i) i = parent[static_cast<size_t>(i)] = parent[static_cast<size_t>(parent[static_cast<size_t>(i)])];
    return i;
  };
  std::sort(glyphs.begin(), glyphs.end(), [](const Glyph& a, const Glyph& b) { return a.box.x < b.box.x; });
  for (size_t i = 0; i < glyphs.size(); ++i)
    for (size_t j = i + 1; j < glyphs.size(); ++j) {
      const cv::Rect &a = glyphs[i].box, &b = glyphs[j].box;
      const int tall = std::max(a.height, b.height), shortest = std::min(a.height, b.height);
      if (b.x - a.x > 330) break;
      if (b.x - a.br().x > 0.9 * tall || shortest * 10 < tall * 6) continue;
      const int overlap = std::min(a.br().y, b.br().y) - std::max(a.y, b.y);
      if (overlap * 10 < shortest * 7) continue;
      parent[static_cast<size_t>(root(static_cast<int>(j)))] = root(static_cast<int>(i));
    }
  std::vector<int> members(glyphs.size(), 0);
  for (size_t i = 0; i < glyphs.size(); ++i) ++members[static_cast<size_t>(root(static_cast<int>(i)))];
  std::vector<char> safe(static_cast<size_t>(n), 0);
  const int least = static_cast<int>(kRowMinGlyphs);
  for (size_t i = 0; i < glyphs.size(); ++i) {
    const int m = members[static_cast<size_t>(root(static_cast<int>(i)))];
    if (m >= least || (m >= 2 && glyphs[i].box.height >= 24)) safe[static_cast<size_t>(glyphs[i].id)] = 1;
  }
  cv::Mat keep = cv::Mat::zeros(work, CV_8U);
  for (int y = 0; y < work.height; ++y)
    for (int x = 0; x < work.width; ++x)
      if (safe[static_cast<size_t>(labels.at<int>(y, x))]) keep.at<uchar>(y, x) = 255;
  cv::dilate(keep, keep, cv::Mat::ones(5, 5, CV_8U));
  return keep;
}

double photo_colour_step(const cv::Mat& photoLab, const cv::Mat& labels, int label) {
  std::vector<float> steps;
  const int reach = 3;
  for (int y = reach; y < labels.rows - reach; ++y)
    for (int x = reach; x < labels.cols - reach; ++x) {
      if (labels.at<int>(y, x) != label) continue;
      for (const cv::Point& d : {cv::Point(1, 0), cv::Point(-1, 0), cv::Point(0, 1), cv::Point(0, -1)}) {
        if (labels.at<int>(y + d.y, x + d.x) == label) continue;
        const cv::Vec3f& in = photoLab.at<cv::Vec3f>(y - d.y * 2, x - d.x * 2);
        const cv::Vec3f& out = photoLab.at<cv::Vec3f>(y + d.y * reach, x + d.x * reach);
        steps.push_back(std::hypot(in[1] - out[1], in[2] - out[2]));
      }
    }
  if (steps.size() < 8) return 0.0;
  std::nth_element(steps.begin(), steps.begin() + static_cast<std::ptrdiff_t>(steps.size() / 2), steps.end());
  return steps[steps.size() / 2];
}

cv::Mat edge_cast(const cv::Mat& photo, const cv::Mat& pageSmall, const cv::Mat& block, const cv::Vec3d& target) {
  const cv::Size small = block.size();
  cv::Mat bg;
  cv::morphologyEx(pageSmall, bg, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {9, 9}), cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
  cv::medianBlur(bg, bg, 5);
  cv::Mat tinted(small, CV_8U);
  const double tintMin = kCastMinTint, tintMax = kCastMaxTint;
  for (int y = 0; y < small.height; ++y)
    for (int x = 0; x < small.width; ++x) {
      double lo = 1e9, hi = 0.0;
      for (int c = 0; c < 3; ++c) {
        const double r = bg.at<cv::Vec3b>(y, x)[c] / std::max(target[c], 1.0);
        lo = std::min(lo, r);
        hi = std::max(hi, r);
      }
      const double tint = (hi - lo) / std::max(hi, 1e-3);
      tinted.at<uchar>(y, x) = tint > tintMin && tint < tintMax && lo > 0.70 ? 255 : 0;
    }
  cv::morphologyEx(tinted, tinted, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(tinted, labels, stats, centroids, 4, CV_32S);
  std::vector<int> touch(static_cast<size_t>(n), 0), printed(static_cast<size_t>(n), 0);
  for (int y = 0; y < small.height; ++y)
    for (int x = 0; x < small.width; ++x) {
      const size_t l = static_cast<size_t>(labels.at<int>(y, x));
      if (std::min({x, y, small.width - 1 - x, small.height - 1 - y}) < 2) ++touch[l];
      if (block.at<uchar>(y, x)) ++printed[l];
    }
  const double largest = kCastMaxArea * static_cast<double>(small.area());
  cv::Mat cast = cv::Mat::zeros(small, CV_32F);
  if (cv::countNonZero(tinted) > 2.0 * largest) return cast;
  cv::Mat photoLab;
  photo.convertTo(photoLab, CV_32FC3, 1.0 / 255.0);
  cv::cvtColor(photoLab, photoLab, cv::COLOR_BGR2Lab);
  cv::medianBlur(photoLab, photoLab, 3);
  std::vector<double> step(static_cast<size_t>(n), 0.0);
  std::vector<double> away(static_cast<size_t>(n), 0.0);
  const auto median_ab = [&](const cv::Mat& mask) {
    std::vector<float> a, b;
    for (int y = 0; y < photoLab.rows; ++y)
      for (int x = 0; x < photoLab.cols; ++x)
        if (mask.at<uchar>(y, x) != 0) {
          a.push_back(photoLab.at<cv::Vec3f>(y, x)[1]);
          b.push_back(photoLab.at<cv::Vec3f>(y, x)[2]);
        }
    if (a.empty()) return cv::Vec2d(0, 0);
    const auto mid = static_cast<std::ptrdiff_t>(a.size() / 2);
    std::nth_element(a.begin(), a.begin() + mid, a.end());
    std::nth_element(b.begin(), b.begin() + mid, b.end());
    return cv::Vec2d(a[a.size() / 2], b[b.size() / 2]);
  };
  const cv::Vec2d pageAb = median_ab(tinted == 0);
  for (int l = 1; l < n; ++l) {
    const size_t i = static_cast<size_t>(l);
    if (touch[i] < 5) continue;
    step[i] = photo_colour_step(photoLab, labels, l);
    away[i] = cv::norm(median_ab(labels == l) - pageAb);
  }
  const auto separate_object = [&](size_t i) {
    const bool printedColour = step[i] > 7.5 && away[i] > 6.0;
    const bool skinLike = step[i] > 2.0 && away[i] > 11.0;
    return printedColour || skinLike;
  };
  for (int y = 0; y < small.height; ++y)
    for (int x = 0; x < small.width; ++x) {
      const int l = labels.at<int>(y, x);
      const size_t i = static_cast<size_t>(l);
      if (l == 0 || touch[i] < 5) continue;
      const int area = stats.at<int>(l, cv::CC_STAT_AREA);
      if (area > largest || printed[i] * 10 >= area || separate_object(i)) continue;
      cast.at<float>(y, x) = 1.0F;
    }
  cv::dilate(cast, cast, cv::getStructuringElement(cv::MORPH_ELLIPSE, {9, 9}));
  cast.setTo(0.0, block);
  cv::GaussianBlur(cast, cast, {0, 0}, 1.5);
  return cast;
}

void drop_stray_ink(cv::Mat& ink, const cv::Mat& rows, const cv::Mat& low) {
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(ink, labels, stats, centroids, 8, CV_32S);
  const int side = std::max(ink.cols, ink.rows);
  const int gap = static_cast<int>(std::lround(kStrayGapShare * side));
  std::vector<int> touch(static_cast<size_t>(n), 0), inRow(static_cast<size_t>(n), 0);
  std::vector<std::vector<float>> tones(static_cast<size_t>(n));
  for (int y = 0; y < ink.rows; ++y)
    for (int x = 0; x < ink.cols; ++x) {
      const size_t l = static_cast<size_t>(labels.at<int>(y, x));
      if (l == 0) continue;
      if (std::min({x, y, ink.cols - 1 - x, ink.rows - 1 - y}) < 3) ++touch[l];
      if (rows.at<uchar>(y, x)) ++inRow[l];
      tones[l].push_back(low.at<float>(y, x));
    }
  std::vector<float> depth(static_cast<size_t>(n), 1.0F), inkTone;
  for (size_t l = 1; l < tones.size(); ++l) {
    auto& v = tones[l];
    const size_t at = v.size() / 8;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(at), v.end());
    depth[l] = v[at];
    if (inRow[l] > 0) inkTone.push_back(depth[l]);
  }
  float typical = 0.35F;
  if (inkTone.size() >= 3) {
    std::nth_element(inkTone.begin(), inkTone.begin() + static_cast<std::ptrdiff_t>(inkTone.size() / 2), inkTone.end());
    typical = inkTone[inkTone.size() / 2];
  }
  const float paleLimit = 1.0F - static_cast<float>(kStrayPaleShare) * (1.0F - typical);
  std::vector<char> kind(static_cast<size_t>(n), 0), drop(static_cast<size_t>(n), 0);
  std::vector<cv::Rect> box(static_cast<size_t>(n));
  for (int l = 1; l < n; ++l) {
    const size_t i = static_cast<size_t>(l);
    const cv::Rect b(stats.at<int>(l, 0), stats.at<int>(l, 1), stats.at<int>(l, 2), stats.at<int>(l, 3));
    box[i] = b;
    if (inRow[i] > 0) continue;
    const int longest = std::max(b.width, b.height), shortest = std::min(b.width, b.height);
    const int d = std::min({b.x, b.y, ink.cols - b.br().x, ink.rows - b.br().y});
    if (longest < 0.03 * side && depth[i] > paleLimit && d < 0.12 * side) kind[i] = 1;
    if (touch[i] > 0 && longest < 0.09 * side && shortest < 0.045 * side) kind[i] = shortest <= 0.007 * side ? 3 : 2;
  }
  std::vector<char> seen(static_cast<size_t>(n), 0);
  for (int l = 1; l < n; ++l) {
    if (!kind[static_cast<size_t>(l)] || seen[static_cast<size_t>(l)]) continue;
    std::vector<int> group{l};
    seen[static_cast<size_t>(l)] = 1;
    bool nearInk = false;
    for (size_t g = 0; g < group.size(); ++g) {
      const size_t i = static_cast<size_t>(group[g]);
      const int reach = kind[i] == 3 ? gap / 3 : gap;
      const cv::Rect around = cv::Rect(box[i].x - reach, box[i].y - reach, box[i].width + 2 * reach, box[i].height + 2 * reach) & cv::Rect(0, 0, ink.cols, ink.rows);
      for (int y = around.y; y < around.br().y; ++y)
        for (int x = around.x; x < around.br().x; ++x) {
          const int other = labels.at<int>(y, x);
          if (other == 0 || other == group[g]) continue;
          if (!kind[static_cast<size_t>(other)]) {
            nearInk = nearInk || !(touch[static_cast<size_t>(other)] > 0 && inRow[static_cast<size_t>(other)] == 0);
          } else if (!seen[static_cast<size_t>(other)]) {
            seen[static_cast<size_t>(other)] = 1;
            group.push_back(other);
          }
        }
    }
    const bool stray = !nearInk && group.size() <= 3;
    for (const int g : group) drop[static_cast<size_t>(g)] = stray ? 1 : 0;
  }
  for (int y = 0; y < ink.rows; ++y)
    for (int x = 0; x < ink.cols; ++x)
      if (drop[static_cast<size_t>(labels.at<int>(y, x))]) ink.at<uchar>(y, x) = 0;
}

cv::Mat lowest_channel(const cv::Mat& bgr) {
  std::vector<cv::Mat> ch;
  cv::split(bgr, ch);
  return cv::Mat(cv::min(ch[0], cv::min(ch[1], ch[2])));
}

cv::Mat darker_than_around(const cv::Mat& paperWork) {
  const cv::Mat plain = lowest_channel(paperWork);
  cv::Mat mean, plainF, meanF;
  cv::blur(plain, mean, {41, 41}, cv::Point(-1, -1), cv::BORDER_REPLICATE);
  plain.convertTo(plainF, CV_32F);
  mean.convertTo(meanF, CV_32F);
  return cv::Mat(plainF < 0.84 * meanF);
}

cv::Mat text_rows(const cv::Mat& pageWork, const cv::Mat& faint) {
  const cv::Mat tone = lowest_channel(pageWork);
  const cv::Mat local = faint & (tone < 170);
  const cv::Mat dark[3] = {tone < 140, tone < 70, local};
  cv::Mat found[3];
  cv::parallel_for_(cv::Range(0, 3), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) found[i] = text_rows_at(dark[i]);
  });
  return found[0] | found[1] | found[2];
}

cv::Mat lowest_ratio(const cv::Mat& pageWork, const cv::Vec3d& target) {
  cv::Mat low(pageWork.size(), CV_32F);
  for (int y = 0; y < low.rows; ++y) {
    const cv::Vec3b* p = pageWork.ptr<cv::Vec3b>(y);
    float* lp = low.ptr<float>(y);
    for (int x = 0; x < low.cols; ++x) {
      double r = 1.0;
      for (int c = 0; c < 3; ++c) r = std::min(r, p[x][c] / std::max(target[c], 1.0));
      lp[x] = static_cast<float>(r);
    }
  }
  return low;
}

cv::Mat erase_allowance(const cv::Mat& lowest) {
  const cv::Size work = lowest.size();
  const double band = kEraseBandShare * std::max(work.width, work.height);
  cv::Mat darkest;
  cv::erode(lowest, darkest, cv::Mat::ones(7, 7, CV_8U));
  cv::Mat allow(work, CV_32F);
  for (int y = 0; y < work.height; ++y) {
    const float* dp = darkest.ptr<float>(y);
    float* ap = allow.ptr<float>(y);
    for (int x = 0; x < work.width; ++x) {
      const double d = std::min({x, y, work.width - 1 - x, work.height - 1 - y});
      const double edge = std::clamp((1.25 * band - d) / (0.25 * band + 1e-6), 0.0, 1.0);
      const double pale = std::clamp((dp[x] - kErasePaleRatio) / 0.06, 0.0, 1.0);
      ap[x] = static_cast<float>(std::max(edge, pale));
    }
  }
  cv::GaussianBlur(allow, allow, {0, 0}, 1.0);
  return allow;
}

cv::Mat blocks_to_keep(const cv::Mat& printed, const std::vector<cv::Mat>& tone, const cv::Vec3d& target) {
  cv::Mat block = printed.clone();
  drop_edge_components(block, 0.0125, 0.8);
  cv::Mat stained = cv::Mat::zeros(block.size(), CV_8U), labels;
  for (int c = 0; c < 3; ++c) stained |= tone[static_cast<size_t>(c)] < 0.86 * target[c];
  cv::morphologyEx(stained, stained, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
  const int n = cv::connectedComponents(stained, labels, 8, CV_32S);
  std::vector<int> area(static_cast<size_t>(n), 0), shared(static_cast<size_t>(n), 0);
  for (int y = 0; y < block.rows; ++y)
    for (int x = 0; x < block.cols; ++x) {
      const size_t l = static_cast<size_t>(labels.at<int>(y, x));
      ++area[l];
      if (block.at<uchar>(y, x)) ++shared[l];
    }
  for (int y = 0; y < block.rows; ++y)
    for (int x = 0; x < block.cols; ++x) {
      const size_t l = static_cast<size_t>(labels.at<int>(y, x));
      if (l > 0 && shared[l] * 10 >= area[l]) block.at<uchar>(y, x) = 255;
    }
  cv::dilate(block, block, cv::Mat::ones(3, 3, CV_8U));
  return block;
}

cv::Vec3d paper_fill(const std::vector<cv::Mat>& tone, const cv::Mat& block, const cv::Mat& zone, const cv::Vec3d& target) {
  cv::Vec3d fill = target;
  for (int c = 0; c < 3; ++c) {
    std::vector<float> v;
    for (int y = zone.rows / 10; y < zone.rows * 9 / 10; ++y)
      for (int x = zone.cols / 10; x < zone.cols * 9 / 10; ++x) {
        const float t = tone[static_cast<size_t>(c)].at<uchar>(y, x);
        if (block.at<uchar>(y, x) == 0 && zone.at<float>(y, x) < 0.01F && t > 0.80 * target[c]) v.push_back(t);
      }
    if (v.size() < 500) continue;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    fill[c] = v[v.size() / 2];
  }
  const cv::Vec3d ratio(fill[0] / target[0], fill[1] / target[1], fill[2] / target[2]);
  return *std::min_element(ratio.val, ratio.val + 3) > kFillKeepRatio ? target : fill;
}

cv::Mat soft_ink(const cv::Mat& mask) {
  cv::Mat ink;
  mask.convertTo(ink, CV_32F, 1.0 / 255.0);
  cv::GaussianBlur(ink, ink, {0, 0}, 0.8);
  return ink;
}

struct Erasure {
  LinearUpsampler zone;
  LinearUpsampler ink;
  LinearUpsampler allow;
  cv::Vec3d fill;
};

struct ErasePlan {
  Erasure reference;
  Erasure page;
};

ErasePlan plan_erasure(const ResidualSurvey& survey, std::future<bool>& whitePage, std::future<cv::Mat>& inkFound,
                       std::future<cv::Mat>& faintFound, const cv::Mat& page) {
  const cv::Size full = page.size();
  const cv::Mat& rel = survey.relativeLight;
  const cv::Vec3d& target = survey.target;
  cv::Mat pageSmall, pageWork, blurred;
  area_shrink(page, pageWork, scaled_size(full, kInkLongSide));
  std::future<cv::Mat> rowsFound = run_in_background([&] { return text_rows(pageWork, faintFound.get()); });
  area_shrink(page, pageSmall, rel.size());
  cv::GaussianBlur(pageSmall, blurred, {0, 0}, 1.0);
  std::vector<cv::Mat> tone;
  cv::split(blurred, tone);
  const cv::Mat block = blocks_to_keep(survey.printed, tone, target);
  cv::Mat zone = cv::min(cv::max((0.80 - rel) / 0.12, 0.0), 1.0);
  zone.setTo(0.0, block);
  cv::GaussianBlur(zone, zone, {0, 0}, 1.0);
  const cv::Mat cast = edge_cast(survey.photo, pageSmall, block, target);
  const cv::Mat pageZone = cv::max(zone, cast);
  const cv::Mat lowest = lowest_ratio(pageWork, target);
  const cv::Mat allow = erase_allowance(lowest);
  const cv::Mat rules = edge_rules(lowest);
  const cv::Mat rows = rowsFound.get();
  cv::Mat ink = inkFound.get();
  const cv::Mat referenceInk = soft_ink(ink | rows);
  drop_stray_ink(ink, rows, lowest);
  ink |= rules;
  ink |= rows;
  cv::Mat wide;
  cv::resize(cast, wide, allow.size(), 0, 0, cv::INTER_LINEAR);
  const cv::Mat pageAllow = cv::max(allow, wide);
  const cv::Vec3d fill = whitePage.get() ? target : paper_fill(tone, block, pageZone, target);
  return {{LinearUpsampler(zone, full), LinearUpsampler(referenceInk, full), LinearUpsampler(allow, full), target},
          {LinearUpsampler(pageZone, full), LinearUpsampler(soft_ink(ink), full), LinearUpsampler(pageAllow, full), fill}};
}

class EraseCursor {
 public:
  explicit EraseCursor(const Erasure& erasure)
      : erasure_(erasure), zone_(erasure.zone), ink_(erasure.ink), allow_(erasure.allow) {
    for (int c = 0; c < 3; ++c) fill_[c] = static_cast<float>(erasure.fill[c]);
  }

  void row(int y, int width, const cv::Vec3b* from, cv::Vec3b* to) {
    if (from != to) std::copy(from, from + width, to);
    if (erasure_.zone.row_peak(y) <= kSkipBelow) return;
    const float* zone = zone_.row(y);
    const float* ink = ink_.row(y);
    const float* allow = allow_.row(y);
    for (int x = 0; x < width; ++x) {
      if (zone[x] <= kSkipBelow) continue;
      const float w = zone[x] * (1.0F - ink[x]) * allow[x];
      if (w <= kMinBlend) continue;
      for (int c = 0; c < 3; ++c) to[x][c] = cv::saturate_cast<uchar>(to[x][c] + (fill_[c] - to[x][c]) * w);
    }
  }

 private:
  const Erasure& erasure_;
  LinearUpsampler::Cursor zone_, ink_, allow_;
  float fill_[3];
};

struct Span {
  int first = 0;
  int last = -1;
  bool empty() const { return last < first; }
};

cv::Mat blurred_window(const cv::Mat& page, const Span& columns, int y0, int y1, double sigma, cv::Point* origin) {
  const int reach = (cvRound(sigma * 6 + 1) | 1) / 2;
  const int left = std::max(0, columns.first - reach), right = std::min(page.cols, columns.last + 1 + reach);
  const int top = std::max(0, y0 - reach), bottom = std::min(page.rows, y1 + reach);
  const cv::Mat window(bottom - top, right - left, CV_8UC3, const_cast<cv::Vec3b*>(page.ptr<cv::Vec3b>(top) + left), page.step);
  cv::Mat soft;
  cv::GaussianBlur(window, soft, {0, 0}, sigma);
  *origin = {left, top};
  return soft;
}

cv::Mat even_out(const ResidualSurvey& survey, const cv::Mat& paper) {
  const cv::Size full = paper.size();
  const LinearUpsampler weight(survey.weight, full);
  const LinearUpsampler background[3] = {
      {survey.background[0], full}, {survey.background[1], full}, {survey.background[2], full}};
  const double sigma = std::max(0.8, std::max(full.width, full.height) / 1600.0);
  const float target[3] = {static_cast<float>(survey.target[0]), static_cast<float>(survey.target[1]), static_cast<float>(survey.target[2])};
  cv::Mat out(full, CV_8UC3);
  parallel_bands(full.height, [&](int y0, int y1) {
    paper.rowRange(y0, y1).copyTo(out.rowRange(y0, y1));
    LinearUpsampler::Cursor weights(weight);
    std::vector<Span> spans(static_cast<size_t>(y1 - y0));
    Span all{full.width, -1};
    for (int y = y0; y < y1; ++y) {
      if (weight.row_peak(y) <= kSkipBelow) continue;
      const float* w = weights.row(y);
      Span s{0, full.width - 1};
      while (s.first <= s.last && w[s.first] <= kMinBlend) ++s.first;
      while (s.last >= s.first && w[s.last] <= kMinBlend) --s.last;
      spans[static_cast<size_t>(y - y0)] = s;
      if (s.empty()) continue;
      all.first = std::min(all.first, s.first);
      all.last = std::max(all.last, s.last);
    }
    if (all.empty()) return;
    cv::Point origin;
    const cv::Mat soft = blurred_window(paper, all, y0, y1, sigma, &origin);
    LinearUpsampler::Cursor b0(background[0]), b1(background[1]), b2(background[2]);
    for (int y = y0; y < y1; ++y) {
      const Span& s = spans[static_cast<size_t>(y - y0)];
      if (s.empty()) continue;
      const float* w = weights.row(y);
      const float* b[3] = {b0.row(y), b1.row(y), b2.row(y)};
      const cv::Vec3b* pp = paper.ptr<cv::Vec3b>(y);
      const cv::Vec3b* sp = soft.ptr<cv::Vec3b>(y - origin.y) - origin.x;
      cv::Vec3b* op = out.ptr<cv::Vec3b>(y);
      for (int x = s.first; x <= s.last; ++x) {
        if (w[x] <= kMinBlend) continue;
        const float level[3] = {std::max(b[0][x], 1.0F), std::max(b[1][x], 1.0F), std::max(b[2][x], 1.0F)};
        float near = 1.0F;
        for (int c = 0; c < 3; ++c) near = std::min(near, sp[x][c] / level[c]);
        const float t = std::clamp((near - kWhitenFrom) / kWhitenRange, 0.0F, 1.0F);
        for (int c = 0; c < 3; ++c) {
          const float v = pp[x][c] * target[c] / level[c];
          const float clean = v + (target[c] - v) * t;
          op[x][c] = cv::saturate_cast<uchar>(pp[x][c] + (clean - pp[x][c]) * w[x]);
        }
      }
    }
  });
  return out;
}

}  // namespace

cv::Mat edge_rules(const cv::Mat& low) {
  const int side = std::max(low.cols, low.rows);
  const int band = static_cast<int>(std::lround(0.055 * side));
  const int thickest = std::max(3, static_cast<int>(std::lround(0.006 * side)));
  const int minRun = static_cast<int>(std::lround(0.06 * side)), maxGap = static_cast<int>(std::lround(0.012 * side));
  const float dark = static_cast<float>(kRuleDarkRatio), clear = 0.82F;
  cv::Mat keep = cv::Mat::zeros(low.size(), CV_8U);
  for (int s = 0; s < 4; ++s) {
    const bool vertical = s < 2;
    const int length = vertical ? low.rows : low.cols, across = vertical ? low.cols : low.rows;
    const int reach = std::min(band, across), farthest = std::min(band + thickest, across);
    auto at = [&](int along, int depth) {
      return cv::Point(s == 0 ? depth : s == 1 ? low.cols - 1 - depth : along, s == 2 ? depth : s == 3 ? low.rows - 1 - depth : along);
    };
    struct Track { int first, last, depth, hits; std::vector<cv::Vec3i> spans; };
    std::vector<Track> open, done;
    for (int i = 0; i < length; ++i) {
      for (int d = 3; d < reach; ++d) {
        if (low.at<float>(at(i, d)) >= dark) continue;
        int e = d;
        while (e < farthest && low.at<float>(at(i, e)) < clear) ++e;
        int b = d;
        while (b > 0 && low.at<float>(at(i, b - 1)) < clear) --b;
        const bool thin = e - b <= thickest + 2 && b >= 3;
        bool open1 = thin, open2 = thin;
        for (int k = 1; thin && k <= 3; ++k) {
          open1 = open1 && low.at<float>(at(i, b - k)) >= clear;
          open2 = open2 && e - 1 + k < across && low.at<float>(at(i, e - 1 + k)) >= clear;
        }
        if (open1 && open2) {
          const int mid = (b + e) / 2;
          Track* best = nullptr;
          for (auto& t : open)
            if (std::abs(t.depth - mid) <= 2 && t.last < i) best = &t;
          if (!best) { open.push_back({i, i, mid, 0, {}}); best = &open.back(); }
          best->last = i;
          best->depth = mid;
          ++best->hits;
          best->spans.push_back({i, b, e});
        }
        d = e;
      }
      for (size_t t = 0; t < open.size();) {
        if (i - open[t].last > maxGap) {
          done.push_back(open[t]);
          open.erase(open.begin() + static_cast<std::ptrdiff_t>(t));
        } else {
          ++t;
        }
      }
    }
    done.insert(done.end(), open.begin(), open.end());
    for (const auto& t : done) {
      if (t.last - t.first < minRun || t.hits * 2 < t.last - t.first) continue;
      for (const auto& p : t.spans)
        for (int d = p[1]; d < p[2]; ++d) keep.at<uchar>(at(p[0], d)) = 255;
    }
  }
  cv::dilate(keep, keep, cv::Mat::ones(5, 5, CV_8U));
  return keep;
}

LinearUpsampler::LinearUpsampler(const cv::Mat& small, const cv::Size& full) : small_(small), full_(full) {
  CV_Assert(small.type() == CV_32FC1 && !small.empty() && full.width > 0 && full.height > 0);
  peaks_.resize(static_cast<size_t>(small.rows));
  for (int y = 0; y < small.rows; ++y) {
    const float* p = small.ptr<float>(y);
    peaks_[static_cast<size_t>(y)] = *std::max_element(p, p + small.cols);
  }
  if (small.cols >= full.width || small.rows >= full.height) {
    cv::resize(small, whole_, full, 0, 0, cv::INTER_LINEAR);
    return;
  }
  const double scale = 1.0 / (static_cast<double>(full.width) / small.cols);
  columns_.resize(static_cast<size_t>(full.width));
  shares_.resize(static_cast<size_t>(full.width));
  for (int x = 0; x < full.width; ++x) {
    float share = static_cast<float>((x + 0.5) * scale - 0.5);
    int column = cvFloor(share);
    share -= static_cast<float>(column);
    if (column < 0) {
      column = 0;
      share = 0.0F;
    }
    if (column >= small.cols - 1) {
      column = small.cols - 1;
      share = 0.0F;
    }
    columns_[static_cast<size_t>(x)] = column;
    shares_[static_cast<size_t>(x)] = share;
  }
}

void LinearUpsampler::source_rows(int y, int* upper, int* lower, float* share) const {
  const double scale = 1.0 / (static_cast<double>(full_.height) / small_.rows);
  float at = static_cast<float>((y + 0.5) * scale - 0.5);
  const int row = cvFloor(at);
  *share = at - static_cast<float>(row);
  *upper = std::clamp(row, 0, small_.rows - 1);
  *lower = std::clamp(row + 1, 0, small_.rows - 1);
}

float LinearUpsampler::row_peak(int y) const {
  int upper = 0, lower = 0;
  float share = 0.0F;
  source_rows(y, &upper, &lower, &share);
  return whole_.empty() ? std::max(peaks_[static_cast<size_t>(upper)], peaks_[static_cast<size_t>(lower)]) : 1.0F;
}

LinearUpsampler::Cursor::Cursor(const LinearUpsampler& source) : source_(source) {
  if (!source.whole_.empty()) return;
  const size_t width = static_cast<size_t>(source.full_.width);
  lines_[0].resize(width);
  lines_[1].resize(width);
  out_.resize(width);
}

const float* LinearUpsampler::Cursor::stretched(int sourceRow) {
#pragma clang fp contract(off)
  const size_t slot = static_cast<size_t>(sourceRow & 1);
  float* line = lines_[slot].data();
  if (held_[slot] == sourceRow) return line;
  const float* s = source_.small_.ptr<float>(sourceRow);
  const int last = source_.small_.cols - 1;
  for (int x = 0; x < source_.full_.width; ++x) {
    const int column = source_.columns_[static_cast<size_t>(x)];
    const float share = source_.shares_[static_cast<size_t>(x)];
    line[x] = s[column] * (1.0F - share) + s[std::min(column + 1, last)] * share;
  }
  held_[slot] = sourceRow;
  return line;
}

const float* LinearUpsampler::Cursor::row(int y) {
  if (!source_.whole_.empty()) return source_.whole_.ptr<float>(y);
  int upper = 0, lower = 0;
  float share = 0.0F;
  source_.source_rows(y, &upper, &lower, &share);
  const float* a = stretched(upper);
  const float* b = stretched(lower);
  const float keep = 1.0F - share;
  for (int x = 0; x < source_.full_.width; ++x) out_[static_cast<size_t>(x)] = a[x] * keep + b[x] * share;
  return out_.data();
}

bool find_shadow(const cv::Mat& shading, const cv::Size& full, ResidualSurvey* survey) {
  const cv::Size small = scaled_size(full, kSurveyLongSide);
  cv::Mat sh;
  cv::resize(shading, sh, small, 0, 0, cv::INTER_LINEAR);
  std::vector<cv::Mat> sc;
  cv::split(sh, sc);
  cv::Mat rel = (sc[0] + sc[1] + sc[2]) / 3.0;
  const double lit = std::max(percentile(rel, 90.0), 1e-3);
  rel /= lit;
  cv::Mat weight = cv::min(cv::max((0.80 - rel) / 0.25, 0.0), 1.0);
  if (cv::countNonZero(weight > 0.5) < 0.002 * weight.total()) return false;
  const cv::Mat litMask = rel > 0.85;
  if (cv::countNonZero(litMask) < 0.05 * litMask.total()) return false;
  survey->weight = weight;
  survey->relativeLight = rel;
  survey->lit = litMask;
  return true;
}

namespace {

void survey_paper(const cv::Mat& bgr, const cv::Mat& paper, ResidualSurvey* survey) {
  const cv::Mat& rel = survey->relativeLight;
  const cv::Mat& litMask = survey->lit;
  const cv::Size small = rel.size();
  cv::Mat weight;
  cv::GaussianBlur(survey->weight, weight, {0, 0}, 4);
  cv::Mat sm;
  area_shrink(paper, sm, small);
  area_shrink(bgr, survey->photo, small);
  std::vector<cv::Mat> ch;
  cv::split(sm, ch);
  const cv::Mat se = cv::getStructuringElement(cv::MORPH_ELLIPSE, {15, 15});
  cv::Mat* bg = survey->background;
  cv::Vec3d& target = survey->target;
  for (int c = 0; c < 3; ++c) {
    cv::Mat m;
    cv::morphologyEx(ch[static_cast<size_t>(c)], m, cv::MORPH_CLOSE, se, cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
    cv::medianBlur(m, m, 7);
    m.convertTo(bg[c], CV_32F);
    cv::GaussianBlur(bg[c], bg[c], {0, 0}, 3);
    std::vector<uchar> v;
    for (int y = 0; y < m.rows; ++y)
      for (int x = 0; x < m.cols; ++x)
        if (litMask.at<uchar>(y, x)) v.push_back(m.at<uchar>(y, x));
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    target[c] = v[v.size() / 2];
  }
  for (int y = 0; y < small.height; ++y)
    for (int x = 0; x < small.width; ++x) {
      double lo = 1e9, hi = 0;
      for (int c = 0; c < 3; ++c) {
        const double r = bg[c].at<float>(y, x) / std::max(target[c], 1.0);
        lo = std::min(lo, r);
        hi = std::max(hi, r);
      }
      const double deep = kDeepShadowRelax * std::clamp((0.45 - rel.at<float>(y, x)) / 0.20, 0.0, 1.0);
      const double chromaOk = std::clamp((0.24 + deep - (hi - lo) / std::max(hi, 1e-3)) / 0.08, 0.0, 1.0);
      const double lumaOk = std::clamp((lo - 0.62 + deep) / 0.12, 0.0, 1.0);
      weight.at<float>(y, x) *= static_cast<float>(chromaOk * lumaOk);
    }
  survey->printed = printed_blocks(survey->photo);
  cv::Mat keep;
  cv::Mat(~survey->printed).convertTo(keep, CV_32F, 1.0 / 255.0);
  cv::multiply(weight, keep, weight);
  cv::GaussianBlur(weight, weight, {0, 0}, 2);
  survey->weight = weight;
}

}  // namespace

void clean_residual(const cv::Mat& bgr, ResidualSurvey survey, std::future<bool>& whitePage, cv::Mat& paper, cv::Mat& reference) {
  cv::Mat paperWork;
  area_shrink(paper, paperWork, scaled_size(paper.size(), kInkLongSide));
  const cv::Mat light = survey.relativeLight;
  std::future<cv::Mat> ink = run_in_background([&] { return ink_mask(paperWork, light); });
  std::future<cv::Mat> faint = run_in_background([&] { return darker_than_around(paperWork); });
  survey_paper(bgr, paper, &survey);
  cv::Mat page = even_out(survey, paper);
  const ErasePlan plan = plan_erasure(survey, whitePage, ink, faint, page);
  reference = paper;
  paper = page;
  parallel_bands(page.rows, [&](int y0, int y1) {
    EraseCursor referenceErase(plan.reference), pageErase(plan.page);
    for (int y = y0; y < y1; ++y) {
      cv::Vec3b* row = page.ptr<cv::Vec3b>(y);
      referenceErase.row(y, page.cols, row, reference.ptr<cv::Vec3b>(y));
      pageErase.row(y, page.cols, row, row);
    }
  });
}

}  // namespace illum_deshadow
