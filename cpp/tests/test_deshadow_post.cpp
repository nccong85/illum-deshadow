#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

#include "area_shrink.h"
#include "background_task.h"
#include "deshadow_internal.h"
#include "illum_deshadow/deshadow_post.h"
#include "shadow_residual.h"
#include "gtest/gtest.h"

namespace {

using illum_deshadow::apply_shading;
using illum_deshadow::paper_gain_small;
using illum_deshadow::percentile;
using illum_deshadow::percentile_u8;
using illum_deshadow::shade_tint_planes;
using illum_deshadow::Stages;

constexpr int kW = 900;
constexpr int kH = 1200;

cv::Mat printed_page() {
  cv::Mat page(kH, kW, CV_8UC3, cv::Scalar(235, 238, 240));
  for (int y = 120; y < kH - 200; y += 48) {
    cv::putText(page, "Hoa don 123456 tong cong", {60, y}, cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(30, 30, 30), 2);
  }
  cv::rectangle(page, {60, kH - 160}, {kW - 60, kH - 100}, cv::Scalar(20, 20, 20), cv::FILLED);
  return page;
}

cv::Mat soft_shading() {
  cv::Mat s(kH, kW, CV_32FC3);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const float d = 0.72F + 0.28F * static_cast<float>(x) / kW;
      s.at<cv::Vec3f>(y, x) = {d, d, d};
    }
  }
  return s;
}

cv::Mat apply(const cv::Mat& page, const cv::Mat& s) {
  cv::Mat f, out;
  page.convertTo(f, CV_32FC3);
  f = f.mul(s);
  f.convertTo(out, CV_8UC3);
  return out;
}

double paper_spread(const cv::Mat& bgr) {
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  std::vector<double> cols;
  for (int x0 = 0; x0 + 100 <= kW; x0 += 100) {
    cv::Mat band = gray(cv::Rect(x0, 0, 100, kH - 220)).clone();
    cols.push_back(percentile(band, 90.0));
  }
  return *std::max_element(cols.begin(), cols.end()) - *std::min_element(cols.begin(), cols.end());
}

cv::Mat low_ink_tinted_page() {
  cv::Mat page(kH, kW, CV_8UC3, cv::Scalar(224, 230, 226));
  page(cv::Rect(0, kH / 2, kW, kH / 10)).setTo(cv::Scalar(202, 207, 203));
  for (int y = 140; y < 260; y += 60) cv::line(page, {80, y}, {kW - 80, y + 6}, cv::Scalar(60, 40, 40), 2);
  return page;
}

cv::Mat flat_shading() {
  return cv::Mat(64, 64, CV_32FC3, cv::Scalar(1.0F, 1.0F, 1.0F));
}

double median_chroma(const cv::Mat& bgr, const cv::Rect& roi) {
  cv::Mat lab;
  cv::cvtColor(bgr(roi), lab, cv::COLOR_BGR2Lab);
  std::vector<double> c;
  for (int y = 0; y < lab.rows; ++y) {
    for (int x = 0; x < lab.cols; ++x) {
      const cv::Vec3b& px = lab.at<cv::Vec3b>(y, x);
      c.push_back(std::hypot(px[1] - 128.0, px[2] - 128.0));
    }
  }
  std::nth_element(c.begin(), c.begin() + static_cast<long>(c.size() / 2), c.end());
  return c[c.size() / 2];
}

cv::Mat smooth_estimate(const cv::Mat& s) {
  cv::Mat small;
  cv::resize(s, small, {256, 256}, 0, 0, cv::INTER_AREA);
  return small;
}

}  // namespace

TEST(DeshadowPost, PercentileMatchesLinearInterpolation) {
  const cv::Mat v(std::vector<float>{5, 1, 4, 2, 3}, true);
  EXPECT_DOUBLE_EQ(percentile(v, 0.0), 1.0);
  EXPECT_DOUBLE_EQ(percentile(v, 50.0), 3.0);
  EXPECT_DOUBLE_EQ(percentile(v, 90.0), 4.6);
  EXPECT_DOUBLE_EQ(percentile(v, 100.0), 5.0);
}

TEST(DeshadowPost, HistogramPercentileMatchesTheSortedOne) {
  cv::Mat v(37, 53, CV_8UC1);
  cv::RNG(7).fill(v, cv::RNG::UNIFORM, 0, 256);
  cv::Mat f;
  v.convertTo(f, CV_32F);
  for (double q : {0.0, 1.0, 37.5, 50.0, 90.0, 99.5, 100.0}) {
    EXPECT_NEAR(percentile_u8(v, q), percentile(f, q), 1e-9) << q;
  }
}

TEST(DeshadowPost, ShadingDivideFlattensPaper) {
  const cv::Mat page = printed_page();
  const cv::Mat s = soft_shading();
  const cv::Mat shot = apply(page, s);
  const cv::Mat out = apply_shading(shot, smooth_estimate(s), Stages{false, false});
  EXPECT_GT(paper_spread(shot), 40.0);
  EXPECT_LT(paper_spread(out), 4.0);
}

TEST(DeshadowPost, PaperFlattenRemovesResidualTheModelLeft) {
  const cv::Mat page = printed_page();
  const cv::Mat s = soft_shading();
  const cv::Mat shot = apply(page, s);
  cv::Mat partial = smooth_estimate(s);
  partial.convertTo(partial, -1, 0.5, 0.5);
  const cv::Mat raw = apply_shading(shot, partial, Stages{false, false});
  const cv::Mat fixed = apply_shading(shot, partial, Stages{false, true});
  EXPECT_GT(paper_spread(raw), 15.0);
  EXPECT_LT(paper_spread(fixed), paper_spread(raw) * 0.4);
}

TEST(DeshadowPost, PaperGainNeverDarkensAndKeepsDarkBlocks) {
  cv::Mat top(kH, kW, CV_8UC1, cv::Scalar(200));
  cv::rectangle(top, {0, 0}, {kW / 3, kH}, cv::Scalar(180), cv::FILLED);
  cv::rectangle(top, {kW / 2, kH / 2}, {kW - 50, kH / 2 + 200}, cv::Scalar(40), cv::FILLED);
  cv::Mat g;
  cv::resize(paper_gain_small(top), g, top.size(), 0, 0, cv::INTER_LINEAR);
  double mn = 0.0, mx = 0.0;
  cv::minMaxLoc(g, &mn, &mx);
  EXPECT_GE(mn, 1.0 - 1e-6);
  EXPECT_LE(mx, 1.15 + 1e-6);
  EXPECT_GT(g.at<float>(kH / 2, kW / 6), 1.08F);
  EXPECT_NEAR(g.at<float>(kH / 2 + 100, kW / 2 + 200), 1.0F, 0.02F);
}

TEST(DeshadowPost, OutputKeepsSizeAndTextContrast) {
  const cv::Mat page = printed_page();
  const cv::Mat s = soft_shading();
  const cv::Mat out = apply_shading(apply(page, s), smooth_estimate(s));
  ASSERT_EQ(out.size(), page.size());
  ASSERT_EQ(out.type(), CV_8UC3);
  cv::Mat gray;
  cv::cvtColor(out, gray, cv::COLOR_BGR2GRAY);
  EXPECT_LT(percentile(gray, 2.0), 60.0);
  EXPECT_GT(percentile(gray, 60.0), 230.0);
}

TEST(DeshadowPost, OutputDoesNotDependOnThreadCount) {
  const cv::Mat page = printed_page();
  cv::Mat s = soft_shading();
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) s.at<cv::Vec3f>(y, x)[0] *= 0.9F - 0.2F * static_cast<float>(y) / kH;
  }
  const cv::Mat shaded = apply(page, s);
  const int saved = cv::getNumThreads();
  cv::setNumThreads(1);
  const cv::Mat serial = apply_shading(shaded, smooth_estimate(s));
  cv::setNumThreads(4);
  const cv::Mat parallel = apply_shading(shaded, smooth_estimate(s));
  cv::setNumThreads(saved);
  cv::Mat diff;
  cv::absdiff(serial, parallel, diff);
  EXPECT_EQ(cv::countNonZero(diff.reshape(1)), 0);
}

TEST(DeshadowPost, ShadowTintCorrectionNeverExceedsWhatThePaperShows) {
  constexpr int w = 800;
  constexpr int h = 600;
  constexpr int darkFrom = 600;
  cv::Mat shading(h, w, CV_32FC3);
  cv::Mat lab(h, w, CV_32FC3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const bool dark = x >= darkFrom;
      const float sv = dark ? 0.25F : 1.0F - 0.25F * static_cast<float>(x) / darkFrom;
      shading.at<cv::Vec3f>(y, x) = {sv, sv, sv};
      const float tint = dark ? 0.0F : -40.0F * std::log(sv);
      lab.at<cv::Vec3f>(y, x) = dark ? cv::Vec3f(30.0F, 50.0F, 35.0F) : cv::Vec3f(92.0F, 0.0F, tint);
    }
  }
  cv::Mat bgrF, bgr;
  cv::cvtColor(lab, bgrF, cv::COLOR_Lab2BGR);
  bgrF.convertTo(bgr, CV_8UC3, 255.0);
  cv::Mat da, db;
  ASSERT_TRUE(shade_tint_planes(bgr, shading, &da, &db));
  cv::Mat amp;
  cv::magnitude(da, db, amp);
  const int split = amp.cols * darkFrom / w;
  const int guard = 4;
  double paperMax = 0.0;
  double darkMax = 0.0;
  cv::minMaxLoc(amp(cv::Rect(0, 0, split - guard, amp.rows)), nullptr, &paperMax);
  cv::minMaxLoc(amp(cv::Rect(split + guard, 0, amp.cols - split - guard, amp.rows)), nullptr, &darkMax);
  EXPECT_GT(paperMax, 3.0);
  EXPECT_LE(darkMax, paperMax * 1.25);
}

namespace {

cv::Mat cast_shadow_shading(const cv::Size& size) {
  cv::Mat s(size, CV_32FC3, cv::Scalar::all(1.0));
  const bool wide = size.width >= size.height;
  const cv::Rect dark = wide ? cv::Rect(size.width / 4, 0, size.width / 3, size.height)
                             : cv::Rect(0, size.height / 4, size.width, size.height / 3);
  s(dark).setTo(cv::Scalar::all(0.45));
  return s;
}

cv::Mat run_with_residual(const cv::Mat& photo, const cv::Mat& shading, bool whitePage, int* asked = nullptr) {
  Stages stages;
  stages.isWhitePage = [=](cv::Mat&) {
    if (asked) ++*asked;
    return whitePage;
  };
  return apply_shading(photo, smooth_estimate(shading), stages);
}

}  // namespace

TEST(AreaShrink, MatchesResizeInterArea) {
  cv::RNG rng(20261226);
  for (int i = 0; i < 120; ++i) {
    const int channels = i % 2 == 0 ? 1 : 3;
    const cv::Size from(rng.uniform(1, 900), rng.uniform(1, 900));
    const cv::Size to = i % 5 == 0 ? cv::Size(std::max(1, from.width / 4), std::max(1, from.height / 4))
                                   : cv::Size(rng.uniform(1, from.width + 1), rng.uniform(1, from.height + 1));
    cv::Mat image(from, CV_8UC(channels));
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    cv::Mat expected, actual;
    cv::resize(image, expected, to, 0, 0, cv::INTER_AREA);
    illum_deshadow::area_shrink(image, actual, to);
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_EQ(actual.type(), expected.type());
    EXPECT_EQ(cv::norm(actual, expected, cv::NORM_INF), 0.0) << from << " -> " << to << " x" << channels;
  }
}

TEST(BackgroundTask, HandsBackTheResultAndTheException) {
  EXPECT_EQ(illum_deshadow::run_in_background([] { return 7; }).get(), 7);
  std::future<int> failing = illum_deshadow::run_in_background([]() -> int { throw cv::Exception(); });
  EXPECT_THROW(failing.get(), cv::Exception);
}

TEST(ShadowResidual, UpsamplerMatchesResize) {
  cv::RNG rng(7);
  const int cases[][4] = {{320, 239, 2991, 2526}, {240, 320, 1956, 2604}, {1600, 1050, 4000, 2623}, {999, 1600, 2497, 4000},
                          {320, 12, 2000, 75},    {320, 240, 160, 120},   {1, 320, 9, 2000},        {320, 1, 2000, 9}};
  for (const auto& c : cases) {
    cv::Mat small(c[1], c[0], CV_32F), expected;
    rng.fill(small, cv::RNG::UNIFORM, 0.0, 1.0);
    const cv::Size full(c[2], c[3]);
    cv::resize(small, expected, full, 0, 0, cv::INTER_LINEAR);
    const illum_deshadow::LinearUpsampler up(small, full);
    illum_deshadow::LinearUpsampler::Cursor cursor(up);
    double worst = 0.0;
    int belowPeak = 0;
    for (int y = 0; y < full.height; ++y) {
      const float* row = cursor.row(y);
      for (int x = 0; x < full.width; ++x) {
        worst = std::max(worst, static_cast<double>(std::abs(row[x] - expected.at<float>(y, x))));
        if (row[x] > up.row_peak(y) + 1e-6F) ++belowPeak;
      }
    }
    EXPECT_LE(worst, 1.2e-7) << full;
    EXPECT_EQ(belowPeak, 0) << full;
  }
}

TEST(ShadowResidual, CleansAPrintedPageAndKeepsItsText) {
  const cv::Mat page = printed_page();
  const cv::Mat shading = cast_shadow_shading(page.size());
  int asked = 0;
  const cv::Mat out = run_with_residual(apply(page, shading), shading, true, &asked);
  ASSERT_EQ(out.size(), page.size());
  EXPECT_EQ(asked, 1);
  cv::Mat gray, ink, original;
  cv::cvtColor(out, gray, cv::COLOR_BGR2GRAY);
  cv::cvtColor(page, original, cv::COLOR_BGR2GRAY);
  ink = original < 60;
  EXPECT_LT(cv::mean(gray, ink)[0], 90.0);
  cv::Mat paper;
  cv::erode(original > 200, paper, cv::Mat::ones(15, 15, CV_8U));
  cv::Mat mean, deviation;
  cv::meanStdDev(gray, mean, deviation, paper);
  EXPECT_GT(mean.at<double>(0), 235.0);
}

TEST(ShadowResidual, NarrowPagesStayInBounds) {
  for (const cv::Size size : {cv::Size(2000, 15), cv::Size(15, 2000), cv::Size(2000, 40), cv::Size(40, 2000), cv::Size(1200, 90)}) {
    cv::Mat page(size, CV_8UC3, cv::Scalar(235, 238, 240));
    cv::rectangle(page, {size.width / 3, size.height / 3}, {size.width / 2, size.height / 2}, cv::Scalar(20, 20, 20), cv::FILLED);
    const cv::Mat shading = cast_shadow_shading(size);
    int asked = 0;
    const cv::Mat out = run_with_residual(apply(page, shading), shading, false, &asked);
    EXPECT_EQ(out.size(), size);
    EXPECT_EQ(asked, 1) << size;
  }
}

TEST(ShadowResidual, EdgeHelpersAcceptMasksNarrowerThanTheirBand) {
  for (const cv::Size size : {cv::Size(1600, 12), cv::Size(12, 1600), cv::Size(1600, 3), cv::Size(1, 1)}) {
    cv::Mat keep(size, CV_8U, cv::Scalar(255));
    illum_deshadow::drop_edge_strips(keep, 20, 60);
    EXPECT_EQ(keep.size(), size);
    EXPECT_EQ(illum_deshadow::edge_rules(cv::Mat(size, CV_32F, cv::Scalar(0.3))).size(), size);
  }
}

TEST(ShadowResidual, OutputDoesNotDependOnThreadCount) {
  const cv::Mat page = printed_page();
  const cv::Mat shading = cast_shadow_shading(page.size());
  const cv::Mat photo = apply(page, shading);
  const int before = cv::getNumThreads();
  cv::setNumThreads(1);
  const cv::Mat one = run_with_residual(photo, shading, false);
  cv::setNumThreads(8);
  const cv::Mat many = run_with_residual(photo, shading, false);
  cv::setNumThreads(before);
  EXPECT_EQ(cv::norm(one, many, cv::NORM_INF), 0.0);
}

TEST(DeshadowPost, ALowInkPageKeepsItsPaperTextureAndTintFaint) {
  const cv::Mat out = apply_shading(low_ink_tinted_page(), flat_shading(), Stages{false, false});
  const cv::Rect crease(0, kH / 2 + 10, kW, kH / 10 - 20);
  const cv::Rect paper(0, kH - 300, kW, 200);
  cv::Mat gray;
  cv::cvtColor(out, gray, cv::COLOR_BGR2GRAY);
  EXPECT_GT(cv::mean(gray(crease))[0], 170.0);
  EXPECT_LT(median_chroma(out, paper), 8.0);
}
