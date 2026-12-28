#include <limits>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "gtest/gtest.h"
#include "illum_deshadow/pipeline.h"

using illum_deshadow::divide_by_shading;
using illum_deshadow::is_white_paper;
using illum_deshadow::remove_shadow;
using illum_deshadow::ShadingModel;

TEST(Pipeline, DivideRestoresAShadedPage) {
  const cv::Mat page(300, 200, CV_8UC3, cv::Scalar(100, 110, 120));
  const cv::Mat shading(256, 256, CV_32FC3, cv::Scalar(0.5F, 0.5F, 0.5F));
  const cv::Mat out = divide_by_shading(page, shading);
  EXPECT_EQ(cv::norm(out, cv::Mat(300, 200, CV_8UC3, cv::Scalar(200, 220, 240)), cv::NORM_INF), 0.0);
}

TEST(Pipeline, DivideInBandsMatchesAWholePageDivide) {
  cv::RNG rng(11);
  for (const cv::Size size : {cv::Size(1, 1), cv::Size(1, 700), cv::Size(120, 90), cv::Size(1501, 1999)}) {
    cv::Mat page(size, CV_8UC3), shading(256, 256, CV_32FC3), light, expected;
    rng.fill(page, cv::RNG::UNIFORM, 0, 256);
    rng.fill(shading, cv::RNG::UNIFORM, 0.0, 1.2);
    cv::resize(shading, light, size, 0, 0, cv::INTER_LINEAR);
    cv::max(light, cv::Scalar::all(0.05F), light);
    page.convertTo(expected, CV_32FC3);
    cv::divide(expected, light, expected);
    expected.convertTo(expected, CV_8UC3);
    EXPECT_LE(cv::norm(divide_by_shading(page, shading), expected, cv::NORM_INF), 1.0) << size;
  }
}

TEST(Pipeline, RefusesAShadingMapThatIsEmptyOrNotFinite) {
  const cv::Mat page(300, 200, CV_8UC3, cv::Scalar(100, 110, 120));
  EXPECT_THROW(remove_shadow(page, cv::Mat()), cv::Exception);
  EXPECT_THROW(divide_by_shading(page, cv::Mat()), cv::Exception);
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    cv::Mat shading(256, 256, CV_32FC3, cv::Scalar(0.5F, 0.5F, 0.5F));
    shading.at<cv::Vec3f>(40, 50)[1] = bad;
    EXPECT_THROW(remove_shadow(page, shading), cv::Exception);
    EXPECT_THROW(divide_by_shading(page, shading), cv::Exception);
  }
}

TEST(Pipeline, WhitePaperRuleSeparatesWhiteFromGreenAndPink) {
  EXPECT_TRUE(is_white_paper(cv::Mat(400, 300, CV_8UC3, cv::Scalar(235, 238, 240))));
  EXPECT_FALSE(is_white_paper(cv::Mat(400, 300, CV_8UC3, cv::Scalar(170, 230, 170))));
  EXPECT_FALSE(is_white_paper(cv::Mat(400, 300, CV_8UC3, cv::Scalar(200, 170, 240))));
}

TEST(Pipeline, ModelReturnsAThreeChannelShadingMap) {
  ShadingModel model(ILLUM_MODEL_PATH);
  const cv::Mat s = model.predict(cv::Mat(600, 400, CV_8UC3, cv::Scalar(180, 185, 190)));
  ASSERT_EQ(s.size(), cv::Size(256, 256));
  ASSERT_EQ(s.type(), CV_32FC3);
  EXPECT_TRUE(cv::checkRange(s, true, nullptr, 0.0, 2.0));
}
