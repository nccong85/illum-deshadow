#ifndef ILLUM_SHADOW_RESIDUAL_H
#define ILLUM_SHADOW_RESIDUAL_H

#include <future>
#include <vector>

#include <opencv2/core.hpp>

namespace illum_deshadow {

struct ResidualSurvey {
  cv::Mat photo;
  cv::Mat relativeLight;
  cv::Mat lit;
  cv::Mat weight;
  cv::Mat printed;
  cv::Mat background[3];
  cv::Vec3d target;
};

bool find_shadow(const cv::Mat& shading, const cv::Size& full, ResidualSurvey* survey);

void clean_residual(const cv::Mat& bgr, ResidualSurvey survey, std::future<bool>& whitePage, cv::Mat& paper, cv::Mat& reference);

class LinearUpsampler {
 public:
  LinearUpsampler(const cv::Mat& small, const cv::Size& full);

  class Cursor {
   public:
    explicit Cursor(const LinearUpsampler& source);
    const float* row(int y);

   private:
    const float* stretched(int sourceRow);

    const LinearUpsampler& source_;
    std::vector<float> lines_[2];
    int held_[2] = {-1, -1};
    std::vector<float> out_;
  };

  float row_peak(int y) const;

 private:
  void source_rows(int y, int* upper, int* lower, float* share) const;

  cv::Mat small_;
  cv::Mat whole_;
  cv::Size full_;
  std::vector<int> columns_;
  std::vector<float> shares_;
  std::vector<float> peaks_;
};

void drop_edge_strips(cv::Mat& keep, int band, int minRun);
cv::Mat edge_rules(const cv::Mat& lowest);

}  // namespace illum_deshadow

#endif  // ILLUM_SHADOW_RESIDUAL_H
