// vision/include/vision/yolo_depth_engine.hpp
#pragma once

#include <opencv2/core.hpp>
#include <memory>
#include <string>

namespace vision {

class YoloDepthEngine {
public:
    explicit YoloDepthEngine(const std::string& modelPath, int numThreads = 2, bool useGpu = false);
    ~YoloDepthEngine();

    YoloDepthEngine(const YoloDepthEngine&) = delete;
    YoloDepthEngine& operator=(const YoloDepthEngine&) = delete;

    [[nodiscard]] bool ok() const noexcept;

    /// CV_32FC1 metric depth in meters, sized to the input frame. Empty on failure.
    cv::Mat estimate(const cv::Mat& frame);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool ok_{false};
};

} // namespace vision
