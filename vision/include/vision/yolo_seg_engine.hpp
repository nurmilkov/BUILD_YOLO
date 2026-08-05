// vision/include/vision/yolo_seg_engine.hpp
#pragma once

#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <vector>

namespace vision {

struct SegDetection {
    cv::Rect box;
    float    conf{0.0f};
    int      classId{0};
    cv::Mat  mask;
};

class YoloSegEngine {
public:
    explicit YoloSegEngine(const std::string& modelPath, int numThreads = 2, bool useGpu = false);
    ~YoloSegEngine();

    YoloSegEngine(const YoloSegEngine&) = delete;
    YoloSegEngine& operator=(const YoloSegEngine&) = delete;

    [[nodiscard]] bool ok() const noexcept;

    std::vector<SegDetection> segment(const cv::Mat& frame,
                                       float confThreshold = 0.25f,
                                       float iouThreshold  = 0.45f);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool ok_{false};
};

} // namespace vision
