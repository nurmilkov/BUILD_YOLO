// vision/source/yolo_depth_engine.cpp
#include "vision/yolo_depth_engine.hpp"

#include "yolos/tasks/depth.hpp"

namespace vision {

struct YoloDepthEngine::Impl {
    yolos::depth::YOLODepthEstimator estimator;

    Impl(const std::string& modelPath, int numThreads, bool useGpu)
        : estimator(modelPath, useGpu, numThreads) {}
};

YoloDepthEngine::YoloDepthEngine(const std::string& modelPath, int numThreads, bool useGpu) {
    try {
        impl_ = std::make_unique<Impl>(modelPath, numThreads, useGpu);
        ok_ = true;
    } catch (...) {
        impl_.reset();
        ok_ = false;
    }
}

YoloDepthEngine::~YoloDepthEngine() = default;

bool YoloDepthEngine::ok() const noexcept { return ok_; }

cv::Mat YoloDepthEngine::estimate(const cv::Mat& frame) {
    if (!ok_ || frame.empty()) {
        return cv::Mat();
    }
    try {
        return impl_->estimator.estimate(frame);
    } catch (...) {
        return cv::Mat();
    }
}

} // namespace vision
