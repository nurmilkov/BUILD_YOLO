// vision/source/yolo_seg_engine.cpp
#include "vision/yolo_seg_engine.hpp"
#include "vision/coco_labels.hpp"

#include "yolos/tasks/segmentation.hpp"

namespace vision {

struct YoloSegEngine::Impl {
    yolos::seg::YOLOSegDetector detector;

    Impl(const std::string& modelPath, int numThreads, bool useGpu)
        : detector(modelPath, /*labelsPath=*/std::string{}, useGpu, numThreads) {}
};

YoloSegEngine::YoloSegEngine(const std::string& modelPath, int numThreads, bool useGpu) {
    try {
        impl_ = std::make_unique<Impl>(modelPath, numThreads, useGpu);
        ok_ = true;
    } catch (...) {
        impl_.reset();
        ok_ = false;
    }
}

YoloSegEngine::~YoloSegEngine() = default;

bool YoloSegEngine::ok() const noexcept { return ok_; }

std::vector<SegDetection> YoloSegEngine::segment(const cv::Mat& frame,
                                                  float confThreshold,
                                                  float iouThreshold) {
    std::vector<SegDetection> out;
    if (!ok_ || frame.empty()) {
        return out;
    }
    try {
        std::vector<yolos::seg::Segmentation> raw =
            impl_->detector.segment(frame, confThreshold, iouThreshold);
        out.reserve(raw.size());
        for (const auto& r : raw) {
            SegDetection d;
            d.box     = cv::Rect(r.box.x, r.box.y, r.box.width, r.box.height);
            d.conf    = r.conf;
            d.classId = r.classId;
            d.mask    = r.mask;
            out.push_back(std::move(d));
        }
    } catch (...) {
        out.clear();
    }
    return out;
}

} // namespace vision
