#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "depth_engine.h"
#include "vision_types.h"
#include "yolos/tasks/segmentation.hpp"

class RealtimeVisionPipeline
{
public:
    explicit RealtimeVisionPipeline(const VisionConfig& config);
    ~RealtimeVisionPipeline();

    RealtimeVisionPipeline(const RealtimeVisionPipeline&) = delete;
    RealtimeVisionPipeline& operator=(const RealtimeVisionPipeline&) = delete;

    VisionResult processFrame(const cv::Mat& frameBgr);

private:
    void depthWorkerLoop();

    static cv::Rect toCvRect(
        const yolos::BoundingBox& box,
        const cv::Size& imageSize);

    static std::string classifyDepthZone(float normalizedDepth);

    VisionConfig config_;

    std::unique_ptr<yolos::seg::YOLOSegDetector> yolo_;
    std::unique_ptr<DepthEngine> depth_;

    std::thread depthWorker_;
    std::atomic<bool> stopRequested_{false};

    std::mutex frameMutex_;
    std::condition_variable frameCondition_;
    cv::Mat pendingDepthFrame_;
    bool hasPendingFrame_ = false;

    std::mutex resultMutex_;
    DepthResult latestDepth_;
    bool hasDepthResult_ = false;
};
