#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "depth_engine.h"
#include "vision_types.h"
#include "yolos/tasks/segmentation.hpp"

class VisionPipeline
{
public:
    explicit VisionPipeline(const VisionConfig& config);

    VisionResult processFrame(const cv::Mat& frameBgr);

private:
    static std::string classifyDepthZone(float normalizedDepth);

    static cv::Rect toCvRect(
        const yolos::BoundingBox& box,
        const cv::Size& imageSize);

    VisionConfig config_;

    std::unique_ptr<yolos::seg::YOLOSegDetector> yolo_;
    std::unique_ptr<DepthEngine> depth_;
};
