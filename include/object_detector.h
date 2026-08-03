#pragma once

#include <cstdint>
#include <memory>

#include <opencv2/core.hpp>

#include "vision_types.h"
#include "yolos/tasks/segmentation.hpp"


class ObjectDetector
{
public:
    explicit ObjectDetector(
        const ObjectDetectorConfig& config);

    DetectionResult detect(
        const cv::Mat& frameBgr,
        std::uint64_t frameId = 0);

    const ObjectDetectorConfig& config() const noexcept;

private:
    static cv::Rect clampBox(
        const yolos::BoundingBox& box,
        const cv::Size& imageSize);

    static cv::Mat prepareMask(
        const cv::Mat& sourceMask,
        const cv::Size& imageSize);

    ObjectDetectorConfig config_;

    std::unique_ptr<yolos::seg::YOLOSegDetector> detector_;
};