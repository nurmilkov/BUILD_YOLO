#include "object_detector.h"

#include <chrono>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>


ObjectDetector::ObjectDetector(
    const ObjectDetectorConfig& config)
    : config_(config)
{
    if (config_.modelPath.empty())
    {
        throw std::invalid_argument(
            "ObjectDetector model path is empty");
    }

    if (config_.labelsPath.empty())
    {
        throw std::invalid_argument(
            "ObjectDetector labels path is empty");
    }

    detector_ =
        std::make_unique<yolos::seg::YOLOSegDetector>(
            config_.modelPath,
            config_.labelsPath,
            config_.useGpu);
}


DetectionResult ObjectDetector::detect(
    const cv::Mat& frameBgr,
    std::uint64_t frameId)
{
    if (frameBgr.empty())
    {
        throw std::invalid_argument(
            "ObjectDetector received an empty frame");
    }

    const auto start =
        std::chrono::steady_clock::now();

    const std::vector<yolos::seg::Segmentation> segmentations =
        detector_->segment(
            frameBgr,
            config_.confidenceThreshold,
            config_.iouThreshold);

    const auto end =
        std::chrono::steady_clock::now();

    DetectionResult result;

    result.frameId = frameId;

    result.inferenceTimeMs =
        std::chrono::duration<double, std::milli>(
            end - start).count();

    const std::vector<std::string>& classNames =
        detector_->getClassNames();

    result.objects.reserve(segmentations.size());

    for (const auto& segmentation : segmentations)
    {
        DetectedObject object;

        object.classId = segmentation.classId;
        object.confidence = segmentation.conf;

        object.box = clampBox(
            segmentation.box,
            frameBgr.size());

        if (object.classId >= 0 &&
            static_cast<std::size_t>(object.classId) <
                classNames.size())
        {
            object.className =
                classNames[object.classId];
        }
        else
        {
            object.className = "unknown";
        }

        object.mask = prepareMask(
            segmentation.mask,
            frameBgr.size());

        result.objects.push_back(
            std::move(object));
    }

    return result;
}


const ObjectDetectorConfig&
ObjectDetector::config() const noexcept
{
    return config_;
}


cv::Rect ObjectDetector::clampBox(
    const yolos::BoundingBox& box,
    const cv::Size& imageSize)
{
    const cv::Rect imageBounds(
        0,
        0,
        imageSize.width,
        imageSize.height);

    const cv::Rect boxRect(
        box.x,
        box.y,
        box.width,
        box.height);

    return boxRect & imageBounds;
}


cv::Mat ObjectDetector::prepareMask(
    const cv::Mat& sourceMask,
    const cv::Size& imageSize)
{
    if (sourceMask.empty())
    {
        return {};
    }

    cv::Mat mask;

    if (sourceMask.size() == imageSize)
    {
        /*
         * cv::Mat assignment is shallow and reference-counted.
         * No full pixel copy occurs here.
         */
        mask = sourceMask;
    }
    else
    {
        cv::resize(
            sourceMask,
            mask,
            imageSize,
            0.0,
            0.0,
            cv::INTER_NEAREST);
    }

    if (mask.type() != CV_8UC1)
    {
        cv::Mat converted;

        mask.convertTo(
            converted,
            CV_8UC1);

        mask = std::move(converted);
    }

    cv::threshold(
        mask,
        mask,
        127,
        255,
        cv::THRESH_BINARY);

    return mask;
}