#include "vision_pipeline.h"

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>


VisionPipeline::VisionPipeline(const VisionConfig& config)
    : config_(config)
{
    if (config_.yoloModelPath.empty())
    {
        throw std::invalid_argument("YOLO model path is empty");
    }

    if (config_.depthModelPath.empty())
    {
        throw std::invalid_argument("Depth model path is empty");
    }

    if (config_.labelsPath.empty())
    {
        throw std::invalid_argument("Labels path is empty");
    }

    yolo_ = std::make_unique<yolos::seg::YOLOSegDetector>(
        config_.yoloModelPath,
        config_.labelsPath,
        config_.useGpu);

    const std::wstring depthPath =
        std::filesystem::path(config_.depthModelPath).wstring();

    depth_ = std::make_unique<DepthEngine>(depthPath);
}


std::string VisionPipeline::classifyDepthZone(
    float normalizedDepth)
{
    if (normalizedDepth >= 0.66f)
    {
        return "near";
    }

    if (normalizedDepth >= 0.33f)
    {
        return "medium";
    }

    return "far";
}


cv::Rect VisionPipeline::toCvRect(
    const yolos::BoundingBox& box,
    const cv::Size& imageSize)
{
    const cv::Rect imageBounds(
        0,
        0,
        imageSize.width,
        imageSize.height);

    const cv::Rect result(
        box.x,
        box.y,
        box.width,
        box.height);

    return result & imageBounds;
}


VisionResult VisionPipeline::processFrame(
    const cv::Mat& frameBgr)
{
    if (frameBgr.empty())
    {
        throw std::invalid_argument(
            "VisionPipeline received an empty frame");
    }

    VisionResult result;

    const auto totalStart =
        std::chrono::steady_clock::now();

    const auto yoloStart =
        std::chrono::steady_clock::now();

    const std::vector<yolos::seg::Segmentation> segmentations =
        yolo_->segment(
            frameBgr,
            config_.confidenceThreshold,
            config_.iouThreshold);

    const auto yoloEnd =
        std::chrono::steady_clock::now();

    result.yoloTimeMs =
        std::chrono::duration<double, std::milli>(
            yoloEnd - yoloStart).count();

    DepthResult depthResult =
        depth_->estimate(frameBgr);

    result.depthTimeMs =
        depthResult.inferenceTimeMs;

    result.rawDepth =
        depthResult.rawDepth.clone();

    result.normalizedDepth =
        depthResult.normalizedDepth.clone();

    result.colorizedDepth =
        depthResult.colorizedDepth.clone();

    result.annotatedFrame =
        frameBgr.clone();

    const std::vector<std::string>& classNames =
        yolo_->getClassNames();

    result.objects.reserve(segmentations.size());

    for (const auto& segmentation : segmentations)
    {
        VisionObject object;

        object.classId =
            segmentation.classId;

        object.confidence =
            segmentation.conf;

        object.box =
            toCvRect(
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
            object.className =
                "unknown";
        }

        if (!segmentation.mask.empty())
        {
            if (segmentation.mask.size() ==
                frameBgr.size())
            {
                object.mask =
                    segmentation.mask.clone();
            }
            else
            {
                cv::resize(
                    segmentation.mask,
                    object.mask,
                    frameBgr.size(),
                    0.0,
                    0.0,
                    cv::INTER_NEAREST);
            }

            if (object.mask.type() != CV_8UC1)
            {
                cv::Mat convertedMask;

                object.mask.convertTo(
                    convertedMask,
                    CV_8UC1);

                object.mask =
                    convertedMask;
            }

            cv::threshold(
                object.mask,
                object.mask,
                127,
                255,
                cv::THRESH_BINARY);

            object.relativeDepth =
                DepthEngine::medianDepthInMask(
                    result.normalizedDepth,
                    object.mask);
        }
        else if (object.box.area() > 0)
        {
            cv::Mat boxMask =
                cv::Mat::zeros(
                    frameBgr.size(),
                    CV_8UC1);

            boxMask(object.box).setTo(255);

            object.relativeDepth =
                DepthEngine::medianDepthInMask(
                    result.normalizedDepth,
                    boxMask);
        }

        object.depthZone =
            classifyDepthZone(
                object.relativeDepth);

        const cv::Scalar color(0, 255, 0);

        if (!object.mask.empty())
        {
            cv::Mat overlay =
                result.annotatedFrame.clone();

            overlay.setTo(
                cv::Scalar(0, 180, 255),
                object.mask);

            cv::addWeighted(
                overlay,
                0.35,
                result.annotatedFrame,
                0.65,
                0.0,
                result.annotatedFrame);
        }

        cv::rectangle(
            result.annotatedFrame,
            object.box,
            color,
            2);

        std::ostringstream label;

        label
            << object.className
            << " "
            << std::fixed
            << std::setprecision(2)
            << object.confidence
            << " depth="
            << object.relativeDepth
            << " "
            << object.depthZone;

        const int textY =
            std::max(20, object.box.y - 6);

        cv::putText(
            result.annotatedFrame,
            label.str(),
            cv::Point(object.box.x, textY),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv::LINE_AA);

        result.objects.push_back(
            std::move(object));
    }

    const auto totalEnd =
        std::chrono::steady_clock::now();

    result.totalTimeMs =
        std::chrono::duration<double, std::milli>(
            totalEnd - totalStart).count();

    return result;
}
