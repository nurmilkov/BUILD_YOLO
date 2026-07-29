#include "realtime_vision_pipeline.h"

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>


RealtimeVisionPipeline::RealtimeVisionPipeline(
    const VisionConfig& config)
    : config_(config)
{
    yolo_ = std::make_unique<yolos::seg::YOLOSegDetector>(
        config_.yoloModelPath,
        config_.labelsPath,
        config_.useGpu);

    const std::wstring depthPath =
        std::filesystem::path(config_.depthModelPath).wstring();

    depth_ = std::make_unique<DepthEngine>(depthPath);

    depthWorker_ = std::thread(
        &RealtimeVisionPipeline::depthWorkerLoop,
        this);
}


RealtimeVisionPipeline::~RealtimeVisionPipeline()
{
    stopRequested_ = true;
    frameCondition_.notify_all();

    if (depthWorker_.joinable())
    {
        depthWorker_.join();
    }
}


void RealtimeVisionPipeline::depthWorkerLoop()
{
    while (!stopRequested_)
    {
        cv::Mat frame;

        {
            std::unique_lock<std::mutex> lock(frameMutex_);

            frameCondition_.wait(
                lock,
                [this]()
                {
                    return stopRequested_ || hasPendingFrame_;
                });

            if (stopRequested_)
            {
                break;
            }

            frame = pendingDepthFrame_.clone();
            hasPendingFrame_ = false;
        }

        if (frame.empty())
        {
            continue;
        }

        DepthResult depthResult = depth_->estimate(frame);

        {
            std::lock_guard<std::mutex> lock(resultMutex_);

            latestDepth_.rawDepth =
                depthResult.rawDepth.clone();

            latestDepth_.normalizedDepth =
                depthResult.normalizedDepth.clone();

            latestDepth_.colorizedDepth =
                depthResult.colorizedDepth.clone();

            latestDepth_.inferenceTimeMs =
                depthResult.inferenceTimeMs;

            hasDepthResult_ = true;
        }
    }
}


cv::Rect RealtimeVisionPipeline::toCvRect(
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


std::string RealtimeVisionPipeline::classifyDepthZone(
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


VisionResult RealtimeVisionPipeline::processFrame(
    const cv::Mat& frameBgr)
{
    if (frameBgr.empty())
    {
        throw std::invalid_argument(
            "RealtimeVisionPipeline received an empty frame");
    }

    VisionResult result;

    const auto totalStart =
        std::chrono::steady_clock::now();

    // Replace any old pending depth frame with the newest frame.
    {
        std::lock_guard<std::mutex> lock(frameMutex_);

        pendingDepthFrame_ = frameBgr.clone();
        hasPendingFrame_ = true;
    }

    frameCondition_.notify_one();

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

    {
        std::lock_guard<std::mutex> lock(resultMutex_);

        if (hasDepthResult_)
        {
            result.rawDepth =
                latestDepth_.rawDepth.clone();

            result.normalizedDepth =
                latestDepth_.normalizedDepth.clone();

            result.colorizedDepth =
                latestDepth_.colorizedDepth.clone();

            result.depthTimeMs =
                latestDepth_.inferenceTimeMs;
        }
    }

    result.annotatedFrame = frameBgr.clone();

    const std::vector<std::string>& classNames =
        yolo_->getClassNames();

    result.objects.reserve(segmentations.size());

    for (const auto& segmentation : segmentations)
    {
        VisionObject object;

        object.classId = segmentation.classId;
        object.confidence = segmentation.conf;

        object.box = toCvRect(
            segmentation.box,
            frameBgr.size());

        if (object.classId >= 0 &&
            static_cast<std::size_t>(object.classId) <
                classNames.size())
        {
            object.className = classNames[object.classId];
        }
        else
        {
            object.className = "unknown";
        }

        if (!segmentation.mask.empty())
        {
            if (segmentation.mask.size() == frameBgr.size())
            {
                object.mask = segmentation.mask.clone();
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
                object.mask.convertTo(
                    object.mask,
                    CV_8UC1);
            }

            cv::threshold(
                object.mask,
                object.mask,
                127,
                255,
                cv::THRESH_BINARY);
        }

        if (!result.normalizedDepth.empty() &&
            !object.mask.empty() &&
            result.normalizedDepth.size() == object.mask.size())
        {
            object.relativeDepth =
                DepthEngine::medianDepthInMask(
                    result.normalizedDepth,
                    object.mask);

            object.depthZone =
                classifyDepthZone(object.relativeDepth);
        }
        else
        {
            object.relativeDepth = 0.0f;
            object.depthZone = "waiting";
        }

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
            cv::Scalar(0, 255, 0),
            2);

        std::ostringstream label;

        label
            << object.className
            << " "
            << std::fixed
            << std::setprecision(2)
            << object.confidence
            << " "
            << object.depthZone;

        cv::putText(
            result.annotatedFrame,
            label.str(),
            cv::Point(
                object.box.x,
                std::max(20, object.box.y - 6)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(0, 255, 0),
            1,
            cv::LINE_AA);

        result.objects.push_back(std::move(object));
    }

    const auto totalEnd =
        std::chrono::steady_clock::now();

    result.totalTimeMs =
        std::chrono::duration<double, std::milli>(
            totalEnd - totalStart).count();

    return result;
}
