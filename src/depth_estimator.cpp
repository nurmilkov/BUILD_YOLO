#include "depth_estimator.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <opencv2/imgproc.hpp>




DepthEstimator::DepthEstimator(
    const DepthEstimatorConfig& config)
    : config_(config)
{
    if (config_.modelPath.empty())
    {
        throw std::invalid_argument(
            "DepthEstimator model path is empty");
    }

    const std::wstring modelPath =
        std::filesystem::path(
            config_.modelPath).wstring();

    switch (config_.backend)
    {
        case DepthBackend::DepthAnythingV2:
            depthAnythingEngine_ =
                std::make_unique<DepthEngine>(
                    modelPath);
            break;

        case DepthBackend::MidasSmall:
            midasEngine_ =
                std::make_unique<MidasSmallEngine>(
                    modelPath,
                    config_.intraOpThreads);
            break;
case DepthBackend::Yolo26Depth:
    yolo26DepthEngine_ =
        std::make_unique<
            yolos::depth::YOLODepthEstimator>(
                config_.modelPath,
                false);
    break;
        default:
            throw std::invalid_argument(
                "Unsupported depth backend");
    }
}

IndependentDepthResult DepthEstimator::estimate(
    const cv::Mat& frameBgr,
    std::uint64_t frameId)
{
    if (frameBgr.empty())
    {
        throw std::invalid_argument(
            "DepthEstimator received an empty frame");
    }

    DepthResult engineResult;

switch (config_.backend)
{
    case DepthBackend::DepthAnythingV2:
        engineResult =
            depthAnythingEngine_->estimate(
                frameBgr);
        break;

    case DepthBackend::MidasSmall:
        engineResult =
            midasEngine_->estimate(
                frameBgr);
        break;

    case DepthBackend::Yolo26Depth:
        return estimateYolo26(
            frameBgr,
            frameId);

    default:
        throw std::runtime_error(
            "DepthEstimator has no valid backend");
}
    IndependentDepthResult result;

    /*
     * cv::Mat assignments are shallow and reference-counted.
     * The image buffers are not cloned here.
     */
    result.rawDepth =
        std::move(engineResult.rawDepth);

    result.normalizedDepth =
        std::move(engineResult.normalizedDepth);

    result.colorizedDepth =
        std::move(engineResult.colorizedDepth);

    result.inferenceTimeMs =
        engineResult.inferenceTimeMs;

    result.frameId = frameId;

    return result;
}

IndependentDepthResult
DepthEstimator::estimateYolo26(
    const cv::Mat& frameBgr,
    std::uint64_t frameId)
{
    const auto start =
        std::chrono::steady_clock::now();

    cv::Mat metricDepth =
        yolo26DepthEngine_->estimate(
            frameBgr);

    const auto end =
        std::chrono::steady_clock::now();

    if (metricDepth.empty())
    {
        throw std::runtime_error(
            "YOLO26 Depth returned an empty depth map");
    }

    IndependentDepthResult result;

    result.rawDepth =
        std::move(metricDepth);

    cv::normalize(
        result.rawDepth,
        result.normalizedDepth,
        0.0,
        1.0,
        cv::NORM_MINMAX,
        CV_32FC1);

    cv::Mat depth8Bit;

    result.normalizedDepth.convertTo(
        depth8Bit,
        CV_8UC1,
        255.0);

    cv::Mat invertedDepth =
        cv::Scalar::all(255) - depth8Bit;

    cv::applyColorMap(
        invertedDepth,
        result.colorizedDepth,
        cv::COLORMAP_TURBO);

    result.inferenceTimeMs =
        std::chrono::duration<double, std::milli>(
            end - start).count();

    result.frameId = frameId;

    return result;
}

DepthStatistics DepthEstimator::statisticsInMask(
    const cv::Mat& depthMap,
    const cv::Mat& mask)
{
    DepthStatistics statistics;

    if (depthMap.empty() || mask.empty())
    {
        return statistics;
    }

    if (depthMap.type() != CV_32FC1)
    {
        throw std::invalid_argument(
            "Depth map must have type CV_32FC1");
    }

    if (mask.type() != CV_8UC1)
    {
        throw std::invalid_argument(
            "Mask must have type CV_8UC1");
    }

    if (depthMap.size() != mask.size())
    {
        throw std::invalid_argument(
            "Depth map and mask dimensions do not match");
    }

    float minimum =
        std::numeric_limits<float>::max();

    float maximum =
        std::numeric_limits<float>::lowest();

    double sum = 0.0;
    std::uint64_t count = 0;

    for (int y = 0; y < depthMap.rows; ++y)
    {
        const float* depthRow =
            depthMap.ptr<float>(y);

        const unsigned char* maskRow =
            mask.ptr<unsigned char>(y);

        for (int x = 0; x < depthMap.cols; ++x)
        {
            if (maskRow[x] == 0)
            {
                continue;
            }

            const float value = depthRow[x];

            if (!std::isfinite(value))
            {
                continue;
            }

            minimum = std::min(minimum, value);
            maximum = std::max(maximum, value);

            sum += value;
            ++count;
        }
    }

    if (count == 0)
    {
        return statistics;
    }

    statistics.minimum = minimum;
    statistics.maximum = maximum;
    statistics.mean =
        static_cast<float>(
            sum / static_cast<double>(count));

    statistics.valid = true;

    return statistics;
}


const DepthEstimatorConfig&
DepthEstimator::config() const noexcept
{
    return config_;
}