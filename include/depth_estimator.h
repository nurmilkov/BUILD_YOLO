#pragma once
#include "midas_small_engine.h"
#include <cstdint>
#include <memory>

#include <opencv2/core.hpp>

#include "depth_engine.h"
#include "vision_types.h"


struct IndependentDepthResult
{
    cv::Mat rawDepth;
    cv::Mat normalizedDepth;
    cv::Mat colorizedDepth;

    double inferenceTimeMs = 0.0;
    std::uint64_t frameId = 0;
};


class DepthEstimator
{
public:
    explicit DepthEstimator(
        const DepthEstimatorConfig& config);

    IndependentDepthResult estimate(
        const cv::Mat& frameBgr,
        std::uint64_t frameId = 0);

    static DepthStatistics statisticsInMask(
        const cv::Mat& depthMap,
        const cv::Mat& mask);

    const DepthEstimatorConfig& config() const noexcept;

private:
    DepthEstimatorConfig config_;
    std::unique_ptr<DepthEngine> depthAnythingEngine_;
std::unique_ptr<MidasSmallEngine> midasEngine_;
};