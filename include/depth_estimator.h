#pragma once

#include <cstdint>
#include <memory>

#include <opencv2/core.hpp>

#include "depth_engine.h"
#include "midas_small_engine.h"
#include "vision_types.h"
#include "yolos/tasks/depth.hpp"


struct IndependentDepthResult
{
    /*
     * For YOLO26 Depth, rawDepth contains metric depth in meters.
     *
     * For the older backends, it contains their original depth output.
     */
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
    IndependentDepthResult estimateYolo26(
        const cv::Mat& frameBgr,
        std::uint64_t frameId);

    DepthEstimatorConfig config_;

    std::unique_ptr<DepthEngine>
        depthAnythingEngine_;

    std::unique_ptr<MidasSmallEngine>
        midasEngine_;

    std::unique_ptr<
        yolos::depth::YOLODepthEstimator>
        yolo26DepthEngine_;
};