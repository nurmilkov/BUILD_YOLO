#pragma once

#include <vector>

#include "depth_estimator.h"
#include "vision_types.h"


struct FusedObject
{
    int classId = -1;
    std::string className;
    float confidence = 0.0f;

    cv::Rect box;
    cv::Mat mask;

    DepthStatistics normalizedDepth;
    DepthStatistics rawDepth;
};


struct FusionResult
{
    std::vector<FusedObject> objects;

    std::uint64_t detectionFrameId = 0;
    std::uint64_t depthFrameId = 0;

    bool frameIdsMatch = false;
};


class VisionFusion
{
public:
    static FusionResult attachDepth(
        const DetectionResult& detections,
        const IndependentDepthResult& depth);
};