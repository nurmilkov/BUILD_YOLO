#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

struct VisionConfig
{
    std::string yoloModelPath;
    std::string depthModelPath;
    std::string labelsPath;

    bool useGpu = false;

    float confidenceThreshold = 0.35f;
    float iouThreshold = 0.45f;
};

struct VisionObject
{
    int classId = -1;
    std::string className;
    float confidence = 0.0f;

    cv::Rect box;
    cv::Mat mask;

    // Relative value normalized within the current frame.
    // Larger values mean the object is visually nearer.
    float relativeDepth = 0.0f;

    std::string depthZone;
};

struct VisionResult
{
    std::vector<VisionObject> objects;

    cv::Mat rawDepth;
    cv::Mat normalizedDepth;
    cv::Mat colorizedDepth;
    cv::Mat annotatedFrame;

    double yoloTimeMs = 0.0;
    double depthTimeMs = 0.0;
    double totalTimeMs = 0.0;
};
