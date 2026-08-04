#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>


struct ObjectDetectorConfig
{
    std::string modelPath;
    std::string labelsPath;

    bool useGpu = false;

    float confidenceThreshold = 0.35f;
    float iouThreshold = 0.45f;
};


enum class DepthBackend
{
    DepthAnythingV2,
    MidasSmall,
    Yolo26Depth
};
struct DepthEstimatorConfig
{
    std::string modelPath;

    DepthBackend backend =
        DepthBackend::DepthAnythingV2;

    int targetWidth = 518;
    int targetHeight = 518;

    int intraOpThreads = 0;
};

struct DepthStatistics
{
    float minimum = 0.0f;
    float maximum = 0.0f;
    float mean = 0.0f;

    bool valid = false;
};


struct DetectedObject
{
    int classId = -1;
    std::string className;

    float confidence = 0.0f;

    cv::Rect box;
    cv::Mat mask;
};


struct DetectionResult
{
    std::vector<DetectedObject> objects;

    double inferenceTimeMs = 0.0;

    std::uint64_t frameId = 0;
};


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

    // Relative depth normalized within the current frame.
    // Larger values currently mean visually nearer.
    float relativeDepth = 0.0f;

    DepthStatistics depthStatistics;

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