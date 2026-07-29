#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>

struct DepthResult
{
    // Raw relative-depth values resized to the original image size.
    cv::Mat rawDepth;

    // Depth normalized to the range 0.0-1.0 for the current frame.
    cv::Mat normalizedDepth;

    // Colored visualization for display/debugging.
    cv::Mat colorizedDepth;

    double inferenceTimeMs = 0.0;
};

class DepthEngine
{
public:
    explicit DepthEngine(const std::wstring& modelPath);

    DepthResult estimate(const cv::Mat& imageBgr);

    // Returns a robust relative-depth value inside a mask.
    // Higher values currently correspond to visually nearer regions
    // for this Depth Anything model.
    static float medianDepthInMask(
        const cv::Mat& rawDepth,
        const cv::Mat& mask);

private:
    static int roundToMultiple(float value, int multiple);

    std::vector<float> preprocess(
        const cv::Mat& imageBgr,
        int& inputWidth,
        int& inputHeight) const;

    Ort::Env env_;
    Ort::SessionOptions sessionOptions_;
    std::unique_ptr<Ort::Session> session_;

    std::string inputName_;
    std::string outputName_;

    int targetWidth_ = 518;
    int targetHeight_ = 518;
    int multiple_ = 14;
};
