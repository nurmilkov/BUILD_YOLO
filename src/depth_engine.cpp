#include "depth_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>


DepthEngine::DepthEngine(const std::wstring& modelPath)
    : env_(ORT_LOGGING_LEVEL_WARNING, "DepthEngine")
{
    sessionOptions_.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);

    sessionOptions_.SetIntraOpNumThreads(0);
    sessionOptions_.SetInterOpNumThreads(1);

    session_ = std::make_unique<Ort::Session>(
        env_,
        modelPath.c_str(),
        sessionOptions_);

    Ort::AllocatorWithDefaultOptions allocator;

    auto inputName = session_->GetInputNameAllocated(0, allocator);
    auto outputName = session_->GetOutputNameAllocated(0, allocator);

    inputName_ = inputName.get();
    outputName_ = outputName.get();
}


int DepthEngine::roundToMultiple(float value, int multiple)
{
    const int rounded = static_cast<int>(
        std::round(value / static_cast<float>(multiple))) * multiple;

    return std::max(multiple, rounded);
}


std::vector<float> DepthEngine::preprocess(
    const cv::Mat& imageBgr,
    int& inputWidth,
    int& inputHeight) const
{
    if (imageBgr.empty())
    {
        throw std::invalid_argument("DepthEngine received an empty image");
    }

    const int originalWidth = imageBgr.cols;
    const int originalHeight = imageBgr.rows;

    const float scale = std::min(
        static_cast<float>(targetWidth_) / originalWidth,
        static_cast<float>(targetHeight_) / originalHeight);

    inputWidth = roundToMultiple(originalWidth * scale, multiple_);
    inputHeight = roundToMultiple(originalHeight * scale, multiple_);

    cv::Mat imageRgb;
    cv::cvtColor(imageBgr, imageRgb, cv::COLOR_BGR2RGB);

    cv::Mat resized;
    cv::resize(
        imageRgb,
        resized,
        cv::Size(inputWidth, inputHeight),
        0.0,
        0.0,
        cv::INTER_CUBIC);

    resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stddev[3] = {0.229f, 0.224f, 0.225f};

    std::vector<float> tensor(
        static_cast<std::size_t>(3) *
        inputWidth *
        inputHeight);

    for (int y = 0; y < inputHeight; ++y)
    {
        const auto* row = resized.ptr<cv::Vec3f>(y);

        for (int x = 0; x < inputWidth; ++x)
        {
            const cv::Vec3f& pixel = row[x];

            for (int channel = 0; channel < 3; ++channel)
            {
                const std::size_t index =
                    static_cast<std::size_t>(channel) *
                        inputHeight * inputWidth +
                    static_cast<std::size_t>(y) * inputWidth +
                    x;

                tensor[index] =
                    (pixel[channel] - mean[channel]) /
                    stddev[channel];
            }
        }
    }

    return tensor;
}


DepthResult DepthEngine::estimate(const cv::Mat& imageBgr)
{
    int inputWidth = 0;
    int inputHeight = 0;

    std::vector<float> inputTensor =
        preprocess(imageBgr, inputWidth, inputHeight);

    const std::array<int64_t, 4> inputShape = {
        1,
        3,
        inputHeight,
        inputWidth
    };

    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator,
        OrtMemTypeDefault);

    Ort::Value inputValue = Ort::Value::CreateTensor<float>(
        memoryInfo,
        inputTensor.data(),
        inputTensor.size(),
        inputShape.data(),
        inputShape.size());

    const char* inputNames[] = {inputName_.c_str()};
    const char* outputNames[] = {outputName_.c_str()};

    const auto start = std::chrono::steady_clock::now();

    std::vector<Ort::Value> outputValues = session_->Run(
        Ort::RunOptions{nullptr},
        inputNames,
        &inputValue,
        1,
        outputNames,
        1);

    const auto end = std::chrono::steady_clock::now();

    const double inferenceTimeMs =
        std::chrono::duration<double, std::milli>(
            end - start).count();

    if (outputValues.empty() || !outputValues[0].IsTensor())
    {
        throw std::runtime_error(
            "Depth model did not return a valid tensor");
    }

    const auto outputInfo =
        outputValues[0].GetTensorTypeAndShapeInfo();

    const std::vector<int64_t> outputShape =
        outputInfo.GetShape();

    if (outputShape.size() != 3)
    {
        throw std::runtime_error(
            "Unexpected depth output rank");
    }

    const int outputHeight =
        static_cast<int>(outputShape[1]);

    const int outputWidth =
        static_cast<int>(outputShape[2]);

    const float* outputData =
        outputValues[0].GetTensorData<float>();

    cv::Mat modelDepth(
        outputHeight,
        outputWidth,
        CV_32F,
        const_cast<float*>(outputData));

    DepthResult result;
    result.inferenceTimeMs = inferenceTimeMs;

    cv::resize(
        modelDepth,
        result.rawDepth,
        imageBgr.size(),
        0.0,
        0.0,
        cv::INTER_CUBIC);

    double minimum = 0.0;
    double maximum = 0.0;

    cv::minMaxLoc(
        result.rawDepth,
        &minimum,
        &maximum);

    const double range = std::max(
        maximum - minimum,
        1e-6);

    result.rawDepth.convertTo(
        result.normalizedDepth,
        CV_32F,
        1.0 / range,
        -minimum / range);

    cv::Mat depthU8;
    result.normalizedDepth.convertTo(
        depthU8,
        CV_8U,
        255.0);

    cv::applyColorMap(
        depthU8,
        result.colorizedDepth,
        cv::COLORMAP_INFERNO);

    return result;
}


float DepthEngine::medianDepthInMask(
    const cv::Mat& rawDepth,
    const cv::Mat& mask)
{
    if (rawDepth.empty() || mask.empty())
    {
        return 0.0f;
    }

    if (rawDepth.size() != mask.size())
    {
        throw std::invalid_argument(
            "Depth map and mask dimensions do not match");
    }

    std::vector<float> values;
    values.reserve(
        static_cast<std::size_t>(
            cv::countNonZero(mask)));

    for (int y = 0; y < rawDepth.rows; ++y)
    {
        const float* depthRow =
            rawDepth.ptr<float>(y);

        const unsigned char* maskRow =
            mask.ptr<unsigned char>(y);

        for (int x = 0; x < rawDepth.cols; ++x)
        {
            if (maskRow[x] != 0 &&
                std::isfinite(depthRow[x]))
            {
                values.push_back(depthRow[x]);
            }
        }
    }

    if (values.empty())
    {
        return 0.0f;
    }

    const std::size_t middle = values.size() / 2;

    std::nth_element(
        values.begin(),
        values.begin() + middle,
        values.end());

    return values[middle];
}
