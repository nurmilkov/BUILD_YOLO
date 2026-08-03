#include "midas_small_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>

#include <opencv2/imgproc.hpp>


MidasSmallEngine::MidasSmallEngine(
    const std::wstring& modelPath,
    int intraOpThreads)
    : env_(
        ORT_LOGGING_LEVEL_WARNING,
        "MidasSmallEngine")
{
    sessionOptions_.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);

    sessionOptions_.SetIntraOpNumThreads(
        intraOpThreads);

    sessionOptions_.SetInterOpNumThreads(1);

    session_ =
        std::make_unique<Ort::Session>(
            env_,
            modelPath.c_str(),
            sessionOptions_);

    Ort::AllocatorWithDefaultOptions allocator;

    auto inputName =
        session_->GetInputNameAllocated(
            0,
            allocator);

    auto outputName =
        session_->GetOutputNameAllocated(
            0,
            allocator);

    inputName_ = inputName.get();
    outputName_ = outputName.get();

    inputTensor_.resize(
        static_cast<std::size_t>(
            3 * inputWidth_ * inputHeight_));
}


void MidasSmallEngine::preprocess(
    const cv::Mat& imageBgr)
{
    if (imageBgr.empty())
    {
        throw std::invalid_argument(
            "MidasSmallEngine received an empty image");
    }

    cv::Mat resized;

    cv::resize(
        imageBgr,
        resized,
        cv::Size(
            inputWidth_,
            inputHeight_),
        0.0,
        0.0,
        cv::INTER_CUBIC);

    cv::Mat imageRgb;

    cv::cvtColor(
        resized,
        imageRgb,
        cv::COLOR_BGR2RGB);

    imageRgb.convertTo(
        imageRgb,
        CV_32FC3,
        1.0 / 255.0);

    constexpr float mean[3] = {
        0.485f,
        0.456f,
        0.406f
    };

    constexpr float stddev[3] = {
        0.229f,
        0.224f,
        0.225f
    };

    for (int y = 0;
         y < inputHeight_;
         ++y)
    {
        const cv::Vec3f* row =
            imageRgb.ptr<cv::Vec3f>(y);

        for (int x = 0;
             x < inputWidth_;
             ++x)
        {
            const cv::Vec3f& pixel =
                row[x];

            for (int channel = 0;
                 channel < 3;
                 ++channel)
            {
                const std::size_t index =
                    static_cast<std::size_t>(channel) *
                        inputHeight_ *
                        inputWidth_ +
                    static_cast<std::size_t>(y) *
                        inputWidth_ +
                    x;

                inputTensor_[index] =
                    (pixel[channel] -
                     mean[channel]) /
                    stddev[channel];
            }
        }
    }

    
}


DepthResult MidasSmallEngine::estimate(
    const cv::Mat& imageBgr)
{
    preprocess(imageBgr);

    const std::array<int64_t, 4> inputShape = {
        1,
        3,
        inputHeight_,
        inputWidth_
    };

    Ort::MemoryInfo memoryInfo =
        Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator,
            OrtMemTypeDefault);

    Ort::Value inputValue =
        Ort::Value::CreateTensor<float>(
            memoryInfo,
            inputTensor_.data(),
            inputTensor_.size(),
            inputShape.data(),
            inputShape.size());

    const char* inputNames[] = {
        inputName_.c_str()
    };

    const char* outputNames[] = {
        outputName_.c_str()
    };

    const auto start =
        std::chrono::steady_clock::now();

    std::vector<Ort::Value> outputs =
        session_->Run(
            Ort::RunOptions{nullptr},
            inputNames,
            &inputValue,
            1,
            outputNames,
            1);

    const auto end =
        std::chrono::steady_clock::now();

    if (outputs.empty() ||
        !outputs[0].IsTensor())
    {
        throw std::runtime_error(
            "MiDaS Small returned no valid tensor");
    }

    const float* outputData =
        outputs[0].GetTensorData<float>();

    cv::Mat modelDepth(
        inputHeight_,
        inputWidth_,
        CV_32F,
        const_cast<float*>(outputData));

    DepthResult result;

    result.inferenceTimeMs =
        std::chrono::duration<double, std::milli>(
            end - start).count();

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

    const double range =
        std::max(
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