#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>

#include "depth_engine.h"


class MidasSmallEngine
{
public:
    explicit MidasSmallEngine(
        const std::wstring& modelPath,
        int intraOpThreads = 0);

    DepthResult estimate(
        const cv::Mat& imageBgr);

private:
    void preprocess(
    const cv::Mat& imageBgr);

    Ort::Env env_;
    Ort::SessionOptions sessionOptions_;
    std::unique_ptr<Ort::Session> session_;

    std::string inputName_;
    std::string outputName_;

    std::vector<float> inputTensor_;

    static constexpr int inputWidth_ = 256;
    static constexpr int inputHeight_ = 256;
};