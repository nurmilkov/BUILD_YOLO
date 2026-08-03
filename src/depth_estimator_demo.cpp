#include <exception>
#include <iostream>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "depth_estimator.h"


int main(int argc, char* argv[])
{
    try
    {
        const std::string imagePath =
            argc > 1
                ? argv[1]
                : "test_images/test.jpg";

        const cv::Mat frame =
            cv::imread(
                imagePath,
                cv::IMREAD_COLOR);

        if (frame.empty())
        {
            std::cerr
                << "Could not open image: "
                << imagePath
                << '\n';

            return 1;
        }

        DepthEstimatorConfig config;

        config.modelPath =
            "models/depth_anything_v2_small/onnx/model.onnx";

        DepthEstimator estimator(config);

        const IndependentDepthResult result =
            estimator.estimate(frame, 1);

        std::cout
            << "Depth inference time: "
            << result.inferenceTimeMs
            << " ms\n";

        std::cout
            << "Frame ID: "
            << result.frameId
            << '\n';

        cv::imshow(
            "Input",
            frame);

        cv::imshow(
            "Independent Depth",
            result.colorizedDepth);

        std::cout
            << "Press any key in an image window to exit.\n";

        cv::waitKey(0);

        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr
            << "Error: "
            << exception.what()
            << '\n';

        return 1;
    }
}