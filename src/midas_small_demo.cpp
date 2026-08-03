#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "midas_small_engine.h"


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

        const std::wstring modelPath =
            std::filesystem::path(
                "models/midas_v21_small/model-small.onnx")
                .wstring();

        MidasSmallEngine engine(
            modelPath);

        /*
         * Warm-up run avoids counting one-time initialization effects.
         */
        engine.estimate(frame);

        constexpr int benchmarkRuns = 10;

        double totalInferenceMs = 0.0;
        DepthResult latestResult;

        for (int run = 0;
             run < benchmarkRuns;
             ++run)
        {
            latestResult =
                engine.estimate(frame);

            totalInferenceMs +=
                latestResult.inferenceTimeMs;

            std::cout
                << "Run "
                << run + 1
                << ": "
                << latestResult.inferenceTimeMs
                << " ms\n";
        }

        const double averageMs =
            totalInferenceMs /
            benchmarkRuns;

        const double estimatedFps =
            averageMs > 0.0
                ? 1000.0 / averageMs
                : 0.0;

        std::cout
            << "\nAverage inference: "
            << averageMs
            << " ms\n";

        std::cout
            << "Estimated model FPS: "
            << estimatedFps
            << '\n';

        cv::imshow(
            "Input",
            frame);

        cv::imshow(
            "MiDaS Small Depth",
            latestResult.colorizedDepth);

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