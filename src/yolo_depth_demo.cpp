#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

#include <algorithm>
#include <numeric>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "yolos/tasks/depth.hpp"

int main(int argc, char* argv[])
{
    const std::string imagePath =
        argc > 1
            ? argv[1]
            : "test_images/test.jpg";

    const std::string modelPath =
    "models/yolo26n-depth.onnx";

    cv::Mat image =
        cv::imread(imagePath);

    if (image.empty())
    {
        std::cerr
            << "Could not load image: "
            << imagePath
            << '\n';

        return 1;
    }

    yolos::depth::YOLODepthEstimator estimator(
        modelPath,
        false);

    // Warm-up
    estimator.estimate(image);

   constexpr int warmupRuns = 5;
constexpr int measuredRuns = 50;

for (int run = 0; run < warmupRuns; ++run)
{
    estimator.estimate(image);
}

std::vector<double> times;
times.reserve(measuredRuns);

cv::Mat depth;

for (int run = 1; run <= measuredRuns; ++run)
{
    const auto start =
        std::chrono::steady_clock::now();

    depth =
        estimator.estimate(image);

    const auto end =
        std::chrono::steady_clock::now();

    const double elapsedMs =
        std::chrono::duration<double, std::milli>(
            end - start).count();

    times.push_back(elapsedMs);

    std::cout
        << "Run "
        << run
        << ": "
        << elapsedMs
        << " ms\n";
}

std::sort(times.begin(), times.end());

const double totalMs =
    std::accumulate(
        times.begin(),
        times.end(),
        0.0);

const double averageMs =
    totalMs / measuredRuns;

const double medianMs =
    measuredRuns % 2 == 0
        ? (times[measuredRuns / 2 - 1] +
           times[measuredRuns / 2]) / 2.0
        : times[measuredRuns / 2];

const double minimumMs = times.front();
const double maximumMs = times.back();

    double minimumDepth = 0.0;
    double maximumDepth = 0.0;

    cv::minMaxLoc(
        depth,
        &minimumDepth,
        &maximumDepth);

    std::cout
    << std::fixed
    << std::setprecision(3)
    << "\nAverage inference: "
    << averageMs
    << " ms\n"
    << "Median inference: "
    << medianMs
    << " ms\n"
    << "Minimum inference: "
    << minimumMs
    << " ms\n"
    << "Maximum inference: "
    << maximumMs
    << " ms\n"
    << "Estimated FPS: "
    << 1000.0 / averageMs
    << '\n'
    << "Depth range: "
    << minimumDepth
    << " - "
    << maximumDepth
    << " meters\n"
    << "Center depth: "
    << depth.at<float>(
        depth.rows / 2,
        depth.cols / 2)
    << " meters\n";

    cv::Mat visualization =
        image.clone();

    estimator.drawDepth(
        visualization,
        depth);

    cv::imshow(
        "YOLO26 Metric Depth",
        visualization);

    cv::waitKey(0);

    return 0;
}