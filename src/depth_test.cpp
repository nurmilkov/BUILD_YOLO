#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "depth_engine.h"

int main()
{
    const std::wstring modelPath =
        LR"(F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter\models\depth_anything_v2_small\onnx\model_int8.onnx)";

    const std::string imagePath =
        R"(F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter\test_images\test.jpg)";

    const std::string outputPath =
        R"(F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter\results\depth_cpp.png)";

    cv::Mat image = cv::imread(imagePath);

    if (image.empty())
    {
        std::cerr << "Could not read image: " << imagePath << '\n';
        return 1;
    }

    DepthEngine depthEngine(modelPath);
    DepthResult result = depthEngine.estimate(image);

    cv::Mat combined;
    cv::hconcat(image, result.colorizedDepth, combined);

    if (!cv::imwrite(outputPath, combined))
    {
        std::cerr << "Could not save output\n";
        return 1;
    }

    double minimum = 0.0;
    double maximum = 0.0;

    cv::minMaxLoc(result.rawDepth, &minimum, &maximum);

    std::cout << "Depth inference: "
              << result.inferenceTimeMs
              << " ms\n";

    std::cout << "Depth range: "
              << minimum
              << " to "
              << maximum
              << '\n';

    std::cout << "Saved: "
              << outputPath
              << '\n';

    return 0;
}
