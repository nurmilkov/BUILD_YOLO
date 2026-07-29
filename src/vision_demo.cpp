#include <iostream>

#include <opencv2/imgcodecs.hpp>

#include "vision_pipeline.h"


int main()
{
    VisionConfig config;

    config.yoloModelPath =
        R"(F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter\models\yolo26n-seg-640.onnx)";

    config.depthModelPath =
        R"(F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter\models\depth_anything_v2_small\onnx\model_int8.onnx)";

    config.labelsPath =
        R"(F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter\models\coco.names)";

    config.useGpu = false;
    config.confidenceThreshold = 0.35f;
    config.iouThreshold = 0.45f;

    const std::string imagePath =
        R"(F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter\test_images\test.jpg)";

    const std::string outputPath =
        R"(F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter\results\vision_pipeline_output.jpg)";

    cv::Mat image =
        cv::imread(imagePath);

    if (image.empty())
    {
        std::cerr
            << "Could not read image: "
            << imagePath
            << '\n';

        return 1;
    }

    VisionPipeline pipeline(config);

    VisionResult result =
        pipeline.processFrame(image);

    std::cout
        << "Objects: "
        << result.objects.size()
        << '\n';

    std::cout
        << "YOLO time: "
        << result.yoloTimeMs
        << " ms\n";

    std::cout
        << "Depth time: "
        << result.depthTimeMs
        << " ms\n";

    std::cout
        << "Total time: "
        << result.totalTimeMs
        << " ms\n\n";

    for (const VisionObject& object : result.objects)
    {
        std::cout
            << object.className
            << " confidence="
            << object.confidence
            << " relativeDepth="
            << object.relativeDepth
            << " zone="
            << object.depthZone
            << '\n';
    }

    if (!cv::imwrite(
            outputPath,
            result.annotatedFrame))
    {
        std::cerr
            << "Could not save output\n";

        return 1;
    }

    std::cout
        << "\nSaved: "
        << outputPath
        << '\n';

    return 0;
}
