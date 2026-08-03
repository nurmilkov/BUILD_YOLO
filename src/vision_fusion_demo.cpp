#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "depth_estimator.h"
#include "object_detector.h"
#include "vision_fusion.h"


int main(int argc, char* argv[])
{
    try
    {
        const std::string imagePath =
            argc > 1
                ? argv[1]
                : "test_images/test.jpg";

        cv::Mat frame =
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

        ObjectDetectorConfig detectorConfig;

        detectorConfig.modelPath =
            "models/yolo26n-seg-640.onnx";

        detectorConfig.labelsPath =
            "models/coco.names";

        DepthEstimatorConfig depthConfig;

        depthConfig.modelPath =
            "models/depth_anything_v2_small/onnx/model.onnx";

        ObjectDetector detector(detectorConfig);
        DepthEstimator depthEstimator(depthConfig);

        constexpr std::uint64_t frameId = 1;

        DetectionResult detections =
            detector.detect(frame, frameId);

        IndependentDepthResult depth =
            depthEstimator.estimate(frame, frameId);

        FusionResult fused =
            VisionFusion::attachDepth(
                detections,
                depth);

        std::cout
            << "Detection time: "
            << detections.inferenceTimeMs
            << " ms\n";

        std::cout
            << "Depth time: "
            << depth.inferenceTimeMs
            << " ms\n";

        std::cout
            << "Frame IDs match: "
            << std::boolalpha
            << fused.frameIdsMatch
            << "\n\n";

        cv::Mat annotated = frame.clone();

        for (const FusedObject& object :
             fused.objects)
        {
            cv::rectangle(
                annotated,
                object.box,
                cv::Scalar(0, 255, 0),
                2);

            std::cout
                << object.className
                << " confidence="
                << object.confidence;

            if (object.normalizedDepth.valid)
            {
                std::cout
                    << std::fixed
                    << std::setprecision(3)
                    << " normalized_depth:"
                    << " min="
                    << object.normalizedDepth.minimum
                    << " max="
                    << object.normalizedDepth.maximum
                    << " mean="
                    << object.normalizedDepth.mean;
            }
            else
            {
                std::cout
                    << " depth unavailable";
            }

            std::cout << '\n';

            std::string label =
                object.className;

            if (object.normalizedDepth.valid)
            {
                label +=
                    " mean=" +
                    std::to_string(
                        object.normalizedDepth.mean);
            }

            cv::putText(
                annotated,
                label,
                cv::Point(
                    object.box.x,
                    std::max(20, object.box.y - 5)),
                cv::FONT_HERSHEY_SIMPLEX,
                0.45,
                cv::Scalar(0, 255, 0),
                1,
                cv::LINE_AA);
        }

        cv::imshow(
            "Optional Vision Fusion",
            annotated);

        cv::imshow(
            "Depth",
            depth.colorizedDepth);

        std::cout
            << "\nPress any key in an image window to exit.\n";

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