#include <exception>
#include <iostream>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "object_detector.h"


int main(int argc, char* argv[])
{
    try
    {
        const std::string imagePath =
            argc > 1
                ? argv[1]
                : "assets/test.jpg";

        cv::Mat frame =
            cv::imread(imagePath, cv::IMREAD_COLOR);

        if (frame.empty())
        {
            std::cerr
                << "Could not open image: "
                << imagePath
                << '\n';

            return 1;
        }

        ObjectDetectorConfig config;

        config.modelPath =
            "models/yolo26n-seg-640.onnx";

        config.labelsPath =
            "models/coco.names";

        config.useGpu = false;
        config.confidenceThreshold = 0.35f;
        config.iouThreshold = 0.45f;

        ObjectDetector detector(config);

        DetectionResult result =
            detector.detect(frame, 1);

        std::cout
            << "Detection time: "
            << result.inferenceTimeMs
            << " ms\n";

        std::cout
            << "Objects detected: "
            << result.objects.size()
            << '\n';

        cv::Mat annotated = frame.clone();

        for (const DetectedObject& object : result.objects)
        {
            if (!object.mask.empty())
            {
                cv::Mat overlay = annotated.clone();

                overlay.setTo(
                    cv::Scalar(0, 180, 255),
                    object.mask);

                cv::addWeighted(
                    overlay,
                    0.35,
                    annotated,
                    0.65,
                    0.0,
                    annotated);
            }

            cv::rectangle(
                annotated,
                object.box,
                cv::Scalar(0, 255, 0),
                2);

            const std::string label =
                object.className +
                " " +
                std::to_string(object.confidence);

            cv::putText(
                annotated,
                label,
                cv::Point(
                    object.box.x,
                    std::max(20, object.box.y - 5)),
                cv::FONT_HERSHEY_SIMPLEX,
                0.5,
                cv::Scalar(0, 255, 0),
                1,
                cv::LINE_AA);

            std::cout
                << object.className
                << " confidence="
                << object.confidence
                << " box=("
                << object.box.x << ", "
                << object.box.y << ", "
                << object.box.width << ", "
                << object.box.height << ")\n";
        }

        cv::imshow(
            "Object Detector Demo",
            annotated);

        std::cout
            << "Press any key in the image window to exit.\n";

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