#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "realtime_vision_pipeline.h"

int main()
{
    VisionConfig config;

    config.yoloModelPath =
        R"(models\yolo26n-seg-640.onnx)";

    config.depthModelPath =
        R"(models\depth_anything_v2_small\onnx\model.onnx)";

    config.labelsPath =
        R"(models\coco.names)";

    config.useGpu = false;
    config.confidenceThreshold = 0.35f;
    config.iouThreshold = 0.45f;

    RealtimeVisionPipeline pipeline(config);

    // Change 0 to 1 if your intended camera is not camera index 0.
    cv::VideoCapture camera(0, cv::CAP_DSHOW);

    if (!camera.isOpened())
    {
        std::cerr << "Could not open camera index 0.\n";
        std::cerr << "Try changing camera(0) to camera(1).\n";
        return 1;
    }

    // These are requested capture dimensions.
    // The models still perform inference at their own input sizes.
    camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    std::cout << "Camera opened successfully.\n";
    std::cout << "Press ESC or Q to exit.\n";

    while (true)
    {
        cv::Mat frame;
        camera.read(frame);

        if (frame.empty())
        {
            std::cerr << "Received an empty camera frame.\n";
            break;
        }

        VisionResult result = pipeline.processFrame(frame);

        cv::Mat display = result.annotatedFrame.clone();

        std::ostringstream timingText;
        timingText
            << std::fixed
            << std::setprecision(1)
            << "Objects: " << result.objects.size()
            << " | YOLO: " << result.yoloTimeMs << " ms"
            << " | Depth: " << result.depthTimeMs << " ms"
            << " | Total: " << result.totalTimeMs << " ms";

        cv::rectangle(
            display,
            cv::Rect(0, 0, display.cols, 38),
            cv::Scalar(0, 0, 0),
            cv::FILLED);

        cv::putText(
            display,
            timingText.str(),
            cv::Point(10, 26),
            cv::FONT_HERSHEY_SIMPLEX,
            0.65,
            cv::Scalar(255, 255, 255),
            2,
            cv::LINE_AA);

        cv::Mat depthDisplay;

        if (!result.colorizedDepth.empty())
        {
            depthDisplay = result.colorizedDepth.clone();

            cv::putText(
                depthDisplay,
                "Relative depth",
                cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX,
                0.8,
                cv::Scalar(255, 255, 255),
                2,
                cv::LINE_AA);
        }

        cv::imshow("Integrated Vision", display);

        if (!depthDisplay.empty())
        {
            cv::imshow("Depth Map", depthDisplay);
        }

        const int key = cv::waitKey(1);

        if (key == 27 || key == 'q' || key == 'Q')
        {
            break;
        }
    }

    camera.release();
    cv::destroyAllWindows();

    return 0;
}
