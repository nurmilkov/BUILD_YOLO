#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "depth_estimator.h"
#include "object_detector.h"
#include "vision_fusion.h"


namespace
{
void drawDetections(
    cv::Mat& frame,
    const DetectionResult& detections,
    const FusionResult* fusion)
{
    for (std::size_t index = 0;
         index < detections.objects.size();
         ++index)
    {
        const DetectedObject& object =
            detections.objects[index];

        if (!object.mask.empty())
        {
            cv::Mat overlay = frame.clone();

            overlay.setTo(
                cv::Scalar(0, 180, 255),
                object.mask);

            cv::addWeighted(
                overlay,
                0.35,
                frame,
                0.65,
                0.0,
                frame);
        }

        cv::rectangle(
            frame,
            object.box,
            cv::Scalar(0, 255, 0),
            2);

        std::ostringstream label;

        label
            << object.className
            << " "
            << std::fixed
            << std::setprecision(2)
            << object.confidence;

        if (fusion != nullptr &&
            index < fusion->objects.size())
        {
            const DepthStatistics& depth =
                fusion->objects[index].normalizedDepth;

            if (depth.valid)
            {
                label
                    << " min=" << std::setprecision(2)
                    << depth.minimum
                    << " max=" << depth.maximum
                    << " mean=" << depth.mean;
            }
        }

        cv::putText(
            frame,
            label.str(),
            cv::Point(
                object.box.x,
                std::max(20, object.box.y - 6)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.45,
            cv::Scalar(0, 255, 0),
            1,
            cv::LINE_AA);
    }
}
}


int main()
{
    try
    {
        ObjectDetectorConfig detectorConfig;

        detectorConfig.modelPath =
            R"(models\yolo26n-seg-640.onnx)";

        detectorConfig.labelsPath =
            R"(models\coco.names)";

        detectorConfig.useGpu = false;
        detectorConfig.confidenceThreshold = 0.35f;
        detectorConfig.iouThreshold = 0.45f;

        DepthEstimatorConfig depthConfig;

        depthConfig.modelPath =
            R"(models\depth_anything_v2_small\onnx\model.onnx)";

        ObjectDetector detector(detectorConfig);
        DepthEstimator depthEstimator(depthConfig);

        cv::VideoCapture camera(0, cv::CAP_DSHOW);

        if (!camera.isOpened())
        {
            std::cerr
                << "Could not open camera index 0.\n"
                << "Try changing camera index 0 to 1.\n";

            return 1;
        }

        camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

        std::atomic<bool> stopRequested{false};

        std::mutex depthInputMutex;
        std::condition_variable depthCondition;

        cv::Mat pendingDepthFrame;
        std::uint64_t pendingDepthFrameId = 0;
        bool hasPendingDepthFrame = false;

        std::mutex depthResultMutex;
        IndependentDepthResult latestDepth;
        bool hasDepthResult = false;

        /*
         * The depth thread owns the calls to DepthEstimator.
         *
         * Only the newest waiting camera frame is retained. If depth is
         * slower than the camera, obsolete queued frames are discarded.
         */
        std::thread depthWorker(
            [&]()
            {
                while (!stopRequested)
                {
                    cv::Mat frame;
                    std::uint64_t frameId = 0;

                    {
                        std::unique_lock<std::mutex> lock(
                            depthInputMutex);

                        depthCondition.wait(
                            lock,
                            [&]()
                            {
                                return stopRequested ||
                                       hasPendingDepthFrame;
                            });

                        if (stopRequested)
                        {
                            break;
                        }

                        frame =
                            std::move(pendingDepthFrame);

                        frameId = pendingDepthFrameId;
                        hasPendingDepthFrame = false;
                    }

                    if (frame.empty())
                    {
                        continue;
                    }

                    IndependentDepthResult result =
                        depthEstimator.estimate(
                            frame,
                            frameId);

                    {
                        std::lock_guard<std::mutex> lock(
                            depthResultMutex);

                        latestDepth = std::move(result);
                        hasDepthResult = true;
                    }
                }
            });

        bool continuousDetection = true;
        bool requestSingleDetection = false;

        DetectionResult latestDetections;
        bool hasDetections = false;

        double latestDetectionTimeMs = 0.0;

        std::uint64_t frameId = 0;

        std::cout
            << "Camera opened successfully.\n"
            << "D: toggle continuous detection\n"
            << "Space: run one detection\n"
            << "Q or Escape: exit\n";

        while (true)
        {
            cv::Mat frame;

            if (!camera.read(frame) || frame.empty())
            {
                std::cerr
                    << "Received an empty camera frame.\n";

                break;
            }

            ++frameId;

            /*
             * A clone is necessary here because the camera/backend may reuse
             * the original frame memory on the next capture.
             *
             * Only one waiting depth frame is kept.
             */
            {
                std::lock_guard<std::mutex> lock(
                    depthInputMutex);

                pendingDepthFrame = frame.clone();
                pendingDepthFrameId = frameId;
                hasPendingDepthFrame = true;
            }

            depthCondition.notify_one();

            if (continuousDetection ||
                requestSingleDetection)
            {
                latestDetections =
                    detector.detect(
                        frame,
                        frameId);

                latestDetectionTimeMs =
                    latestDetections.inferenceTimeMs;

                hasDetections = true;
                requestSingleDetection = false;
            }

            IndependentDepthResult depthSnapshot;
            bool depthAvailable = false;

            {
                std::lock_guard<std::mutex> lock(
                    depthResultMutex);

                if (hasDepthResult)
                {
                    /*
                     * cv::Mat members use shared reference-counted storage.
                     * This copies only their small headers, not every pixel.
                     */
                    depthSnapshot = latestDepth;
                    depthAvailable = true;
                }
            }

            cv::Mat display = frame.clone();

            FusionResult fusion;
            bool hasFusion = false;

            if (hasDetections && depthAvailable)
            {
                /*
                 * The models run independently. Their frame IDs may differ
                 * because depth is much slower.
                 *
                 * For now we allow approximate live fusion and display both
                 * frame IDs. Later we can reject results that are too old.
                 */
                fusion =
                    VisionFusion::attachDepth(
                        latestDetections,
                        depthSnapshot);

                hasFusion = true;
            }

            if (hasDetections)
            {
                drawDetections(
                    display,
                    latestDetections,
                    hasFusion ? &fusion : nullptr);
            }

            std::ostringstream status;

            status
                << std::fixed
                << std::setprecision(1)
                << "Detection: "
                << (continuousDetection ? "continuous" : "on demand")
                << " | Objects: "
                << (hasDetections
                        ? latestDetections.objects.size()
                        : 0)
                << " | Det: "
                << latestDetectionTimeMs
                << " ms";

            if (depthAvailable)
            {
                status
                    << " | Depth: "
                    << depthSnapshot.inferenceTimeMs
                    << " ms"
                    << " | Depth age: "
                    << (frameId - depthSnapshot.frameId)
                    << " frames";
            }
            else
            {
                status << " | Depth: waiting";
            }

            cv::rectangle(
                display,
                cv::Rect(0, 0, display.cols, 40),
                cv::Scalar(0, 0, 0),
                cv::FILLED);

            cv::putText(
                display,
                status.str(),
                cv::Point(10, 27),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(255, 255, 255),
                1,
                cv::LINE_AA);

            cv::imshow(
                "Modular Vision",
                display);

            if (depthAvailable &&
                !depthSnapshot.colorizedDepth.empty())
            {
                cv::Mat depthDisplay =
                    depthSnapshot.colorizedDepth.clone();

                cv::putText(
                    depthDisplay,
                    "Independent asynchronous depth",
                    cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.7,
                    cv::Scalar(255, 255, 255),
                    2,
                    cv::LINE_AA);

                cv::imshow(
                    "Depth Map",
                    depthDisplay);
            }

            const int key = cv::waitKey(1);

            if (key == 27 ||
                key == 'q' ||
                key == 'Q')
            {
                break;
            }

            if (key == 'd' ||
                key == 'D')
            {
                continuousDetection =
                    !continuousDetection;

                std::cout
                    << "Continuous detection: "
                    << std::boolalpha
                    << continuousDetection
                    << '\n';
            }

            if (key == ' ')
            {
                requestSingleDetection = true;
            }
        }

        stopRequested = true;
        depthCondition.notify_all();

        if (depthWorker.joinable())
        {
            depthWorker.join();
        }

        camera.release();
        cv::destroyAllWindows();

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