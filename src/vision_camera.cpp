#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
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
using SharedFrame = std::shared_ptr<const cv::Mat>;

std::uint64_t frameAge(
    std::uint64_t currentFrameId,
    std::uint64_t resultFrameId)
{
    if (currentFrameId < resultFrameId)
    {
        return 0;
    }

    return currentFrameId - resultFrameId;
}


std::uint64_t frameDistance(
    std::uint64_t first,
    std::uint64_t second)
{
    return first >= second
        ? first - second
        : second - first;
}


void drawDetections(
    cv::Mat& frame,
    const DetectionResult& detections,
    const FusionResult* fusion)
{
    /*
     * Create only one overlay for all masks.
     * The previous version cloned the full image once per object.
     */
    cv::Mat overlay;
    bool hasAnyMask = false;

    for (const DetectedObject& object : detections.objects)
    {
        if (object.mask.empty())
        {
            continue;
        }

        if (!hasAnyMask)
        {
            overlay = frame.clone();
            hasAnyMask = true;
        }

        overlay.setTo(
            cv::Scalar(0, 180, 255),
            object.mask);
    }

    if (hasAnyMask)
    {
        cv::addWeighted(
            overlay,
            0.35,
            frame,
            0.65,
            0.0,
            frame);
    }

    for (std::size_t index = 0;
         index < detections.objects.size();
         ++index)
    {
        const DetectedObject& object =
            detections.objects[index];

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
            const DepthStatistics& statistics =
                fusion->objects[index].normalizedDepth;

            if (statistics.valid)
            {
                label
                    << " min=" << statistics.minimum
                    << " max=" << statistics.maximum
                    << " mean=" << statistics.mean;
            }
        }

        cv::putText(
            frame,
            label.str(),
            cv::Point(
                object.box.x,
                std::max(20, object.box.y - 6)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.43,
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
            R"(models\midas_v21_small\model-small.onnx)";

        depthConfig.backend =
            DepthBackend::MidasSmall;

        /*
         * Each model is owned by exactly one worker thread.
         */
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

        /*
         * Depth input: only the newest pending frame is retained.
         */
        std::mutex depthInputMutex;
        std::condition_variable depthCondition;

        SharedFrame pendingDepthFrame;
        std::uint64_t pendingDepthFrameId = 0;
        bool hasPendingDepthFrame = false;

        /*
         * Latest completed depth result.
         */
        std::mutex depthResultMutex;

        IndependentDepthResult latestDepth;
        bool hasDepthResult = false;

        /*
         * Detection input: only the newest pending request is retained.
         */
        std::mutex detectionInputMutex;
        std::condition_variable detectionCondition;

        SharedFrame pendingDetectionFrame;
        std::uint64_t pendingDetectionFrameId = 0;
        bool hasPendingDetectionFrame = false;

        /*
         * Latest completed detection result.
         */
        std::mutex detectionResultMutex;

        DetectionResult latestDetections;
        bool hasDetectionResult = false;

        std::thread depthWorker(
            [&]()
            {
                try
                {
                    while (!stopRequested)
                    {
                        SharedFrame frame;
                        std::uint64_t workerFrameId = 0;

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

                            workerFrameId =
                                pendingDepthFrameId;

                            hasPendingDepthFrame = false;
                        }

                        if (!frame || frame->empty())
                        {
                            continue;
                        }

                        IndependentDepthResult result =
                            depthEstimator.estimate(
                                *frame,
                                workerFrameId);

                        {
                            std::lock_guard<std::mutex> lock(
                                depthResultMutex);

                            latestDepth = std::move(result);
                            hasDepthResult = true;
                        }
                    }
                }
                catch (const std::exception& exception)
                {
                    std::cerr
                        << "Depth worker error: "
                        << exception.what()
                        << '\n';

                    stopRequested = true;
                    detectionCondition.notify_all();
                }
            });

        std::thread detectionWorker(
            [&]()
            {
                try
                {
                    while (!stopRequested)
                    {
                        SharedFrame frame;
                        std::uint64_t workerFrameId = 0;

                        {
                            std::unique_lock<std::mutex> lock(
                                detectionInputMutex);

                            detectionCondition.wait(
                                lock,
                                [&]()
                                {
                                    return stopRequested ||
                                           hasPendingDetectionFrame;
                                });

                            if (stopRequested)
                            {
                                break;
                            }

                            frame =
                                std::move(pendingDetectionFrame);

                            workerFrameId =
                                pendingDetectionFrameId;

                            hasPendingDetectionFrame = false;
                        }

                        if (!frame || frame->empty())
                        {
                            continue;
                        }

                        DetectionResult result =
                            detector.detect(
                                *frame,
                                workerFrameId);

                        {
                            std::lock_guard<std::mutex> lock(
                                detectionResultMutex);

                            latestDetections =
                                std::move(result);

                            hasDetectionResult = true;
                        }
                    }
                }
                catch (const std::exception& exception)
                {
                    std::cerr
                        << "Detection worker error: "
                        << exception.what()
                        << '\n';

                    stopRequested = true;
                    depthCondition.notify_all();
                }
            });

        bool continuousDetection = false;
        int requestedDetectionBurst = 0;

        std::uint64_t currentFrameId = 0;
        auto fpsWindowStart =
            std::chrono::steady_clock::now();

        std::uint64_t displayedFrames = 0;
        double cameraFps = 0.0;

        /*
         * Hide detections that are too old for the current camera image.
         * Increase this value if boxes disappear too quickly.
         */
        constexpr std::uint64_t maximumDetectionAge = 150;

        /*
         * Only attach depth when both results came from reasonably close
         * camera frames.
         */
        constexpr std::uint64_t maximumFusionDistance = 30;

        std::cout
            << "Camera opened successfully.\n"
            << "D: toggle continuous detection\n"
            << "Space: request one detection\n"
            << "Q or Escape: exit\n";

        while (!stopRequested)
        {
            cv::Mat cameraFrame;

            if (!camera.read(cameraFrame) ||
                cameraFrame.empty())
            {
                std::cerr
                    << "Received an empty camera frame.\n";

                break;
            }

            ++currentFrameId;
            ++displayedFrames;

            const auto fpsNow =
                std::chrono::steady_clock::now();

            const double fpsElapsedSeconds =
                std::chrono::duration<double>(
                    fpsNow - fpsWindowStart).count();

            if (fpsElapsedSeconds >= 1.0)
            {
                cameraFps =
                    static_cast<double>(displayedFrames) /
                    fpsElapsedSeconds;

                displayedFrames = 0;
                fpsWindowStart = fpsNow;
            }

            /*
             * One pixel copy per captured frame.
             *
             * Depth and detection workers share this immutable image.
             * The previous design made separate full copies for different
             * processing paths.
             */
            SharedFrame sharedFrame =
                std::make_shared<const cv::Mat>(
                    cameraFrame.clone());

            {
                std::lock_guard<std::mutex> lock(
                    depthInputMutex);

                pendingDepthFrame = sharedFrame;
                pendingDepthFrameId = currentFrameId;
                hasPendingDepthFrame = true;
            }

            depthCondition.notify_one();

            if (continuousDetection ||
                requestedDetectionBurst > 0)
            {
                bool requestQueued = false;

                {
                    std::lock_guard<std::mutex> lock(
                        detectionInputMutex);

                    /*
                     * Do not overwrite a frame that is already waiting.
                     * This ensures each burst request is actually processed.
                     */
                    if (!hasPendingDetectionFrame)
                    {
                        pendingDetectionFrame = sharedFrame;
                        pendingDetectionFrameId = currentFrameId;
                        hasPendingDetectionFrame = true;

                        requestQueued = true;
                    }
                }

                if (requestQueued)
                {
                    detectionCondition.notify_one();

                    if (!continuousDetection &&
                        requestedDetectionBurst > 0)
                    {
                        --requestedDetectionBurst;
                    }
                }
            }

            IndependentDepthResult depthSnapshot;
            bool depthAvailable = false;

            {
                std::lock_guard<std::mutex> lock(
                    depthResultMutex);

                if (hasDepthResult)
                {
                    /*
                     * cv::Mat data remains shared and reference-counted.
                     * Full depth images are not cloned here.
                     */
                    depthSnapshot = latestDepth;
                    depthAvailable = true;
                }
            }

            DetectionResult detectionSnapshot;
            bool detectionAvailable = false;

            {
                std::lock_guard<std::mutex> lock(
                    detectionResultMutex);

                if (hasDetectionResult)
                {
                    detectionSnapshot =
                        latestDetections;

                    detectionAvailable = true;
                }
            }

            const std::uint64_t detectionAge =
                detectionAvailable
                    ? frameAge(
                        currentFrameId,
                        detectionSnapshot.frameId)
                    : 0;

            const bool detectionFresh =
                detectionAvailable &&
                detectionAge <= maximumDetectionAge;

            FusionResult fusion;
            bool fusionAvailable = false;

            if (detectionFresh && depthAvailable)
            {
                const std::uint64_t distance =
                    frameDistance(
                        detectionSnapshot.frameId,
                        depthSnapshot.frameId);

                if (distance <= maximumFusionDistance)
                {
                    fusion =
                        VisionFusion::attachDepth(
                            detectionSnapshot,
                            depthSnapshot);

                    fusionAvailable = true;
                }
            }

            /*
             * One display copy is necessary because drawing must not modify
             * the captured image shared by the inference workers.
             */
            cv::Mat display = cameraFrame.clone();

            if (detectionFresh)
            {
                drawDetections(
                    display,
                    detectionSnapshot,
                    fusionAvailable
                        ? &fusion
                        : nullptr);
            }

            std::ostringstream status;

            status
                << std::fixed
                << std::setprecision(1)
                << "Detection: "
                << (continuousDetection
                        ? "continuous"
                        : "on demand");

            if (detectionAvailable)
            {
                status
                    << " | Det: "
                    << detectionSnapshot.inferenceTimeMs
                    << " ms"
                    << " | Det age: "
                    << detectionAge;
            }
            else
            {
                status << " | Det: waiting";
            }

            if (depthAvailable)
            {
                status
                    << " | Depth: "
                    << depthSnapshot.inferenceTimeMs
                    << " ms"
                    << " | Depth age: "
                    << frameAge(
                        currentFrameId,
                        depthSnapshot.frameId);
            }
            else
            {
                status << " | Depth: waiting";
            }

            status
                << " | Fusion: "
                << (fusionAvailable ? "yes" : "no")
                << " | FPS: "
                << cameraFps;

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
                0.52,
                cv::Scalar(255, 255, 255),
                1,
                cv::LINE_AA);

            cv::imshow(
                "Modular Vision",
                display);

            if (depthAvailable &&
                !depthSnapshot.colorizedDepth.empty())
            {
                cv::imshow(
                    "Depth Map",
                    depthSnapshot.colorizedDepth);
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
                if (requestedDetectionBurst == 0)
                {
                    requestedDetectionBurst = 3;

                    std::cout
                        << "Requested 3-frame detection burst.\n";
                }
            }
        }

        stopRequested = true;

        depthCondition.notify_all();
        detectionCondition.notify_all();

        if (depthWorker.joinable())
        {
            depthWorker.join();
        }

        if (detectionWorker.joinable())
        {
            detectionWorker.join();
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