#include "vision_fusion.h"

#include <stdexcept>
#include <utility>


FusionResult VisionFusion::attachDepth(
    const DetectionResult& detections,
    const IndependentDepthResult& depth)
{
    if (depth.rawDepth.empty() ||
        depth.normalizedDepth.empty())
    {
        throw std::invalid_argument(
            "VisionFusion received an empty depth result");
    }

    FusionResult result;

    result.detectionFrameId = detections.frameId;
    result.depthFrameId = depth.frameId;

    result.frameIdsMatch =
        detections.frameId == depth.frameId;

    result.objects.reserve(
        detections.objects.size());

    for (const DetectedObject& detected :
         detections.objects)
    {
        FusedObject fused;

        fused.classId = detected.classId;
        fused.className = detected.className;
        fused.confidence = detected.confidence;
        fused.box = detected.box;

        /*
         * Shallow cv::Mat assignment.
         * This does not copy all mask pixels.
         */
        fused.mask = detected.mask;

        if (!detected.mask.empty())
        {
            fused.normalizedDepth =
                DepthEstimator::statisticsInMask(
                    depth.normalizedDepth,
                    detected.mask);

            fused.rawDepth =
                DepthEstimator::statisticsInMask(
                    depth.rawDepth,
                    detected.mask);
        }

        result.objects.push_back(
            std::move(fused));
    }

    return result;
}