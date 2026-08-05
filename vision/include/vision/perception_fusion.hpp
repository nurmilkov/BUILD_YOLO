// vision/include/vision/perception_fusion.hpp
#pragma once

#include "vision/perception_types.hpp"
#include "vision/yolo_depth_engine.hpp"
#include "vision/yolo_seg_engine.hpp"

#include <opencv2/core.hpp>

namespace vision {

/// Runs segmentation + depth on the same frame and fuses them into a
/// PerceptionSnapshot. median_depth_cm is sampled over each detection's mask
/// (falls back to its bbox if the mask is empty). valid is true whenever the
/// seg engine is ok() — even with zero detections in frame.
PerceptionSnapshot fuse(YoloSegEngine& segEngine,
                        YoloDepthEngine& depthEngine,
                        const cv::Mat& frame,
                        float confThreshold = 0.25f,
                        float iouThreshold  = 0.45f);

} // namespace vision
