// vision/source/perception_fusion.cpp
#include "vision/perception_fusion.hpp"
#include "vision/coco_labels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <vector>

namespace vision {

namespace {

float medianDepthMeters(const cv::Mat& depth, const SegDetection& det) {
    if (depth.empty()) {
        return 0.0f;
    }
    cv::Rect bbox = det.box & cv::Rect(0, 0, depth.cols, depth.rows);
    if (bbox.width <= 0 || bbox.height <= 0) {
        return 0.0f;
    }

    std::vector<float> samples;
    samples.reserve(static_cast<size_t>(bbox.width) * static_cast<size_t>(bbox.height));

    const bool useMask = !det.mask.empty() &&
                          det.mask.size() == depth.size() &&
                          det.mask.type() == CV_8UC1;

    for (int y = bbox.y; y < bbox.y + bbox.height; ++y) {
        const float* depthRow = depth.ptr<float>(y);
        const uchar* maskRow  = useMask ? det.mask.ptr<uchar>(y) : nullptr;
        for (int x = bbox.x; x < bbox.x + bbox.width; ++x) {
            if (useMask && maskRow[x] == 0) {
                continue;
            }
            const float v = depthRow[x];
            if (v > 0.0f && std::isfinite(v)) {
                samples.push_back(v);
            }
        }
    }

    if (samples.empty()) {
        return 0.0f;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void copyLabel(FixedStringType& label, const char* src) {
    std::snprintf(label, sizeof(FixedStringType), "%s", src);
}

} // namespace

PerceptionSnapshot fuse(YoloSegEngine& segEngine,
                        YoloDepthEngine& depthEngine,
                        const cv::Mat& frame,
                        float confThreshold,
                        float iouThreshold) {
    PerceptionSnapshot snapshot;
    snapshot.host_stamp_us = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());

    if (!segEngine.ok()) {
        return snapshot;
    }

    std::vector<SegDetection> detections = segEngine.segment(frame, confThreshold, iouThreshold);
    cv::Mat depth = depthEngine.ok() ? depthEngine.estimate(frame) : cv::Mat();

    const u32 n = std::min(static_cast<u32>(detections.size()), PerceptionSnapshot::kMaxDetections);
    for (u32 i = 0; i < n; ++i) {
        const SegDetection& d = detections[i];
        TargetDetection& out  = snapshot.dets[i];

        copyLabel(out.label, coco_class_name(d.classId));
        out.bbox_xmin = d.box.x;
        out.bbox_ymin = d.box.y;
        out.bbox_xmax = d.box.x + d.box.width;
        out.bbox_ymax = d.box.y + d.box.height;
        out.confidence = d.conf;
        out.median_depth_cm = medianDepthMeters(depth, d) * 100.0f;
    }

    snapshot.count = n;
    snapshot.valid = true;
    return snapshot;
}

} // namespace vision
