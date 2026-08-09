// vision/include/vision/perception_types.hpp
#pragma once

#include <util2/C/base_type.h>

using FixedStringType = char[32];

struct TargetDetection {
    FixedStringType label{"\0"};
    i32 bbox_xmin{0};
    i32 bbox_ymin{0};
    i32 bbox_xmax{0};
    i32 bbox_ymax{0};
    f32 confidence{0.0f};
    f32 median_depth_cm{0.0f};
};

struct PerceptionSnapshot {
    static constexpr u32 kMaxDetections = 16;
    TargetDetection dets[kMaxDetections];
    u32  count{0};
    u64  host_stamp_us{0};
    bool valid{false};
};
