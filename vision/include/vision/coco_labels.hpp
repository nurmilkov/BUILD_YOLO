// vision/include/vision/coco_labels.hpp
#pragma once

#include <array>
#include <string>
#include <vector>

namespace vision {

inline constexpr std::array<const char*, 80> kCocoClassNames = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};
static_assert(kCocoClassNames.size() == 80, "COCO has exactly 80 classes");

constexpr const char* coco_class_name(int classId) noexcept {
    return (classId >= 0 && classId < static_cast<int>(kCocoClassNames.size()))
        ? kCocoClassNames[static_cast<std::size_t>(classId)]
        : "unknown";
}

inline std::vector<std::string> coco_class_names_vector() {
    return std::vector<std::string>(kCocoClassNames.begin(), kCocoClassNames.end());
}

} // namespace vision
