#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace
{
    constexpr int kInputWidth = 640;
    constexpr int kInputHeight = 640;

    constexpr float kConfidenceThreshold = 0.35F;
    constexpr float kNmsThreshold = 0.45F;
    constexpr float kMaskThreshold = 0.50F;

    constexpr int kNumClasses = 80;
    constexpr int kNumMaskCoefficients = 32;
    constexpr int kPrototypeWidth = 160;
    constexpr int kPrototypeHeight = 160;

    const std::array<const char*, kNumClasses> kClassNames{
        "person", "bicycle", "car", "motorcycle", "airplane",
        "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird",
        "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon",
        "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut",
        "cake", "chair", "couch", "potted plant", "bed",
        "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock",
        "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };

    struct LetterboxResult
    {
        cv::Mat image;
        float scale = 1.0F;
        int pad_x = 0;
        int pad_y = 0;
        int resized_width = 0;
        int resized_height = 0;
    };

    struct Detection
    {
        int class_id = -1;
        float confidence = 0.0F;
        cv::Rect box;
        std::array<float, kNumMaskCoefficients> mask_coefficients{};
        cv::Mat mask;
    };

    LetterboxResult letterbox(
        const cv::Mat& input,
        int target_width,
        int target_height)
    {
        if (input.empty()) {
            throw std::runtime_error("Cannot letterbox an empty image.");
        }

        const float scale = std::min(
            static_cast<float>(target_width) /
            static_cast<float>(input.cols),
            static_cast<float>(target_height) /
            static_cast<float>(input.rows)
        );

        const int resized_width =
            static_cast<int>(std::round(input.cols * scale));

        const int resized_height =
            static_cast<int>(std::round(input.rows * scale));

        cv::Mat resized;

        cv::resize(
            input,
            resized,
            cv::Size(resized_width, resized_height),
            0.0,
            0.0,
            cv::INTER_LINEAR
        );

        const int total_padding_x = target_width - resized_width;
        const int total_padding_y = target_height - resized_height;

        const int pad_left = total_padding_x / 2;
        const int pad_right = total_padding_x - pad_left;
        const int pad_top = total_padding_y / 2;
        const int pad_bottom = total_padding_y - pad_top;

        cv::Mat padded;

        cv::copyMakeBorder(
            resized,
            padded,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv::BORDER_CONSTANT,
            cv::Scalar(114, 114, 114)
        );

        return {
            padded,
            scale,
            pad_left,
            pad_top,
            resized_width,
            resized_height
        };
    }

    std::vector<float> imageToCHWTensor(const cv::Mat& bgr_image)
    {
        cv::Mat rgb_image;

        cv::cvtColor(
            bgr_image,
            rgb_image,
            cv::COLOR_BGR2RGB
        );

        cv::Mat float_image;

        rgb_image.convertTo(
            float_image,
            CV_32FC3,
            1.0 / 255.0
        );

        const std::size_t channel_size =
            static_cast<std::size_t>(kInputWidth) *
            static_cast<std::size_t>(kInputHeight);

        std::vector<float> tensor_data(channel_size * 3);

        for (int y = 0; y < kInputHeight; ++y) {
            for (int x = 0; x < kInputWidth; ++x) {
                const cv::Vec3f pixel =
                    float_image.at<cv::Vec3f>(y, x);

                const std::size_t index =
                    static_cast<std::size_t>(y) *
                    static_cast<std::size_t>(kInputWidth) +
                    static_cast<std::size_t>(x);

                tensor_data[index] = pixel[0];
                tensor_data[channel_size + index] = pixel[1];
                tensor_data[(2 * channel_size) + index] = pixel[2];
            }
        }

        return tensor_data;
    }

    std::vector<Detection> decodeDetections(
        const Ort::Value& detection_output,
        const LetterboxResult& letterbox_result,
        const cv::Size& original_size)
    {
        const auto tensor_info =
            detection_output.GetTensorTypeAndShapeInfo();

        const std::vector<std::int64_t> shape =
            tensor_info.GetShape();

        if (shape.size() != 3) {
            throw std::runtime_error(
                "Unexpected detection output rank."
            );
        }

        const int channels = static_cast<int>(shape[1]);
        const int candidates = static_cast<int>(shape[2]);

        const int expected_channels =
            4 + kNumClasses + kNumMaskCoefficients;

        if (channels != expected_channels) {
            throw std::runtime_error(
                "Unexpected detection channel count: " +
                std::to_string(channels)
            );
        }

        const float* data =
            detection_output.GetTensorData<float>();

        std::vector<cv::Rect> candidate_boxes;
        std::vector<float> candidate_scores;
        std::vector<int> candidate_class_ids;
        std::vector<std::array<float, kNumMaskCoefficients>>
            candidate_mask_coefficients;

        candidate_boxes.reserve(candidates);
        candidate_scores.reserve(candidates);
        candidate_class_ids.reserve(candidates);
        candidate_mask_coefficients.reserve(candidates);

        for (int i = 0; i < candidates; ++i) {
            int best_class_id = -1;
            float best_class_score = 0.0F;

            for (int class_id = 0;
                class_id < kNumClasses;
                ++class_id) {
                const int channel = 4 + class_id;

                const float score =
                    data[channel * candidates + i];

                if (score > best_class_score) {
                    best_class_score = score;
                    best_class_id = class_id;
                }
            }

            if (best_class_score < kConfidenceThreshold) {
                continue;
            }

            const float center_x =
                data[0 * candidates + i];

            const float center_y =
                data[1 * candidates + i];

            const float width =
                data[2 * candidates + i];

            const float height =
                data[3 * candidates + i];

            float x1 = center_x - width * 0.5F;
            float y1 = center_y - height * 0.5F;
            float x2 = center_x + width * 0.5F;
            float y2 = center_y + height * 0.5F;

            x1 =
                (x1 - letterbox_result.pad_x) /
                letterbox_result.scale;

            y1 =
                (y1 - letterbox_result.pad_y) /
                letterbox_result.scale;

            x2 =
                (x2 - letterbox_result.pad_x) /
                letterbox_result.scale;

            y2 =
                (y2 - letterbox_result.pad_y) /
                letterbox_result.scale;

            x1 = std::clamp(
                x1,
                0.0F,
                static_cast<float>(original_size.width - 1)
            );

            y1 = std::clamp(
                y1,
                0.0F,
                static_cast<float>(original_size.height - 1)
            );

            x2 = std::clamp(
                x2,
                0.0F,
                static_cast<float>(original_size.width - 1)
            );

            y2 = std::clamp(
                y2,
                0.0F,
                static_cast<float>(original_size.height - 1)
            );

            const int left =
                static_cast<int>(std::round(x1));

            const int top =
                static_cast<int>(std::round(y1));

            const int box_width =
                static_cast<int>(std::round(x2 - x1));

            const int box_height =
                static_cast<int>(std::round(y2 - y1));

            if (box_width <= 0 || box_height <= 0) {
                continue;
            }

            std::array<float, kNumMaskCoefficients>
                coefficients{};

            for (int coefficient_index = 0;
                coefficient_index < kNumMaskCoefficients;
                ++coefficient_index) {
                const int channel =
                    4 +
                    kNumClasses +
                    coefficient_index;

                coefficients[coefficient_index] =
                    data[channel * candidates + i];
            }

            candidate_boxes.emplace_back(
                left,
                top,
                box_width,
                box_height
            );

            candidate_scores.push_back(
                best_class_score
            );

            candidate_class_ids.push_back(
                best_class_id
            );

            candidate_mask_coefficients.push_back(
                coefficients
            );
        }

        std::vector<int> kept_indices;

        cv::dnn::NMSBoxesBatched(
            candidate_boxes,
            candidate_scores,
            candidate_class_ids,
            kConfidenceThreshold,
            kNmsThreshold,
            kept_indices
        );

        std::vector<Detection> detections;
        detections.reserve(kept_indices.size());

        for (const int index : kept_indices) {
            Detection detection;
            detection.class_id =
                candidate_class_ids[index];

            detection.confidence =
                candidate_scores[index];

            detection.box =
                candidate_boxes[index];

            detection.mask_coefficients =
                candidate_mask_coefficients[index];

            detections.push_back(
                std::move(detection)
            );
        }

        return detections;
    }

    float sigmoid(float value)
    {
        return 1.0F /
            (1.0F + std::exp(-value));
    }

    void buildMasks(
        std::vector<Detection>& detections,
        const Ort::Value& prototype_output,
        const LetterboxResult& letterbox_result,
        const cv::Size& original_size)
    {
        const auto tensor_info =
            prototype_output.GetTensorTypeAndShapeInfo();

        const std::vector<std::int64_t> shape =
            tensor_info.GetShape();

        if (shape.size() != 4 ||
            shape[1] != kNumMaskCoefficients ||
            shape[2] != kPrototypeHeight ||
            shape[3] != kPrototypeWidth) {
            throw std::runtime_error(
                "Unexpected prototype mask tensor shape."
            );
        }

        const float* prototype_data =
            prototype_output.GetTensorData<float>();

        const int prototype_pixels =
            kPrototypeWidth * kPrototypeHeight;

        cv::Mat prototype_matrix(
            kNumMaskCoefficients,
            prototype_pixels,
            CV_32F,
            const_cast<float*>(prototype_data)
        );

        const int crop_x =
            static_cast<int>(std::round(
                static_cast<float>(letterbox_result.pad_x) *
                static_cast<float>(kPrototypeWidth) /
                static_cast<float>(kInputWidth)
            ));

        const int crop_y =
            static_cast<int>(std::round(
                static_cast<float>(letterbox_result.pad_y) *
                static_cast<float>(kPrototypeHeight) /
                static_cast<float>(kInputHeight)
            ));

        const int crop_width =
            static_cast<int>(std::round(
                static_cast<float>(letterbox_result.resized_width) *
                static_cast<float>(kPrototypeWidth) /
                static_cast<float>(kInputWidth)
            ));

        const int crop_height =
            static_cast<int>(std::round(
                static_cast<float>(letterbox_result.resized_height) *
                static_cast<float>(kPrototypeHeight) /
                static_cast<float>(kInputHeight)
            ));

        const cv::Rect prototype_crop{
            std::clamp(crop_x, 0, kPrototypeWidth - 1),
            std::clamp(crop_y, 0, kPrototypeHeight - 1),
            std::clamp(crop_width, 1, kPrototypeWidth - crop_x),
            std::clamp(crop_height, 1, kPrototypeHeight - crop_y)
        };

        for (Detection& detection : detections) {
            cv::Mat coefficient_row(
                1,
                kNumMaskCoefficients,
                CV_32F,
                detection.mask_coefficients.data()
            );

            cv::Mat mask_flat =
                coefficient_row * prototype_matrix;

            cv::Mat mask_160 =
                mask_flat.reshape(
                    1,
                    kPrototypeHeight
                );

            for (int y = 0;
                y < mask_160.rows;
                ++y) {
                float* row =
                    mask_160.ptr<float>(y);

                for (int x = 0;
                    x < mask_160.cols;
                    ++x) {
                    row[x] =
                        sigmoid(row[x]);
                }
            }

            cv::Mat cropped =
                mask_160(prototype_crop);

            cv::Mat resized_to_original;

            cv::resize(
                cropped,
                resized_to_original,
                original_size,
                0.0,
                0.0,
                cv::INTER_LINEAR
            );

            cv::Mat binary_mask;

            cv::threshold(
                resized_to_original,
                binary_mask,
                kMaskThreshold,
                255.0,
                cv::THRESH_BINARY
            );

            binary_mask.convertTo(
                binary_mask,
                CV_8U
            );

            cv::Mat box_mask =
                cv::Mat::zeros(
                    original_size,
                    CV_8U
                );

            const cv::Rect image_bounds{
                0,
                0,
                original_size.width,
                original_size.height
            };

            const cv::Rect safe_box =
                detection.box &
                image_bounds;

            if (safe_box.area() > 0) {
                box_mask(safe_box).setTo(255);
            }

            cv::bitwise_and(
                binary_mask,
                box_mask,
                detection.mask
            );
        }
    }

    cv::Scalar maskColor(int class_id)
    {
        const int blue =
            (37 * class_id + 80) % 256;

        const int green =
            (17 * class_id + 140) % 256;

        const int red =
            (29 * class_id + 200) % 256;

        return cv::Scalar(
            blue,
            green,
            red
        );
    }

    void drawSegmentation(
        cv::Mat& image,
        const std::vector<Detection>& detections)
    {
        cv::Mat overlay =
            image.clone();

        for (const Detection& detection : detections) {
            const cv::Scalar color =
                maskColor(detection.class_id);

            overlay.setTo(
                color,
                detection.mask
            );
        }

        cv::addWeighted(
            overlay,
            0.45,
            image,
            0.55,
            0.0,
            image
        );

        for (const Detection& detection : detections) {
            const cv::Scalar color =
                maskColor(detection.class_id);

            std::vector<std::vector<cv::Point>>
                contours;

            cv::findContours(
                detection.mask,
                contours,
                cv::RETR_EXTERNAL,
                cv::CHAIN_APPROX_SIMPLE
            );

            cv::drawContours(
                image,
                contours,
                -1,
                color,
                2
            );

            cv::rectangle(
                image,
                detection.box,
                color,
                2
            );

            const std::string label =
                std::string(
                    kClassNames[detection.class_id]
                ) +
                " " +
                cv::format(
                    "%.2f",
                    detection.confidence
                );

            int baseline = 0;

            const cv::Size text_size =
                cv::getTextSize(
                    label,
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.55,
                    1,
                    &baseline
                );

            const int label_top =
                std::max(
                    detection.box.y,
                    text_size.height + 8
                );

            cv::rectangle(
                image,
                cv::Rect{
                    detection.box.x,
                    label_top -
                        text_size.height -
                        8,
                    text_size.width + 8,
                    text_size.height + 8
                },
                color,
                cv::FILLED
            );

            cv::putText(
                image,
                label,
                cv::Point(
                    detection.box.x + 4,
                    label_top - 4
                ),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(0, 0, 0),
                1,
                cv::LINE_AA
            );
        }
    }
}

int main(int argc, char* argv[])
{
    using Clock = std::chrono::high_resolution_clock;

    constexpr int kWarmupRuns = 10;
    constexpr int kBenchmarkRuns = 100;

    std::filesystem::path image_path =
        "test_images/test.jpg";

    std::filesystem::path model_path =
        "models/yolo11n-seg.onnx";

    if (argc >= 2) {
        image_path = argv[1];
    }

    if (argc >= 3) {
        model_path = argv[2];
    }

    if (!std::filesystem::exists(image_path)) {
        throw std::runtime_error(
            "Image not found: " +
            image_path.string()
        );
    }

    if (!std::filesystem::exists(model_path)) {
        throw std::runtime_error(
            "Model not found: " +
            model_path.string()
        );
    }

    cv::Mat original_image =
        cv::imread(
            image_path.string(),
            cv::IMREAD_COLOR
        );

    if (original_image.empty()) {
        throw std::runtime_error(
            "OpenCV could not read the image."
        );
    }

    Ort::Env environment{
        ORT_LOGGING_LEVEL_WARNING,
        "yolo_segmentation_benchmark"
    };

    Ort::SessionOptions session_options;

    session_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL
    );

#ifdef _WIN32
    const std::wstring model_path_wide =
        model_path.wstring();

    Ort::Session session{
        environment,
        model_path_wide.c_str(),
        session_options
    };
#else
    const std::string model_path_string =
        model_path.string();

    Ort::Session session{
        environment,
        model_path_string.c_str(),
        session_options
    };
#endif

    Ort::AllocatorWithDefaultOptions allocator;

    auto input_name_allocated =
        session.GetInputNameAllocated(
            0,
            allocator
        );

    const std::string input_name =
        input_name_allocated.get();

    std::vector<std::string> output_name_strings;

    for (std::size_t i = 0;
        i < session.GetOutputCount();
        ++i) {
        auto output_name_allocated =
            session.GetOutputNameAllocated(
                i,
                allocator
            );

        output_name_strings.emplace_back(
            output_name_allocated.get()
        );
    }

    std::vector<const char*> output_names;

    for (const std::string& name :
        output_name_strings) {
        output_names.push_back(
            name.c_str()
        );
    }

    const std::array<const char*, 1> input_names{
        input_name.c_str()
    };

    const std::array<std::int64_t, 4> input_shape{
        1,
        3,
        kInputHeight,
        kInputWidth
    };

    Ort::MemoryInfo memory_info =
        Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator,
            OrtMemTypeDefault
        );

    std::cout
        << "Model input: "
        << kInputWidth
        << "x"
        << kInputHeight
        << '\n';

    std::cout
        << "Warm-up runs: "
        << kWarmupRuns
        << '\n';

    std::cout
        << "Measured runs: "
        << kBenchmarkRuns
        << "\n\n";

    // Warm-up runs are intentionally excluded from the benchmark.
    for (int run = 0;
        run < kWarmupRuns;
        ++run) {
        LetterboxResult letterbox_result =
            letterbox(
                original_image,
                kInputWidth,
                kInputHeight
            );

        std::vector<float> input_data =
            imageToCHWTensor(
                letterbox_result.image
            );

        Ort::Value input_tensor =
            Ort::Value::CreateTensor<float>(
                memory_info,
                input_data.data(),
                input_data.size(),
                input_shape.data(),
                input_shape.size()
            );

        std::vector<Ort::Value> outputs =
            session.Run(
                Ort::RunOptions{ nullptr },
                input_names.data(),
                &input_tensor,
                input_names.size(),
                output_names.data(),
                output_names.size()
            );

        std::vector<Detection> detections =
            decodeDetections(
                outputs[0],
                letterbox_result,
                original_image.size()
            );

        buildMasks(
            detections,
            outputs[1],
            letterbox_result,
            original_image.size()
        );
    }

    std::vector<double> preprocessing_times_ms;
    std::vector<double> inference_times_ms;
    std::vector<double> postprocessing_times_ms;
    std::vector<double> total_times_ms;

    preprocessing_times_ms.reserve(kBenchmarkRuns);
    inference_times_ms.reserve(kBenchmarkRuns);
    postprocessing_times_ms.reserve(kBenchmarkRuns);
    total_times_ms.reserve(kBenchmarkRuns);

    std::vector<Detection> final_detections;

    std::cout << "Running benchmark...\n";

    for (int run = 0;
        run < kBenchmarkRuns;
        ++run) {
        const auto total_start =
            Clock::now();

        const auto preprocessing_start =
            Clock::now();

        LetterboxResult letterbox_result =
            letterbox(
                original_image,
                kInputWidth,
                kInputHeight
            );

        std::vector<float> input_data =
            imageToCHWTensor(
                letterbox_result.image
            );

        Ort::Value input_tensor =
            Ort::Value::CreateTensor<float>(
                memory_info,
                input_data.data(),
                input_data.size(),
                input_shape.data(),
                input_shape.size()
            );

        const auto preprocessing_end =
            Clock::now();

        const auto inference_start =
            Clock::now();

        std::vector<Ort::Value> outputs =
            session.Run(
                Ort::RunOptions{ nullptr },
                input_names.data(),
                &input_tensor,
                input_names.size(),
                output_names.data(),
                output_names.size()
            );

        const auto inference_end =
            Clock::now();

        const auto postprocessing_start =
            Clock::now();

        std::vector<Detection> detections =
            decodeDetections(
                outputs[0],
                letterbox_result,
                original_image.size()
            );

        buildMasks(
            detections,
            outputs[1],
            letterbox_result,
            original_image.size()
        );

        const auto postprocessing_end =
            Clock::now();

        const auto total_end =
            Clock::now();

        const double preprocessing_ms =
            std::chrono::duration<double, std::milli>(
                preprocessing_end -
                preprocessing_start
            ).count();

        const double inference_ms =
            std::chrono::duration<double, std::milli>(
                inference_end -
                inference_start
            ).count();

        const double postprocessing_ms =
            std::chrono::duration<double, std::milli>(
                postprocessing_end -
                postprocessing_start
            ).count();

        const double total_ms =
            std::chrono::duration<double, std::milli>(
                total_end -
                total_start
            ).count();

        preprocessing_times_ms.push_back(
            preprocessing_ms
        );

        inference_times_ms.push_back(
            inference_ms
        );

        postprocessing_times_ms.push_back(
            postprocessing_ms
        );

        total_times_ms.push_back(
            total_ms
        );

        if (run == kBenchmarkRuns - 1) {
            final_detections =
                std::move(detections);
        }
    }

    const auto print_statistics =
        [](const std::string& name,
            const std::vector<double>& values) {
                const double total =
                    std::accumulate(
                        values.begin(),
                        values.end(),
                        0.0
                    );

                const double average =
                    total /
                    static_cast<double>(values.size());

                const auto [minimum_it, maximum_it] =
                    std::minmax_element(
                        values.begin(),
                        values.end()
                    );

                std::cout
                    << std::left
                    << std::setw(20)
                    << name
                    << " average="
                    << std::right
                    << std::fixed
                    << std::setprecision(3)
                    << std::setw(9)
                    << average
                    << " ms"
                    << "  min="
                    << std::setw(9)
                    << *minimum_it
                    << " ms"
                    << "  max="
                    << std::setw(9)
                    << *maximum_it
                    << " ms\n";

                return average;
        };

    std::cout << "\nBenchmark results\n";
    std::cout << "-----------------\n";

    const double average_preprocessing_ms =
        print_statistics(
            "Preprocessing:",
            preprocessing_times_ms
        );

    const double average_inference_ms =
        print_statistics(
            "Inference:",
            inference_times_ms
        );

    const double average_postprocessing_ms =
        print_statistics(
            "Postprocessing:",
            postprocessing_times_ms
        );

    const double average_total_ms =
        print_statistics(
            "Total frame:",
            total_times_ms
        );

    const double inference_fps =
        1000.0 /
        average_inference_ms;

    const double complete_pipeline_fps =
        1000.0 /
        average_total_ms;

    std::cout
        << "\nEstimated inference-only FPS: "
        << std::fixed
        << std::setprecision(2)
        << inference_fps
        << '\n';

    std::cout
        << "Estimated complete-pipeline FPS: "
        << std::fixed
        << std::setprecision(2)
        << complete_pipeline_fps
        << '\n';

    std::cout
        << "Final detected objects: "
        << final_detections.size()
        << '\n';

    std::cout
        << "\nTiming check: "
        << average_preprocessing_ms +
        average_inference_ms +
        average_postprocessing_ms
        << " ms measured stage sum\n";

    cv::Mat segmented =
        original_image.clone();

    drawSegmentation(
        segmented,
        final_detections
    );

    std::filesystem::create_directories(
        "results"
    );

    const std::filesystem::path output_path =
        "results/segmentation_benchmark.jpg";

    if (!cv::imwrite(
        output_path.string(),
        segmented)) {
        throw std::runtime_error(
            "Failed to save segmentation image."
        );
    }

    std::cout
        << "\nSaved final segmentation image to: "
        << output_path.string()
        << '\n';

    return 0;
}