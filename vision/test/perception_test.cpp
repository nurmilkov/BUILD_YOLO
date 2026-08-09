// vision/test/perception_test.cpp
/*
    Correctness + latency/thread benchmark for the vision/ perception library.
    Run: ./test.sh [models_dir] [image_path]   (repo root) -- it locates the most recently
    built perception_test under build/ and always passes both arguments, defaulting to
    /root/models/vision and scripts/dog.png.
    Do NOT use ./build.sh <build_type> <link_type> test: it passes argv[1] only, so the
    image falls back to the argc<=2 default below ("dog.jpg", relative to the build dir),
    which does not exist and aborts the run. The old run_perception_test CMake target it
    was written against no longer exists.
*/
#include "vision/coco_labels.hpp"
#include "vision/perception_fusion.hpp"
#include "vision/perception_types.hpp"
#include "vision/yolo_depth_engine.hpp"
#include "vision/yolo_seg_engine.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDefaultBenchIterations  = 100;
constexpr uint32_t kDefaultWarmupIterations = 20;

struct Latency {
	double meanMs{0.0};
	double p95Ms{0.0};
};

template <typename Fn>
Latency benchmark(Fn&& fn, int warmup, int iters) {
	for (int i = 0; i < warmup; ++i)
		fn();
	std::vector<double> samples;
	samples.reserve(static_cast<size_t>(iters));
	for (int i = 0; i < iters; ++i) {
		const auto start = std::chrono::steady_clock::now();
		fn();
		const auto end = std::chrono::steady_clock::now();
		samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
	}
	std::sort(samples.begin(), samples.end());
	Latency out;
	out.meanMs = std::accumulate(samples.begin(), samples.end(), 0.0) /
	             static_cast<double>(samples.size());
	const size_t p95Index = static_cast<size_t>(0.95 * static_cast<double>(samples.size() - 1));
	out.p95Ms             = samples[p95Index];
	return out;
}

std::string modelPath(const std::string& modelsDir, const std::string& stem, const std::string& variant) {
	const std::string suffix = (variant == "fp32") ? "" : ("." + variant);
	return modelsDir + "/" + stem + suffix + ".onnx";
}

bool fileExists(const std::string& path) {
	return std::ifstream(path).good();
}

} // namespace


int main(int argc, char** argv) {
	const std::string modelsDir = argc > 1 ? argv[1] : "/root/models/vision";
	const std::string imagePath = argc > 2 ? argv[2] : "dog.jpg";

	cv::Mat frame = cv::imread(imagePath);
	if (frame.empty()) {
		std::fprintf(stderr, "FAIL: could not load test image '%s'\n", imagePath.c_str());
		return 1;
	}
	std::printf("Loaded test image %s (%dx%d)\n", imagePath.c_str(), frame.cols, frame.rows);

	// --- Correctness: fp32, 2 threads ---
	{
		vision::YoloSegEngine   seg(modelPath(modelsDir, "yolo26n-seg", "fp32"), /*numThreads=*/2);
		vision::YoloDepthEngine depth(modelPath(modelsDir, "yolo26n-depth", "fp32"), /*numThreads=*/2);

		assert(seg.ok() && "seg engine failed to load fp32 model");
		assert(depth.ok() && "depth engine failed to load fp32 model");

		std::vector<vision::SegDetection> detections = seg.segment(frame);
		assert(!detections.empty() && "expected at least one detection on the test image");
		for (const auto& d : detections) {
			assert(d.box.x >= 0 && d.box.y >= 0);
			assert(d.box.x + d.box.width <= frame.cols);
			assert(d.box.y + d.box.height <= frame.rows);
			assert(d.conf > 0.0f && d.conf <= 1.0f);
		}
		std::printf("Correctness: seg found %zu detection(s), first label='%s' conf=%.3f\n", detections.size(), vision::coco_class_name(detections.front().classId), detections.front().conf);

		cv::Mat depthMap = depth.estimate(frame);
		assert(!depthMap.empty());
		assert(depthMap.type() == CV_32FC1);
		double minDepth = 0.0, maxDepth = 0.0;
		cv::minMaxLoc(depthMap, &minDepth, &maxDepth);
		assert(std::isfinite(minDepth) && std::isfinite(maxDepth) && maxDepth > 0.0);
		std::printf("Correctness: depth map %dx%d, range [%.3f, %.3f] m\n", depthMap.cols, depthMap.rows, minDepth, maxDepth);

		PerceptionSnapshot snapshot = vision::fuse(seg, depth, frame);
		assert(snapshot.valid);
		assert(snapshot.count > 0);
		for (u32 i = 0; i < snapshot.count; ++i) {
			assert(snapshot.dets[i].median_depth_cm > 0.0f);
		}
		std::printf("Correctness: fused PerceptionSnapshot count=%u first_depth_cm=%.1f\n", snapshot.count, snapshot.dets[0].median_depth_cm);
	}
	std::printf("ALL CORRECTNESS CHECKS PASSED\n\n");

	// --- Benchmark: fp32/int8/int4 x 1/2/4 threads ---
	const std::vector<std::string> variants     = {"fp32", "int8", "int4"};
	const std::vector<int>         threadCounts = {1, 2, 4};

	std::printf("%-8s %-8s %10s %10s %10s %10s\n", "task", "variant", "threads", "mean_ms", "p95_ms", "vs_target");
	for (const auto& variant : variants) {
		const std::string segPath = modelPath(modelsDir, "yolo26n-seg", variant);
		if (!fileExists(segPath)) {
			std::printf("seg      %-8s  (model file missing, skipped: %s)\n", variant.c_str(), segPath.c_str());
		} else {
			for (int threads : threadCounts) {
				vision::YoloSegEngine seg(segPath, threads);
				if (!seg.ok()) {
					std::printf("seg      %-8s %10d  (failed to load)\n", variant.c_str(), threads);
					continue;
				}
				Latency     lat     = benchmark([&] { seg.segment(frame); }, kDefaultWarmupIterations, kDefaultBenchIterations);
				const char* verdict = lat.meanMs <= 33.0 ? "MEETS" : "MISSES";
				std::printf("seg      %-8s %10d %10.2f %10.2f %10s (target ~33ms/30Hz)\n", variant.c_str(), threads, lat.meanMs, lat.p95Ms, verdict);
			}
		}

		const std::string depthPath = modelPath(modelsDir, "yolo26n-depth", variant);
		if (!fileExists(depthPath)) {
			std::printf("depth    %-8s  (model file missing, skipped: %s)\n", variant.c_str(), depthPath.c_str());
			continue;
		}
		for (int threads : threadCounts) {
			vision::YoloDepthEngine depth(depthPath, threads);
			if (!depth.ok()) {
				std::printf("depth    %-8s %10d  (failed to load)\n", variant.c_str(), threads);
				continue;
			}
			Latency     lat     = benchmark([&] { depth.estimate(frame); }, kDefaultWarmupIterations, kDefaultBenchIterations);
			const char* verdict = lat.meanMs <= 25.0 ? "MEETS" : "MISSES";
			std::printf("depth    %-8s %10d %10.2f %10.2f %10s (target ~25ms/40Hz)\n", variant.c_str(), threads, lat.meanMs, lat.p95Ms, verdict);
		}
	}


	// --- Benchmark: static-shape 384/480 variants (real reduced compute canvas,
	// unlike the dynamic-axis models above which YOLOs-CPP letterboxes to a
	// hardcoded 640x640 target regardless of input frame size) ---
	struct StaticModel {
		std::string label;
		std::string segPath;
		std::string depthPath;
	};
	const std::vector<StaticModel> staticModels = {
		{"384", modelsDir + "/yolo26n-seg-384.onnx", modelsDir + "/yolo26n-depth-384.onnx"},
		{"480", modelsDir + "/yolo26n-seg-480.onnx", modelsDir + "/yolo26n-depth-480.onnx"},
	};

	for (const auto& sm : staticModels) {
		if (!fileExists(sm.segPath)) {
			std::printf("seg      static-%-3s  (model file missing, skipped: %s)\n", sm.label.c_str(), sm.segPath.c_str());
		} else {
			for (int threads : threadCounts) {
				vision::YoloSegEngine seg(sm.segPath, threads);
				if (!seg.ok()) {
					std::printf("seg      static-%-3s %10d  (failed to load)\n", sm.label.c_str(), threads);
					continue;
				}
				Latency     lat     = benchmark([&] { seg.segment(frame); }, kDefaultWarmupIterations, kDefaultBenchIterations);
				const char* verdict = lat.meanMs <= 33.0 ? "MEETS" : "MISSES";
				std::printf("seg      static-%-3s %10d %10.2f %10.2f %10s (target ~33ms/30Hz)\n", sm.label.c_str(), threads, lat.meanMs, lat.p95Ms, verdict);
			}
		}

		if (!fileExists(sm.depthPath)) {
			std::printf("depth    static-%-3s  (model file missing, skipped: %s)\n", sm.label.c_str(), sm.depthPath.c_str());
			continue;
		}
		for (int threads : threadCounts) {
			vision::YoloDepthEngine depth(sm.depthPath, threads);
			if (!depth.ok()) {
				std::printf("depth    static-%-3s %10d  (failed to load)\n", sm.label.c_str(), threads);
				continue;
			}
			Latency     lat     = benchmark([&] { depth.estimate(frame); }, kDefaultWarmupIterations, kDefaultBenchIterations);
			const char* verdict = lat.meanMs <= 25.0 ? "MEETS" : "MISSES";
			std::printf("depth    static-%-3s %10d %10.2f %10.2f %10s (target ~25ms/40Hz)\n", sm.label.c_str(), threads, lat.meanMs, lat.p95Ms, verdict);
		}
	}

	return 0;
}
