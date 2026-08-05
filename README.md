# BUILD_YOLO — vision perception library

ROS-free C++17 perception library (`vision/`) that wraps [YOLOs-CPP](https://github.com/Geekgineer/YOLOs-CPP)
to run YOLO26 instance segmentation and monocular metric depth on a single frame, then fuses both
into one `PerceptionSnapshot`. Built as a standalone dependency, modeled on how
[groundstation](https://github.com/nurmilkov/groundstation) consumes `inonitz/sttserv` — vendor it
via CMake, link a static/shared target, no ROS message bus in between.

## What it does

Given a `cv::Mat` frame, `vision::fuse()` runs segmentation + depth and returns a
`PerceptionSnapshot`: up to 16 `TargetDetection`s, each with a class label, bounding box, confidence,
and median depth in centimeters (sampled over the segmentation mask, falling back to the bbox if the
mask is empty).

## Architecture

```
vision/include/vision/
  coco_labels.hpp        constexpr COCO-80 classId -> label table
  perception_types.hpp   TargetDetection, PerceptionSnapshot (fixed-size, no heap alloc)
  yolo_seg_engine.hpp     YoloSegEngine   - wraps yolos::seg::YOLOSegDetector
  yolo_depth_engine.hpp   YoloDepthEngine - wraps yolos::depth::YOLODepthEstimator
  perception_fusion.hpp   fuse() - runs both engines, computes median depth per detection
vision/source/            .cpp implementations of the above
vision/test/perception_test.cpp   correctness asserts + fp32/int8/int4 x 1/2/4-thread benchmark
```

Both engine wrappers catch YOLOs-CPP's internal exceptions and expose `bool ok()` instead — nothing
in the public API throws.

## Dependencies

- **YOLOs-CPP** (pinned commit `2b3b2f640a085c2be8e62d3566117c84d623cee0`), fetched via CPM
  `DOWNLOAD_ONLY` (header-first, no upstream CMake target) and patched in-place
  (`cmake/FetchYOLOsCPP.cmake`) to forward a `numThreads` constructor argument into ONNX Runtime's
  session thread config.
- **ONNX Runtime 1.20.1** (CPU execution provider), fetched as a prebuilt tarball, exposed as the
  `ONNXRuntime::onnxruntime` imported target.
- **OpenCV** (`opencv_core`, `opencv_imgproc`, `opencv_imgcodecs`).
- **util2** (`UTIL2::util2`) for fixed-width types (`f32`/`i32`/`u32`/`u64`) and `FixedStringType`.

## Build

`build.sh` (Linux) / `build.ps1` (Windows/WSL) follow the same sttserv-style positional CLI:

```
./build.sh <build_type> <library_type> <action>
```

- `build_type`: `debug`, `release`, `release_dbginfo`, `debug_perf`, `release_perf`
- `library_type`: `shared`, `static`
- `action`: `cleanbuild`, `configure`, `build`, `test`

```bash
./build.sh release static configure
./build.sh release static build
./build.sh release static test     # runs ./vision/perception_test against /root/models/vision
```

## Model export

`scripts/export_vision_models.py` exports `yolo26n-seg`/`yolo26n-depth` from ultralytics `.pt`
checkpoints to ONNX (dynamic `batch`/`height`/`width` axes), then produces two quantized variants:

- **int8** — `quant_pre_process` (symbolic shape inference) then `quantize_dynamic` (`QInt8`)
- **int4** — `MatMulNBitsQuantizer` (`bits=4`, `block_size=32`, symmetric) on the preprocessed graph

```bash
cd scripts
./venv.sh                    # or venv.ps1 on Windows
pip install -r requirements.txt
python export_vision_models.py
```

Output: `/root/models/vision/{yolo26n-seg,yolo26n-depth}[.int8|.int4].onnx` (host path, kept out of
git — regenerate rather than commit).

## Benchmarks

Two harnesses, same sweep (`fp32`/`int8`/`int4` x `1`/`2`/`4` threads), so the cheap one can steer
before paying for a full C++ build:

- `scripts/bench_vision_models.py` — Python/onnxruntime, also sweeps input resolution (`640`/`384`)
- `vision/test/perception_test.cpp` — same sweep against the actual C++ inference path (this is the
  number that gates the plan, not the Python one)

Targets: seg ≤ 33ms (30Hz), depth ≤ 25ms (40Hz).

### Results — 2026-08-05, Python/CPU, 16-core dev container, 640x640 input

Unconstrained threads (ORT default, auto-picks all 16 cores), 100 runs each:

| model | variant | mean |
|---|---|---|
| seg | fp32 | 60.2ms |
| seg | int8 | 250.3ms |
| seg | int4 | 76.9ms |
| depth | fp32 | 164.9ms |
| depth | int8 | 424.4ms |
| depth | int4 | 167.9ms |

Capped threads (`intra_op_num_threads` = 1/2/4, simulates a smaller edge/companion-computer core
budget), 20 iters each, mean/p95 ms:

| model | variant | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| seg | fp32 | 264.5 / 269.8 | 149.0 / 162.3 | 82.9 / 92.3 |
| seg | int8 | 799.4 / 1013.7 | 441.1 / 460.8 | 268.0 / 281.6 |
| seg | int4 | 267.3 / 279.8 | 149.3 / 161.6 | 82.3 / 88.8 |
| depth | fp32 | 736.2 / 750.1 | 409.7 / 501.9 | 207.7 / 220.6 |
| depth | int8 | 1996.5 / 2008.7 | 1058.2 / 1069.4 | 575.6 / 585.3 |
| depth | int4 | 728.5 / 740.7 | 387.5 / 393.5 | 207.5 / 218.5 |

384x384 resolution sweep: pending re-run, see `scripts/bench_vision_models.py` for latest.

### Findings

- **int8 dynamic quantization is consistently slower than fp32** on this CPU, both models, every
  thread count. This CPU has no AVX512-VNNI, so ONNX Runtime's dynamic-quant path pays for
  `DynamicQuantizeLinear`/`DequantizeLinear` around every MatMul without the fused `u8s8` kernel that
  would offset it. Don't ship the int8 variant on non-VNNI hardware.
- **int4 (`MatMulNBitsQuantizer`) roughly matches fp32**, no meaningful win either. Both models are
  compute-bound on the conv backbone, not memory-bound, so weight quantization alone doesn't move
  the needle the way it does on transformer matmul-heavy models.
- **depth misses its 40Hz target by 6-8x in every tested config** (any variant, any thread count, at
  640 resolution). seg misses 30Hz by ~2.5x at best (4 threads, fp32 or int4).
- Next step: re-run at 384x384. If it still doesn't clear target, the seg/depth backbone itself needs
  replacing — the wrapper API (`vision::YoloSegEngine`/`YoloDepthEngine`/`vision::fuse`) was built
  model-agnostic enough that swapping the underlying ONNX model shouldn't require touching
  `PerceptionSnapshot` consumers. We'll still integrate the current YOLO26 code into groundstation
  and check real-world performance there before deciding whether to swap.

## Provenance

Forked from [nurmilkov/BUILD_YOLO](https://github.com/nurmilkov/BUILD_YOLO) (`yolodepth-update`
branch — validated YOLO26 seg+depth via YOLOs-CPP/ONNX). `feature-vision-api` roots that history via
an `--allow-unrelated-histories -s ours` merge, keeping this scaffold's own tree while preserving the
real upstream history as an ancestor.
