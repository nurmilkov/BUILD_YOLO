# BUILD_YOLO Vision Module

A native C++ vision module for object detection, instance segmentation, monocular depth estimation, and optional per-object depth fusion.

The module is being developed for later integration with the BUILD drone and ground-station software. Runtime inference is performed in C++ using OpenCV, ONNX Runtime, and YOLOs-CPP. Python is only needed when exporting models to ONNX.

## Current Status

Implemented:

- Native C++ inference
- YOLO26n-Seg object detection and instance segmentation
- COCO class labels, confidence filtering, and NMS
- MiDaS Small monocular relative-depth estimation
- Separate object-detection and depth APIs
- Optional fusion of segmentation masks with depth maps
- Per-object minimum, maximum, and mean relative depth
- Live 1280×720 camera capture and display
- Asynchronous camera, detection, and depth processing
- On-demand three-frame detection bursts
- Optional continuous detection
- Serialized neural-network inference so detection and depth do not execute simultaneously
- Newest-frame replacement instead of building long processing queues
- Reduced unnecessary `cv::Mat` cloning
- Live camera FPS, inference latency, and result-age display
- Fail-fast worker behavior instead of broad exception handling

Not yet finalized:

- Hardware-specific GPU acceleration
- Confirmed 30 FPS object-detection inference
- Metric distance in metres
- Deployment on the final Linux drone companion computer

## Architecture

Detection and depth are independent modules.

```cpp
ObjectDetector detector(detectorConfig);
DetectionResult detections =
    detector.detect(frame, frameId);
```

```cpp
DepthEstimator depthEstimator(depthConfig);
IndependentDepthResult depth =
    depthEstimator.estimate(frame, frameId);
```

Fusion is optional:

```cpp
FusionResult fusion =
    VisionFusion::attachDepth(
        detections,
        depth);
```

This allows another application to run object detection only, depth only, both at different times, or combine results only when required.

## Processing Design

```text
1280×720 camera frame
        |
        +------------------------+
        |                        |
        v                        v
Object-detection request     Depth request
        |                        |
        v                        v
YOLO26n-Seg                MiDaS Small
        |                        |
        v                        v
Boxes, classes, masks      Relative depth map
        |                        |
        +-----------+------------+
                    |
             Optional fusion
                    |
                    v
 Min / max / mean relative depth
       for each detected object
```

Detection and depth use separate worker threads, but a shared inference mutex prevents both neural networks from running at the same time. Camera capture and display remain responsive while inference is running.

Only the newest pending frame is retained for each worker. Obsolete frames are replaced rather than queued.

## Performance

Measured on:

```text
CPU: Intel Core i7-9700K
GPU: NVIDIA GTX 1060 6 GB
Execution provider: ONNX Runtime CPU
Build: 64-bit Release
Camera: 1280×720
YOLO tensor: 640×640
MiDaS tensor: 256×256
```

Observed results:

| Test | Approximate result |
|---|---:|
| Camera display | 28–34 FPS |
| MiDaS Small isolated average | 24.7 ms |
| MiDaS Small isolated estimated rate | 40.5 FPS |
| MiDaS Small live, depth only | about 19.7 ms |
| MiDaS Small depth-only rate | about 50 FPS |
| YOLO isolated image test | about 55.0 ms |
| YOLO isolated rate | about 18 FPS |
| YOLO live camera | about 110–126 ms |
| YOLO live rate | about 8–9 FPS |

Depth meets the 30-runs-per-second target when used independently. The remaining major performance limitation is YOLO segmentation on the current CPU.

The camera is captured and displayed at 1280×720. The current YOLO ONNX model uses a 640×640 internal input tensor and maps results back to the original camera frame.

## Repository Structure

```text
vision_onnx_starter/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── depth_engine.h
│   ├── depth_estimator.h
│   ├── midas_small_engine.h
│   ├── object_detector.h
│   ├── vision_fusion.h
│   └── vision_types.h
├── src/
│   ├── depth_engine.cpp
│   ├── depth_estimator.cpp
│   ├── depth_estimator_demo.cpp
│   ├── inspect_onnx.cpp
│   ├── main.cpp
│   ├── midas_small_demo.cpp
│   ├── midas_small_engine.cpp
│   ├── object_detector.cpp
│   ├── object_detector_demo.cpp
│   ├── vision_camera.cpp
│   ├── vision_fusion.cpp
│   └── vision_fusion_demo.cpp
├── models/
│   ├── coco.names
│   ├── yolo26n-seg-640.onnx
│   └── midas_v21_small/
│       └── model-small.onnx
├── third_party/
│   └── YOLOs-CPP/
├── test_images/
└── build/
```

`third_party/YOLOs-CPP` is included as a Git submodule.

Local development folders such as `build/`, `.venv/`, OpenCV, and ONNX Runtime installations should not be committed unless intentionally required.

## Requirements

### Common

- C++17 compiler
- CMake
- Git
- OpenCV
- ONNX Runtime
- YOLOs-CPP submodule

### Tested Windows configuration

```text
Windows 10/11
Visual Studio 18 2026
OpenCV 4.15.0-dev
ONNX Runtime 1.28.0 CPU
64-bit Release build
```

The source-level APIs are portable C++. The current setup instructions below are Windows-specific because that is the development machine. Linux deployment will require Linux builds of OpenCV and ONNX Runtime and an appropriate CMake generator.

## Clone

```powershell
git clone --recursive https://github.com/nurmilkov/BUILD_YOLO.git
cd BUILD_YOLO
```

If cloned without submodules:

```powershell
git submodule update --init --recursive
```

## Configure on Windows

Replace the example paths with the local OpenCV and ONNX Runtime locations.

```powershell
cmake -S . -B build -A x64 `
  -DOpenCV_DIR="F:/Coding/Libraries/opencv_install/x64/vc18/lib" `
  -DONNXRUNTIME_ROOT="F:/Coding/Libraries/onnxruntime"
```

## Build

Build everything:

```powershell
cmake --build build --config Release
```

Build individual targets:

```powershell
cmake --build build --config Release --target object_detector_demo
cmake --build build --config Release --target depth_estimator_demo
cmake --build build --config Release --target vision_fusion_demo
cmake --build build --config Release --target midas_small_demo
cmake --build build --config Release --target vision_camera
```

## Runtime DLL Paths on Windows

Before running in a new PowerShell session:

```powershell
$env:PATH = `
"F:\Coding\Libraries\opencv_install\x64\vc18\bin;" +
"F:\Coding\Libraries\onnxruntime\lib;" +
$env:PATH
```

This changes `PATH` only for the current PowerShell window.

## Run the Demos

### Object detection and segmentation

```powershell
.\build\Release\object_detector_demo.exe `
  .\test_images\test.jpg
```

### MiDaS Small benchmark

```powershell
.\build\Release\midas_small_demo.exe `
  .\test_images\test.jpg
```

### Independent depth API

```powershell
.\build\Release\depth_estimator_demo.exe `
  .\test_images\test.jpg
```

### Detection-depth fusion

```powershell
.\build\Release\vision_fusion_demo.exe `
  .\test_images\test.jpg
```

### Live camera

```powershell
.\build\Release\vision_camera.exe
```

Live controls:

```text
D       toggle continuous detection
Space   request a three-frame detection burst
Q       exit
Escape  exit
```

The top status bar displays camera FPS, detection latency, detection result age, depth latency, depth result age, and fusion status.

## Model Configuration

The live camera currently uses:

```cpp
detectorConfig.modelPath =
    R"(models\yolo26n-seg-640.onnx)";

depthConfig.modelPath =
    R"(models\midas_v21_small\model-small.onnx)";

depthConfig.backend =
    DepthBackend::MidasSmall;
```

Detection thresholds:

```cpp
detectorConfig.confidenceThreshold = 0.35f;
detectorConfig.iouThreshold = 0.45f;
```

## Depth Output

MiDaS Small produces relative depth, not calibrated physical distance.

For every detected object, fusion calculates:

```text
minimum relative depth
maximum relative depth
mean relative depth
```

The values are calculated over the object's segmentation mask rather than over its full rectangular bounding box.

Relative depth cannot be assumed to represent metres. Metric distance would require camera calibration and a suitable metric-depth model, stereo cameras, LiDAR, ultrasonic or other range sensors, or another validated distance-estimation method.

## Copying and Queue Behaviour

The live implementation is designed to reduce avoidable copying:

- one immutable shared camera frame is provided to inference workers;
- workers retain only the newest pending frame;
- completed `cv::Mat` results use reference-counted storage;
- depth snapshots copy matrix headers rather than full pixel buffers;
- segmentation masks share one visualization overlay;
- one display copy is retained because drawing must not modify inference input.

This is not completely zero-copy. Camera ownership and display annotation still require controlled copies.

## Error Policy

The live camera application uses fail-fast worker threads. Broad `try/catch` handlers were removed so unexpected inference failures are not silently converted into a partially functioning state.

An exception escaping a worker thread terminates the process.

## Platform and Acceleration Policy

CPU inference remains the portable baseline.

GPU acceleration has intentionally not been hardcoded because the final Linux hardware is not yet confirmed. ONNX Runtime can later use a hardware-appropriate execution provider without changing the public detection and depth APIs.

Possible future backends include:

```text
CUDA or TensorRT    NVIDIA hardware
OpenVINO            supported Intel hardware
CPU                 portable fallback
Other providers     selected for the final companion computer
```

The target execution provider should be chosen only after the Linux companion computer and GPU are known.

## Current Limitations

- YOLO segmentation does not yet reach 30 inference FPS on the tested CPU.
- Depth and detections are relative to different camera frames when requested at different times.
- Fusion is accepted only when frame IDs are sufficiently close.
- Depth is relative, not metric.
- The current YOLO model recognizes the standard COCO classes.
- GPU acceleration is not configured.
- Final Linux deployment has not been tested.
- 1280×720 is the camera resolution; YOLO currently uses a 640×640 model tensor.

## Next Steps

1. Send the modular CPU version for integration feedback.
2. Confirm the exact Linux companion-computer hardware.
3. Clarify whether “720p” refers to camera capture or the YOLO input tensor.
4. Choose the matching ONNX Runtime execution provider.
5. Optimize YOLO toward 30 FPS on the final hardware.
6. Add repeatable benchmarks for detection, depth, and combined scheduling.
7. Integrate structured results with the drone or ground-station control code.

## License Note

Before commercial, proprietary, military, or otherwise restricted deployment, review the licences and model terms for:

- YOLOs-CPP
- Ultralytics and the YOLO model weights
- MiDaS Small
- OpenCV
- ONNX Runtime
- any future acceleration provider or model

## Author

Developed as part of the BUILD drone vision and ground-station project.
