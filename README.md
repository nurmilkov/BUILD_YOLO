<<<<<<< HEAD
[README.md](https://github.com/user-attachments/files/30499177/README.md)
=======
>>>>>>> a09fb80 (Add realtime threaded vision pipeline and camera demo)
# BUILD_YOLO

C++ vision pipeline that combines:

- YOLO26n object detection
- Instance segmentation
- Monocular depth estimation
- One relative-depth value per detected object
- Near / medium / far depth classification
- Annotated output images

The project exposes one main C++ API:

```cpp
VisionPipeline pipeline(config);
VisionResult result = pipeline.processFrame(frame);
```

Internally, the pipeline uses two ONNX models:

1. `YOLO26n-Seg` for detection and segmentation
2. `Depth Anything V2 Small` for relative depth estimation

## Important limitation

The depth model returns **relative depth**, not guaranteed distance in meters.

A larger normalized depth value currently means that an object appears nearer within the current frame. Metric distance requires calibration, a metric-depth model, stereo vision, LiDAR, or another distance sensor.

## Repository structure

```text
BUILD_YOLO/
├── include/
│   ├── depth_engine.h
│   ├── vision_pipeline.h
│   └── vision_types.h
├── src/
│   ├── depth_engine.cpp
│   ├── vision_pipeline.cpp
│   ├── vision_demo.cpp
│   ├── depth_test.cpp
│   └── main.cpp
├── models/
│   ├── yolo26n-seg-640.onnx
│   ├── coco.names
│   └── depth_anything_v2_small/
│       ├── config.json
│       ├── preprocessor_config.json
│       └── onnx/
│           └── model_int8.onnx
├── third_party/
│   └── YOLOs-CPP/
├── test_images/
├── results/
├── CMakeLists.txt
└── README.md
```

## Requirements

- Windows 10 or Windows 11
- Visual Studio with Desktop development with C++
- CMake
- OpenCV
- ONNX Runtime
- Git

Tested configuration:

```text
OpenCV 4.15.0-dev
ONNX Runtime 1.28.0 CPU
Visual Studio 18 2026
64-bit Release build
```

## Clone the repository

The project uses YOLOs-CPP as a Git submodule.

```powershell
git clone --recursive https://github.com/nurmilkov/BUILD_YOLO.git
cd BUILD_YOLO
```

When cloned without `--recursive`:

```powershell
git submodule update --init --recursive
```

## Configure

Replace the example paths with the OpenCV and ONNX Runtime paths on the target computer.

```powershell
cmake `
  -S . `
  -B build `
  -A x64 `
  -DOpenCV_DIR="PATH_TO_OPENCV_CONFIG" `
  -DONNXRUNTIME_ROOT="PATH_TO_ONNXRUNTIME"
```

Example used during development:

```powershell
cmake `
  -S . `
  -B build `
  -A x64 `
  -DOpenCV_DIR="F:/Coding/Libraries/opencv_install/x64/vc18/lib" `
  -DONNXRUNTIME_ROOT="F:/Coding/Libraries/onnxruntime"
```

## Build

```powershell
cmake --build build --config Release
```

The integrated demo executable is created at:

```text
build/Release/vision_demo.exe
```

## Set runtime DLL paths

Before running, add the OpenCV and ONNX Runtime DLL folders to `PATH` for the current PowerShell session.

```powershell
$env:PATH = `
"PATH_TO_OPENCV_BIN;" +
"PATH_TO_ONNXRUNTIME_LIB;" +
$env:PATH
```

Example:

```powershell
$env:PATH = `
"F:\Coding\Libraries\opencv_install\x64\vc18\bin;" +
"F:\Coding\Libraries\onnxruntime\lib;" +
$env:PATH
```

## Run the integrated demo

```powershell
.\build\Release\vision_demo.exe
```

The demo:

1. Loads the YOLO segmentation model.
2. Loads the depth model.
3. Reads the test image.
4. Detects and segments objects.
5. Produces a relative-depth map.
6. Calculates the median depth inside every object mask.
7. Labels every object as `near`, `medium`, or `far`.
8. Saves an annotated output image.

Output:

```text
results/vision_pipeline_output.jpg
```

## Basic API usage

```cpp
#include <opencv2/opencv.hpp>
#include "vision_pipeline.h"

int main()
{
    VisionConfig config;

    config.yoloModelPath =
        "models/yolo26n-seg-640.onnx";

    config.depthModelPath =
        "models/depth_anything_v2_small/onnx/model_int8.onnx";

    config.labelsPath =
        "models/coco.names";

    config.useGpu = false;
    config.confidenceThreshold = 0.35f;
    config.iouThreshold = 0.45f;

    // Create once and reuse. Model loading is expensive.
    VisionPipeline pipeline(config);

    cv::Mat frame = cv::imread("test_images/test.jpg");

    if (frame.empty())
    {
        return 1;
    }

    VisionResult result = pipeline.processFrame(frame);

    for (const VisionObject& object : result.objects)
    {
        std::cout
            << object.className
            << " confidence=" << object.confidence
            << " relativeDepth=" << object.relativeDepth
            << " zone=" << object.depthZone
            << '\n';
    }

    cv::imwrite(
        "results/output.jpg",
        result.annotatedFrame);

    return 0;
}
```

## Returned data

Each `VisionObject` contains:

```cpp
object.classId;
object.className;
object.confidence;
object.box;
object.mask;
object.relativeDepth;
object.depthZone;
```

The complete `VisionResult` also contains:

```cpp
result.objects;
result.rawDepth;
result.normalizedDepth;
result.colorizedDepth;
result.annotatedFrame;
result.yoloTimeMs;
result.depthTimeMs;
result.totalTimeMs;
```

## Camera example

```cpp
#include <opencv2/opencv.hpp>
#include "vision_pipeline.h"

int main()
{
    VisionConfig config;

    config.yoloModelPath =
        "models/yolo26n-seg-640.onnx";

    config.depthModelPath =
        "models/depth_anything_v2_small/onnx/model_int8.onnx";

    config.labelsPath =
        "models/coco.names";

    VisionPipeline pipeline(config);

    cv::VideoCapture camera(0);

    if (!camera.isOpened())
    {
        return 1;
    }

    while (true)
    {
        cv::Mat frame;
        camera >> frame;

        if (frame.empty())
        {
            break;
        }

        VisionResult result = pipeline.processFrame(frame);

        cv::imshow(
            "Integrated Vision",
            result.annotatedFrame);

        if (cv::waitKey(1) == 27)
        {
            break;
        }
    }

    return 0;
}
```

Press `Esc` to exit.



## Live Camera Demo

The repository includes a live camera demo that runs:

- YOLO26 object detection and segmentation on every frame
- Depth Anything in a background thread
- object-relative depth using the newest available depth map
- annotated boxes, masks, confidence, and depth zones

The threaded design prevents the slow depth model from blocking the camera feed.

### Build

Configure the project first:

```powershell
cmake `
  -S . `
  -B build `
  -A x64 `
  -DOpenCV_DIR="PATH_TO_OPENCV_CONFIG" `
  -DONNXRUNTIME_ROOT="PATH_TO_ONNXRUNTIME"




## Current performance

Development machine:

```text
Intel Core i7-9700K
CPU execution
640x640 YOLO input
```

Integrated test result:

```text
Objects detected: 12
YOLO time: approximately 59 ms
Depth time: approximately 1045 ms
Total time: approximately 1123 ms
```

The current pipeline is a working prototype, but depth estimation is the main CPU bottleneck.

A practical optimization is:

```text
YOLO: run every frame
Depth: run every N frames
```

The last valid depth map can be reused between depth updates.

## How the fusion works

YOLO returns:

- class ID
- class name
- confidence
- bounding box
- segmentation mask

Depth Anything returns one relative-depth value per pixel.

The pipeline calculates the median normalized-depth value inside each segmentation mask. This produces one relative-depth value for every detected object.

## Model files

Main models used by the integrated pipeline:

```text
models/yolo26n-seg-640.onnx
models/depth_anything_v2_small/onnx/model_int8.onnx
models/coco.names
```

## License notice

This project uses YOLOs-CPP as a Git submodule.

YOLOs-CPP is licensed under AGPL-3.0. Confirm that this license is acceptable before using the project in proprietary or closed-source software.

The included machine-learning models may have their own licenses and usage conditions. Review the corresponding model documentation before production deployment.
