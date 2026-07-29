<<<<<<< Updated upstream
[README.md](https://github.com/user-attachments/files/30427241/README.md)
=======
>>>>>>> Stashed changes
# BUILD_YOLO Vision Module

A native C++ computer-vision prototype for object detection and instance segmentation using YOLO11, OpenCV, and ONNX Runtime.

The project is being developed as a vision module that can later integrate directly with a larger C/C++ ground-station system.

## Current Status

Implemented:

- Native C++ inference
- YOLO11n-Seg ONNX model loading
- Object detection
- COCO class identification
- Confidence filtering
- Class-aware Non-Maximum Suppression (NMS)
- Bounding-box conversion to the original image size
- Per-object instance segmentation masks
- Annotated detection and segmentation images

Planned:

- Monocular depth estimation
- Relative or metric depth per detected object
- Video and live-camera input
- Reusable C++ classes and API
- Ground-station integration

## Example Results

The current implementation produces:

- `results/detections.jpg` — bounding boxes, classes, and confidence values
- `results/segmentation.jpg` — per-object segmentation masks and bounding boxes

## Processing Pipeline

```text
Input image
    |
    v
OpenCV image loading
    |
    v
Letterbox resize to 640x640
    |
    v
BGR to RGB conversion
    |
    v
Normalization and HWC-to-CHW conversion
    |
    v
ONNX Runtime inference
    |
    +--> Detection tensor: [1, 116, 8400]
    |
    +--> Prototype-mask tensor: [1, 32, 160, 160]
    |
    v
Confidence filtering and class-aware NMS
    |
    v
Bounding-box scaling to the original image
    |
    v
Instance-mask reconstruction
    |
    v
Annotated output image
```

For the exported YOLO11n-Seg model, the 116 detection channels contain:

```text
4 bounding-box values
80 COCO class scores
32 segmentation-mask coefficients
```

## Technology Stack

- C++17
- CMake
- Microsoft Visual C++
- OpenCV
- ONNX Runtime
- YOLO11n-Seg
- Python only for exporting the pretrained model to ONNX

Python is not required when running the final C++ executable.

## Repository Structure

```text
vision_onnx_starter/
├── CMakeLists.txt
├── README.md
├── src/
│   └── main.cpp
├── models/
│   └── yolo11n-seg.onnx
├── test_images/
│   └── test.jpg
└── results/
    ├── detections.jpg
    └── segmentation.jpg
```

The following local folders are intentionally not included in Git:

```text
build/
.venv/
OpenCV installation
ONNX Runtime installation
Visual Studio files
```

External libraries should be installed separately on each development machine.

## Requirements

### Build Tools

- Windows 10 or Windows 11
- Visual Studio with **Desktop development with C++**
- CMake 3.20 or newer
- Git

### Libraries

- OpenCV
- ONNX Runtime Windows x64 CPU package

The project currently uses dynamically linked versions of OpenCV and ONNX Runtime.

## Installing ONNX Runtime

Download the Windows x64 CPU ZIP from the official ONNX Runtime releases page.

Use the package named similarly to:

```text
onnxruntime-win-x64-<version>.zip
```

Do not use the ARM64, Linux, macOS, source-code, or GPU package for the initial CPU setup.

Extract it so the folder contains:

```text
onnxruntime/
├── include/
│   └── onnxruntime_cxx_api.h
└── lib/
    ├── onnxruntime.lib
    └── onnxruntime.dll
```

Example development path:

```text
F:\Coding\Libraries\onnxruntime
```

## Installing OpenCV

OpenCV must be compatible with the Visual Studio compiler used to build the project.

If the official prebuilt OpenCV Windows package is incompatible with your Visual Studio version, build OpenCV from source:

```powershell
git clone --branch 4.x --depth 1 `
  https://github.com/opencv/opencv.git `
  F:\Coding\Libraries\opencv_source
```

Configure it:

```powershell
cmake `
  -S "F:\Coding\Libraries\opencv_source" `
  -B "F:\Coding\Libraries\opencv_build" `
  -A x64 `
  -DCMAKE_INSTALL_PREFIX="F:/Coding/Libraries/opencv_install" `
  -DBUILD_SHARED_LIBS=ON `
  -DBUILD_TESTS=OFF `
  -DBUILD_PERF_TESTS=OFF `
  -DBUILD_EXAMPLES=OFF `
  -DBUILD_opencv_python3=OFF `
  -DBUILD_opencv_java=OFF `
  -DBUILD_opencv_apps=OFF
```

Build and install it:

```powershell
cmake --build "F:\Coding\Libraries\opencv_build" `
  --config Release `
  --target INSTALL `
  --parallel 8
```

## Configure the Project

Open PowerShell in the repository root:

```powershell
cd F:\Coding\Projects\BUILD_YOLO\vision_onnx_starter
```

Configure with CMake:

```powershell
cmake -S . -B build `
  -A x64 `
  -DOpenCV_DIR="F:/Coding/Libraries/opencv_install/x64/vc18/lib" `
  -DONNXRUNTIME_ROOT="F:/Coding/Libraries/onnxruntime"
```

The OpenCV directory may differ depending on your compiler and installation. Point `OpenCV_DIR` to the directory containing `OpenCVConfig.cmake`.

## Build

```powershell
cmake --build build --config Release
```

The executable will normally be created at:

```text
build\Release\vision_test.exe
```

## Runtime DLL Paths

Before running in a new PowerShell window, add the OpenCV and ONNX Runtime DLL directories to `PATH`:

```powershell
$env:PATH = `
"F:\Coding\Libraries\opencv_install\x64\vc18\bin;" +
"F:\Coding\Libraries\onnxruntime\lib;" +
$env:PATH
```

These values only affect the current PowerShell session.

## Run Detection and Segmentation

```powershell
.\build\Release\vision_test.exe `
  ".\test_images\test.jpg" `
  ".\models\yolo11n-seg.onnx"
```

The current segmentation version saves:

```text
results\segmentation.jpg
```

Open it with:

```powershell
Start-Process ".\results\segmentation.jpg"
```

## Exporting the YOLO Model

The C++ application runs the ONNX model directly. Python is only used once to download and export the pretrained YOLO weights.

Create and activate a Python 3.12 virtual environment:

```powershell
py -3.12 -m venv .venv

Set-ExecutionPolicy `
  -Scope Process `
  -ExecutionPolicy Bypass

.\.venv\Scripts\Activate.ps1
```

Install the export tools:

```powershell
python -m pip install --upgrade pip
python -m pip install ultralytics onnx
```

Export YOLO11n-Seg:

```powershell
yolo export `
  model=yolo11n-seg.pt `
  format=onnx `
  imgsz=640 `
  simplify=True
```

Move the generated file into:

```text
models\yolo11n-seg.onnx
```

The `.venv` folder and original `.pt` file should not be committed.

## Configuration Values

Important constants are currently located near the top of `src/main.cpp`:

```cpp
constexpr float kConfidenceThreshold = 0.35F;
constexpr float kNmsThreshold = 0.45F;
constexpr float kMaskThreshold = 0.50F;
```

- `kConfidenceThreshold` removes weak detections.
- `kNmsThreshold` controls how aggressively overlapping boxes are removed.
- `kMaskThreshold` converts the predicted floating-point mask into a binary object mask.

## Current Limitations

- Inference currently runs on the CPU.
- Input is currently a single image.
- The model only recognizes the standard 80 COCO classes.
- Segmentation quality depends on the pretrained model.
- Depth estimation is not integrated yet.
- The implementation is still contained mainly in `main.cpp` and has not yet been refactored into reusable classes.
- The current model produces object masks and detections but not physical distance in metres.

## Next Development Milestone

The next major step is depth estimation:

```text
Input image
    |
    +--> YOLO11n-Seg
    |       |
    |       +--> Object detections
    |       +--> Per-object masks
    |
    +--> Depth-estimation ONNX model
            |
            +--> Full-image depth map

Object mask + depth map
            |
            v
Median depth value for each detected object
```

The first depth implementation will likely use relative depth. Metric distance in metres may require a metric-depth model, camera calibration, stereo vision, or a dedicated depth sensor.

After depth estimation works, the project should be refactored into reusable components:

```text
include/
├── vision_types.hpp
├── yolo_segmenter.hpp
├── depth_estimator.hpp
└── vision_system.hpp

src/
├── main.cpp
├── yolo_segmenter.cpp
├── depth_estimator.cpp
└── vision_system.cpp
```

The intended final API could resemble:

```cpp
VisionSystem vision{
    "models/yolo11n-seg.onnx",
    "models/depth-model.onnx"
};

VisionResult result = vision.process(frame);
```

## License Note

The repository contains integration code and an exported pretrained model. Before commercial, proprietary, or restricted deployment, review the licenses of:

- Ultralytics
- YOLO model weights
- OpenCV
- ONNX Runtime
- Any future depth-estimation model

## Author

Developed as part of the BUILD drone ground-station project.
