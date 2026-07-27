# Vision ONNX Starter

This starter verifies that a Windows C++ program can use OpenCV and ONNX Runtime.

## Configure

```powershell
cmake -S . -B build `
  -A x64 `
  -DOpenCV_DIR="D:/Libraries/opencv/build" `
  -DONNXRUNTIME_ROOT="D:/Libraries/onnxruntime-win-x64-<version>"
```

## Build

```powershell
cmake --build build --config Release
```

## Run

```powershell
.\build\Release\vision_test.exe
```

Expected output:

```text
OpenCV version: 4.x.x
OpenCV test image: 100x100
ONNX Runtime initialized successfully.
Setup test passed.
```
