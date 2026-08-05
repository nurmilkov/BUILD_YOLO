import time
import numpy as np
import cv2
import onnxruntime as ort

models = [
    "/root/models/vision/yolo26n-seg.onnx", 
    "/root/models/vision/yolo26n-seg.int8.onnx", 
    "/root/models/vision/yolo26n-seg.int4.onnx",
    "/root/models/vision/yolo26n-depth.onnx", 
    "/root/models/vision/yolo26n-depth.int8.onnx", 
    "/root/models/vision/yolo26n-depth.int4.onnx"
]

img_path = "sample.jpeg"
img = cv2.imread(img_path)

if img is None:
    print(f"FAIL: Cannot find {img_path}")
    exit()

# Scale to 640x640
img_resized = cv2.resize(img, (640, 640))

# Convert HWC to CHW format, normalize 0-1
input_tensor = img_resized.transpose(2, 0, 1).astype(np.float32) / 255.0
# Add batch dimension: [1, 3, 640, 640]
input_tensor = np.expand_dims(input_tensor, axis=0)

for m in models:
    try:
        print(f"--- Testing {m} ---")
        # Load raw ONNX
        session = ort.InferenceSession(m, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        
        # Warmup
        session.run(None, {input_name: input_tensor})
        
        # Benchmark
        runs = 100
        start = time.time()
        for _ in range(runs):
            session.run(None, {input_name: input_tensor})
        end = time.time()
        
        total = end - start
        print(f"PASS. {runs} runs: {total:.4f}s. Avg: {total/runs:.4f}s.\n")
    except Exception as e:
        print(f"FAIL: {m}. Error: {e}\n")