"""
Thread x resolution latency benchmark for exported vision models.
Mirrors vision/test/perception_test.cpp's fp32/int8/int4 x 1/2/4-thread
sweep, but in Python via onnxruntime SessionOptions - use this to pick
a variant/thread-count/resolution before paying for a full C++ build.

Run: python bench_vision_models.py
"""
import time
import numpy as np
import cv2
import onnxruntime as ort

MODELS_DIR = "/root/models/vision"
IMG_PATH = "sample.jpeg"

STEMS = ["yolo26n-seg", "yolo26n-depth"]
VARIANTS = ["fp32", "int8", "int4"]
THREAD_COUNTS = [1, 2, 4]
RESOLUTIONS = [384, 384]
WARMUP = 3
ITERS = 20

TARGET_MS = {"yolo26n-seg": 33.0, "yolo26n-depth": 25.0}
TARGET_HZ = {"yolo26n-seg": "30Hz", "yolo26n-depth": "40Hz"}


def model_path(stem: str, variant: str) -> str:
    suffix = "" if variant == "fp32" else f".{variant}"
    return f"{MODELS_DIR}/{stem}{suffix}.onnx"


def load_input(resolution: int, img):
    img_resized = cv2.resize(img, (resolution, resolution))
    tensor = img_resized.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(tensor, axis=0)


def bench(path: str, threads: int, input_tensor: np.ndarray):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for _ in range(WARMUP):
        session.run(None, {input_name: input_tensor})

    samples = []
    for _ in range(ITERS):
        start = time.perf_counter()
        session.run(None, {input_name: input_tensor})
        samples.append((time.perf_counter() - start) * 1000.0)

    samples.sort()
    mean_ms = sum(samples) / len(samples)
    p95_ms = samples[int(0.95 * (len(samples) - 1))]
    return mean_ms, p95_ms


def main():
    img = cv2.imread(IMG_PATH)
    if img is None:
        raise FileNotFoundError(f"Cannot find {IMG_PATH}")

    header = f"{'task':<12} {'variant':<8} {'res':>6} {'threads':>8} {'mean_ms':>10} {'p95_ms':>10} {'verdict':>10}"
    print(header)

    for stem in STEMS:
        target = TARGET_MS[stem]
        for variant in VARIANTS:
            path = model_path(stem, variant)
            for resolution in RESOLUTIONS:
                input_tensor = load_input(resolution, img)
                for threads in THREAD_COUNTS:
                    try:
                        mean_ms, p95_ms = bench(path, threads, input_tensor)
                        verdict = "MEETS" if mean_ms <= target else "MISSES"
                        print(f"{stem:<12} {variant:<8} {resolution:>6} {threads:>8} {mean_ms:>10.2f} {p95_ms:>10.2f} {verdict:>10}"
                              f" (target <= {target}ms/{TARGET_HZ[stem]})")
                    except Exception as e:
                        print(f"{stem:<12} {variant:<8} {resolution:>6} {threads:>8}  FAIL: {e}")


if __name__ == "__main__":
    main()
