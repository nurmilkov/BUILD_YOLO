"""
Thread-sweep latency benchmark for exported vision models.
Mirrors vision/test/perception_test.cpp's fp32/int8/int4 x 1/2/4-thread
sweep, but in Python via onnxruntime SessionOptions - use this to pick
a variant/thread-count before paying for a full C++ build.

Covers every model export_yolo26_onnx.py produces: the dynamic-axis fp32
model, its int8/int4 quantizations, and the static-shape fp32 variants.
Each model is fed at its own input size - the static exports declare a
fixed HxW, the dynamic ones are run at RESOLUTION (bump it and re-run to
compare a different compute canvas).

Run: python bench_yolo26_onnx.py [--models-dir DIR] [--image PATH]

Both arguments are optional; without them the defaults below are used.
"""
import argparse
import time
import numpy as np
import cv2
import onnxruntime as ort

MODELS_DIR = "/root/models/vision"
IMG_PATH = "sample.jpeg"

STEMS = ["yolo26n-seg", "yolo26n-depth"]
VARIANTS = ["fp32", "int8", "int4"]
STATIC_RESOLUTIONS = [384, 480]  # keep in sync with export_yolo26_onnx.py
THREAD_COUNTS = [1, 2, 4]
RESOLUTION = 384
WARMUP = 3
ITERS = 20

TARGET_MS = {"yolo26n-seg": 33.0, "yolo26n-depth": 25.0}
TARGET_HZ = {"yolo26n-seg": "30Hz", "yolo26n-depth": "40Hz"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", default=MODELS_DIR,
                        help=f"directory holding the exported .onnx files (default: {MODELS_DIR})")
    parser.add_argument("--image", default=IMG_PATH,
                        help=f"input image to feed the sweep (default: {IMG_PATH})")
    return parser.parse_args()


def variants_for(models_dir: str, stem: str):
    """Every benchmarkable export for one stem, as (label, path) pairs.

    Mirrors export_yolo26_onnx.py's outputs; -prep.onnx is skipped since it is a
    quantization intermediate, not a deployable model.
    """
    entries = []
    for variant in VARIANTS:
        suffix = "" if variant == "fp32" else f".{variant}"
        entries.append((variant, f"{models_dir}/{stem}{suffix}.onnx"))
    for resolution in STATIC_RESOLUTIONS:
        entries.append((f"fp32-{resolution}", f"{models_dir}/{stem}-{resolution}.onnx"))
    return entries


def load_image(img_path: str):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot find {img_path}")
    return img


def make_tensor(img, height: int, width: int) -> np.ndarray:
    img_resized = cv2.resize(img, (width, height))
    tensor = img_resized.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(tensor, axis=0)


def input_hw(session) -> tuple:
    """Input HxW the model demands - its declared static shape, else RESOLUTION.

    The static exports fix NCHW to concrete ints; the dynamic ones carry symbolic
    dim_params ('height'/'width'), which arrive here as str and mean "caller picks".
    """
    shape = session.get_inputs()[0].shape
    height = shape[2] if isinstance(shape[2], int) else RESOLUTION
    width = shape[3] if isinstance(shape[3], int) else RESOLUTION
    return height, width


def bench(path: str, threads: int, img, tensor_cache: dict):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    height, width = input_hw(session)
    if (height, width) not in tensor_cache:
        tensor_cache[(height, width)] = make_tensor(img, height, width)
    input_tensor = tensor_cache[(height, width)]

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
    return mean_ms, p95_ms, f"{height}x{width}"


def main():
    args = parse_args()
    img = load_image(args.image)
    tensor_cache = {}

    print(f"models dir: {args.models_dir}")
    print(f"image: {args.image}")
    print(f"dynamic-axis resolution: {RESOLUTION}x{RESOLUTION} (static exports use their own)")
    header = (f"{'task':<14} {'variant':<10} {'threads':>8} {'input':>10} "
              f"{'mean_ms':>10} {'p95_ms':>10} {'verdict':>10}")
    print(header)

    for stem in STEMS:
        target = TARGET_MS[stem]
        for label, path in variants_for(args.models_dir, stem):
            for threads in THREAD_COUNTS:
                try:
                    mean_ms, p95_ms, res = bench(path, threads, img, tensor_cache)
                    verdict = "MEETS" if mean_ms <= target else "MISSES"
                    print(f"{stem:<14} {label:<10} {threads:>8} {res:>10} "
                          f"{mean_ms:>10.2f} {p95_ms:>10.2f} {verdict:>10}"
                          f" (target <= {target}ms/{TARGET_HZ[stem]})")
                except Exception as e:
                    print(f"{stem:<14} {label:<10} {threads:>8}  FAIL: {e}")


if __name__ == "__main__":
    main()
