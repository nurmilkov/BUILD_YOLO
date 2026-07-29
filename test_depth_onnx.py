from pathlib import Path
import json
import time

import cv2
import numpy as np
import onnxruntime as ort


MODEL_PATH = Path(r"models\depth_anything_v2_small\onnx\model.onnx")
CONFIG_PATH = Path(r"models\depth_anything_v2_small\preprocessor_config.json")
IMAGE_PATH = Path(r"test_images\test.jpg")
OUTPUT_DIR = Path(r"results\depth_test")


def round_to_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple) * multiple))


def preprocess(image_bgr: np.ndarray, config: dict) -> tuple[np.ndarray, tuple[int, int]]:
    original_h, original_w = image_bgr.shape[:2]

    target_h = int(config["size"]["height"])
    target_w = int(config["size"]["width"])
    multiple = int(config.get("ensure_multiple_of", 14))

    # Resize while preserving the original aspect ratio.
    scale = min(target_w / original_w, target_h / original_h)

    resized_w = round_to_multiple(original_w * scale, multiple)
    resized_h = round_to_multiple(original_h * scale, multiple)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(
        image_rgb,
        (resized_w, resized_h),
        interpolation=cv2.INTER_CUBIC,
    )

    tensor = resized.astype(np.float32)

    if config.get("do_rescale", True):
        tensor *= float(config.get("rescale_factor", 1.0 / 255.0))

    if config.get("do_normalize", True):
        mean = np.asarray(config["image_mean"], dtype=np.float32)
        std = np.asarray(config["image_std"], dtype=np.float32)
        tensor = (tensor - mean) / std

    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)

    return np.ascontiguousarray(tensor, dtype=np.float32), (original_w, original_h)


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing config: {CONFIG_PATH}")

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Missing image: {IMAGE_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise RuntimeError(f"Could not load image: {IMAGE_PATH}")

    tensor, original_size = preprocess(image, config)

    print("Prepared input shape:", tensor.shape)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]

    print("Input name:", input_info.name)
    print("Model input shape:", input_info.shape)
    print("Output name:", output_info.name)
    print("Model output shape:", output_info.shape)

    # Warm-up
    for _ in range(3):
        session.run(None, {input_info.name: tensor})

    start = time.perf_counter()
    outputs = session.run(None, {input_info.name: tensor})
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    depth = np.squeeze(outputs[0]).astype(np.float32)

    print("Actual output shape:", depth.shape)
    print("Minimum depth value:", float(depth.min()))
    print("Maximum depth value:", float(depth.max()))
    print(f"Inference time: {elapsed_ms:.3f} ms")

    depth_resized = cv2.resize(
        depth,
        original_size,
        interpolation=cv2.INTER_CUBIC,
    )

    depth_min = float(depth_resized.min())
    depth_max = float(depth_resized.max())

    normalized = (
        (depth_resized - depth_min)
        / max(depth_max - depth_min, 1e-6)
    )

    depth_u8 = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)

    combined = np.hstack((image, depth_color))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    depth_path = OUTPUT_DIR / "depth_map.png"
    combined_path = OUTPUT_DIR / "image_and_depth.png"
    raw_path = OUTPUT_DIR / "depth_raw.npy"

    if not cv2.imwrite(str(depth_path), depth_color):
        raise RuntimeError(f"Could not save {depth_path}")

    if not cv2.imwrite(str(combined_path), combined):
        raise RuntimeError(f"Could not save {combined_path}")

    np.save(raw_path, depth_resized)

    print("Saved:", depth_path.resolve())
    print("Saved:", combined_path.resolve())
    print("Saved:", raw_path.resolve())


if __name__ == "__main__":
    main()
