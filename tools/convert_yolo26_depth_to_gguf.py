from __future__ import annotations

import argparse
from pathlib import Path

import gguf
import numpy as np
import torch


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert fused YOLO26 Depth PyTorch weights "
            "to a GGUF tensor container."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to yolo26n-depth.pt",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output GGUF path",
    )

    parser.add_argument(
        "--type",
        choices=("f32", "f16"),
        default="f16",
        help="Storage type for floating-point weight tensors",
    )

    return parser.parse_args()


def load_fused_model(model_path: Path) -> torch.nn.Module:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Input model does not exist: {model_path.resolve()}"
        )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict):
        model = checkpoint.get("model")

        if model is None:
            model = checkpoint.get("ema")
    else:
        model = checkpoint

    if model is None:
        raise RuntimeError(
            "Could not find 'model' or 'ema' inside checkpoint"
        )

    model = model.float().eval()

    if not hasattr(model, "fuse"):
        raise RuntimeError(
            "Loaded model does not provide fuse()"
        )

    model.fuse(verbose=False)
    return model


def convert_tensor(
    name: str,
    tensor: torch.Tensor,
    storage_type: str,
) -> np.ndarray:
    array = (
        tensor.detach()
        .cpu()
        .contiguous()
        .numpy()
    )

    if not np.issubdtype(array.dtype, np.floating):
        return np.ascontiguousarray(array)

    # Keep one-dimensional bias tensors as FP32.
    # Store convolution and matrix weights as FP16 when requested.
    if storage_type == "f16" and array.ndim >= 2:
        array = array.astype(
            np.float16,
            copy=False,
        )
    else:
        array = array.astype(
            np.float32,
            copy=False,
        )

    return np.ascontiguousarray(array)


def main() -> None:
    arguments = parse_arguments()

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = load_fused_model(arguments.input)
    state_dict = model.state_dict()

    writer = gguf.GGUFWriter(
        str(arguments.output),
        "yolo26-depth",
    )

    writer.add_name("YOLO26n Depth")
    writer.add_description(
        "Ultralytics YOLO26n metric depth model"
    )

    writer.add_uint32(
        "yolo26_depth.input_width",
        640,
    )

    writer.add_uint32(
        "yolo26_depth.input_height",
        640,
    )

    writer.add_uint32(
        "yolo26_depth.output_width",
        160,
    )

    writer.add_uint32(
        "yolo26_depth.output_height",
        160,
    )

    writer.add_string(
        "yolo26_depth.task",
        "metric-depth",
    )

    writer.add_string(
        "yolo26_depth.tensor_layout",
        "pytorch",
    )

    writer.add_string(
        "yolo26_depth.storage_type",
        arguments.type,
    )

    tensor_count = 0
    parameter_count = 0
    byte_count = 0

    for name, tensor in state_dict.items():
        array = convert_tensor(
            name,
            tensor,
            arguments.type,
        )

        writer.add_tensor(
            name,
            array,
            raw_shape=tuple(array.shape),
        )

        tensor_count += 1
        parameter_count += array.size
        byte_count += array.nbytes

        print(
            f"{tensor_count:3d}  "
            f"{name:75s} "
            f"shape={str(array.shape):24s} "
            f"dtype={str(array.dtype):8s} "
            f"bytes={array.nbytes}"
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print()
    print("Conversion completed")
    print(f"Input: {arguments.input}")
    print(f"Output: {arguments.output}")
    print(f"Tensors: {tensor_count}")
    print(f"Parameters: {parameter_count}")
    print(
        "Tensor data size: "
        f"{byte_count / (1024 * 1024):.2f} MiB"
    )
    print(
        "GGUF file size: "
        f"{arguments.output.stat().st_size / (1024 * 1024):.2f} MiB"
    )


if __name__ == "__main__":
    main()