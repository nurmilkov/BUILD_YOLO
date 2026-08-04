from pathlib import Path
from typing import Any

import torch
from torch import nn


MODEL_PATH = Path("yolo26n-depth.pt")
INPUT_SIZE = 640


def describe_value(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return (
            f"Tensor shape={tuple(value.shape)}, "
            f"dtype={value.dtype}"
        )

    if isinstance(value, (list, tuple)):
        parts = [
            describe_value(item)
            for item in value
        ]
        return (
            f"{type(value).__name__}["
            + ", ".join(parts)
            + "]"
        )

    return type(value).__name__


def main() -> None:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    model = checkpoint.get("model")

    if model is None:
        model = checkpoint.get("ema")

    if model is None:
        raise RuntimeError(
            "No model or EMA model found in checkpoint"
        )

    model = model.float().eval()

    print("MODEL TYPE")
    print(type(model).__name__)

    print("\nTOP-LEVEL GRAPH")
    print(
        "Index | From | Layer type | Parameters"
    )

    for index, layer in enumerate(model.model):
        source = getattr(layer, "f", "?")
        layer_type = type(layer).__name__

        parameter_count = sum(
            parameter.numel()
            for parameter in layer.parameters()
        )

        print(
            f"{index:5d} | "
            f"{str(source):15s} | "
            f"{layer_type:25s} | "
            f"{parameter_count}"
        )

    print("\nUNIQUE MODULE TYPES")

    unique_types = sorted({
        type(module).__name__
        for module in model.modules()
    })

    for module_type in unique_types:
        print(module_type)

    print("\nFINAL LAYER")
    print(model.model[-1])

    print("\nFORWARD OUTPUT")

    dummy_input = torch.zeros(
        1,
        3,
        INPUT_SIZE,
        INPUT_SIZE,
        dtype=torch.float32,
    )

    with torch.inference_mode():
        output = model(dummy_input)

    print(describe_value(output))

    print("\nFUSED MODEL")

    if hasattr(model, "fuse"):
        model.fuse(verbose=False)
        print("Batch normalization fused successfully")
    else:
        print("Model has no fuse() method")

    fused_state = model.state_dict()

    print("\nFUSED TENSOR COUNT")
    print(len(fused_state))

    print("\nFUSED TENSORS")

    total_parameters = 0

    for name, tensor in fused_state.items():
        total_parameters += tensor.numel()

        print(
            f"{name:75s} "
            f"shape={str(tuple(tensor.shape)):24s} "
            f"dtype={str(tensor.dtype)}"
        )

    print("\nTOTAL FUSED PARAMETERS")
    print(total_parameters)


if __name__ == "__main__":
    main()