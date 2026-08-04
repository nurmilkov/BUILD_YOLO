from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional


MODEL_PATH = Path("yolo26n-depth.pt")

OUTPUT_DIRECTORY = Path(
    "experiments/ggml_layer01_test/data"
)

INPUT_PATH = (
    OUTPUT_DIRECTORY / "layer01_input_f32.bin"
)

REFERENCE_PATH = (
    OUTPUT_DIRECTORY / "layer01_reference_f32.bin"
)


def load_fused_model() -> torch.nn.Module:
    checkpoint = torch.load(
        MODEL_PATH,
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
            "Could not find model in checkpoint"
        )

    model = model.float().eval()
    model.fuse(verbose=False)

    return model


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = load_fused_model()

    layer0 = model.model[0]
    layer1 = model.model[1]

    input_tensor = (
        torch.arange(
            3 * 640 * 640,
            dtype=torch.float32,
        )
        .remainder(251)
        .div(250.0)
        .reshape(1, 3, 640, 640)
    )

    weight0 = (
        layer0.conv.weight
        .detach()
        .cpu()
        .to(torch.float16)
        .to(torch.float32)
    )

    bias0 = (
        layer0.conv.bias
        .detach()
        .cpu()
        .to(torch.float32)
    )

    weight1 = (
        layer1.conv.weight
        .detach()
        .cpu()
        .to(torch.float16)
        .to(torch.float32)
    )

    bias1 = (
        layer1.conv.bias
        .detach()
        .cpu()
        .to(torch.float32)
    )

    with torch.no_grad():
        output = functional.conv2d(
            input_tensor,
            weight0,
            bias=bias0,
            stride=2,
            padding=1,
            dilation=1,
        )

        output = functional.silu(output)

        output = functional.conv2d(
            output,
            weight1,
            bias=bias1,
            stride=2,
            padding=1,
            dilation=1,
        )

        output = functional.silu(output)

    input_array = (
        input_tensor
        .contiguous()
        .numpy()
        .astype(np.float32, copy=False)
    )

    reference_array = (
        output
        .contiguous()
        .numpy()
        .astype(np.float32, copy=False)
    )

    input_array.tofile(INPUT_PATH)
    reference_array.tofile(REFERENCE_PATH)

    print(
        "Input shape:",
        tuple(input_tensor.shape),
    )

    print(
        "Output shape:",
        tuple(output.shape),
    )

    print(
        "Input values:",
        input_array.size,
        "bytes:",
        input_array.nbytes,
    )

    print(
        "Reference values:",
        reference_array.size,
        "bytes:",
        reference_array.nbytes,
    )

    print(
        "Reference range:",
        float(reference_array.min()),
        "to",
        float(reference_array.max()),
    )

    print("Saved:", INPUT_PATH)
    print("Saved:", REFERENCE_PATH)


if __name__ == "__main__":
    main()