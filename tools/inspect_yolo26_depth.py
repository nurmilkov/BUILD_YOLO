from pathlib import Path

import torch


MODEL_PATH = Path("yolo26n-depth.pt")


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH.resolve()}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    print("Checkpoint type:", type(checkpoint))

    if isinstance(checkpoint, dict):
        print("\nCheckpoint keys:")
        for key in checkpoint.keys():
            print(" -", key)

    model = None

    if isinstance(checkpoint, dict):
        model = checkpoint.get("model")
        if model is None:
            model = checkpoint.get("ema")
    else:
        model = checkpoint

    if model is None:
        raise RuntimeError(
            "Could not find a model object in the checkpoint"
        )

    model = model.float().eval()

    print("\nModel type:")
    print(type(model))

    print("\nModel architecture:")
    print(model)

    state_dict = model.state_dict()

    print("\nTensor count:", len(state_dict))

    total_parameters = 0

    print("\nTensor names and shapes:")
    for name, tensor in state_dict.items():
        parameter_count = tensor.numel()
        total_parameters += parameter_count

        print(
            f"{name:70s} "
            f"shape={tuple(tensor.shape)!s:24s} "
            f"dtype={str(tensor.dtype):15s} "
            f"params={parameter_count}"
        )

    print("\nTotal parameters:", total_parameters)


if __name__ == "__main__":
    main()