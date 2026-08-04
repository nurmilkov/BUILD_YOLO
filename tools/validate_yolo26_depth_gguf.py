from __future__ import annotations

import argparse
from pathlib import Path

import gguf


EXPECTED_TENSOR_COUNT = 184

REQUIRED_TENSORS = {
    "model.0.conv.weight",
    "model.0.conv.bias",
    "model.10.m.0.attn.qkv.conv.weight",
    "model.23.cal_a",
    "model.23.cal_b",
    "model.23.head.1.weight",
    "model.23.head.3.weight",
    "model.23.head.3.bias",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a YOLO26 Depth GGUF file."
    )

    parser.add_argument(
        "model",
        type=Path,
        help="Path to the GGUF model",
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    if not arguments.model.exists():
        raise FileNotFoundError(
            f"GGUF file not found: {arguments.model.resolve()}"
        )

    reader = gguf.GGUFReader(
        str(arguments.model)
    )

    print("GGUF file:", arguments.model)
    print("Tensor count:", len(reader.tensors))
    print("Metadata fields:", len(reader.fields))

    print("\nMetadata:")

    for name, field in reader.fields.items():
        print(
            f"{name:45s} "
            f"types={field.types} "
            f"parts={len(field.parts)}"
        )

    tensor_names = {
        tensor.name
        for tensor in reader.tensors
    }

    print("\nRequired tensors:")

    missing_tensors = []

    for name in sorted(REQUIRED_TENSORS):
        if name in tensor_names:
            print("[OK]     ", name)
        else:
            print("[MISSING]", name)
            missing_tensors.append(name)

    print("\nFirst 15 tensors:")

    for tensor in reader.tensors[:15]:
        print(
            f"{tensor.name:75s} "
            f"shape={tuple(tensor.shape)!s:24s} "
            f"type={tensor.tensor_type}"
        )

    print("\nLast 15 tensors:")

    for tensor in reader.tensors[-15:]:
        print(
            f"{tensor.name:75s} "
            f"shape={tuple(tensor.shape)!s:24s} "
            f"type={tensor.tensor_type}"
        )

    if len(reader.tensors) != EXPECTED_TENSOR_COUNT:
        raise RuntimeError(
            "Unexpected tensor count: "
            f"expected {EXPECTED_TENSOR_COUNT}, "
            f"found {len(reader.tensors)}"
        )

    if missing_tensors:
        raise RuntimeError(
            "Missing required tensors: "
            + ", ".join(missing_tensors)
        )

    print("\nGGUF validation passed.")


if __name__ == "__main__":
    main()