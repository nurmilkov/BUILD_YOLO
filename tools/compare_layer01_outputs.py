from pathlib import Path

import numpy as np


REFERENCE_PATH = Path(
    "experiments/ggml_layer01_test/data/"
    "layer01_reference_f32.bin"
)

GGML_PATH = Path(
    "experiments/ggml_layer01_test/data/"
    "layer01_ggml_f32.bin"
)
EXPECTED_ELEMENTS = 32 * 160 * 160

def main() -> None:
    reference = np.fromfile(
        REFERENCE_PATH,
        dtype=np.float32,
    )

    ggml_output = np.fromfile(
        GGML_PATH,
        dtype=np.float32,
    )

    if reference.size != EXPECTED_ELEMENTS:
        raise RuntimeError(
            f"Reference has {reference.size} values; "
            f"expected {EXPECTED_ELEMENTS}"
        )

    if ggml_output.size != EXPECTED_ELEMENTS:
        raise RuntimeError(
            f"GGML output has {ggml_output.size} values; "
            f"expected {EXPECTED_ELEMENTS}"
        )

    difference = (
        ggml_output.astype(np.float64)
        - reference.astype(np.float64)
    )

    absolute_error = np.abs(difference)

    maximum_absolute_error = float(
        absolute_error.max()
    )

    mean_absolute_error = float(
        absolute_error.mean()
    )

    root_mean_squared_error = float(
        np.sqrt(np.mean(difference * difference))
    )

    maximum_reference_value = float(
        np.max(np.abs(reference))
    )

    relative_maximum_error = (
        maximum_absolute_error
        / max(maximum_reference_value, 1e-12)
    )

    print("Elements:", reference.size)
    print(
        "Maximum absolute error:",
        maximum_absolute_error,
    )
    print(
        "Mean absolute error:",
        mean_absolute_error,
    )
    print(
        "RMSE:",
        root_mean_squared_error,
    )
    print(
        "Relative maximum error:",
        relative_maximum_error,
    )

    print(
        "PyTorch range:",
        float(reference.min()),
        "to",
        float(reference.max()),
    )

    print(
        "GGML range:",
        float(ggml_output.min()),
        "to",
        float(ggml_output.max()),
    )

    if not np.isfinite(ggml_output).all():
        raise RuntimeError(
            "GGML output contains NaN or infinity"
        )

    if mean_absolute_error > 1e-3:
        raise RuntimeError(
            "Layer-0 mean error is unexpectedly high"
        )

    print("Layers 0-1 numerical comparison passed.")


if __name__ == "__main__":
    main()