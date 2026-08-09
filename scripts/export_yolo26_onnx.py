#!/usr/bin/env python3
"""Export + quantize YOLO26 seg + depth models for the vision perception library.

Produces, under ./ (see OUT_DIR):
  yolo26n-seg.onnx        yolo26n-seg.int8.onnx        yolo26n-seg.int4.onnx
  yolo26n-depth.onnx      yolo26n-depth.int8.onnx      yolo26n-depth.int4.onnx
  yolo26n-seg-384.onnx    yolo26n-seg-480.onnx     (static input shape, fp32 only)
  yolo26n-depth-384.onnx  yolo26n-depth-480.onnx   (static input shape, fp32 only)

The dynamic-axis .onnx above lets YOLOs-CPP's letterbox pick its target size from the
model's declared input shape - but for dynamic axes it falls back to a hardcoded 640x640
(see vendored session_base.hpp), so testing a smaller compute canvas in C++ requires a
model that actually declares that smaller shape. The static exports below do that.

Requires: ultralytics, onnx, onnxruntime (see scripts/README.md for install command).
"""
import onnx
from pathlib import Path
from ultralytics import YOLO
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from onnxruntime.quantization.shape_inference import quant_pre_process

OUT_DIR = Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["yolo26n-seg", "yolo26n-depth"]
STATIC_RESOLUTIONS = [384, 480]

for name in MODELS:
    # Static exports run FIRST. ultralytics always writes its ONNX to <stem>.onnx beside
    # the .pt regardless of imgsz, so when OUT_DIR is "." each static export lands on the
    # same path as the dynamic fp32 model. Exporting statics afterwards would overwrite
    # the dynamic fp32 file and then rename it away to <stem>-<res>.onnx, leaving no fp32
    # model on disk at all. Doing them first means the dynamic export writes last and stays.
    for resolution in STATIC_RESOLUTIONS:
        print(f"[export] {name}.pt -> {name}-{resolution}.onnx (static {resolution}x{resolution})")
        static_exported_path = YOLO(f"{name}.pt").export(
            format="onnx", dynamic=False, imgsz=resolution
        )
        static_path = OUT_DIR / f"{name}-{resolution}.onnx"
        Path(static_exported_path).replace(static_path)

    print(f"[export] {name}.pt -> {name}.onnx (dynamic axes)")
    exported_path = YOLO(f"{name}.pt").export(format="onnx", dynamic=True)
    fp32_path = OUT_DIR / f"{name}.onnx"
    Path(exported_path).replace(fp32_path)

    # ADD PREPROCESSING HERE:
    prep_path = OUT_DIR / f"{name}-prep.onnx"
    print(f"[preprocess] {name}.onnx -> {name}-prep.onnx")
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)

    print(f"[quantize:int8] {name}-prep.onnx -> {name}.int8.onnx")
    quantize_dynamic(
        str(prep_path), # USE PREPROCESSED PATH
        str(OUT_DIR / f"{name}.int8.onnx"),
        weight_type=QuantType.QInt8,
    )

    print(f"[quantize:int4] {name}-prep.onnx -> {name}.int4.onnx")
    model = onnx.load(str(prep_path)) # USE PREPROCESSED PATH
    quantizer = MatMulNBitsQuantizer(model, bits=4, block_size=32, is_symmetric=True)
    quantizer.process()
    quantizer.model.save_model_to_file(
        str(OUT_DIR / f"{name}.int4.onnx"), use_external_data_format=False
    )

    if not fp32_path.exists():
        raise RuntimeError(f"{fp32_path} missing after export - an export clobbered it")

print(f"Done. Models under {OUT_DIR}")
