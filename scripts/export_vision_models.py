#!/usr/bin/env python3
"""Export + quantize YOLO26 seg + depth models for the vision perception library.

Produces, under /root/models/vision/:
  yolo26n-seg.onnx    yolo26n-seg.int8.onnx    yolo26n-seg.int4.onnx
  yolo26n-depth.onnx  yolo26n-depth.int8.onnx  yolo26n-depth.int4.onnx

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

for name in MODELS:
    print(f"[export] {name}.pt -> {name}.onnx (dynamic axes)")
    weights = YOLO(f"{name}.pt")
    exported_path = weights.export(format="onnx", dynamic=True)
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

print(f"Done. Models under {OUT_DIR}")