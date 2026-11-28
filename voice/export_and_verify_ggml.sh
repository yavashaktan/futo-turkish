#!/usr/bin/env bash
set -euo pipefail

CKPT_DIR="${1:-checkpoints/whisper-small-tr-acft}"
OUT_DIR="${2:-dist}"
MODEL_NAME="${3:-ggml-whisper-small-tr-acft}"

mkdir -p "$OUT_DIR"

echo "=== 1. Converting HF checkpoint to GGML (f16) ==="
.venv/bin/python whisper.cpp/models/convert-h5-to-ggml.py \
  "$CKPT_DIR" \
  whisper \
  "$OUT_DIR"

mv "$OUT_DIR/ggml-model.bin" "$OUT_DIR/${MODEL_NAME}-f16.bin"

echo "=== 2. Quantizing to q8_0 and q5_0 ==="
./whisper.cpp/build/bin/whisper-quantize \
  "$OUT_DIR/${MODEL_NAME}-f16.bin" \
  "$OUT_DIR/${MODEL_NAME}-q8_0.bin" \
  q8_0

./whisper.cpp/build/bin/whisper-quantize \
  "$OUT_DIR/${MODEL_NAME}-f16.bin" \
  "$OUT_DIR/${MODEL_NAME}-q5_0.bin" \
  q5_0

ls -lh "$OUT_DIR/${MODEL_NAME}"-*.bin
