#!/usr/bin/env bash
# Downloads the bge-small-en-v1.5 int8 ONNX model + BERT vocab used by the
# example app and the offline builder. Files are intentionally NOT committed
# to the repo / published package (large binaries).
set -euo pipefail

DEST="${1:-$(dirname "$0")/builder/models/bge-small-en-v1.5}"
BASE="https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main"

mkdir -p "$DEST/onnx"
echo "Downloading bge-small-en-v1.5 int8 -> $DEST"
curl -fSL -o "$DEST/onnx/model_quantized.onnx" "$BASE/onnx/model_quantized.onnx"
curl -fSL -o "$DEST/vocab.txt"                  "$BASE/vocab.txt"
curl -fSL -o "$DEST/tokenizer.json"             "$BASE/tokenizer.json"
curl -fSL -o "$DEST/config.json"                "$BASE/config.json"

echo "Done. Model: $DEST/onnx/model_quantized.onnx ($(du -h "$DEST/onnx/model_quantized.onnx" | cut -f1))"
echo "To use it in the example app, also copy into example/assets/models/bge-small-en-v1.5/:"
echo "  cp $DEST/onnx/model_quantized.onnx example/assets/models/bge-small-en-v1.5/"
echo "  cp $DEST/vocab.txt                 example/assets/models/bge-small-en-v1.5/"
