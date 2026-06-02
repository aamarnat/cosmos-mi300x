#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="cosmos-rocm-benchmark"

echo "=== Building Docker image ==="
docker build -f Dockerfile.cosmos -t "$IMAGE_NAME" "$SCRIPT_DIR"

echo "=== Generating synthetic input image ==="
python3 "$SCRIPT_DIR/generate_input_image.py"

echo "=== Launching benchmark container ==="
docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  --ipc=host \
  --shm-size 16G \
  -e HIP_VISIBLE_DEVICES=0 \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  -e HSA_OVERRIDE_GFX_VERSION=9.4.2 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v "$SCRIPT_DIR":/workspace \
  -w /workspace \
  "$IMAGE_NAME" \
  python3 benchmark_cosmos.py

echo "=== Benchmark complete. Outputs ==="
ls -lh "$SCRIPT_DIR"/cosmos_benchmark_results.* "$SCRIPT_DIR"/*.mp4 "$SCRIPT_DIR"/*.png 2>/dev/null || true
