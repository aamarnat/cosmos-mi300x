#!/bin/bash
set -e
IMAGE_NAME="cosmos-rocm-benchmark"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Building Docker image ==="
docker build -f Dockerfile.cosmos -t $IMAGE_NAME $SCRIPT_DIR

echo "=== Generating input image (host-side) ==="
python3 generate_input_image.py

echo "=== Running Cosmos 2.5 benchmark inside Docker ==="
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
  -v $SCRIPT_DIR:/workspace \
  -w /workspace \
  $IMAGE_NAME \
  python3 benchmark_cosmos.py

echo "=== Benchmark complete. Outputs in $SCRIPT_DIR ==="
ls -lh cosmos_benchmark_results.* cosmos_output_*.mp4 cosmos_*_frame_*.png 2>/dev/null || true
