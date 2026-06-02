#!/bin/bash
set -e

echo "=== Cosmos 2.5 Predict 14B MI300X Benchmark ==="
echo "Building Docker image..."

# Build Docker image
docker build -f Dockerfile.cosmos -t cosmos-rocm .

echo "Generating input image..."
# Generate input image (try locally first, fall back to container)
python3 generate_input_image.py || docker run --rm -v $(pwd):/workspace -w /workspace cosmos-rocm python generate_input_image.py

echo "Running benchmark..."
# Run benchmark inside container with all required ROCm flags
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
  -v $(pwd):/workspace \
  -w /workspace \
  cosmos-rocm \
  python benchmark_cosmos.py

echo "=== Done! ==="
echo "Check cosmos_benchmark_results.md for results."
echo "Check cosmos_benchmark_results.json for machine-readable data."
echo "Video outputs: cosmos_bf16_output.mp4, cosmos_fp16_output.mp4"
