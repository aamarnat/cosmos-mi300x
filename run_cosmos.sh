#!/usr/bin/env bash
set -euo pipefail

# Step 1: Generate synthetic input image
echo "Generating input image..."
python generate_input_image.py

# Step 2: Build Docker image
echo "Building Docker image..."
docker build -f Dockerfile.cosmos -t cosmos-rocm .

# Step 3: Run benchmark inside container
echo "Running Cosmos 2.5 benchmark..."
docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --group-add render \
  --security-opt seccomp=unconfined \
  --ipc=host \
  --shm-size 16G \
  -e HIP_VISIBLE_DEVICES=0 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v $(pwd):/workspace \
  -w /workspace \
  cosmos-rocm python benchmark_cosmos.py

echo "Benchmark complete!"
