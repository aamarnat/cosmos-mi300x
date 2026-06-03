#!/bin/bash
set -euo pipefail

# Configuration via environment variables with defaults
IMAGE_NAME="${IMAGE_NAME:-cosmos-rocm:1.0.0}"  # tested with ROCm 6.2; override via IMAGE_NAME env var
CONTAINER_NAME="${CONTAINER_NAME:-cosmos-rocm-bench}"
WORKSPACE="${WORKSPACE:-$(pwd)}"

# Remove old container if it exists
docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

# Run the container
docker run --rm \
  --name "${CONTAINER_NAME}" \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  --group-add render \
  --ipc host \
  --security-opt seccomp=unconfined \
  --shm-size=128g \
  -e PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx1100}" \
  -e HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.0}" \
  -e ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}" \
  -e HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" \
  -e HSA_ENABLE_SDMA="${HSA_ENABLE_SDMA:-0}" \
  -e GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-2}" \
  -e TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}" \
  -e HF_HOME="/workspace/.cache/huggingface" \
  -e PYTHONPATH="/workspace" \
  -v "${WORKSPACE}:/workspace" \
  -v "${HOME}/.cache/huggingface:/workspace/.cache/huggingface" \
  -w /workspace \
  "${IMAGE_NAME}" \
  "${@:-bash}"
