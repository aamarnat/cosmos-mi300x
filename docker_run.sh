#!/usr/bin/env bash
# Verified GPU passthrough flags from T002 live testing on 8×MI300X system.
# --privileged is NOT required (confirmed experimentally).
# HSA_OVERRIDE_GFX_VERSION is NOT set — gfx942 supported natively in ROCm 7.2.4.

set -euo pipefail

IMAGE="${COSMOS_IMAGE:-cosmos-rocm:latest}"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

# Ensure HF cache dir exists on host
mkdir -p "$HF_CACHE"

docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --group-add render \
  --ipc=host \
  --network=host \
  -e HIP_VISIBLE_DEVICES=0 \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  -e TOKENIZERS_PARALLELISM=false \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -v "$HF_CACHE":/root/.cache/huggingface \
  -v "$(pwd)":/workspace \
  -w /workspace \
  "$IMAGE" \
  "$@"
