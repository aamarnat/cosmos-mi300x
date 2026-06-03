#!/usr/bin/env bash
# Verified GPU passthrough flags from T002 live testing on 8×MI300X system.
# --privileged is NOT required (confirmed experimentally).
# HSA_OVERRIDE_GFX_VERSION is NOT set — gfx942 supported natively in ROCm 7.2.4.

set -euo pipefail

# Required environment variables:
#   COSMOS_IMAGE            — Docker image to run (must be pinned). Default: cosmos-rocm:7.2.4-20260603
#   HF_HOME                 — Host path for Hugging Face model cache. Default: ~/.cache/huggingface
#   HF_TOKEN                — Hugging Face access token; required for gated models (e.g. Cosmos weights).
#   HIP_VISIBLE_DEVICES     — Comma-separated GPU indices visible to ROCm. Default below is "0,1,2,3,4,5,6,7"
#                             (all GPUs on an 8×MI300X system). Override to e.g. "0" to use a single GPU.
#   PYTORCH_ROCM_ARCH       — ROCm GPU architecture target. Set to gfx942 for MI300X.
#   TOKENIZERS_PARALLELISM  — Disable HuggingFace tokenizer parallelism warning inside container.

IMAGE="${COSMOS_IMAGE:-cosmos-rocm:7.2.4-20260603}"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

# Ensure HF cache dir exists on host
mkdir -p "$HF_CACHE"

# WHY: --group-add render is omitted because the 'render' group does not exist
# in this host environment (Ubuntu 24.04 / ROCm 7.2.4).  The 'video' group
# provides the required /dev/kfd and /dev/dri access for GPU passthrough.
# If your host has a 'render' group, add --group-add render below.
docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --ipc=host \
  --network=host \
  -e HIP_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES" \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  -e TOKENIZERS_PARALLELISM=false \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -v "$HF_CACHE":/root/.cache/huggingface \
  -v "$(pwd)":/workspace \
  -w /workspace \
  "$IMAGE" \
  "$@"
