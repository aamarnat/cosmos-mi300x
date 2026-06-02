#!/usr/bin/env bash
set -euo pipefail

RENDER_GID=$(getent group render | cut -d: -f3 || echo 109)
VIDEO_GID=$(getent group video | cut -d: -f4 || echo 44)

docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add "${RENDER_GID}" \
  --group-add "${VIDEO_GID}" \
  -v "$(pwd)":/workspace \
  -v model_cache:/root/.cache \
  -v outputs:/workspace/outputs \
  -e HSA_OVERRIDE_GFX_VERSION=9.4.2 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e GPU_MAX_HW_QUEUES=8 \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  --shm-size=16g \
  cosmos3-mi300x:latest \
  "$@"
