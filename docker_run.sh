#!/usr/bin/env bash
# chmod +x docker_run.sh
set -euo pipefail

docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  -v "$(pwd)/output:/workspace/output" \
  -e HIP_VISIBLE_DEVICES=0 \
  -e HSA_FORCE_FINE_GRAIN_PCIE=1 \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  cosmos-mi300x \
  python scripts/benchmark.py
