#!/usr/bin/env bash
set -euo pipefail

# Derive a deterministic, immutable tag from the current Git commit SHA.
# This ensures every build is uniquely and reproducibly identified.
GIT_SHA="$(git rev-parse --short HEAD)"
IMAGE_TAG="cosmos3-mi300x:${GIT_SHA}"

echo "Building image: ${IMAGE_TAG}"
docker build -t "${IMAGE_TAG}" .
echo "Build complete: ${IMAGE_TAG}"

# Post-build smoke test: validate ROCm GPU device visibility inside the container.
# --device=/dev/kfd  exposes the KFD (Kernel Fusion Driver) used by ROCm.
# --device=/dev/dri  exposes DRM render nodes (GPU framebuffer/compute nodes).
echo "Running GPU passthrough smoke test for ${IMAGE_TAG} ..."
docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  "${IMAGE_TAG}" \
  rocm-smi
echo "GPU smoke test passed: ROCm devices are accessible inside ${IMAGE_TAG}"
