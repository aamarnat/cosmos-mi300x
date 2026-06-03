#!/usr/bin/env bash
set -euo pipefail

echo "=== Building Cosmos 2.5 ROCm Docker image ==="

GIT_SHA=$(git rev-parse --short HEAD)
IMAGE_TAG="cosmos-rocm:2.5-rocm-${GIT_SHA}"

docker build --progress=plain -t "${IMAGE_TAG}" .

# Convenience alias so tooling that expects :latest still works
docker tag "${IMAGE_TAG}" cosmos-rocm:latest

echo "=== Post-build smoke test ==="
docker run --rm "${IMAGE_TAG}" python --version

echo "=== Build complete: ${IMAGE_TAG} ==="
