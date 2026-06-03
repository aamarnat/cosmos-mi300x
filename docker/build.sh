#!/bin/bash
set -euo pipefail

# Determine script and project root directories
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Configuration via environment variables with defaults
IMAGE_NAME="${IMAGE_NAME:-cosmos-rocm}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
ROCM_VERSION="${ROCM_VERSION:-6.2}"

# Print build info banner
echo "============================================"
echo "  Docker Build: ${IMAGE_NAME}:${IMAGE_TAG}"
echo "  ROCm Version: ${ROCM_VERSION}"
echo "  Project Root: ${PROJECT_ROOT}"
echo "============================================"

# Run docker build, tee output to build.log
docker build \
  --platform linux/amd64 \
  --file "${PROJECT_ROOT}/docker/Dockerfile.rocm" \
  --tag "${IMAGE_NAME}:${IMAGE_TAG}" \
  --build-arg ROCM_VERSION="${ROCM_VERSION}" \
  --progress=plain \
  "${PROJECT_ROOT}" \
  2>&1 | tee "${PROJECT_ROOT}/docker/build.log"

echo "============================================"
echo "  Build successful: ${IMAGE_NAME}:${IMAGE_TAG}"
echo "============================================"
