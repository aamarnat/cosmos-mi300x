#!/usr/bin/env bash
set -euo pipefail

echo "=== Building Cosmos 2.5 ROCm Docker image ==="
docker build --progress=plain -t cosmos-rocm:latest .
echo "=== Build complete ==="
