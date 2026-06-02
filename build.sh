#!/usr/bin/env bash
set -euo pipefail

docker build -t cosmos3-mi300x:latest .
echo "Build complete: cosmos3-mi300x:latest"
