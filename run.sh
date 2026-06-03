#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# run.sh — Cosmos 2.5 Predict 14B benchmark launcher (AMD ROCm / MI300X)
# ---------------------------------------------------------------------------
# Usage: ./run.sh [WEIGHTS_PATH]
#   WEIGHTS_PATH  Path to model weights directory (default: ./weights)
# ---------------------------------------------------------------------------

WEIGHTS_PATH="${1:-./weights}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Cosmos 2.5 Predict 14B — AMD Instinct MI300X Benchmark"
echo "========================================================"
echo "  Script dir  : ${SCRIPT_DIR}"
echo "  Weights path: ${WEIGHTS_PATH}"
echo "  Image       : cosmos-rocm:latest"
echo "  Compose file: ${SCRIPT_DIR}/docker-compose.yml"
echo "========================================================"
echo ""

# ---------------------------------------------------------------------------
# Pre-flight: verify AMD GPU device node is present
# ---------------------------------------------------------------------------
if [[ ! -e /dev/kfd ]]; then
  echo "[ERROR] /dev/kfd not found — AMD GPU (ROCm) device is required but unavailable." >&2
  echo "[ERROR] Ensure the host has an AMD GPU with ROCm drivers installed and /dev/kfd exposed." >&2
  exit 1
fi
echo "[OK] /dev/kfd detected — AMD GPU present."
echo ""

# ---------------------------------------------------------------------------
# Create output directories
# ---------------------------------------------------------------------------
mkdir -p "${SCRIPT_DIR}/outputs"
mkdir -p "${SCRIPT_DIR}/assets"
echo "[OK] Output directories ready: outputs/ assets/"
echo ""

# ---------------------------------------------------------------------------
# Step [1/3]: Build Docker image
# ---------------------------------------------------------------------------
echo "[1/3] Building Docker image cosmos-rocm:latest ..."
if ! docker build -t cosmos-rocm:latest "${SCRIPT_DIR}"; then
  echo "[ERROR] Docker build failed. Check the Dockerfile and build context." >&2
  exit 1
fi
echo "[OK] Docker image built successfully."
echo ""

# ---------------------------------------------------------------------------
# Step [2/3]: Run benchmark via docker-compose
# ---------------------------------------------------------------------------
echo "[2/3] Running benchmark (this may take several minutes) ..."
if ! WEIGHTS_PATH="${WEIGHTS_PATH}" docker-compose -f "${SCRIPT_DIR}/docker-compose.yml" run --rm cosmos-benchmark; then
  echo "[ERROR] Benchmark container exited with a non-zero status." >&2
  echo "[ERROR] Check the container logs above for details." >&2
  exit 1
fi
echo "[OK] Benchmark container exited successfully."
echo ""

# ---------------------------------------------------------------------------
# Step [3/3]: Display benchmark report
# ---------------------------------------------------------------------------
echo "[3/3] Benchmark report:"
echo "--------------------------------------------------------"
if [[ -f "${SCRIPT_DIR}/cosmos_benchmark_results.md" ]]; then
  cat "${SCRIPT_DIR}/cosmos_benchmark_results.md"
else
  echo "[ERROR] Report file not found at ${SCRIPT_DIR}/cosmos_benchmark_results.md" >&2
  echo "[ERROR] The benchmark may have failed to produce output." >&2
  exit 1
fi
echo "--------------------------------------------------------"
echo ""

# ---------------------------------------------------------------------------
# Output artifact paths
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Output Artifacts"
echo "========================================================"
echo "  Report (Markdown) : ${SCRIPT_DIR}/cosmos_benchmark_results.md"
echo "  Timing (JSON)     : ${SCRIPT_DIR}/outputs/timing_results.json"
echo "  Video (BF16)      : ${SCRIPT_DIR}/outputs/output_bf16.mp4"
echo "  Video (FP16)      : ${SCRIPT_DIR}/outputs/output_fp16.mp4"
echo "========================================================"
