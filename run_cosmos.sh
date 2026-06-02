#!/usr/bin/env bash
# run_cosmos.sh — Build the Cosmos benchmark Docker image and run it on MI300X.
#
# Usage:
#   bash run_cosmos.sh
#
# What this script does:
#   1. Resolves the repo root (the directory containing this script).
#   2. Builds the Docker image from Dockerfile.cosmos, tagged cosmos-benchmark.
#   3. Creates a host-side output directory  (<repo-root>/output).
#   4. Runs the container with every mandatory ROCm flag, mounting:
#        ~/.cache/huggingface  → /root/.cache/huggingface  (weight cache)
#        <repo-root>/output   → /workspace/output          (artefacts land here)
#   5. After the run, lists every artefact written to the output directory.

set -euo pipefail

# ── Colour helpers ─────────────────────────────────────────────────────────────
_bold=$'\e[1m'
_cyan=$'\e[1;36m'
_green=$'\e[1;32m'
_yellow=$'\e[1;33m'
_reset=$'\e[0m'

banner() {
    local width=70
    local msg=" $* "
    local pad=$(( (width - ${#msg}) / 2 ))
    printf '\n%s' "${_cyan}"
    printf '%0.s═' $(seq 1 $width)
    printf '\n%*s%s%*s\n' $pad '' "${_bold}${msg}${_cyan}" $pad ''
    printf '%0.s═' $(seq 1 $width)
    printf '%s\n\n' "${_reset}"
}

info()    { printf '%s[INFO]%s  %s\n'    "${_green}"  "${_reset}" "$*"; }
warn()    { printf '%s[WARN]%s  %s\n'    "${_yellow}" "${_reset}" "$*"; }

# ── Configuration ──────────────────────────────────────────────────────────────
IMAGE_TAG="cosmos-benchmark"
DOCKERFILE="Dockerfile.cosmos"

# Resolve the directory that contains this script, regardless of CWD.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Host output directory — all .mp4 / .png / .json / .md files land here.
OUTPUT_DIR="${REPO_DIR}/output"

# HuggingFace weight cache on the host.
HF_CACHE_DIR="${HOME}/.cache/huggingface"

# ── Pre-flight checks ──────────────────────────────────────────────────────────
if ! command -v docker &>/dev/null; then
    echo "ERROR: docker is not installed or not on PATH." >&2
    exit 1
fi

if [[ ! -f "${REPO_DIR}/${DOCKERFILE}" ]]; then
    echo "ERROR: ${DOCKERFILE} not found in ${REPO_DIR}" >&2
    exit 1
fi

# Ensure host directories exist.
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${HF_CACHE_DIR}"

# ── Step 1: Build the Docker image ────────────────────────────────────────────
banner "STEP 1 / 2 — Building Docker image: ${IMAGE_TAG}"
info "Dockerfile : ${REPO_DIR}/${DOCKERFILE}"
info "Image tag  : ${IMAGE_TAG}"
info "Build ctx  : ${REPO_DIR}"

docker build \
    --file  "${REPO_DIR}/${DOCKERFILE}" \
    --tag   "${IMAGE_TAG}" \
    "${REPO_DIR}"

info "Image built successfully → ${IMAGE_TAG}"

# ── Step 2: Run the container ─────────────────────────────────────────────────
banner "STEP 2 / 2 — Running Cosmos benchmark inside container"
info "ROCm device flags : --device=/dev/kfd --device=/dev/dri"
info "HF cache mount    : ${HF_CACHE_DIR} → /root/.cache/huggingface"
info "Output mount      : ${OUTPUT_DIR}   → /workspace/output"
info "Visible GPU       : HIP_VISIBLE_DEVICES=0"
echo ""

docker run --rm \
    `# ── ROCm / HIP mandatory flags ───────────────────────────────────` \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    --security-opt seccomp=unconfined \
    --ipc=host \
    --shm-size 16G \
    `# ── GPU selection & ROCm tuning env vars ─────────────────────────` \
    -e HIP_VISIBLE_DEVICES=0 \
    -e PYTORCH_ROCM_ARCH=gfx942 \
    -e HSA_OVERRIDE_GFX_VERSION=9.4.2 \
    `# ── HuggingFace weight cache (persisted on host) ──────────────────` \
    -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
    `# ── Benchmark script & output directory (persisted on host) ───────` \
    -v "${REPO_DIR}/benchmark_cosmos.py:/workspace/benchmark_cosmos.py:ro" \
    -v "${OUTPUT_DIR}:/workspace/output" \
    `# ── Working directory inside the container ────────────────────────` \
    -w /workspace \
    "${IMAGE_TAG}" \
    python3 benchmark_cosmos.py --output-dir /workspace/output

# ── Results summary ───────────────────────────────────────────────────────────
banner "Benchmark complete — output files"
info "Host output directory: ${OUTPUT_DIR}"
echo ""

if compgen -G "${OUTPUT_DIR}/*" &>/dev/null; then
    ls -lh "${OUTPUT_DIR}"/
else
    warn "No output files found in ${OUTPUT_DIR}."
    warn "Check container logs above for errors."
fi
