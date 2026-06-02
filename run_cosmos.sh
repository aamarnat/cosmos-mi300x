#!/usr/bin/env bash
# run_cosmos.sh — Build the Cosmos benchmark Docker image and run it on MI300X.
#
# Usage:
#   bash run_cosmos.sh
#
# What this script does:
#   1. Resolves the repo root (the directory containing this script).
#   2. Builds the Docker image from Dockerfile.cosmos, tagged cosmos-benchmark.
#   3. Creates a host-side output directory (<repo-root>/output).
#   4. Runs the container with every mandatory ROCm flag, mounting:
#        ~/.cache/huggingface  → /root/.cache/huggingface  (weight cache)
#        <repo-root>/output   → /workspace/output          (artefacts land here)
#   5. After the run, lists every artefact written to the output directory.

set -e

# ── Colour helpers ─────────────────────────────────────────────────────────────
_bold=$'\e[1m'
_cyan=$'\e[1;36m'
_green=$'\e[1;32m'
_yellow=$'\e[1;33m'
_red=$'\e[1;31m'
_reset=$'\e[0m'

banner() {
    local width=72
    local msg=" $* "
    local pad=$(( (width - ${#msg}) / 2 ))
    (( pad < 0 )) && pad=0
    printf '\n%s' "${_cyan}"
    printf '═%.0s' $(seq 1 "$width")
    printf '\n%*s%s%*s\n' "$pad" '' "${_bold}${msg}${_cyan}" "$pad" ''
    printf '═%.0s' $(seq 1 "$width")
    printf '%s\n\n' "${_reset}"
}

info()  { printf '%s[INFO]%s  %s\n' "${_green}"  "${_reset}" "$*"; }
warn()  { printf '%s[WARN]%s  %s\n' "${_yellow}" "${_reset}" "$*"; }
err()   { printf '%s[ERR ]%s  %s\n' "${_red}"    "${_reset}" "$*" >&2; }

# ── Configuration ──────────────────────────────────────────────────────────────
IMAGE_TAG="cosmos-benchmark"
DOCKERFILE="Dockerfile.cosmos"

# Resolve the directory that contains this script, regardless of CWD.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Host output directory — all .mp4 / .png / .json / .md files land here.
OUTPUT_DIR="${REPO_DIR}/output"

# HuggingFace weight cache on the host.
HF_CACHE_DIR="${HOME}/.cache/huggingface"

# ── Pre-flight checks ─────────────────────────────────────────────────────────
if ! command -v docker &>/dev/null; then
    err "docker is not installed or not on PATH."
    exit 1
fi

if [[ ! -f "${REPO_DIR}/${DOCKERFILE}" ]]; then
    err "${DOCKERFILE} not found in ${REPO_DIR}"
    exit 1
fi

# Ensure host directories exist before docker tries to bind-mount them.
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${HF_CACHE_DIR}"

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Build the Docker image
# ══════════════════════════════════════════════════════════════════════════════
banner "STEP 1 / 2 — Building Docker image: ${IMAGE_TAG}"
info "Dockerfile : ${REPO_DIR}/${DOCKERFILE}"
info "Image tag  : ${IMAGE_TAG}"
info "Build ctx  : ${REPO_DIR}"

docker build \
    --file  "${REPO_DIR}/${DOCKERFILE}" \
    --tag   "${IMAGE_TAG}" \
    "${REPO_DIR}"

info "Image built successfully → ${IMAGE_TAG}"

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Run the container
# ══════════════════════════════════════════════════════════════════════════════
banner "STEP 2 / 2 — Running Cosmos benchmark inside container"
info "ROCm device flags : --device=/dev/kfd --device=/dev/dri"
info "HF cache mount    : ${HF_CACHE_DIR} → /root/.cache/huggingface"
info "Output mount      : ${OUTPUT_DIR} → /workspace/output"
info "Visible GPU       : HIP_VISIBLE_DEVICES=0"
echo ""

# The benchmark script writes all artefacts (.mp4, .png, .json, .md) to its
# CWD.  We set the container's working directory to /workspace/output (the
# bind-mounted host output directory) so every file lands on the host.
# benchmark_cosmos.py is already COPYed into /workspace by Dockerfile.cosmos.

docker run --rm \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    --security-opt seccomp=unconfined \
    --ipc=host \
    --shm-size 16G \
    -e HIP_VISIBLE_DEVICES=0 \
    -e PYTORCH_ROCM_ARCH=gfx942 \
    -e HSA_OVERRIDE_GFX_VERSION=9.4.2 \
    -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
    -v "${OUTPUT_DIR}:/workspace/output" \
    -w /workspace/output \
    "${IMAGE_TAG}" \
    python3 /workspace/benchmark_cosmos.py

# ══════════════════════════════════════════════════════════════════════════════
# Results summary
# ══════════════════════════════════════════════════════════════════════════════
banner "Benchmark complete — output files"
info "Host output directory: ${OUTPUT_DIR}"
echo ""

if ls "${OUTPUT_DIR}"/* &>/dev/null 2>&1; then
    ls -lh "${OUTPUT_DIR}"/
else
    warn "No output files found in ${OUTPUT_DIR}."
    warn "Check container logs above for errors."
fi
