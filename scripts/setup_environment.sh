#!/usr/bin/env bash
# scripts/setup_environment.sh — Cosmos environment setup for ROCm/MI300X
# This script is idempotent: safe to run multiple times.
# Make executable with: chmod +x scripts/setup_environment.sh
set -euo pipefail

# ---------------------------------------------------------------------------
# Pinned configuration variables
# ---------------------------------------------------------------------------
COSMOS_COMMIT_SHA="aec264da48b53cac7b88e53e7703a5ad3e05a1e7"
COSMOS_REPO="https://github.com/NVIDIA/Cosmos"
COSMOS_DIR="/workspace/cosmos_src"
PATCHES_DIR="/workspace/patches"

# ---------------------------------------------------------------------------
# Section 3 — Idempotent clone + checkout
# ---------------------------------------------------------------------------
echo "── Step 1/4: Clone Cosmos repository ──"

if [ ! -d "${COSMOS_DIR}/.git" ]; then
    echo "Cloning ${COSMOS_REPO} into ${COSMOS_DIR} ..."
    git clone "${COSMOS_REPO}" "${COSMOS_DIR}"
else
    echo "Cosmos repo already cloned at ${COSMOS_DIR}, skipping clone."
fi

cd "${COSMOS_DIR}"

# Fetch latest refs so the pinned SHA is available even if the initial clone
# was shallow or outdated.
git fetch origin
git checkout "${COSMOS_COMMIT_SHA}"

echo "Cosmos repo pinned to ${COSMOS_COMMIT_SHA}"

# ---------------------------------------------------------------------------
# Section 4 — Filtered pip install from requirements.txt
#
# We exclude three packages that are CUDA-only and incompatible with ROCm:
#   • transformer_engine — NVIDIA-proprietary FP8 transformer kernels
#   • flash_attn         — CUDA-only FlashAttention; replaced by
#                          torch.nn.functional.scaled_dot_product_attention
#   • apex               — NVIDIA fused optimizers/normalization; replaced by
#                          torch.nn.LayerNorm and manual RMSNorm
# ---------------------------------------------------------------------------
echo ""
echo "── Step 2/4: Install Python requirements (filtered) ──"

grep -v -i -E 'transformer[_-]engine|flash[_-]attn|apex' "${COSMOS_DIR}/requirements.txt" \
    | pip install --no-cache-dir -r /dev/stdin

echo "Filtered requirements installed."

# ---------------------------------------------------------------------------
# Section 5 — Editable install of Cosmos
#
# --no-deps is critical: without it pip would resolve Cosmos's own dependency
# list and pull back the excluded CUDA-only packages (transformer_engine,
# flash_attn, apex) that we just filtered out above.
# ---------------------------------------------------------------------------
echo ""
echo "── Step 3/4: Editable install of Cosmos (--no-deps) ──"

pip install --no-cache-dir --no-deps -e "${COSMOS_DIR}"

echo "Cosmos installed in editable mode."

# ---------------------------------------------------------------------------
# Section 6 — Apply ROCm patches
# ---------------------------------------------------------------------------
echo ""
echo "── Step 4/4: Apply ROCm compatibility patches ──"

if [ ! -f "${PATCHES_DIR}/apply_all_patches.py" ]; then
    echo "ERROR: ${PATCHES_DIR}/apply_all_patches.py not found."
    echo "Cannot proceed without the ROCm patch script."
    exit 1
fi

python "${PATCHES_DIR}/apply_all_patches.py" --cosmos-src "${COSMOS_DIR}"

echo "ROCm patches applied successfully."

# ---------------------------------------------------------------------------
# Section 7 — Confirmation
# ---------------------------------------------------------------------------
echo ""
echo "============================================"
echo "✅ Cosmos environment ready for MI300X"
echo "============================================"
