#!/usr/bin/env bash
# =============================================================================
# scripts/setup_environment.sh
#
# In-container setup script for Cosmos on AMD MI300X (gfx942 / ROCm 6.2).
#
# What this script does, in order:
#   1. Clones the NVIDIA/Cosmos repository at a pinned commit SHA (idempotent).
#   2. Installs Cosmos Python requirements, excluding the three NVIDIA-specific
#      packages that are incompatible with ROCm:
#        • transformer_engine  (replaced by torch.nn equivalents via patches/)
#        • flash_attn          (replaced by torch.nn.functional.scaled_dot_product_attention)
#        • apex                (replaced by torch.nn.LayerNorm / manual RMSNorm)
#   3. Installs Cosmos itself as an editable package (no-deps).
#   4. Applies the ROCm compatibility patches from /workspace/patches/.
#
# Idempotency guarantee:
#   Running this script more than once in the same container will succeed
#   without errors — each step checks whether work is already done before
#   repeating it.
#
# Usage (inside the container):
#   bash /workspace/scripts/setup_environment.sh
# =============================================================================
set -euo pipefail

# -----------------------------------------------------------------------------
# Pinned versions / paths — all hardcoded; do NOT parameterise these from the
# environment so that the environment is fully reproducible.
# -----------------------------------------------------------------------------

# git SHA from the NVIDIA/Cosmos main branch (pinned 2025-05-28).
COSMOS_COMMIT_SHA="6a8d54406296d1abe35a8547f1a7694aedae3e57"

COSMOS_REPO="https://github.com/NVIDIA/Cosmos"
COSMOS_DIR="/workspace/cosmos_src"

PATCHES_SCRIPT="/workspace/patches/apply_all_patches.py"

# -----------------------------------------------------------------------------
# Step 1 — Clone the Cosmos repository (idempotent)
# -----------------------------------------------------------------------------
echo "──────────────────────────────────────────────────────────────"
echo "Step 1/4 · Cloning NVIDIA/Cosmos @ ${COSMOS_COMMIT_SHA}"
echo "──────────────────────────────────────────────────────────────"

if [ ! -d "${COSMOS_DIR}/.git" ]; then
    echo "→ Cloning ${COSMOS_REPO} into ${COSMOS_DIR} …"
    git clone "${COSMOS_REPO}" "${COSMOS_DIR}"
else
    echo "→ Cosmos repo already cloned, skipping clone."
fi

cd "${COSMOS_DIR}"
git fetch origin
git checkout "${COSMOS_COMMIT_SHA}"
echo "✓ Cosmos source pinned to ${COSMOS_COMMIT_SHA}"

# -----------------------------------------------------------------------------
# Step 2 — Install Python requirements (skip excluded NVIDIA packages)
# -----------------------------------------------------------------------------
echo ""
echo "──────────────────────────────────────────────────────────────"
echo "Step 2/4 · Installing Python requirements (filtered)"
echo "──────────────────────────────────────────────────────────────"

REQUIREMENTS_FILE="${COSMOS_DIR}/requirements.txt"

if [ ! -f "${REQUIREMENTS_FILE}" ]; then
    echo "WARNING: ${REQUIREMENTS_FILE} not found — skipping filtered install."
else
    echo "→ Installing requirements (excluding transformer_engine, flash_attn, apex) …"
    grep -v -i -E 'transformer_engine|flash_attn|apex' "${REQUIREMENTS_FILE}" \
        | pip install --no-cache-dir -r /dev/stdin
    echo "✓ Requirements installed."
fi

# -----------------------------------------------------------------------------
# Step 3 — Editable install of Cosmos itself
# -----------------------------------------------------------------------------
echo ""
echo "──────────────────────────────────────────────────────────────"
echo "Step 3/4 · Editable install of Cosmos (no-deps)"
echo "──────────────────────────────────────────────────────────────"

# --no-deps prevents pip from pulling back the excluded packages (e.g. if
# Cosmos declares flash_attn as a hard dependency in its setup.py/pyproject).
pip install --no-cache-dir -e "${COSMOS_DIR}" --no-deps
echo "✓ Cosmos installed in editable mode."

# -----------------------------------------------------------------------------
# Step 4 — Apply ROCm compatibility patches
# -----------------------------------------------------------------------------
echo ""
echo "──────────────────────────────────────────────────────────────"
echo "Step 4/4 · Applying ROCm patches"
echo "──────────────────────────────────────────────────────────────"

if [ ! -f "${PATCHES_SCRIPT}" ]; then
    echo "WARNING: ${PATCHES_SCRIPT} not found — skipping patch application."
    echo "         Ensure the container was built with the patches/ directory copied in."
else
    echo "→ Running ${PATCHES_SCRIPT} …"
    python "${PATCHES_SCRIPT}" --cosmos-src "${COSMOS_DIR}"
    echo "✓ ROCm patches applied."
fi

# -----------------------------------------------------------------------------
# Done
# -----------------------------------------------------------------------------
echo ""
echo "✅ Cosmos environment ready for MI300X"
