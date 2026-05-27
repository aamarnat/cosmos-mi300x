#!/usr/bin/env bash
# clone_cosmos_repo.sh
#
# Clones the nvidia-cosmos/cosmos-predict2 repository into the current working
# directory (read-only — no push access configured).
#
# Usage:
#   bash scripts/clone_cosmos_repo.sh
#
# Output (on success):
#   COSMOS_REPO_PATH=<absolute path to cloned repo root>
#
# Exit codes:
#   0  — success
#   1  — git clone failed

set -euo pipefail

REPO_URL="https://github.com/nvidia-cosmos/cosmos-predict2"
REPO_DIR_NAME="cosmos-predict2"

# Resolve the absolute path of the working directory at runtime so that no
# paths are ever hardcoded in the script itself.
WORK_DIR="$(pwd)"
TARGET_DIR="${WORK_DIR}/${REPO_DIR_NAME}"

# ── Step 1: check whether the repo directory already exists ─────────────────
if [[ -d "${TARGET_DIR}" ]]; then
    echo "INFO: Repository directory already exists at '${TARGET_DIR}'. Skipping clone." >&2
    echo "COSMOS_REPO_PATH=${TARGET_DIR}"
    exit 0
fi

# ── Step 2: clone in read-only mode (https, no push remote configured) ───────
echo "INFO: Cloning ${REPO_URL} into '${TARGET_DIR}' …" >&2

if ! git clone --config remote.origin.pushurl="DISABLED_NO_PUSH" \
               "${REPO_URL}" "${TARGET_DIR}"; then
    echo "ERROR: git clone failed." >&2
    exit 1
fi

# ── Step 3: print the structured output ─────────────────────────────────────
echo "COSMOS_REPO_PATH=${TARGET_DIR}"
exit 0
