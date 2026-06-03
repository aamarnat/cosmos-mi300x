#!/usr/bin/env bash
# clone_cosmos.sh — Clone NVIDIA Cosmos and record commit provenance.
# Exits with a non-zero code on any failure; errors are never silently swallowed.

set -euo pipefail

REPO_URL="https://github.com/NVIDIA/Cosmos.git"
CLONE_DIR="/workspace/Cosmos"
AUDIT_DIR="${CLONE_DIR}/audit"
COMMIT_INFO="${AUDIT_DIR}/_commit_info.txt"

# ---------------------------------------------------------------------------
# Helper: print to stderr and exit non-zero
# ---------------------------------------------------------------------------
die() {
    echo "ERROR: $*" >&2
    exit 1
}

# ---------------------------------------------------------------------------
# Step 1 — Clone (skip if already present so the script is idempotent)
# ---------------------------------------------------------------------------
if [[ -d "${CLONE_DIR}/.git" ]]; then
    echo "Repository already cloned at ${CLONE_DIR} — skipping clone step."
else
    echo "Cloning ${REPO_URL} → ${CLONE_DIR} …"
    git clone "${REPO_URL}" "${CLONE_DIR}" \
        || die "git clone failed (network error, disk full, or permission denied)."
fi

# ---------------------------------------------------------------------------
# Step 2 — Create the audit directory
# ---------------------------------------------------------------------------
mkdir -p "${AUDIT_DIR}" \
    || die "Could not create audit directory: ${AUDIT_DIR}"

# ---------------------------------------------------------------------------
# Step 3 — Record commit history and HEAD hash
# ---------------------------------------------------------------------------
echo "Writing commit info to ${COMMIT_INFO} …"

(
    cd "${CLONE_DIR}" || die "Cannot cd into ${CLONE_DIR}"

    # Last 5 commits (short hashes + subjects)
    git log --oneline -5 > "${COMMIT_INFO}" \
        || die "git log failed."

    # Full HEAD SHA appended on its own line for unambiguous pinning
    git rev-parse HEAD >> "${COMMIT_INFO}" \
        || die "git rev-parse HEAD failed."
)

echo "Done. Audit file written:"
echo "---"
cat "${COMMIT_INFO}"
echo "---"
