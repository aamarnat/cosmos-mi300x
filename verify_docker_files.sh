#!/usr/bin/env bash
# =============================================================================
# verify_docker_files.sh — Static checks for Dockerfile.rocm & docker-compose.yml
# =============================================================================
# Runs every success criterion listed in the task spec and prints PASS/FAIL
# per check.  No Docker daemon / build required.
#
# Usage:
#   bash verify_docker_files.sh          # from the repo root
#   bash verify_docker_files.sh --color  # force colour output even in CI
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Colour helpers (auto-disable when stdout is not a terminal)
# ---------------------------------------------------------------------------
if [[ -t 1 || "${1-}" == "--color" ]]; then
    GREEN='\033[0;32m'
    RED='\033[0;31m'
    BOLD='\033[1m'
    RESET='\033[0m'
else
    GREEN='' RED='' BOLD='' RESET=''
fi

PASS=0
FAIL=0

# ---------------------------------------------------------------------------
# check <label> <file> <grep-args…>
#   Returns PASS when grep finds at least one matching line, FAIL otherwise.
# ---------------------------------------------------------------------------
check() {
    local label="$1"
    local file="$2"
    shift 2
    # remaining args forwarded verbatim to grep
    if grep -q "$@" -- "$file" 2>/dev/null; then
        printf '%bPASS%b  %s\n' "$GREEN" "$RESET" "$label"
        (( PASS++ )) || true
    else
        printf '%bFAIL%b  %s\n' "$RED" "$RESET" "$label"
        (( FAIL++ )) || true
    fi
}

# ---------------------------------------------------------------------------
# file_exists <label> <file>
#   Explicit existence check (grep on a missing file would always fail, but
#   a dedicated check gives a clearer error message).
# ---------------------------------------------------------------------------
file_exists() {
    local label="$1"
    local file="$2"
    if [[ -f "$file" ]]; then
        printf '%bPASS%b  %s\n' "$GREEN" "$RESET" "$label"
        (( PASS++ )) || true
    else
        printf '%bFAIL%b  %s\n' "$RED" "$RESET" "$label"
        (( FAIL++ )) || true
    fi
}

# ---------------------------------------------------------------------------
# Resolve script directory so the script works from any CWD
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKERFILE="${SCRIPT_DIR}/Dockerfile.rocm"
COMPOSE="${SCRIPT_DIR}/docker-compose.yml"

printf '\n%b=== Docker file static verification ===%b\n\n' "$BOLD" "$RESET"
printf '%b--- Dockerfile.rocm ---%b\n' "$BOLD" "$RESET"

# 1. File exists
file_exists \
    "[1] Dockerfile.rocm exists" \
    "$DOCKERFILE"

# 2. Correct base image in FROM instruction
check \
    "[2] FROM uses rocm/pytorch:rocm6.3_ubuntu24.04_py3.12_pytorch_release_2.6.0" \
    "$DOCKERFILE" \
    -E \
    '^FROM[[:space:]]+rocm/pytorch:rocm6\.3_ubuntu24\.04_py3\.12_pytorch_release_2\.6\.0'

# 3. HSA_OVERRIDE_GFX_VERSION=9.4.2 set via ENV
check \
    "[3] ENV HSA_OVERRIDE_GFX_VERSION=9.4.2" \
    "$DOCKERFILE" \
    -E \
    'HSA_OVERRIDE_GFX_VERSION=9\.4\.2'

# 4. PYTORCH_ROCM_ARCH=gfx942 set via ENV
check \
    "[4] ENV PYTORCH_ROCM_ARCH=gfx942" \
    "$DOCKERFILE" \
    -E \
    'PYTORCH_ROCM_ARCH=gfx942'

# 5. CUDA-only package filter — grep -v filtering transformer_engine
check \
    "[5a] grep -v filters transformer_engine from requirements.txt" \
    "$DOCKERFILE" \
    -iE \
    'grep[[:space:]].*-v.*transformer_engine|grep[[:space:]].*transformer_engine.*-v'

# 5b. Same filter covers flash_attn
check \
    "[5b] grep -v filters flash_attn from requirements.txt" \
    "$DOCKERFILE" \
    -iE \
    'grep[[:space:]].*flash_attn|flash_attn.*grep'

# 5c. Same filter covers apex
check \
    "[5c] grep -v filters apex from requirements.txt" \
    "$DOCKERFILE" \
    -iE \
    'grep[[:space:]].*apex|apex.*grep'

# 6. COPY cosmos_rocm/
check \
    "[6] COPY cosmos_rocm/ present" \
    "$DOCKERFILE" \
    -E \
    '^COPY[[:space:]]+cosmos_rocm/'

# 7. COPY benchmark.py
check \
    "[7] COPY benchmark.py present" \
    "$DOCKERFILE" \
    -E \
    '^COPY[[:space:]]+benchmark\.py'

# 8. PYTHONPATH contains both /workspace/Cosmos and /workspace
check \
    "[8] ENV PYTHONPATH=/workspace/Cosmos:/workspace" \
    "$DOCKERFILE" \
    -E \
    'PYTHONPATH=/workspace/Cosmos:/workspace'

# 9. WORKDIR /workspace
check \
    "[9] WORKDIR /workspace" \
    "$DOCKERFILE" \
    -E \
    '^WORKDIR[[:space:]]+/workspace$'

# 10. CMD ["python", "benchmark.py"]
check \
    '[10] CMD ["python", "benchmark.py"]' \
    "$DOCKERFILE" \
    -F \
    'CMD ["python", "benchmark.py"]'

printf '\n%b--- docker-compose.yml ---%b\n' "$BOLD" "$RESET"

# 11. File exists
file_exists \
    "[11] docker-compose.yml exists" \
    "$COMPOSE"

# 12. References Dockerfile.rocm
check \
    "[12] dockerfile: Dockerfile.rocm" \
    "$COMPOSE" \
    -E \
    'dockerfile:[[:space:]]*Dockerfile\.rocm'

# 13. /dev/kfd device mapping
check \
    "[13] /dev/kfd device mapping present" \
    "$COMPOSE" \
    -F \
    '/dev/kfd'

# 14. /dev/dri device mapping
check \
    "[14] /dev/dri device mapping present" \
    "$COMPOSE" \
    -F \
    '/dev/dri'

# 15. group_add: video
check \
    "[15] group_add: video present" \
    "$COMPOSE" \
    -E \
    'video'

# 16. ./models volume mount
check \
    "[16] ./models volume mount present" \
    "$COMPOSE" \
    -E \
    '\./models'

# 17. ./output volume mount
check \
    "[17] ./output volume mount present" \
    "$COMPOSE" \
    -E \
    '\./output'

# 18. HSA_OVERRIDE_GFX_VERSION=9.4.2 in compose environment block
check \
    "[18] HSA_OVERRIDE_GFX_VERSION=9.4.2 in compose environment" \
    "$COMPOSE" \
    -E \
    'HSA_OVERRIDE_GFX_VERSION=9\.4\.2'

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
TOTAL=$(( PASS + FAIL ))
printf '\n%b=== Results: %d/%d checks passed ===%b\n\n' "$BOLD" "$PASS" "$TOTAL" "$RESET"

if [[ $FAIL -eq 0 ]]; then
    printf '%bAll checks passed.%b\n\n' "$GREEN" "$RESET"
    exit 0
else
    printf '%b%d check(s) failed. Review the FAIL lines above.%b\n\n' "$RED" "$FAIL" "$RESET"
    exit 1
fi
