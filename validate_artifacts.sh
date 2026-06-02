#!/usr/bin/env bash
# validate_artifacts.sh
# Verifies that every expected output artifact from run_cosmos.sh exists and is non-zero in size.
# Exit 0 on full success; exit 1 if any file is missing or empty.

set -euo pipefail

# ---------------------------------------------------------------------------
# Expected artifacts
# ---------------------------------------------------------------------------
VIDEO_FILES=(
    "cosmos_output_bf16_5fps.mp4"
    "cosmos_output_bf16_16fps.mp4"
    "cosmos_output_fp16_5fps.mp4"
    "cosmos_output_fp16_16fps.mp4"
)

FRAME_FILES=(
    "cosmos_first_frame_bf16.png"
    "cosmos_last_frame_bf16.png"
    "cosmos_first_frame_fp16.png"
    "cosmos_last_frame_fp16.png"
)

ALL_FILES=("${VIDEO_FILES[@]}" "${FRAME_FILES[@]}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
BOLD='\033[1m'
RESET='\033[0m'

print_header() {
    echo ""
    echo -e "${BOLD}${CYAN}=== $* ===${RESET}"
    echo ""
}

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
FAILED_FILES=()

check_group() {
    local label="$1"
    shift
    local files=("$@")

    print_header "$label"

    for f in "${files[@]}"; do
        # --- existence check ---
        if ! test -f "$f"; then
            echo -e "  ${RED}[MISSING]${RESET}  $f"
            FAILED_FILES+=("$f (missing)")
            continue
        fi

        # --- non-zero size check ---
        if ! test -s "$f"; then
            echo -e "  ${RED}[EMPTY]${RESET}    $f"
            FAILED_FILES+=("$f (zero size)")
            continue
        fi

        # --- success: print filename + human-readable size ---
        size_info=$(ls -lh "$f" | awk '{print $5}')
        echo -e "  ${GREEN}[OK]${RESET}       $f  (${size_info})"
        ls -lh "$f"
    done
}

check_group "Video files (4 expected)" "${VIDEO_FILES[@]}"
check_group "Frame images (4 expected)" "${FRAME_FILES[@]}"

# ---------------------------------------------------------------------------
# Final result
# ---------------------------------------------------------------------------
echo ""
if [[ ${#FAILED_FILES[@]} -gt 0 ]]; then
    echo -e "${RED}${BOLD}ARTIFACT VALIDATION FAILED${RESET}"
    echo ""
    echo -e "${RED}The following file(s) did not pass validation:${RESET}"
    for entry in "${FAILED_FILES[@]}"; do
        echo -e "  ${RED}•${RESET} $entry"
    done
    echo ""
    exit 1
fi

echo -e "${GREEN}${BOLD}ARTIFACT VALIDATION PASSED${RESET}"
echo ""
exit 0
