#!/usr/bin/env bash
# validate_artifacts.sh
# Verifies that every expected output artifact from run_cosmos.sh exists and
# is non-zero in size.
#
# Expected artifacts (10 total):
#   - 2 report files   (.md, .json)
#   - 4 video files    (.mp4)
#   - 4 frame images   (.png)
#
# Exit 0 on full success; exit 1 if any file is missing or zero-size.

set -uo pipefail

# ---------------------------------------------------------------------------
# Expected artifacts (10 total)
# ---------------------------------------------------------------------------

# Report files (2 required)
REPORT_FILES=(
    "cosmos_benchmark_results.md"
    "cosmos_benchmark_results.json"
)

# Video files (4 required)
VIDEO_FILES=(
    "cosmos_output_bf16_5fps.mp4"
    "cosmos_output_bf16_16fps.mp4"
    "cosmos_output_fp16_5fps.mp4"
    "cosmos_output_fp16_16fps.mp4"
)

# Frame images (4 required)
FRAME_FILES=(
    "cosmos_first_frame_bf16.png"
    "cosmos_last_frame_bf16.png"
    "cosmos_first_frame_fp16.png"
    "cosmos_last_frame_fp16.png"
)

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
FAILED_FILES=()

validate_file() {
    local f="$1"

    # 1. Check the file exists
    if ! test -f "$f"; then
        echo "  [FAIL] $f — file does not exist"
        FAILED_FILES+=("$f (missing)")
        return
    fi

    # 2. Check the file has size > 0 bytes
    if ! test -s "$f"; then
        echo "  [FAIL] $f — file exists but is zero-size"
        FAILED_FILES+=("$f (zero size)")
        return
    fi

    # 3. Print the filename and its size for confirmation
    echo "  [OK]   $(ls -lh "$f")"
}

echo ""
echo "=== Checking report files (2 required) ==="
echo ""
for f in "${REPORT_FILES[@]}"; do
    validate_file "$f"
done

echo ""
echo "=== Checking video files (4 required) ==="
echo ""
for f in "${VIDEO_FILES[@]}"; do
    validate_file "$f"
done

echo ""
echo "=== Checking frame images (4 required) ==="
echo ""
for f in "${FRAME_FILES[@]}"; do
    validate_file "$f"
done

# ---------------------------------------------------------------------------
# Final result
# ---------------------------------------------------------------------------
echo ""
if [[ ${#FAILED_FILES[@]} -gt 0 ]]; then
    echo "ARTIFACT VALIDATION FAILED"
    echo ""
    echo "The following file(s) failed validation:"
    for entry in "${FAILED_FILES[@]}"; do
        echo "  - $entry"
    done
    exit 1
fi

echo "ARTIFACT VALIDATION PASSED"
exit 0
