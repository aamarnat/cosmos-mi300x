#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_both_precisions.sh — Launch BF16 and FP16 inference as isolated runs.
#
# Team rule: "Never mix precision modes within a single run."
#
# This script enforces the rule by:
#   --precision bf16    → runs only BF16 in this process
#   --precision fp16    → runs only FP16 in this process
#   --precision both    → spawns two *completely separate* child shells,
#                         one for bf16 and one for fp16 (each is its own
#                         process tree, so precision is never mixed).
#
# After each inference run the output artefacts are validated (frame count
# and video dimensions) before the user is directed to generate a report.
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="${BASH_SOURCE[0]}"

# ── Expected output dimensions (must match run_inference.py defaults) ──
EXPECTED_WIDTH=1280
EXPECTED_HEIGHT=704
EXPECTED_CHANNELS=3

# ── Parse arguments ──────────────────────────────────────────────────────
REQUESTED_PRECISION=""
PASSTHROUGH_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --precision)
            if [[ $# -lt 2 ]]; then
                echo "Error: --precision requires an argument (bf16 | fp16 | both)" >&2
                exit 1
            fi
            REQUESTED_PRECISION="$2"
            shift 2
            ;;
        *)
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ -z "$REQUESTED_PRECISION" ]]; then
    echo "Usage: $0 --precision <bf16|fp16|both> [additional args...]" >&2
    echo "" >&2
    echo "Examples:" >&2
    echo "  $0 --precision bf16              # single BF16 run" >&2
    echo "  $0 --precision fp16              # single FP16 run" >&2
    echo "  $0 --precision both              # both, in separate processes" >&2
    exit 1
fi

if [[ "$REQUESTED_PRECISION" != "bf16" && \
      "$REQUESTED_PRECISION" != "fp16" && \
      "$REQUESTED_PRECISION" != "both" ]]; then
    echo "Error: --precision must be one of: bf16, fp16, both" >&2
    exit 1
fi

# ── Validate output artefacts for a single precision run ─────────────────
#
# Checks:
#   1. The timing JSON exists and records "validated": true.
#   2. The output MP4 exists and is non-empty.
#   3. The frames directory has exactly the expected number of PNGs.
#   4. Each PNG has the expected dimensions (WxH) via `identify` if available,
#      otherwise falls back to a Python one-liner.
# ────────────────────────────────────────────────────────────────────────────
validate_outputs() {
    local prec="$1"
    # Determine output dir — honour --output-dir if it was passed through.
    local outdir="outputs"
    for (( i=0; i<${#PASSTHROUGH_ARGS[@]}; i++ )); do
        if [[ "${PASSTHROUGH_ARGS[$i]}" == "--output-dir" ]]; then
            outdir="${PASSTHROUGH_ARGS[$((i+1))]}"
            break
        fi
    done

    local frames_dir="${outdir}/frames_${prec}"
    local mp4_path="${outdir}/output_${prec}.mp4"
    local json_path="${outdir}/timing_${prec}.json"

    echo "--- Validating ${prec^^} outputs ---"

    # 1. Timing JSON — must exist and contain "validated": true
    if [[ ! -f "$json_path" ]]; then
        echo "[VALIDATION FAIL] Timing JSON not found: $json_path" >&2
        return 1
    fi
    if ! python3 -c "
import json, sys
d = json.load(open('${json_path}'))
if not d.get('validated'):
    print('[VALIDATION FAIL] timing JSON reports validated=false', file=sys.stderr)
    sys.exit(1)
num_frames = d.get('num_frames', 0)
print(f'  timing JSON OK — validated=true, num_frames={num_frames}')
"; then
        return 1
    fi

    # 2. MP4 exists and is non-empty
    if [[ ! -s "$mp4_path" ]]; then
        echo "[VALIDATION FAIL] MP4 missing or empty: $mp4_path" >&2
        return 1
    fi
    echo "  MP4 exists: $mp4_path ($(du -h "$mp4_path" | cut -f1))"

    # 3. Frame count
    local expected_frames
    expected_frames=$(python3 -c "import json; print(json.load(open('${json_path}'))['num_frames'])")
    local actual_frames
    actual_frames=$(find "$frames_dir" -maxdepth 1 -name '*.png' | wc -l)
    if [[ "$actual_frames" -ne "$expected_frames" ]]; then
        echo "[VALIDATION FAIL] Expected $expected_frames frames, found $actual_frames in $frames_dir" >&2
        return 1
    fi
    echo "  Frame count OK: $actual_frames frames"

    # 4. Per-frame dimension check
    local fail=0
    for png in "$frames_dir"/*.png; do
        if ! python3 -c "
from PIL import Image; import sys
im = Image.open('${png}')
w, h = im.size
ch = len(im.getbands())
if w != ${EXPECTED_WIDTH} or h != ${EXPECTED_HEIGHT}:
    print(f'[VALIDATION FAIL] ${png}: {w}x{h} (expected ${EXPECTED_WIDTH}x${EXPECTED_HEIGHT})', file=sys.stderr)
    sys.exit(1)
if ch != ${EXPECTED_CHANNELS}:
    print(f'[VALIDATION FAIL] ${png}: {ch} channels (expected ${EXPECTED_CHANNELS})', file=sys.stderr)
    sys.exit(1)
"; then
            fail=1
            break
        fi
    done
    if [[ "$fail" -ne 0 ]]; then
        return 1
    fi
    echo "  Frame dimensions OK: ${EXPECTED_WIDTH}x${EXPECTED_HEIGHT}x${EXPECTED_CHANNELS}"

    echo "--- ${prec^^} validation passed ✓ ---"
    return 0
}

# ── Run a single precision ───────────────────────────────────────────────
run_single_precision() {
    local prec="$1"

    echo "=== Running ${prec^^} inference ==="
    python /workspace/scripts/run_inference.py --precision "$prec" "${PASSTHROUGH_ARGS[@]}"
    echo ""

    # Validate outputs before allowing report generation
    if ! validate_outputs "$prec"; then
        echo "" >&2
        echo "[FATAL] ${prec^^} output validation failed — aborting." >&2
        exit 1
    fi
    echo ""
}

# ── Dispatch ─────────────────────────────────────────────────────────────
if [[ "$REQUESTED_PRECISION" == "both" ]]; then
    # Each precision runs in a completely separate shell process tree so
    # that precision modes are never mixed (team rule).
    echo "=== Launching BF16 in a separate process ==="
    bash "$SELF" --precision bf16 "${PASSTHROUGH_ARGS[@]}"

    echo "=== Launching FP16 in a separate process ==="
    bash "$SELF" --precision fp16 "${PASSTHROUGH_ARGS[@]}"

    echo "=== Both precisions complete. Run generate_report.py to produce cosmos_benchmark_results.md ==="
else
    run_single_precision "$REQUESTED_PRECISION"
    echo "=== ${REQUESTED_PRECISION^^} complete. Run generate_report.py to produce cosmos_benchmark_results.md ==="
fi
