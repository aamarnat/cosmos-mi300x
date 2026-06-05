#!/usr/bin/env bash
# =============================================================================
# verify_architect_spec.sh
# =============================================================================
# Verifies that ARCHITECT_SPEC.md exists at the project root and satisfies
# all required success criteria.
#
# Usage:
#   ./verify_architect_spec.sh [--file <path>]
#
# Options:
#   --file <path>   Override the spec file location (default: ARCHITECT_SPEC.md
#                   relative to this script's directory / project root).
#
# Exit codes:
#   0  — all checks PASS
#   1  — one or more checks FAIL
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Resolve project root (directory that contains this script)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
SPEC_PATH=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --file)
      SPEC_PATH="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,20p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

# Default: ARCHITECT_SPEC.md at project root
if [[ -z "$SPEC_PATH" ]]; then
  SPEC_PATH="$PROJECT_ROOT/ARCHITECT_SPEC.md"
fi

# ---------------------------------------------------------------------------
# Colour helpers (degrade gracefully when not a terminal)
# ---------------------------------------------------------------------------
if [[ -t 1 ]]; then
  GREEN='\033[0;32m'
  RED='\033[0;31m'
  YELLOW='\033[1;33m'
  CYAN='\033[0;36m'
  BOLD='\033[1m'
  NC='\033[0m'   # No Colour
else
  GREEN=''; RED=''; YELLOW=''; CYAN=''; BOLD=''; NC=''
fi

# ---------------------------------------------------------------------------
# State tracking
# ---------------------------------------------------------------------------
PASS_COUNT=0
FAIL_COUNT=0
WARNINGS=()

# ---------------------------------------------------------------------------
# Helper: print_result
# ---------------------------------------------------------------------------
print_result() {
  local status="$1"   # PASS | FAIL
  local label="$2"
  local detail="${3:-}"

  if [[ "$status" == "PASS" ]]; then
    printf "  ${GREEN}[PASS]${NC} %s\n" "$label"
    (( PASS_COUNT++ )) || true
  else
    printf "  ${RED}[FAIL]${NC} %s\n" "$label"
    if [[ -n "$detail" ]]; then
      printf "         ${YELLOW}↳ %s${NC}\n" "$detail"
    fi
    (( FAIL_COUNT++ )) || true
  fi
}

# ---------------------------------------------------------------------------
# Helper: grep_check
#   grep_check <pattern> <flags>
#   Returns 0 if pattern found, 1 otherwise
# ---------------------------------------------------------------------------
grep_check() {
  local pattern="$1"
  shift
  grep -q "$@" "$pattern" "$SPEC_PATH" 2>/dev/null
}

# ---------------------------------------------------------------------------
# Helper: grep_any
#   grep_any <flags> <pattern1> [<pattern2> ...]
#   Returns 0 if ANY pattern matches, 1 if none match
# ---------------------------------------------------------------------------
grep_any() {
  local flags="$1"
  shift
  for pat in "$@"; do
    if grep -q $flags "$pat" "$SPEC_PATH" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

# ---------------------------------------------------------------------------
# Helper: all_patterns_present
#   all_patterns_present <flags> <pattern1> [<pattern2> ...]
#   Returns 0 only if EVERY pattern matches
# ---------------------------------------------------------------------------
all_patterns_present() {
  local flags="$1"
  shift
  for pat in "$@"; do
    if ! grep -q $flags "$pat" "$SPEC_PATH" 2>/dev/null; then
      echo "$pat"   # echo the failing pattern so caller can display it
      return 1
    fi
  done
  return 0
}

# =============================================================================
# BEGIN CHECKS
# =============================================================================
echo ""
printf "${BOLD}${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}\n"
printf "${BOLD}${CYAN}║         ARCHITECT_SPEC.md Verification Suite                 ║${NC}\n"
printf "${BOLD}${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}\n"
echo ""
printf "  Spec file  : %s\n" "$SPEC_PATH"
printf "  Date       : %s\n" "$(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# =============================================================================
# CHECK 1 — File existence at the project root (not a subdirectory)
# =============================================================================
printf "${BOLD}Check 1: File Existence${NC}\n"

if [[ -f "$SPEC_PATH" ]]; then
  # Verify it really is at the project root (no subdirectory component after root)
  SPEC_DIRNAME="$(dirname "$SPEC_PATH")"
  SPEC_DIRNAME_REAL="$(cd "$SPEC_DIRNAME" && pwd)"
  PROJECT_ROOT_REAL="$(cd "$PROJECT_ROOT" && pwd)"

  if [[ "$SPEC_DIRNAME_REAL" == "$PROJECT_ROOT_REAL" ]]; then
    print_result PASS "ARCHITECT_SPEC.md exists at project root ($PROJECT_ROOT_REAL)"
  else
    print_result FAIL \
      "ARCHITECT_SPEC.md found but NOT at project root" \
      "Found at: $SPEC_DIRNAME_REAL  |  Expected: $PROJECT_ROOT_REAL"
  fi
else
  print_result FAIL \
    "ARCHITECT_SPEC.md does not exist" \
    "Expected path: $SPEC_PATH"
  echo ""
  printf "${RED}Cannot continue — target file missing.${NC}\n"
  echo ""
  printf "  ${BOLD}Results: %d passed, %d failed${NC}\n" "$PASS_COUNT" "$FAIL_COUNT"
  exit 1
fi
echo ""

# From here on we know the file exists; alias it for brevity
F="$SPEC_PATH"

# =============================================================================
# CHECK 2 — Three patch descriptions: TE removal
# =============================================================================
printf "${BOLD}Check 2a: TE (TransformerEngine) Removal Patch Description${NC}\n"

# 2a-i: Section heading
if grep -qiE '(TE Removal Patch|transformer_engine.*torch\.nn|Patch.*transformer_engine)' "$F"; then
  print_result PASS "TE removal patch section heading found"
else
  print_result FAIL "TE removal patch section heading missing" \
    "Expected heading mentioning 'TE Removal Patch' or 'transformer_engine → torch.nn'"
fi

# 2a-ii: ROCm/AMD incompatibility rationale (the WHY)
failing_why=$(all_patterns_present "-iE" \
  "ROCm" \
  "(no ROCm|not.*ROCm|ROCm.*incompatib|NVIDIA.*proprietary|FP8.*CUDA|CUDA.*extension)" \
) && te_why_ok=0 || te_why_ok=1

if [[ $te_why_ok -eq 0 ]]; then
  print_result PASS "TE removal — ROCm incompatibility rationale (why) documented"
else
  print_result FAIL "TE removal — ROCm incompatibility rationale incomplete" \
    "Missing pattern: $failing_why"
fi

# 2a-iii: Specific code changes (the WHAT) — sys.modules injection + replacements
te_what_checks=(
  "sys\.modules"
  "transformer_engine\.pytorch"
  "LayerNormLinear"
  "LayerNormMLP"
  "fp8_autocast"
  "get_fp8_recipe"
  "DelayedScaling"
)
te_what_fail=""
for pat in "${te_what_checks[@]}"; do
  if ! grep -qE "$pat" "$F"; then
    te_what_fail="$pat"
    break
  fi
done

if [[ -z "$te_what_fail" ]]; then
  print_result PASS "TE removal — specific code changes (what) documented (sys.modules injection + all 6 replacements)"
else
  print_result FAIL "TE removal — specific code changes incomplete" \
    "Missing pattern: $te_what_fail"
fi
echo ""

# =============================================================================
# CHECK 2b — FA → SDPA patch description
# =============================================================================
printf "${BOLD}Check 2b: FA → SDPA (Flash Attention → Scaled Dot-Product Attention) Patch Description${NC}\n"

# 2b-i: Section heading
if grep -qiE '(FA.*SDPA|Flash Attention.*Scaled Dot|flash_attn.*scaled_dot_product)' "$F"; then
  print_result PASS "FA→SDPA patch section heading found"
else
  print_result FAIL "FA→SDPA patch section heading missing" \
    "Expected heading mentioning 'FA → SDPA' or 'Flash Attention → Scaled Dot-Product Attention'"
fi

# 2b-ii: ROCm/AMD incompatibility rationale (the WHY)
if grep -qiE "(CUDA.only|flash_attn.*CUDA|ROCm.*HIP|HIP.*runtime|not.*ROCm|no.*ROCm)" "$F"; then
  print_result PASS "FA→SDPA — ROCm/CUDA-only incompatibility rationale (why) documented"
else
  print_result FAIL "FA→SDPA — ROCm incompatibility rationale missing" \
    "Expected explanation that flash_attn is CUDA-only / unavailable on ROCm/HIP"
fi

# 2b-iii: Specific code changes (the WHAT)
fa_what_checks=(
  "scaled_dot_product_attention"
  "transpose"
  "flash_attn_func"
  "FlashSelfAttention"
  "FlashCrossAttention"
  "flash_attn\.flash_attn_interface"
  "flash_attn\.modules\.mha"
)
fa_what_fail=""
for pat in "${fa_what_checks[@]}"; do
  if ! grep -qE "$pat" "$F"; then
    fa_what_fail="$pat"
    break
  fi
done

if [[ -z "$fa_what_fail" ]]; then
  print_result PASS "FA→SDPA — specific code changes (what) documented (transpose layout + all class/module names)"
else
  print_result FAIL "FA→SDPA — specific code changes incomplete" \
    "Missing pattern: $fa_what_fail"
fi

# 2b-iv: Layout transpose explanation (B,S,H,D ↔ B,H,S,D)
if grep -qE "\(B,\s*[SH],\s*[HS],\s*D\)" "$F" || \
   grep -qiE "(B.*S.*H.*D|B.*H.*S.*D|batch.*seq.*head|transpose.*layout|layout.*differ)" "$F"; then
  print_result PASS "FA→SDPA — tensor layout difference (B,S,H,D ↔ B,H,S,D) documented"
else
  print_result FAIL "FA→SDPA — tensor layout difference not documented" \
    "Expected description of (B,S,H,D) ↔ (B,H,S,D) transpose needed for SDPA"
fi
echo ""

# =============================================================================
# CHECK 2c — Apex removal patch description
# =============================================================================
printf "${BOLD}Check 2c: Apex Removal Patch Description${NC}\n"

# 2c-i: Section heading
if grep -qiE '(Apex Removal Patch|apex.*Pure-PyTorch|apex.*torch\.nn)' "$F"; then
  print_result PASS "Apex removal patch section heading found"
else
  print_result FAIL "Apex removal patch section heading missing" \
    "Expected heading mentioning 'Apex Removal Patch' or 'apex → Pure-PyTorch'"
fi

# 2c-ii: ROCm/AMD incompatibility rationale (the WHY)
if grep -qiE "(apex.*ROCm|ROCm.*apex|CUDA.*toolchain|no ROCm build|fused CUDA|NVIDIA.*fused)" "$F"; then
  print_result PASS "Apex removal — ROCm incompatibility rationale (why) documented"
else
  print_result FAIL "Apex removal — ROCm incompatibility rationale missing" \
    "Expected explanation that Apex requires CUDA toolchain / has no ROCm build"
fi

# 2c-iii: Specific code changes (the WHAT)
apex_what_checks=(
  "FusedLayerNorm"
  "FusedRMSNorm"
  "apex\.normalization"
  "apex\.optimizers"
  "install_apex_shim"
)
apex_what_fail=""
for pat in "${apex_what_checks[@]}"; do
  if ! grep -qE "$pat" "$F"; then
    apex_what_fail="$pat"
    break
  fi
done

if [[ -z "$apex_what_fail" ]]; then
  print_result PASS "Apex removal — specific code changes (what) documented (FusedLayerNorm, FusedRMSNorm, sys.modules injection)"
else
  print_result FAIL "Apex removal — specific code changes incomplete" \
    "Missing pattern: $apex_what_fail"
fi

# 2c-iv: RMSNorm formula
if grep -qiE "(root mean square|RMS|x\.pow\(2\)|sqrt.*mean|mean.*sqrt)" "$F"; then
  print_result PASS "Apex removal — FusedRMSNorm formula documented"
else
  print_result FAIL "Apex removal — FusedRMSNorm formula not documented" \
    "Expected description of RMS normalisation formula (sqrt(mean(x²) + ε))"
fi
echo ""

# =============================================================================
# CHECK 3 — Docker commands with correct base image, env vars, device flags
# =============================================================================
printf "${BOLD}Check 3: Docker Commands${NC}\n"

# 3a: docker build command
if grep -qE "docker build" "$F"; then
  print_result PASS "docker build command present"
else
  print_result FAIL "docker build command missing"
fi

# 3b: docker run command
if grep -qE "docker run" "$F"; then
  print_result PASS "docker run command present"
else
  print_result FAIL "docker run command missing"
fi

# 3c: Correct base image
BASE_IMAGE="rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0"
if grep -qF "$BASE_IMAGE" "$F"; then
  print_result PASS "Correct base image documented: $BASE_IMAGE"
else
  print_result FAIL "Base image missing or incorrect" \
    "Expected: $BASE_IMAGE"
fi

# 3d: Required environment variables
env_vars=("HSA_FORCE_FINE_GRAIN_PCIE" "PYTORCH_ROCM_ARCH" "HIP_VISIBLE_DEVICES")
env_fail=""
for ev in "${env_vars[@]}"; do
  if ! grep -qF "$ev" "$F"; then
    env_fail="$ev"
    break
  fi
done

if [[ -z "$env_fail" ]]; then
  print_result PASS "All required environment variables documented: ${env_vars[*]}"
else
  print_result FAIL "Environment variable missing" \
    "Missing: $env_fail  (required: ${env_vars[*]})"
fi

# 3d-detail: Values are present
if grep -qE "HSA_FORCE_FINE_GRAIN_PCIE[=\s]+1" "$F" && \
   grep -qE "PYTORCH_ROCM_ARCH[=\s]+gfx942" "$F" && \
   grep -qE "HIP_VISIBLE_DEVICES[=\s]+0" "$F"; then
  print_result PASS "Environment variable values documented (HSA=1, ROCM_ARCH=gfx942, HIP_DEV=0)"
else
  print_result FAIL "Environment variable values missing or incorrect" \
    "Expected: HSA_FORCE_FINE_GRAIN_PCIE=1, PYTORCH_ROCM_ARCH=gfx942, HIP_VISIBLE_DEVICES=0"
fi

# 3e: Device flags — each checked individually (inline strings avoid array glob issues)
device_fail=""
for df in "--device=/dev/kfd" "--device=/dev/dri" "--group-add video" "--security-opt seccomp=unconfined"; do
  if ! grep -qF -- "$df" "$F"; then
    device_fail="$df"
    break
  fi
done

if [[ -z "$device_fail" ]]; then
  print_result PASS "All required device flags documented: --device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined"
else
  print_result FAIL "Device flag missing" \
    "Missing: $device_fail"
fi
echo ""

# =============================================================================
# CHECK 4 — Expected timing ranges with specific numeric values
# =============================================================================
printf "${BOLD}Check 4: Expected Performance / Timing Ranges${NC}\n"

# 4a: A section heading for timing/performance
if grep -qiE "(Expected Performance|Timing Range|Phase Timing|timing.*table|performance.*timing)" "$F"; then
  print_result PASS "Performance/timing section heading found"
else
  print_result FAIL "Performance/timing section heading missing" \
    "Expected a section titled 'Expected Performance' or 'Timing Ranges'"
fi

# 4b: Numeric ranges are present (look for patterns like "X – Y s" or "X - Y s")
timing_checks=(
  "t_load"
  "t_preprocess"
  "t_denoise"
  "t_postprocess"
  "t_total"
)
timing_fail=""
for tc in "${timing_checks[@]}"; do
  if ! grep -qE "$tc" "$F"; then
    timing_fail="$tc"
    break
  fi
done

if [[ -z "$timing_fail" ]]; then
  print_result PASS "All five timing variables documented: ${timing_checks[*]}"
else
  print_result FAIL "Timing variable missing" "Missing: $timing_fail"
fi

# 4c: Numeric upper-bound validation criteria (≤ N s)
if grep -qE "(≤|<=)\s*[0-9]+" "$F" || grep -qE "[0-9]+\s*s\s*\(" "$F"; then
  print_result PASS "Numeric upper-bound validation criteria present (≤ N s)"
else
  print_result FAIL "Numeric validation criteria missing" \
    "Expected lines like 't_load ≤ 120 s' or equivalent"
fi

# 4d: BF16/FP16 ranges present
if grep -qiE "(BF16|bf16).*(FP16|fp16)" "$F" || grep -qiE "(FP16|fp16).*(BF16|bf16)" "$F"; then
  print_result PASS "BF16 and FP16 precision comparison present"
else
  print_result FAIL "BF16/FP16 precision comparison missing" \
    "Expected a table or section comparing BF16 and FP16 timing ranges"
fi

# 4e: At least two concrete numeric timing values (e.g. "30", "90", "240")
NUMERIC_TIMING_COUNT=$(grep -oE '[0-9]+\s*[–-]\s*[0-9]+\s*s' "$F" 2>/dev/null | wc -l)
if [[ "$NUMERIC_TIMING_COUNT" -ge 2 ]]; then
  print_result PASS "Numeric timing ranges present ($NUMERIC_TIMING_COUNT range(s) of form 'X–Y s' found)"
else
  print_result FAIL "Insufficient numeric timing ranges" \
    "Found $NUMERIC_TIMING_COUNT range(s) matching 'X–Y s'; need at least 2"
fi

# 4f: Memory budget
if grep -qiE "(memory budget|VRAM|HBM|GB)" "$F"; then
  print_result PASS "Memory budget section present"
else
  print_result FAIL "Memory budget section missing" \
    "Expected a section describing VRAM requirements"
fi
echo ""

# =============================================================================
# CHECK 5 — File structure section
# =============================================================================
printf "${BOLD}Check 5: File Structure Section${NC}\n"

# 5a: Section heading
if grep -qiE "(File Structure|Directory Layout|Project Layout|directory.*structure|file.*layout)" "$F"; then
  print_result PASS "File/directory structure section heading found"
else
  print_result FAIL "File/directory structure section heading missing" \
    "Expected a section titled 'File Structure' or 'Directory Layout'"
fi

# 5b: Key project files are listed
struct_checks=(
  "Dockerfile.rocm"
  "patches/"
  "scripts/"
  "ARCHITECT_SPEC.md"
  "te_replacement.py"
  "replace_flash_attn.py"
  "remove_apex.py"
  "run_inference.py"
)
struct_fail=""
for sf in "${struct_checks[@]}"; do
  if ! grep -qF "$sf" "$F"; then
    struct_fail="$sf"
    break
  fi
done

if [[ -z "$struct_fail" ]]; then
  print_result PASS "All key project files/directories listed in structure section"
else
  print_result FAIL "File/directory structure section incomplete" \
    "Missing entry: $struct_fail"
fi

# 5c: Tree-style or tabular layout (code fence or | separator present near structure)
if grep -qE '(├|└|│|─)' "$F"; then
  print_result PASS "Directory tree characters (├, └, │, ─) used for layout visualisation"
else
  print_result FAIL "No directory tree characters found" \
    "Expected a tree-style listing using ├ └ │ ─ characters"
fi
echo ""

# =============================================================================
# CHECK 6 — Markdown well-formedness
# =============================================================================
printf "${BOLD}Check 6: Markdown Well-Formedness${NC}\n"

# 6a: At least one level-1 heading
H1_COUNT=$(grep -c '^# ' "$F" 2>/dev/null || echo 0)
if [[ "$H1_COUNT" -ge 1 ]]; then
  print_result PASS "Level-1 heading present ($H1_COUNT found)"
else
  print_result FAIL "No level-1 heading found" "Expected at least one '# Title' line"
fi

# 6b: At least 3 level-2 headings
H2_COUNT=$(grep -c '^## ' "$F" 2>/dev/null || echo 0)
if [[ "$H2_COUNT" -ge 3 ]]; then
  print_result PASS "Level-2 headings present ($H2_COUNT found; need ≥ 3)"
else
  print_result FAIL "Too few level-2 headings ($H2_COUNT found; need ≥ 3)" \
    "Expected sections for patches, docker, timing, file structure"
fi

# 6c: At least 3 level-3 headings (individual patch sub-sections)
H3_COUNT=$(grep -c '^### ' "$F" 2>/dev/null || echo 0)
if [[ "$H3_COUNT" -ge 3 ]]; then
  print_result PASS "Level-3 headings present ($H3_COUNT found; need ≥ 3)"
else
  print_result FAIL "Too few level-3 headings ($H3_COUNT found; need ≥ 3)" \
    "Expected sub-sections for TE patch, FA patch, Apex patch"
fi

# 6d: Code fences are balanced (opening ``` count == closing ``` count)
FENCE_LINES=$(grep -c '^\s*```' "$F" 2>/dev/null || echo 0)
if (( FENCE_LINES % 2 == 0 )) && (( FENCE_LINES >= 4 )); then
  print_result PASS "Code fences balanced ($FENCE_LINES fence markers; $((FENCE_LINES/2)) blocks)"
else
  if (( FENCE_LINES % 2 != 0 )); then
    print_result FAIL "Code fences UNBALANCED ($FENCE_LINES markers — must be even)" \
      "Unclosed code block detected"
  else
    print_result FAIL "Too few code blocks ($FENCE_LINES fence markers; need ≥ 4)" \
      "Expected fenced code blocks for docker commands and code snippets"
  fi
fi

# 6e: No header has more than one space after '#' characters (common error)
# Use grep -c safely: it may return "0" with exit code 1 when no matches — capture stdout only.
BAD_HEADERS=$(grep -cE '^#{1,6}  +' "$F" 2>/dev/null; true)
BAD_HEADERS="${BAD_HEADERS//[^0-9]/}"   # strip any non-digit chars (e.g. newlines)
BAD_HEADERS="${BAD_HEADERS:-0}"
if [[ "$BAD_HEADERS" -eq 0 ]]; then
  print_result PASS "No malformed headers (double-space after #) found"
else
  print_result FAIL "Malformed headers found ($BAD_HEADERS lines with extra spaces after '#')"
fi

# 6f: Tables have pipe characters (at least a few Markdown tables present)
TABLE_LINES=$(grep -cE '^\|' "$F" 2>/dev/null; true)
TABLE_LINES="${TABLE_LINES//[^0-9]/}"
TABLE_LINES="${TABLE_LINES:-0}"
if [[ "$TABLE_LINES" -ge 6 ]]; then
  print_result PASS "Markdown tables present ($TABLE_LINES pipe-prefixed lines found)"
else
  print_result FAIL "Insufficient Markdown tables ($TABLE_LINES pipe-prefixed lines; need ≥ 6)" \
    "Expected tables for patch replacement mapping, docker flags, timing ranges"
fi

# 6g: No trailing whitespace on header lines (a common rendering artifact)
BAD_TRAILING=$(grep -cE '^#{1,6}.*[[:blank:]]$' "$F" 2>/dev/null; true)
BAD_TRAILING="${BAD_TRAILING//[^0-9]/}"
BAD_TRAILING="${BAD_TRAILING:-0}"
if [[ "$BAD_TRAILING" -eq 0 ]]; then
  print_result PASS "No trailing whitespace on header lines"
else
  # This is a warning, not a hard failure
  WARNINGS+=("$BAD_TRAILING header line(s) have trailing whitespace — may affect some renderers")
  print_result PASS "Headers present ($BAD_TRAILING with trailing whitespace — see warnings)"
fi

# 6h: Document ends with a newline (required by POSIX / most linters)
LAST_BYTE=$(tail -c 1 "$F" | wc -c)
if [[ "$LAST_BYTE" -gt 0 ]]; then
  print_result PASS "File ends with a newline (non-empty last byte)"
else
  print_result FAIL "File does not end with a newline"
fi
echo ""

# =============================================================================
# SUMMARY
# =============================================================================
TOTAL=$(( PASS_COUNT + FAIL_COUNT ))

printf "${BOLD}${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}\n"
printf "${BOLD}${CYAN}║                        SUMMARY                              ║${NC}\n"
printf "${BOLD}${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}\n"
echo ""
printf "  Total checks : %d\n" "$TOTAL"
printf "  ${GREEN}Passed       : %d${NC}\n" "$PASS_COUNT"
printf "  ${RED}Failed       : %d${NC}\n" "$FAIL_COUNT"
echo ""

if [[ ${#WARNINGS[@]} -gt 0 ]]; then
  printf "  ${YELLOW}Warnings:${NC}\n"
  for w in "${WARNINGS[@]}"; do
    printf "    ${YELLOW}⚠ %s${NC}\n" "$w"
  done
  echo ""
fi

if [[ "$FAIL_COUNT" -eq 0 ]]; then
  printf "  ${BOLD}${GREEN}✔  ALL CHECKS PASSED — ARCHITECT_SPEC.md is complete and valid.${NC}\n"
  echo ""
  exit 0
else
  printf "  ${BOLD}${RED}✘  %d CHECK(S) FAILED — see details above.${NC}\n" "$FAIL_COUNT"
  echo ""
  exit 1
fi
