#!/usr/bin/env python3
"""
Verification script for scripts/run_inference.py.

Checks all success criteria using static analysis (no GPU required).
Prints PASS/FAIL for each check and exits with code 0 only if ALL pass.

Design notes
------------
Several checks intentionally strip Python comment tokens from the source
before testing for *absent* strings.  This prevents false positives from
comment text such as ``# no time.time()`` or ``# NEVER cv2.VideoWriter``.

The helper ``_strip_comments`` uses the tokenize module for accuracy and
falls back to a simple regex if tokenisation fails.
"""

import io
import os
import py_compile
import re
import sys
import tokenize

# ---------------------------------------------------------------------------
# Resolve paths relative to this script's location
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "run_inference.py")

# ---------------------------------------------------------------------------
# Check registry
# ---------------------------------------------------------------------------
results: list[tuple[str, bool, str]] = []  # (label, passed, detail)


def check(label: str, passed: bool, detail: str = "") -> bool:
    results.append((label, passed, detail))
    status = "PASS" if passed else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{status}] {label}{suffix}")
    return passed


# ---------------------------------------------------------------------------
# Source helpers
# ---------------------------------------------------------------------------

def _strip_non_code(src: str) -> str:
    """
    Return the source with all comment and docstring tokens removed.

    Specifically removes:
      * COMMENT tokens  (``# …``)
      * STRING tokens that are *bare expression statements* (docstrings),
        i.e. STRING tokens immediately followed by a NEWLINE token with no
        other meaningful tokens in between on that logical statement.

    This prevents false positives when checking for *absent* strings that
    happen to appear only in docstrings or comments (e.g. the module docstring
    saying "no time.time()" or a comment saying "NEVER cv2.VideoWriter").

    Uses ``tokenize`` for accuracy.  Falls back to a simple regex on error.
    """
    try:
        raw_tokens = list(
            tokenize.generate_tokens(io.StringIO(src).readline)
        )
    except tokenize.TokenError:
        # Fallback: strip comment lines and triple-quoted docstrings crudely.
        no_comments = re.sub(r"#[^\n]*", "", src)
        no_docstrings = re.sub(
            r'(?ms)^[ \t]*(""".*?"""|\'\'\'.*?\'\'\')\s*$', "", no_comments
        )
        return no_docstrings

    # Identify bare-string-expression (docstring) token positions.
    # A STRING token is a docstring if the very next non-NL, non-INDENT,
    # non-DEDENT, non-COMMENT token is a NEWLINE (logical line terminator).
    _TRANSPARENT = {
        tokenize.NL, tokenize.INDENT, tokenize.DEDENT,
        tokenize.COMMENT, tokenize.ENCODING,
    }

    docstring_positions: set[tuple] = set()
    n = len(raw_tokens)
    for i, (tok_type, tok_string, start, end, line) in enumerate(raw_tokens):
        if tok_type != tokenize.STRING:
            continue
        # Look ahead for the next meaningful token.
        j = i + 1
        while j < n and raw_tokens[j].type in _TRANSPARENT:
            j += 1
        if j < n and raw_tokens[j].type == tokenize.NEWLINE:
            docstring_positions.add(start)

    # Rebuild source excluding COMMENT tokens and docstring STRINGs.
    result: list[str] = []
    for tok_type, tok_string, start, end, line in raw_tokens:
        if tok_type == tokenize.COMMENT:
            continue
        if tok_type == tokenize.STRING and start in docstring_positions:
            continue
        result.append(tok_string)

    return " ".join(result)


# ===========================================================================
# 1. File existence
# ===========================================================================
print("\n=== Check 1: File existence ===")
file_exists = os.path.isfile(TARGET)
check("scripts/run_inference.py exists", file_exists, TARGET)

if not file_exists:
    print("\n[FATAL] Target file missing — cannot continue remaining checks.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Load source once for all subsequent string-based checks.
# CODE_ONLY = source with comment tokens removed (used for "absent" checks).
# ---------------------------------------------------------------------------
with open(TARGET, "r", encoding="utf-8") as _fh:
    SOURCE = _fh.read()

CODE_ONLY = _strip_non_code(SOURCE)

# ===========================================================================
# 2. API correctness
# ===========================================================================
print("\n=== Check 2: API correctness ===")
check(
    "Contains 'CosmosPredictPipeline'",
    "CosmosPredictPipeline" in SOURCE,
)
# Check only non-comment code so that a docstring explaining what NOT to use
# does not cause a spurious failure.
check(
    "Does NOT contain 'CosmosTextToWorldPipeline' (comments excluded)",
    "CosmosTextToWorldPipeline" not in CODE_ONLY,
    "deprecated API must be absent from executable code",
)

# ===========================================================================
# 3. Timing instrumentation — all 5 category strings present
# ===========================================================================
print("\n=== Check 3: Timing instrumentation ===")
timing_keys = [
    "model_load_seconds",
    "preprocess_seconds",
    "denoise_seconds",
    "postprocess_seconds",
    "total_e2e_seconds",
]
for key in timing_keys:
    check(f"Timing key '{key}' present", key in SOURCE)

# ===========================================================================
# 4. perf_counter usage / no time.time() in executable code
# ===========================================================================
print("\n=== Check 4: perf_counter usage ===")
check(
    "time.perf_counter() is used",
    "time.perf_counter()" in SOURCE,
)
# Use CODE_ONLY so a comment such as "# no time.time()" does not trigger a
# false failure — we only care whether time.time() appears in real code.
check(
    "time.time() is NOT used in executable code (comments excluded)",
    "time.time()" not in CODE_ONLY,
    "time.time() must be absent from executable code",
)

# ===========================================================================
# 5. Precision runs — both bfloat16 and float16
# ===========================================================================
print("\n=== Check 5: Precision runs ===")
bf16_present = "torch.bfloat16" in SOURCE or "bfloat16" in SOURCE
fp16_present = "torch.float16" in SOURCE or "float16" in SOURCE
check(
    "torch.bfloat16 (or bfloat16) present",
    bf16_present,
)
check(
    "torch.float16 (or float16) present",
    fp16_present,
)

# ===========================================================================
# 6. NaN detection
# ===========================================================================
print("\n=== Check 6: NaN detection ===")
# Accept torch.isnan, .isnan(), or np.isnan — all confirm NaN detection logic.
nan_present = (
    "torch.isnan" in SOURCE
    or bool(re.search(r"\.isnan\(\)", SOURCE))
    or "np.isnan" in SOURCE
)
check(
    "torch.isnan / .isnan() / np.isnan present (NaN detection logic)",
    nan_present,
)

# ===========================================================================
# 7. Timing output — timing_results.json string
# ===========================================================================
print("\n=== Check 7: Timing output ===")
check(
    "'timing_results.json' string present",
    "timing_results.json" in SOURCE,
)

# ===========================================================================
# 8. Video encoding — imageio used, cv2.VideoWriter absent from code
# ===========================================================================
print("\n=== Check 8: Video encoding ===")
check(
    "imageio is imported/used",
    "imageio" in SOURCE,
)
# Strip comments before checking for absence so that a comment like
# "# NEVER cv2.VideoWriter" does not cause a spurious failure.
check(
    "cv2.VideoWriter does NOT appear in executable code (comments excluded)",
    "cv2.VideoWriter" not in CODE_ONLY,
    "cv2.VideoWriter must be absent from executable code",
)

# ===========================================================================
# 9. HF_TOKEN handling with error handling logic
# ===========================================================================
print("\n=== Check 9: HF_TOKEN handling ===")
hf_token_present = "HF_TOKEN" in SOURCE
hf_token_with_error = hf_token_present and (
    "sys.exit" in SOURCE or "raise" in SOURCE or "ERROR" in SOURCE
)
check("HF_TOKEN appears in source", hf_token_present)
check("HF_TOKEN has error handling logic", hf_token_with_error)

# ===========================================================================
# 10. ROCm settings
# ===========================================================================
print("\n=== Check 10: ROCm settings ===")
check("allow_tf32 present",               "allow_tf32" in SOURCE)
check("enable_flash_sdp present",         "enable_flash_sdp" in SOURCE)
check("enable_mem_efficient_sdp present", "enable_mem_efficient_sdp" in SOURCE)

# ===========================================================================
# 11. Env var check — PYTORCH_HIP_ALLOC_CONF or expandable_segments
# ===========================================================================
print("\n=== Check 11: Env var check ===")
env_var_present = (
    "PYTORCH_HIP_ALLOC_CONF" in SOURCE or "expandable_segments" in SOURCE
)
check(
    "PYTORCH_HIP_ALLOC_CONF or expandable_segments referenced",
    env_var_present,
)

# ===========================================================================
# 12. Python syntax — py_compile
# ===========================================================================
print("\n=== Check 12: Python syntax ===")
try:
    py_compile.compile(TARGET, doraise=True)
    syntax_ok = True
    syntax_detail = ""
except py_compile.PyCompileError as exc:
    syntax_ok = False
    syntax_detail = str(exc)
check("No syntax errors (py_compile)", syntax_ok, syntax_detail)

# ===========================================================================
# Final verdict
# ===========================================================================
total  = len(results)
passed = sum(1 for _, ok, _ in results if ok)
failed = total - passed

print("\n" + "=" * 60)
print(f"Results: {passed}/{total} checks passed, {failed} failed.")

if failed == 0:
    print("ALL CHECKS PASSED ✓")
    sys.exit(0)
else:
    print("SOME CHECKS FAILED ✗")
    print("\nFailed checks:")
    for label, ok, detail in results:
        if not ok:
            suffix = f"  ({detail})" if detail else ""
            print(f"  - {label}{suffix}")
    sys.exit(1)
