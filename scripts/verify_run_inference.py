#!/usr/bin/env python3
"""
Verification script for scripts/run_inference.py.

Checks all success criteria using static analysis only (no GPU required).
Prints PASS/FAIL for each check and exits with code 0 only if ALL pass,
exit code 1 otherwise.

IMPORTANT: py_compile is invoked with a temporary cfile so that no .pyc
bytecode is written into the source tree.
"""

import io
import os
import py_compile
import re
import sys
import tempfile
import tokenize

# ---------------------------------------------------------------------------
# Resolve paths relative to this script's location
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "run_inference.py")

# ---------------------------------------------------------------------------
# Check registry
# ---------------------------------------------------------------------------
results: list[tuple[str, bool, str]] = []


def check(label: str, passed: bool, detail: str = "") -> bool:
    """Record and print a single check result."""
    results.append((label, passed, detail))
    status = "PASS" if passed else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{status}] {label}{suffix}")
    return passed


# ---------------------------------------------------------------------------
# Source helper: strip comments and docstrings for "absent" checks
# ---------------------------------------------------------------------------
def _strip_non_code(src: str) -> str:
    """
    Return source with all COMMENT tokens and standalone-string-expression
    (docstring) tokens removed.

    This prevents false positives when asserting that a string is *absent*
    from executable code — e.g. a docstring saying "no time.time()" should
    not trigger a failure for the "time.time() must not appear" check.
    """
    try:
        raw_tokens = list(
            tokenize.generate_tokens(io.StringIO(src).readline)
        )
    except tokenize.TokenError:
        # Fallback: crude regex-based stripping
        no_comments = re.sub(r"#[^\n]*", "", src)
        no_docstrings = re.sub(
            r'(?ms)^[ \t]*(""".*?"""|\'\'\'.*?\'\'\')\s*$', "", no_comments
        )
        return no_docstrings

    # Identify bare-string-expression (docstring) positions.
    _TRANSPARENT = {
        tokenize.NL, tokenize.INDENT, tokenize.DEDENT,
        tokenize.COMMENT, tokenize.ENCODING,
    }

    docstring_positions: set[tuple] = set()
    n = len(raw_tokens)
    for i, tok in enumerate(raw_tokens):
        if tok.type != tokenize.STRING:
            continue
        j = i + 1
        while j < n and raw_tokens[j].type in _TRANSPARENT:
            j += 1
        if j < n and raw_tokens[j].type == tokenize.NEWLINE:
            docstring_positions.add(tok.start)

    # Rebuild without COMMENT and docstring tokens
    parts: list[str] = []
    for tok in raw_tokens:
        if tok.type == tokenize.COMMENT:
            continue
        if tok.type == tokenize.STRING and tok.start in docstring_positions:
            continue
        parts.append(tok.string)

    return " ".join(parts)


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
# Load source once
# ---------------------------------------------------------------------------
with open(TARGET, "r", encoding="utf-8") as fh:
    SOURCE = fh.read()

CODE_ONLY = _strip_non_code(SOURCE)

# ===========================================================================
# 2. API correctness
# ===========================================================================
print("\n=== Check 2: API correctness ===")
check(
    "Contains 'CosmosPredictPipeline'",
    "CosmosPredictPipeline" in SOURCE,
)
check(
    "Does NOT contain 'CosmosTextToWorldPipeline' (code only)",
    "CosmosTextToWorldPipeline" not in CODE_ONLY,
    "deprecated API must be absent from executable code",
)

# ===========================================================================
# 3. Timing instrumentation — all 5 category strings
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
# 4. perf_counter usage / no time.time()
# ===========================================================================
print("\n=== Check 4: perf_counter usage ===")
check(
    "time.perf_counter() is used",
    "time.perf_counter()" in SOURCE,
)
check(
    "time.time() is NOT used in executable code",
    "time.time()" not in CODE_ONLY,
    "time.time() must be absent from executable code",
)

# ===========================================================================
# 5. Precision runs — both bfloat16 and float16
# ===========================================================================
print("\n=== Check 5: Precision runs ===")
check(
    "torch.bfloat16 (or bfloat16) present",
    "torch.bfloat16" in SOURCE or "bfloat16" in SOURCE,
)
check(
    "torch.float16 (or float16) present",
    "torch.float16" in SOURCE or "float16" in SOURCE,
)

# ===========================================================================
# 6. NaN detection
# ===========================================================================
print("\n=== Check 6: NaN detection ===")
nan_present = (
    "torch.isnan" in SOURCE
    or bool(re.search(r"\.isnan\(\)", SOURCE))
    or "np.isnan" in SOURCE
)
check(
    "torch.isnan / .isnan() / np.isnan present",
    nan_present,
)

# ===========================================================================
# 7. Timing output — timing_results.json
# ===========================================================================
print("\n=== Check 7: Timing output ===")
check(
    "'timing_results.json' string present",
    "timing_results.json" in SOURCE,
)

# ===========================================================================
# 8. Video encoding — imageio used, cv2.VideoWriter absent
# ===========================================================================
print("\n=== Check 8: Video encoding ===")
check(
    "imageio is imported/used",
    "imageio" in SOURCE,
)
check(
    "cv2.VideoWriter does NOT appear in code",
    "cv2.VideoWriter" not in CODE_ONLY,
    "cv2.VideoWriter must be absent from executable code",
)

# ===========================================================================
# 9. HF_TOKEN handling
# ===========================================================================
print("\n=== Check 9: HF_TOKEN handling ===")
hf_token_present = "HF_TOKEN" in SOURCE
hf_token_error = hf_token_present and (
    "sys.exit" in SOURCE or "raise" in SOURCE or "ERROR" in SOURCE
)
check("HF_TOKEN appears in source", hf_token_present)
check("HF_TOKEN has error handling logic", hf_token_error)

# ===========================================================================
# 10. ROCm settings
# ===========================================================================
print("\n=== Check 10: ROCm settings ===")
check("allow_tf32 present", "allow_tf32" in SOURCE)
check("enable_flash_sdp present", "enable_flash_sdp" in SOURCE)
check("enable_mem_efficient_sdp present", "enable_mem_efficient_sdp" in SOURCE)

# ===========================================================================
# 11. Env var check
# ===========================================================================
print("\n=== Check 11: Env var check ===")
check(
    "PYTORCH_HIP_ALLOC_CONF or expandable_segments referenced",
    "PYTORCH_HIP_ALLOC_CONF" in SOURCE or "expandable_segments" in SOURCE,
)

# ===========================================================================
# 12. Python syntax — py_compile (write .pyc to a temp file, not __pycache__)
# ===========================================================================
print("\n=== Check 12: Python syntax ===")
try:
    # Write compiled bytecode to a temporary file so we never pollute the
    # source tree with __pycache__/*.pyc artifacts.
    with tempfile.NamedTemporaryFile(suffix=".pyc", delete=True) as tmp:
        py_compile.compile(TARGET, cfile=tmp.name, doraise=True)
    syntax_ok = True
    syntax_detail = ""
except py_compile.PyCompileError as exc:
    syntax_ok = False
    syntax_detail = str(exc)
check("No syntax errors (py_compile)", syntax_ok, syntax_detail)

# ===========================================================================
# Final verdict
# ===========================================================================
total = len(results)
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
