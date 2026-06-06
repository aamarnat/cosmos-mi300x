#!/usr/bin/env python3
"""
Verification script for scripts/run_inference.py.

Performs 12 static-analysis checks against the inference script.
No GPU required.

Output contract:
  - One line per check: PASS: <label>  or  FAIL: <label> — <reason>
  - Summary line: N/12 checks passed
  - Exit 0 iff all 12 pass; exit 1 otherwise.
"""

import io
import os
import py_compile
import re
import sys
import tempfile
import tokenize

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "run_inference.py")

# ---------------------------------------------------------------------------
# Results tracking
# ---------------------------------------------------------------------------
results = []


def record(label, passed, reason=""):
    """Print and record a single check result."""
    results.append((label, passed, reason))
    if passed:
        print("PASS: " + label)
    else:
        if reason:
            print("FAIL: " + label + " — " + reason)
        else:
            print("FAIL: " + label)


# ---------------------------------------------------------------------------
# Helper: strip comments and docstrings so "absent" checks don't false-positive
# ---------------------------------------------------------------------------
def strip_non_code(src):
    """Return source with COMMENT and docstring tokens removed."""
    try:
        raw_tokens = list(
            tokenize.generate_tokens(io.StringIO(src).readline)
        )
    except tokenize.TokenError:
        no_comments = re.sub(r"#[^\n]*", "", src)
        no_docstrings = re.sub(
            r'(?ms)^[ \t]*(""".*?"""|\'\'\'.*?\'\'\')\s*$', "", no_comments
        )
        return no_docstrings

    transparent = {
        tokenize.NL, tokenize.INDENT, tokenize.DEDENT,
        tokenize.COMMENT, tokenize.ENCODING,
    }
    docstring_positions = set()
    n = len(raw_tokens)
    for i, tok in enumerate(raw_tokens):
        if tok.type != tokenize.STRING:
            continue
        j = i + 1
        while j < n and raw_tokens[j].type in transparent:
            j += 1
        if j < n and raw_tokens[j].type == tokenize.NEWLINE:
            docstring_positions.add(tok.start)

    parts = []
    for tok in raw_tokens:
        if tok.type == tokenize.COMMENT:
            continue
        if tok.type == tokenize.STRING and tok.start in docstring_positions:
            continue
        parts.append(tok.string)
    return " ".join(parts)


# ===========================================================================
# Check 1: File existence
# ===========================================================================
file_exists = os.path.isfile(TARGET)
record("File existence", file_exists,
       "scripts/run_inference.py not found" if not file_exists else "")

if not file_exists:
    print("\n0/12 checks passed")
    sys.exit(1)

# Load source once
with open(TARGET, "r", encoding="utf-8") as fh:
    SOURCE = fh.read()
CODE_ONLY = strip_non_code(SOURCE)

# ===========================================================================
# Check 2: Correct API
# ===========================================================================
api_ok = ("CosmosPredictPipeline" in SOURCE
          and "CosmosTextToWorldPipeline" not in CODE_ONLY)
reason2 = ""
if "CosmosPredictPipeline" not in SOURCE:
    reason2 = "CosmosPredictPipeline not found"
elif "CosmosTextToWorldPipeline" in CODE_ONLY:
    reason2 = "CosmosTextToWorldPipeline found in executable code"
record("Correct API", api_ok, reason2)

# ===========================================================================
# Check 3: Timing categories
# ===========================================================================
timing_keys = [
    "model_load_seconds",
    "preprocess_seconds",
    "denoise_seconds",
    "postprocess_seconds",
    "total_e2e_seconds",
]
missing_keys = [k for k in timing_keys if k not in SOURCE]
timing_ok = len(missing_keys) == 0
record("Timing categories", timing_ok,
       "missing: " + ", ".join(missing_keys) if missing_keys else "")

# ===========================================================================
# Check 4: perf_counter
# ===========================================================================
perf_ok = ("time.perf_counter()" in SOURCE
           and "time.time()" not in CODE_ONLY)
reason4 = ""
if "time.perf_counter()" not in SOURCE:
    reason4 = "time.perf_counter() not found"
elif "time.time()" in CODE_ONLY:
    reason4 = "time.time() found in executable code"
record("perf_counter", perf_ok, reason4)

# ===========================================================================
# Check 5: Dual precision
# ===========================================================================
has_bf16 = "bfloat16" in SOURCE
has_fp16 = "float16" in SOURCE
dual_ok = has_bf16 and has_fp16
reason5 = ""
if not has_bf16:
    reason5 = "bfloat16 not found"
elif not has_fp16:
    reason5 = "float16 not found"
record("Dual precision", dual_ok, reason5)

# ===========================================================================
# Check 6: NaN detection
# ===========================================================================
nan_ok = ("torch.isnan" in SOURCE
          or bool(re.search(r"\.isnan\(\)", SOURCE))
          or "np.isnan" in SOURCE)
record("NaN detection", nan_ok,
       "no torch.isnan / .isnan() / np.isnan found" if not nan_ok else "")

# ===========================================================================
# Check 7: Timing output file
# ===========================================================================
timing_file_ok = "timing_results.json" in SOURCE
record("Timing output file", timing_file_ok,
       "timing_results.json string not found" if not timing_file_ok else "")

# ===========================================================================
# Check 8: Video encoding
# ===========================================================================
has_imageio = "imageio" in SOURCE
no_cv2_writer = "cv2.VideoWriter" not in CODE_ONLY
video_ok = has_imageio and no_cv2_writer
reason8 = ""
if not has_imageio:
    reason8 = "imageio not found"
elif not no_cv2_writer:
    reason8 = "cv2.VideoWriter found in executable code"
record("Video encoding", video_ok, reason8)

# ===========================================================================
# Check 9: HF_TOKEN
# ===========================================================================
hf_ok = "HF_TOKEN" in SOURCE
record("HF_TOKEN", hf_ok,
       "HF_TOKEN not found" if not hf_ok else "")

# ===========================================================================
# Check 10: ROCm settings
# ===========================================================================
has_tf32 = "allow_tf32" in SOURCE
has_flash = "enable_flash_sdp" in SOURCE
has_mem = "enable_mem_efficient_sdp" in SOURCE
rocm_ok = has_tf32 and has_flash and has_mem
missing_rocm = []
if not has_tf32:
    missing_rocm.append("allow_tf32")
if not has_flash:
    missing_rocm.append("enable_flash_sdp")
if not has_mem:
    missing_rocm.append("enable_mem_efficient_sdp")
record("ROCm settings", rocm_ok,
       "missing: " + ", ".join(missing_rocm) if missing_rocm else "")

# ===========================================================================
# Check 11: HIP alloc config
# ===========================================================================
hip_ok = ("PYTORCH_HIP_ALLOC_CONF" in SOURCE
          or "expandable_segments" in SOURCE)
record("HIP alloc config", hip_ok,
       "neither PYTORCH_HIP_ALLOC_CONF nor expandable_segments found"
       if not hip_ok else "")

# ===========================================================================
# Check 12: Python syntax
# ===========================================================================
try:
    with tempfile.NamedTemporaryFile(suffix=".pyc", delete=True) as tmp:
        py_compile.compile(TARGET, cfile=tmp.name, doraise=True)
    syntax_ok = True
    syntax_detail = ""
except py_compile.PyCompileError as exc:
    syntax_ok = False
    syntax_detail = str(exc)

# Extra safety: clean up any __pycache__ that py_compile might have created
pycache_dir = os.path.join(HERE, "__pycache__")
if os.path.isdir(pycache_dir):
    import shutil
    shutil.rmtree(pycache_dir, ignore_errors=True)

record("Python syntax", syntax_ok, syntax_detail)

# ===========================================================================
# Summary
# ===========================================================================
total = len(results)
passed = sum(1 for _, ok, _ in results if ok)

print("")
print(str(passed) + "/12 checks passed")

if passed == total:
    sys.exit(0)
else:
    sys.exit(1)
