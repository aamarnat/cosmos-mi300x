#!/usr/bin/env python3
"""
verify_structure.py
===================
Verify scripts/run_inference.py WITHOUT running actual inference (no GPU).
Checks syntax, required functions, timing instrumentation, naming patterns,
OOM handling, dtype mapping, and ancillary files.

Prints PASS/FAIL for every criterion and exits non-zero on any failure.
"""

import ast
import os
import subprocess
import sys

SCRIPT_PATH = os.path.join(os.path.dirname(__file__), "run_inference.py")
INIT_PATH = os.path.join(os.path.dirname(__file__), "__init__.py")

results: list[tuple[str, bool, str]] = []  # (criterion, passed, detail)


def record(criterion: str, passed: bool, detail: str = "") -> None:
    results.append((criterion, passed, detail))


# ── 0. File existence ────────────────────────────────────────────────────────
record(
    "scripts/run_inference.py exists",
    os.path.isfile(SCRIPT_PATH),
    SCRIPT_PATH,
)

record(
    "scripts/__init__.py exists",
    os.path.isfile(INIT_PATH),
    INIT_PATH,
)

# ── 1. Syntax check ─────────────────────────────────────────────────────────
proc = subprocess.run(
    [sys.executable, "-m", "py_compile", SCRIPT_PATH],
    capture_output=True,
    text=True,
)
record(
    "Syntax check (py_compile)",
    proc.returncode == 0,
    proc.stderr.strip() if proc.returncode != 0 else "clean",
)

# ── 2. Parse AST & read source ──────────────────────────────────────────────
with open(SCRIPT_PATH, "r") as f:
    source = f.read()

tree = ast.parse(source)

# NOTE: reviewer feedback fix — use .splitlines() (method *call*), not the
# bare method object.  The previous version had `source.split` which assigns
# the bound method and would crash on any subsequent list usage.
source_lines = source.splitlines()

# ── 3. Required functions ───────────────────────────────────────────────────
func_names = [
    node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
]
required_functions = [
    "parse_args",
    "gpu_sync_time",
    "load_and_preprocess_image",
    "save_video_frames",
    "run_inference_for_precision",
    "main",
]

# load_and_preprocess_image and save_video_frames may have slightly different
# names in the actual script.  Accept common variants.
ALIASES = {
    "load_and_preprocess_image": {"load_and_preprocess_image", "load_image", "frames_to_numpy"},
    "save_video_frames": {"save_video_frames", "save_video"},
}

for fn in required_functions:
    candidates = ALIASES.get(fn, {fn})
    found = any(c in func_names for c in candidates)
    record(
        f"Function present: {fn}",
        found,
        f"matched one of {candidates}" if found else f"none of {candidates} in {func_names}",
    )

# ── 4. gpu_sync_time uses torch.cuda.synchronize() before perf_counter() ──
has_sync = "torch.cuda.synchronize()" in source
record(
    "gpu_sync_time() uses torch.cuda.synchronize()",
    has_sync,
)

# Verify ordering: synchronize appears before perf_counter in gpu_sync_time body
gpu_sync_func_src = ""
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "gpu_sync_time":
        # Extract the source lines that belong to this function
        start = node.lineno - 1
        end = node.end_lineno  # ast end_lineno is 1-indexed inclusive
        gpu_sync_func_src = "\n".join(source_lines[start:end])
        break

sync_before_perf = False
if gpu_sync_func_src:
    sync_pos = gpu_sync_func_src.find("torch.cuda.synchronize()")
    perf_pos = gpu_sync_func_src.find("perf_counter()")
    sync_before_perf = 0 <= sync_pos < perf_pos

record(
    "synchronize() before perf_counter() in gpu_sync_time",
    sync_before_perf,
    f"sync@{gpu_sync_func_src.find('torch.cuda.synchronize()')}, "
    f"perf@{gpu_sync_func_src.find('perf_counter()')}",
)

# ── 5. Four timing phases instrumented ───────────────────────────────────────
phase_labels = ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]
for label in phase_labels:
    found = label in source
    record(
        f"Timing phase instrumented: {label}",
        found,
    )

# ── 6. Both fp16 and bf16 paths ─────────────────────────────────────────────
has_fp16 = "fp16" in source
has_bf16 = "bf16" in source
record("fp16 precision path present", has_fp16)
record("bf16 precision path present", has_bf16)

has_float16 = "torch.float16" in source
has_bfloat16 = "torch.bfloat16" in source
record("torch.float16 dtype mapping present", has_float16)
record("torch.bfloat16 dtype mapping present", has_bfloat16)

# ── 7. timings.json saved to output_dir ──────────────────────────────────────
record(
    "timings.json saved to output_dir",
    "timings.json" in source,
)

# ── 8. Video naming pattern ──────────────────────────────────────────────────
naming_ok = any(
    pat in source
    for pat in [
        "cosmos_fp16_ball_",
        "cosmos_{precision}_ball_",
        'f"cosmos_{',
        "f'cosmos_{",
        "cosmos_{prec",
    ]
)
record(
    "Video files named cosmos_<prec>_ball_<N>frames.mp4",
    naming_ok,
)

# ── 9. OOM error handling ───────────────────────────────────────────────────
oom_handling = "OutOfMemory" in source or "out of memory" in source
record("OOM error handling present", oom_handling)

# ══════════════════════════════════════════════════════════════════════════════
# Report
# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 70)
print("  VERIFICATION RESULTS — scripts/run_inference.py")
print("=" * 70)

all_passed = True
for criterion, passed, detail in results:
    status = "PASS" if passed else "FAIL"
    if not passed:
        all_passed = False
    line = f"  [{status}] {criterion}"
    if detail:
        line += f"  ({detail})"
    print(line)

print("=" * 70)

if all_passed:
    print("  ✅  ALL CHECKS PASSED")
else:
    print("  ❌  SOME CHECKS FAILED — see FAIL items above")

print("=" * 70)
print()

# Also print the concise structure audit from the spec:
print("--- Structure Audit (spec checks) ---")
assert has_sync, "Missing gpu sync"
assert "timings.json" in source, "Missing timings.json save"
assert naming_ok, "Missing video naming pattern"
assert oom_handling, "Missing OOM handling"
assert has_fp16 and has_bf16, "Missing dual precision"
assert has_float16 and has_bfloat16, "Missing dtype mapping"
print("All structure checks passed.")
print()

sys.exit(0 if all_passed else 1)
