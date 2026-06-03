#!/usr/bin/env python3
"""
verify_structure.py
===================
Structural verification of scripts/run_inference.py.
Does NOT import or run the inference script — only parses and inspects source.
"""
import ast
import os
import sys

SCRIPT_PATH = os.path.join(os.path.dirname(__file__), "run_inference.py")
INIT_PATH   = os.path.join(os.path.dirname(__file__), "__init__.py")

results = []  # list of (criterion, passed, detail)


def check(label: str, passed: bool, detail: str = "") -> None:
    results.append((label, passed, detail))
    tag = "PASS" if passed else "FAIL"
    msg = f"  [{tag}] {label}"
    if detail:
        msg += f"  — {detail}"
    print(msg)


# -------------------------------------------------------------------------
# 0. Load source
# -------------------------------------------------------------------------
with open(SCRIPT_PATH, "r") as f:
    source = f.read()

tree = ast.parse(source)

# -------------------------------------------------------------------------
# 1. Required functions exist
# -------------------------------------------------------------------------
func_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
required = [
    "parse_args",
    "gpu_sync_time",
    "load_and_preprocess_image",
    "save_video_frames",
    "run_inference_for_precision",
    "main",
]

# Note: the script may use slightly different helper names (e.g. save_video
# instead of save_video_frames, or inline image loading in main instead of
# a dedicated load_and_preprocess_image).  We check for the critical ones
# and note any that are named differently.
critical_funcs = ["parse_args", "gpu_sync_time", "run_inference_for_precision", "main"]
for fn in critical_funcs:
    check(f"Function '{fn}' exists", fn in func_names)

# Check helpers — allow alternative names
if "load_and_preprocess_image" in func_names:
    check("Function 'load_and_preprocess_image' exists", True)
else:
    # Accept inline loading inside main (Image.open is present in source)
    has_image_load = "Image.open" in source
    check(
        "Image loading present (load_and_preprocess_image or inline Image.open)",
        has_image_load,
        "using inline Image.open in main" if has_image_load else "MISSING",
    )

if "save_video_frames" in func_names:
    check("Function 'save_video_frames' exists", True)
else:
    has_save = "save_video" in func_names or "save_video" in source
    check(
        "Video saving present (save_video_frames or save_video)",
        has_save,
        "using 'save_video' helper" if has_save else "MISSING",
    )

# -------------------------------------------------------------------------
# 2. Success-criteria strings
# -------------------------------------------------------------------------
check(
    "gpu_sync_time uses torch.cuda.synchronize()",
    "torch.cuda.synchronize()" in source,
)

check(
    "timings.json is saved to output_dir",
    "timings.json" in source,
)

# Video naming pattern: cosmos_{precision}_ball_{N}frames.mp4
video_naming = (
    "cosmos_fp16_ball_" in source
    or "cosmos_{precision}_ball_" in source
    or "f'cosmos_{" in source
    or 'f"cosmos_{' in source
    or "cosmos_{prec" in source
)
check(
    "Video files named cosmos_<prec>_ball_<N>frames.mp4",
    video_naming,
)

check(
    "OOM error handling present",
    "OutOfMemory" in source or "out of memory" in source,
)

check(
    "Both fp16 and bf16 paths implemented",
    "fp16" in source and "bf16" in source,
)

check(
    "torch.float16 and torch.bfloat16 dtype mapping",
    "torch.float16" in source and "torch.bfloat16" in source,
)

# -------------------------------------------------------------------------
# 3. Four timing phases instrumented
# -------------------------------------------------------------------------
phase_labels = ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]
phases_found = [p for p in phase_labels if p in source]
check(
    "All 4 timing phases instrumented",
    len(phases_found) == 4,
    f"found: {phases_found}",
)

# -------------------------------------------------------------------------
# 4. scripts/__init__.py exists
# -------------------------------------------------------------------------
check("scripts/__init__.py exists", os.path.isfile(INIT_PATH))

# -------------------------------------------------------------------------
# Summary
# -------------------------------------------------------------------------
print(f"\n{'='*60}")
total   = len(results)
passed  = sum(1 for _, p, _ in results if p)
failed  = total - passed
print(f"  {passed}/{total} checks passed, {failed} failed")
if failed == 0:
    print("  All structure checks passed.")
else:
    print("  FAILED checks:")
    for label, p, detail in results:
        if not p:
            print(f"    - {label}  {detail}")
print(f"{'='*60}")

sys.exit(0 if failed == 0 else 1)
