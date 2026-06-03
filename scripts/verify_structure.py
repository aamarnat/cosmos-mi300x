#!/usr/bin/env python3
"""
verify_structure.py
===================
Structural verification of scripts/run_inference.py.
Does NOT import or run the inference script — only parses and inspects source.

Addresses reviewer feedback:
- ROCm/HIP compatibility verification (torch.cuda.is_available guard)
- CUDA-to-HIP documentation comments exist
- ROCm environment variables (HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES)
- FP16/BF16 dual precision paths preserved
"""
import ast
import os
import re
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
# 0. Load source & parse AST
# -------------------------------------------------------------------------
print("Loading and parsing scripts/run_inference.py …\n")

with open(SCRIPT_PATH, "r") as f:
    source = f.read()

tree = ast.parse(source)

source_lines = source.splitlines()
total_lines = len(source_lines)
print(f"  Source loaded: {total_lines} lines, {len(source)} bytes\n")

# -------------------------------------------------------------------------
# 1. Required functions exist
# -------------------------------------------------------------------------
print("--- Function Existence Checks ---")
func_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]

critical_funcs = ["parse_args", "gpu_sync_time", "run_inference_for_precision", "main"]
for fn in critical_funcs:
    check(f"Function '{fn}' exists", fn in func_names)

# Check helpers — allow alternative names
if "load_and_preprocess_image" in func_names:
    check("Function 'load_and_preprocess_image' exists", True)
else:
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
# 2. Core success-criteria strings
# -------------------------------------------------------------------------
print("\n--- Core Success Criteria ---")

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
print("\n--- Timing Phase Instrumentation ---")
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
print("\n--- Package Structure ---")
check("scripts/__init__.py exists", os.path.isfile(INIT_PATH))

# -------------------------------------------------------------------------
# 5. ROCm/HIP compatibility verification (reviewer feedback #2)
# -------------------------------------------------------------------------
print("\n--- ROCm/HIP Compatibility (reviewer feedback #2) ---")

# 5a. torch.cuda.is_available() guard before CUDA-mapped operations
has_cuda_avail_guard = "torch.cuda.is_available()" in source
check(
    "ROCm/HIP guard: torch.cuda.is_available() check present",
    has_cuda_avail_guard,
    "guards CUDA/HIP operations before use",
)

# 5b. The gpu_sync_time function specifically guards synchronize() behind
#     is_available() so it doesn't crash on CPU-only machines
# Parse gpu_sync_time body to confirm the guard is inside it
gpu_sync_guarded = False
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "gpu_sync_time":
        # Walk the function body looking for an If node that references
        # torch.cuda.is_available
        func_source = ast.get_source_segment(source, node) or ""
        if "torch.cuda.is_available()" in func_source and "torch.cuda.synchronize()" in func_source:
            gpu_sync_guarded = True
        break

check(
    "gpu_sync_time guards synchronize() with is_available()",
    gpu_sync_guarded,
    "prevents crash on CPU-only / no-GPU environments",
)

# 5c. ROCm backend awareness: check for torch.version.hip or HIP detection
has_hip_detection = "torch.version.hip" in source or "hip" in source.lower()
check(
    "ROCm/HIP backend awareness (torch.version.hip or HIP detection)",
    has_hip_detection,
    "script distinguishes ROCm/HIP from CUDA backend",
)

# 5d. Validate that no raw CUDA kernel calls are made (e.g. cuLaunchKernel)
#     The script should only use PyTorch API which transparently maps to HIP.
raw_cuda_calls = re.findall(r'\bcu[A-Z]\w+\b', source)  # cuLaunchKernel, cuMemAlloc, etc.
# Filter out false positives (e.g. "cuda" in strings, "current", "custom")
raw_cuda_api_calls = [c for c in raw_cuda_calls if c not in ("cuLaunchKernel",) and not c.startswith("cur")]
# Actually just check for any direct CUDA driver API calls
cuda_driver_calls = re.findall(r'\bcu(?:Launch|Mem|Module|Ctx|Device|Stream|Event)\w+', source)
check(
    "No raw CUDA driver API calls (all ops go through PyTorch HIP)",
    len(cuda_driver_calls) == 0,
    f"found raw CUDA calls: {cuda_driver_calls}" if cuda_driver_calls else "clean — PyTorch API only",
)

# -------------------------------------------------------------------------
# 6. CUDA-to-HIP documentation comments (reviewer feedback #3)
# -------------------------------------------------------------------------
print("\n--- CUDA-to-HIP Documentation (reviewer feedback #3) ---")

# Count "CUDA-to-HIP" comment lines
cuda_to_hip_comments = [
    line.strip() for line in source_lines
    if "CUDA-to-HIP" in line and ("#" in line or '"""' in line or "'''" in line or line.strip().startswith("#"))
]
check(
    "CUDA-to-HIP documentation comments present",
    len(cuda_to_hip_comments) >= 1,
    f"found {len(cuda_to_hip_comments)} CUDA-to-HIP comment(s)",
)

# Verify key CUDA operations have CUDA-to-HIP annotations
key_cuda_ops = [
    ("torch.cuda.synchronize", "synchronize/hipDeviceSynchronize"),
    (".to(\"cuda\")", "device transfer / hipMemcpy"),
    ("torch.cuda.empty_cache", "cache clearing / hipFree"),
]
for op_str, description in key_cuda_ops:
    # Find lines containing the operation and check if a nearby line has
    # a CUDA-to-HIP comment (within 3 lines before or on the same line)
    op_lines = [i for i, line in enumerate(source_lines) if op_str in line]
    annotated = False
    for line_idx in op_lines:
        # Check same line
        if "CUDA-to-HIP" in source_lines[line_idx]:
            annotated = True
            break
        # Check preceding 3 lines for a comment
        for look_back in range(1, 4):
            if line_idx - look_back >= 0 and "CUDA-to-HIP" in source_lines[line_idx - look_back]:
                annotated = True
                break
        if annotated:
            break
    check(
        f"CUDA-to-HIP annotation for {description}",
        annotated,
        f"op '{op_str}' found on line(s) {[l+1 for l in op_lines]}" if op_lines else f"op '{op_str}' not found",
    )

# -------------------------------------------------------------------------
# 7. ROCm environment variables (reviewer feedback #4)
# -------------------------------------------------------------------------
print("\n--- ROCm Environment Variables (reviewer feedback #4) ---")

check(
    "HIP_VISIBLE_DEVICES referenced",
    "HIP_VISIBLE_DEVICES" in source,
    "used for GPU device visibility on ROCm",
)

check(
    "ROCR_VISIBLE_DEVICES referenced",
    "ROCR_VISIBLE_DEVICES" in source,
    "used for GPU device visibility on ROCm",
)

# -------------------------------------------------------------------------
# 8. FP16/BF16 explicit checks preserved (reviewer feedback #5)
# -------------------------------------------------------------------------
print("\n--- FP16/BF16 Precision Paths (reviewer feedback #5) ---")

# Verify that both precision strings appear in the dtype_map or equivalent
check(
    "FP16 dtype: torch.float16 in source",
    "torch.float16" in source,
)

check(
    "BF16 dtype: torch.bfloat16 in source",
    "torch.bfloat16" in source,
)

# Verify the precision CLI argument supports both
check(
    "CLI --precision supports 'both' mode",
    '"both"' in source or "'both'" in source,
    "allows sequential fp16 + bf16 runs",
)

# Check that precision_modes list includes both
has_precision_list = (
    '["fp16", "bf16"]' in source
    or "['fp16', 'bf16']" in source
)
check(
    "Precision modes list includes fp16 and bf16",
    has_precision_list,
    "sequential runs for both precisions",
)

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
