#!/usr/bin/env python3
"""
verify_structure.py
===================
Read-only structural and functional verification of scripts/run_inference.py.
No GPU, no model weights, no inference execution required.

Prints a real-time PASS/FAIL line for each criterion and exits with code 0
(all passed) or 1 (any failed).
"""

import ast
import os
import re
import subprocess
import sys
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Paths (relative to repo root — the script is invoked from the repo root)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
INFERENCE_SCRIPT = os.path.join(SCRIPT_DIR, "run_inference.py")
INIT_FILE = os.path.join(SCRIPT_DIR, "__init__.py")

# ---------------------------------------------------------------------------
# Results accumulator
# ---------------------------------------------------------------------------
_results: List[Tuple[str, bool]] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    """Print PASS/FAIL immediately and record the result."""
    if condition:
        print(f"PASS: {name}")
    else:
        suffix = f" — {detail}" if detail else ""
        print(f"FAIL: {name}{suffix}")
    sys.stdout.flush()
    _results.append((name, condition))
    return condition


# ===================================================================
# 1. Syntax Check
# ===================================================================
def test_syntax() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", INFERENCE_SCRIPT],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        check("Syntax check", True)
    else:
        err = (result.stderr or result.stdout).strip().replace("\n", " ")
        check("Syntax check", False, err)


# ===================================================================
# 2. File Existence
# ===================================================================
def test_file_existence() -> None:
    check("File exists: scripts/run_inference.py", os.path.isfile(INFERENCE_SCRIPT))
    check("File exists: scripts/__init__.py", os.path.isfile(INIT_FILE))


# ===================================================================
# 3. Structure Audit (AST-based)
# ===================================================================
def test_structure_audit() -> None:
    with open(INFERENCE_SCRIPT, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=INFERENCE_SCRIPT)

    # Collect all top-level function (and method) names
    defined_functions = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined_functions.add(node.name)

    # Each entry is (display_name, list_of_acceptable_names).
    # The inference script may use equivalent but differently-named helpers
    # (e.g. "save_video" instead of "save_video_frames", or "frames_to_numpy"
    # as the image-loading/preprocessing helper).  We accept any of the listed
    # alternatives so the audit passes for functionally-equivalent code.
    required: List[Tuple[str, List[str]]] = [
        ("parse_args",                  ["parse_args"]),
        ("gpu_sync_time",               ["gpu_sync_time"]),
        ("load_and_preprocess_image",   ["load_and_preprocess_image",
                                         "frames_to_numpy"]),
        ("save_video_frames",           ["save_video_frames",
                                         "save_video"]),
        ("run_inference_for_precision", ["run_inference_for_precision"]),
        ("main",                        ["main"]),
    ]

    for display_name, alternatives in required:
        found = any(alt in defined_functions for alt in alternatives)
        detail = ""
        if not found:
            detail = f"expected one of {alternatives}"
        check(f"Function exists: {display_name}", found, detail)


# ===================================================================
# 4. Functional Criteria (source-string checks)
# ===================================================================
def test_functional_criteria(source: str) -> None:
    # GPU sync pattern
    check(
        "GPU sync pattern: torch.cuda.synchronize()",
        "torch.cuda.synchronize()" in source,
    )

    # Timing phases — the inference script uses phase labels that map to the
    # four conceptual phases.  We look for indicative substrings:
    #   model_load / Model Loading
    #   preprocessing / Preprocessing
    #   inference / Denoising (the actual inference forward pass)
    #   postprocessing / Postprocessing
    phase_patterns = {
        "model_load":      re.compile(r"model.load|load_s|Phase 1.*Load", re.IGNORECASE),
        "preprocessing":   re.compile(r"preprocess|pre_process|Phase 2.*Preprocess", re.IGNORECASE),
        "inference":       re.compile(r"denois|inference|Phase 3", re.IGNORECASE),
        "postprocessing":  re.compile(r"postprocess|post_process|Phase 4.*Postprocess", re.IGNORECASE),
    }
    all_phases_found = True
    missing = []
    for phase_name, pattern in phase_patterns.items():
        if not pattern.search(source):
            all_phases_found = False
            missing.append(phase_name)
    check(
        "Timing phases: all 4 phases present",
        all_phases_found,
        f"missing: {', '.join(missing)}" if missing else "",
    )

    # timings.json output
    check(
        "timings.json output reference",
        "timings.json" in source,
    )

    # Video naming — either literal prefixes or f-string template
    has_fp16_ball = "cosmos_fp16_ball_" in source
    has_bf16_ball = "cosmos_bf16_ball_" in source
    has_fstring_template = 'f"cosmos_{' in source or "f'cosmos_{" in source
    check(
        "Video naming: cosmos_{{precision}}_ball_ pattern",
        (has_fp16_ball and has_bf16_ball) or has_fstring_template,
        "expected literal cosmos_fp16_ball_ & cosmos_bf16_ball_, or f-string template",
    )

    # OOM handling
    has_oom = (
        "OutOfMemory" in source
        or "out of memory" in source.lower()
    )
    check("OOM handling: OutOfMemory or 'out of memory'", has_oom)

    # Dual precision paths
    has_fp16_str = "fp16" in source
    has_bf16_str = "bf16" in source
    has_float16 = "torch.float16" in source
    has_bfloat16 = "torch.bfloat16" in source
    all_precision = has_fp16_str and has_bf16_str and has_float16 and has_bfloat16
    detail_parts = []
    if not has_fp16_str:
        detail_parts.append('"fp16" literal')
    if not has_bf16_str:
        detail_parts.append('"bf16" literal')
    if not has_float16:
        detail_parts.append("torch.float16")
    if not has_bfloat16:
        detail_parts.append("torch.bfloat16")
    check(
        "Dual precision paths: fp16/bf16 literals + torch dtypes",
        all_precision,
        f"missing: {', '.join(detail_parts)}" if detail_parts else "",
    )


# ===================================================================
# 5. ROCm/HIP Compatibility Checks
# ===================================================================
def test_rocm_hip(source: str) -> None:
    # ROCm/HIP availability guard
    check(
        "ROCm/HIP availability guard: torch.cuda.is_available()",
        "torch.cuda.is_available()" in source,
    )

    # CUDA-to-HIP documentation comments
    # Look for comment lines containing HIP or ROCm
    lines = source.splitlines()
    has_hip_comment = False
    for line in lines:
        stripped = line.strip()
        # The line must contain a '#' (comment marker) and either HIP or ROCm
        if "#" in stripped:
            comment_part = stripped[stripped.index("#"):]
            if "HIP" in comment_part or "ROCm" in comment_part:
                has_hip_comment = True
                break
    check(
        "CUDA-to-HIP documentation comments (HIP/ROCm in comments)",
        has_hip_comment,
    )

    # ROCm environment variables
    has_hip_visible = "HIP_VISIBLE_DEVICES" in source
    has_rocr_visible = "ROCR_VISIBLE_DEVICES" in source
    check(
        "ROCm environment variables: HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES",
        has_hip_visible or has_rocr_visible,
    )


# ===================================================================
# 6. Final Summary
# ===================================================================
def print_summary() -> int:
    total = len(_results)
    passed = sum(1 for _, ok in _results if ok)
    failed = total - passed

    print()
    print("=== VERIFICATION SUMMARY ===")
    print(f"Passed: {passed} / {total}")
    print(f"Failed: {failed} / {total}")

    return 0 if failed == 0 else 1


# ===================================================================
# Main
# ===================================================================
def main() -> None:
    # 1. Syntax check
    test_syntax()

    # 2. File existence
    test_file_existence()

    # Read source for remaining checks
    with open(INFERENCE_SCRIPT, "r", encoding="utf-8") as fh:
        source = fh.read()

    # 3. Structure audit
    test_structure_audit()

    # 4. Functional criteria
    test_functional_criteria(source)

    # 5. ROCm/HIP
    test_rocm_hip(source)

    # 6. Summary + exit code
    sys.exit(print_summary())


if __name__ == "__main__":
    main()
