#!/usr/bin/env python3
"""
verify_inference.py — Static analysis of /workspace/inference.py.

Checks all 12 success criteria and exits with:
  0  — all 12 checks pass
  1  — one or more checks fail
"""

import os
import re
import sys

INFERENCE_PATH = "/workspace/inference.py"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _pass(n: int, desc: str) -> bool:
    print(f"  [PASS] Check {n:02d}: {desc}")
    return True


def _fail(n: int, desc: str, detail: str = "") -> bool:
    msg = f"  [FAIL] Check {n:02d}: {desc}"
    if detail:
        msg += f"\n         Detail: {detail}"
    print(msg)
    return False


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    results: list[bool] = []

    # ------------------------------------------------------------------
    # Check 1 — file exists
    # ------------------------------------------------------------------
    label = "inference.py exists at /workspace/inference.py"
    if os.path.exists(INFERENCE_PATH):
        results.append(_pass(1, label))
        with open(INFERENCE_PATH, "r", encoding="utf-8") as fh:
            source = fh.read()
        lines = source.splitlines()
    else:
        results.append(_fail(1, label, f"Path not found: {INFERENCE_PATH}"))
        # Without the file we cannot perform any further checks.
        print("\n  (Remaining checks skipped — source file missing.)")
        for n in range(2, 13):
            results.append(_fail(n, f"Check {n} (skipped — file missing)"))
        _print_summary(results)
        return 1

    # ------------------------------------------------------------------
    # Check 2 — CosmosVideoToWorldPipeline imported from diffusers
    # ------------------------------------------------------------------
    label = "CosmosVideoToWorldPipeline imported from diffusers"
    # Accept both single-name and parenthesised multi-name imports
    pattern = re.compile(
        r"from\s+diffusers\s+import\s+[^\n]*CosmosVideoToWorldPipeline"
    )
    if pattern.search(source):
        results.append(_pass(2, label))
    else:
        results.append(_fail(2, label,
            "No 'from diffusers import ... CosmosVideoToWorldPipeline' found"))

    # ------------------------------------------------------------------
    # Check 3 — no banned imports
    # ------------------------------------------------------------------
    label = "No banned imports (flash_attn, flash-attn, transformer_engine, apex, megatron)"
    banned = ["flash_attn", "flash-attn", "transformer_engine", "apex", "megatron"]
    # Only inspect lines that are actual import statements
    import_lines = [ln for ln in lines if re.match(r"\s*(import|from)\s+", ln)]
    violations: list[str] = []
    for ln in import_lines:
        for b in banned:
            if b in ln:
                violations.append(f"  banned token '{b}' in: {ln.strip()}")
    if not violations:
        results.append(_pass(3, label))
    else:
        results.append(_fail(3, label, "\n         ".join(violations)))

    # ------------------------------------------------------------------
    # Check 4 — num_frames=25
    # ------------------------------------------------------------------
    label = "num_frames set to 25"
    # Match assignment (NUM_FRAMES = 25) OR keyword argument (num_frames=25 / num_frames = 25)
    pattern = re.compile(r"\bnum_frames\s*=\s*25\b", re.IGNORECASE)
    if pattern.search(source):
        results.append(_pass(4, label))
    else:
        results.append(_fail(4, label,
            "Neither 'num_frames=25' nor 'num_frames = 25' found"))

    # ------------------------------------------------------------------
    # Check 5 — both fp16 and bf16
    # ------------------------------------------------------------------
    label = "Both torch.float16 and torch.bfloat16 referenced"
    has_fp16 = "torch.float16" in source
    has_bf16 = "torch.bfloat16" in source
    if has_fp16 and has_bf16:
        results.append(_pass(5, label))
    else:
        missing = []
        if not has_fp16:
            missing.append("torch.float16")
        if not has_bf16:
            missing.append("torch.bfloat16")
        results.append(_fail(5, label, f"Missing: {', '.join(missing)}"))

    # ------------------------------------------------------------------
    # Check 6 — torch.cuda.Event used for GPU timing
    # ------------------------------------------------------------------
    label = "torch.cuda.Event(enable_timing=True) used"
    # Allow optional spaces around the equals sign
    pattern = re.compile(r"torch\.cuda\.Event\(\s*enable_timing\s*=\s*True\s*\)")
    if pattern.search(source):
        results.append(_pass(6, label))
    else:
        results.append(_fail(6, label,
            "'torch.cuda.Event(enable_timing=True)' not found"))

    # ------------------------------------------------------------------
    # Check 7 — time.perf_counter used
    # ------------------------------------------------------------------
    label = "time.perf_counter() used"
    if "time.perf_counter()" in source:
        results.append(_pass(7, label))
    else:
        results.append(_fail(7, label, "'time.perf_counter()' not found"))

    # ------------------------------------------------------------------
    # Check 8 — all 4 timing phases measured
    # ------------------------------------------------------------------
    label = "All 4 phases timed: model load, preprocess, denoise/generation, postprocess"
    # For each phase, look for any of several plausible indicators
    # (PhaseTimer labels, variable names, print-statement strings, comments, etc.)
    phase_patterns: list[tuple[str, list[str]]] = [
        ("model_load", [
            r"[Mm]odel\s+[Ll]oad",
            r"model_load",
            r"load_model",
            r"\"Model Loading\"",
            r"'Model Loading'",
        ]),
        ("preprocess", [
            r"[Pp]reprocess",
            r"preprocess_image",
            r"\"Preprocessing\"",
            r"'Preprocessing'",
        ]),
        ("denoise/generation", [
            r"[Dd]enois",
            r"[Gg]enerat",
            r"denoise_t",
            r"\"Denoising",
            r"'Denoising",
            r"run_inference",
        ]),
        ("postprocess", [
            r"[Pp]ostprocess",
            r"postprocess_and_save",
            r"\"Postprocessing\"",
            r"'Postprocessing'",
        ]),
    ]
    missing_phases: list[str] = []
    for phase_name, pats in phase_patterns:
        found = any(re.search(p, source) for p in pats)
        if not found:
            missing_phases.append(phase_name)
    if not missing_phases:
        results.append(_pass(8, label))
    else:
        results.append(_fail(8, label,
            f"No evidence of timing for phase(s): {', '.join(missing_phases)}"))

    # ------------------------------------------------------------------
    # Check 9 — videos saved as MP4 via imageio
    # ------------------------------------------------------------------
    label = "Videos saved as MP4 via imageio (imageio.mimwrite or imageio.v3 write)"
    has_mimwrite = bool(re.search(r"imageio\.mimwrite\b", source))
    has_v3_write = bool(re.search(r"imageio\.v3\.[^\n]*write\b", source))
    has_mp4 = ".mp4" in source
    if (has_mimwrite or has_v3_write) and has_mp4:
        results.append(_pass(9, label))
    else:
        detail_parts: list[str] = []
        if not (has_mimwrite or has_v3_write):
            detail_parts.append("No imageio.mimwrite or imageio.v3 write call found")
        if not has_mp4:
            detail_parts.append("No '.mp4' string reference found")
        results.append(_fail(9, label, "; ".join(detail_parts)))

    # ------------------------------------------------------------------
    # Check 10 — cosmos_benchmark_results.md written
    # ------------------------------------------------------------------
    label = "cosmos_benchmark_results.md referenced"
    if "cosmos_benchmark_results.md" in source:
        results.append(_pass(10, label))
    else:
        results.append(_fail(10, label,
            "'cosmos_benchmark_results.md' not found in source"))

    # ------------------------------------------------------------------
    # Check 11 — system info collection (rocm-smi + /opt/rocm/.info/version)
    # ------------------------------------------------------------------
    label = "System info collected via rocm-smi and /opt/rocm/.info/version"
    has_rocm_smi = "rocm-smi" in source
    has_rocm_version = "/opt/rocm/.info/version" in source
    if has_rocm_smi and has_rocm_version:
        results.append(_pass(11, label))
    else:
        missing = []
        if not has_rocm_smi:
            missing.append("'rocm-smi'")
        if not has_rocm_version:
            missing.append("'/opt/rocm/.info/version'")
        results.append(_fail(11, label, f"Missing: {', '.join(missing)}"))

    # ------------------------------------------------------------------
    # Check 12 — HF_TOKEN error handling
    # ------------------------------------------------------------------
    label = "HF_TOKEN referenced (error handling present)"
    if "HF_TOKEN" in source:
        results.append(_pass(12, label))
    else:
        results.append(_fail(12, label, "'HF_TOKEN' not found in source"))

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    return _print_summary(results)


def _print_summary(results: list[bool]) -> int:
    passed = sum(results)
    total = len(results)
    print()
    print("-" * 50)
    print(f"{passed}/{total} checks passed")
    print("-" * 50)
    return 0 if passed == total else 1


if __name__ == "__main__":
    print("=" * 50)
    print("verify_inference.py — Static Analysis")
    print(f"Target: {INFERENCE_PATH}")
    print("=" * 50)
    sys.exit(main())
