#!/usr/bin/env python3
"""Programmatic verification of run_benchmark.py via AST parsing and text search.

Performs 13 checks on the *source code* of run_benchmark.py (no runtime execution)
and prints a PASS/FAIL summary table.
"""

import ast
import os
import re
import sys

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_benchmark.py")

# ── helpers ──────────────────────────────────────────────────────────────────


def _lines(src: str):
    return src.splitlines()


def _line_no_of(src: str, pattern: str) -> list[int]:
    """Return 1-based line numbers where *pattern* appears (plain substring)."""
    return [i + 1 for i, line in enumerate(_lines(src)) if pattern in line]


def _all_import_names(tree: ast.Module) -> set[str]:
    """Collect every name brought in by import / from…import statements."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
                if alias.asname:
                    names.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names.add(module)
            for alias in node.names:
                names.add(f"{module}.{alias.name}")
                names.add(alias.name)
                if alias.asname:
                    names.add(alias.asname)
    return names


def _last_import_line(tree: ast.Module) -> int:
    """Return the largest line number of any import statement."""
    last = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last = max(last, node.end_lineno or node.lineno)
    return last


def _find_add_argument_calls(src: str) -> list[str]:
    """Return all first-string-argument values of add_argument calls."""
    return re.findall(r'add_argument\(\s*["\']([^"\']+)["\']', src)


def _find_default_for(src: str, arg_name: str):
    """Try to extract the default= value for a given --arg in add_argument."""
    escaped = re.escape(arg_name)
    m = re.search(
        rf'add_argument\([^)]*{escaped}[^)]*default\s*=\s*([^,\s\)]+)',
        src,
    )
    if m:
        return m.group(1)
    return None


# ── check implementations ───────────────────────────────────────────────────

results: dict[int, tuple[bool, str]] = {}


def record(check_no: int, passed: bool, detail: str = ""):
    results[check_no] = (passed, detail)


def check_1_syntax(src: str):
    """Syntax check via ast.parse."""
    try:
        tree = ast.parse(src, filename=TARGET)
        record(1, True)
        return tree
    except SyntaxError as exc:
        record(1, False, f"SyntaxError: {exc}")
        return None


def check_2_imports(tree: ast.Module, src: str):
    """Verify required imports are present."""
    names = _all_import_names(tree)

    # Map display names to check lambdas
    checks = {
        "sys": lambda: "sys" in names,
        "os": lambda: "os" in names,
        "time": lambda: "time" in names,
        "json": lambda: "json" in names,
        "argparse": lambda: "argparse" in names,
        "traceback": lambda: "traceback" in names,
        "threading": lambda: "threading" in names,
        "numpy (as np)": lambda: ("numpy" in names or "np" in names),
        "PIL.Image": lambda: ("PIL.Image" in names or "Image" in names),
        "torch": lambda: "torch" in names,
        "imageio": lambda: "imageio" in names,
        "system_info.collect_system_info": lambda: (
            "system_info.collect_system_info" in names
            or "collect_system_info" in names
        ),
        "diffusers.Cosmos2_5_PredictBasePipeline": lambda: (
            "diffusers.Cosmos2_5_PredictBasePipeline" in names
            or "Cosmos2_5_PredictBasePipeline" in names
        ),
    }

    missing = []
    for display, fn in checks.items():
        if not fn():
            missing.append(display)

    if missing:
        record(2, False, f"Missing imports: {', '.join(missing)}")
    else:
        record(2, True)


def check_3_rocm(tree: ast.Module, src: str):
    """Verify torch.backends.cuda.matmul.allow_tf32 = False after imports."""
    pattern = "torch.backends.cuda.matmul.allow_tf32 = False"
    hits = _line_no_of(src, pattern)
    if not hits:
        record(3, False, f"'{pattern}' not found in source")
        return

    last_import = _last_import_line(tree)
    setting_line = hits[0]
    if setting_line <= last_import:
        record(
            3,
            False,
            f"Setting at line {setting_line} but last import at line {last_import} "
            f"(must appear AFTER imports)",
        )
    else:
        record(3, True)


def check_4_cli(src: str):
    """Check CLI arguments."""
    args_found = _find_add_argument_calls(src)
    required_args = {"--input", "--output-dir", "--num-frames", "--dt", "--model-path", "--steps"}
    forbidden_args = {"--precision"}

    missing = required_args - set(args_found)
    present_forbidden = forbidden_args & set(args_found)

    issues = []
    if missing:
        issues.append(f"Missing CLI args: {', '.join(sorted(missing))}")
    if present_forbidden:
        issues.append(f"Forbidden CLI args present: {', '.join(sorted(present_forbidden))}")

    # Check defaults
    defaults_expected = {
        "--num-frames": "24",
        "--dt": "0.2",
        "--steps": "35",
    }
    for arg, expected_val in defaults_expected.items():
        actual = _find_default_for(src, arg)
        if actual != expected_val:
            issues.append(
                f"Default for {arg}: expected {expected_val}, got {actual}"
            )

    record(4, not issues, "; ".join(issues) if issues else "")


def check_5_timing(src: str):
    """Verify timing instrumentation with team-mandated stage names."""
    mandated_stages = ["load", "preprocess", "denoise", "postprocess"]

    # Discover actual stage names by looking at patterns like t0_<stage> = time.perf_counter()
    stage_pattern = re.findall(r't[01]_(\w+)\s*=\s*time\.perf_counter\(\)', src)
    actual_stages = sorted(set(stage_pattern))

    issues = []

    # Check if all mandated stage names are present
    mandated_set = set(mandated_stages)
    actual_set = set(actual_stages)
    missing_mandated = mandated_set - actual_set
    non_mandated = actual_set - mandated_set

    if missing_mandated:
        detail_parts = [
            f"Missing mandated stages: {', '.join(sorted(missing_mandated))}"
        ]
        if non_mandated:
            detail_parts.append(
                f"Found non-mandated stages instead: {', '.join(sorted(non_mandated))}"
            )
        detail_parts.append(
            f"Actual stage names found: {', '.join(actual_stages)}"
        )
        issues.append("; ".join(detail_parts))

    if non_mandated and not missing_mandated:
        issues.append(
            f"Extra non-mandated stages found: {', '.join(sorted(non_mandated))}; "
            f"actual stage names: {', '.join(actual_stages)}"
        )

    # Count time.perf_counter() calls – need at least 2 per stage (start + stop)
    perf_calls = len(re.findall(r'time\.perf_counter\(\)', src))
    needed = len(mandated_stages) * 2
    if perf_calls < needed:
        issues.append(
            f"time.perf_counter() called {perf_calls} times, "
            f"need at least {needed} for {len(mandated_stages)} stages"
        )

    # Verify torch.cuda.synchronize() appears before BOTH start and stop timing
    # calls for each stage: check line-by-line that each t0_ and t1_ perf_counter
    # call is immediately preceded by a synchronize call.
    lines = _lines(src)
    sync_before_perf = 0
    perf_counter_lines = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r't[01]_\w+\s*=\s*time\.perf_counter\(\)', stripped):
            perf_counter_lines.append(i)
            # Look backwards for the nearest non-blank, non-comment line
            found_sync = False
            for j in range(i - 1, max(i - 5, -1), -1):
                prev = lines[j].strip()
                if not prev or prev.startswith("#"):
                    continue
                if "torch.cuda.synchronize()" in prev:
                    found_sync = True
                break
            if found_sync:
                sync_before_perf += 1

    min_syncs = len(mandated_stages) * 2  # 2 per stage (before start + before stop)
    if sync_before_perf < min_syncs:
        issues.append(
            f"torch.cuda.synchronize() found before {sync_before_perf} of "
            f"{len(perf_counter_lines)} perf_counter calls; "
            f"need at least {min_syncs} (before both start and stop of each stage)"
        )

    record(5, not issues, "\n    ".join(issues) if issues else "")


def check_6_gpu_memory(src: str):
    """Verify peak and avg VRAM tracking for each stage."""
    mandated_stages = ["load", "preprocess", "denoise", "postprocess"]
    issues = []

    # Check for peak memory mechanism (max_memory_allocated or a .peak property)
    has_peak = "torch.cuda.max_memory_allocated" in src or ".peak" in src
    has_avg = ".avg" in src or ".average" in src

    if not has_peak:
        issues.append("No peak memory measurement found (torch.cuda.max_memory_allocated or .peak)")
    if not has_avg:
        issues.append("No average memory measurement found (.avg / .average)")

    # Check for memory_allocated sampling mechanism (background thread or repeated calls)
    has_sampling = "torch.cuda.memory_allocated" in src or "memory_allocated" in src
    if not has_sampling:
        issues.append("No torch.cuda.memory_allocated() sampling mechanism found")

    # Count VRAM metric fields in the result dict per stage
    # Look for result["<stage>_vram_peak"], result["<stage>_vram_avg"], etc.
    all_vram_fields = re.findall(
        r'result\[[\'"](\w+?)_(?:vram|memory|mem)_(?:peak|avg|average)[\'"]\]', src
    )
    # Also match the assignment pattern: result["xxx_vram_peak"] = ...
    all_vram_assign = re.findall(
        r'result\[[\'"](\w+?)_(?:vram|memory|mem)_(?:peak|avg|average)[\'"]\]\s*=', src
    )

    total_fields = len(all_vram_assign) if all_vram_assign else len(all_vram_fields)

    if total_fields < 8:
        issues.append(
            f"Found {total_fields} VRAM metric assignments in result dict, expected at least 8 "
            f"(peak+avg × 4 stages)"
        )

    # Check each mandated stage has both peak and avg
    for stage in mandated_stages:
        peak_pat = re.compile(
            rf'result\[[\'\"]{stage}_(?:vram|memory|mem)_peak[\'\"]\]', re.IGNORECASE
        )
        avg_pat = re.compile(
            rf'result\[[\'\"]{stage}_(?:vram|memory|mem)_(?:avg|average)[\'\"]\]', re.IGNORECASE
        )
        has_stage_peak = bool(peak_pat.search(src))
        has_stage_avg = bool(avg_pat.search(src))
        if not has_stage_peak:
            issues.append(f"Stage '{stage}' missing peak VRAM metric in result dict")
        if not has_stage_avg:
            issues.append(f"Stage '{stage}' missing avg VRAM metric in result dict")

    record(6, not issues, "; ".join(issues) if issues else "")


def check_7_precision_loop(src: str):
    """Verify loop over bf16/fp16 with try/except + traceback."""
    issues = []

    has_loop = bool(
        re.search(r'for\s+\w+\s+in\s+\[.*"bf16".*"fp16".*\]', src)
        or re.search(r'for\s+\w+\s+in\s+\[.*"fp16".*"bf16".*\]', src)
    )
    if not has_loop:
        issues.append('No loop over ["bf16", "fp16"] or ["fp16", "bf16"] found')

    if "try:" not in src or "except" not in src:
        issues.append("No try/except block found")

    if "traceback.format_exc()" not in src:
        issues.append("traceback.format_exc() not found")

    record(7, not issues, "; ".join(issues) if issues else "")


def check_8_pipeline_api(src: str):
    """Verify pipeline API patterns."""
    issues = []

    if "from_pretrained(" not in src:
        issues.append("from_pretrained( not found")
    if "use_safetensors=True" not in src:
        issues.append("use_safetensors=True not found")
    if '.to("cuda")' not in src and ".to('cuda')" not in src:
        issues.append('.to("cuda") not found')
    if "guidance_scale=7.0" not in src:
        issues.append("guidance_scale=7.0 not found")
    if "num_inference_steps=" not in src:
        issues.append("num_inference_steps= not found")
    if "output.frames[0]" not in src and "output.frames[ 0]" not in src:
        issues.append("output.frames[0] not found")

    record(8, not issues, "; ".join(issues) if issues else "")


def check_9_frame_validation(src: str):
    """Verify frame count assertion/check."""
    has_assert = bool(re.search(r'assert\s+len\(\w+\)\s*==\s*num_frames', src))
    has_if = bool(re.search(r'if\s+len\(\w+\)\s*!=\s*num_frames', src))
    has_check = has_assert or has_if

    if not has_check:
        record(
            9,
            False,
            "No frame-count assertion or conditional check found "
            "(expected assert len(frames) == num_frames or if len(frames) != num_frames)",
        )
    else:
        record(9, True)


def check_10_video_output(src: str):
    """Verify video output format, fps, and integrity check."""
    issues = []

    has_mimwrite = "imageio.mimwrite" in src or "imageio.mimsave" in src
    if not has_mimwrite:
        issues.append("imageio.mimwrite / imageio.mimsave not found")

    has_mp4 = ".mp4" in src
    if not has_mp4:
        issues.append("No .mp4 file path found")

    # fps derived from dt
    has_fps_calc = bool(re.search(r'1(?:\.0)?\s*/\s*dt', src))
    if not has_fps_calc:
        issues.append("fps = 1.0 / dt (or equivalent) not found")

    # Post-save integrity
    has_exists = "os.path.exists" in src
    has_size = "os.path.getsize" in src
    if not has_exists:
        issues.append("No os.path.exists check on output video")
    if not has_size:
        issues.append("No file-size > 0 check on output video")

    record(10, not issues, "; ".join(issues) if issues else "")


def check_11_json_output(src: str):
    """Verify JSON output format."""
    issues = []

    if "json.dump" not in src:
        issues.append("json.dump not found")
    if "indent=2" not in src:
        issues.append("indent=2 not found in json.dump call")
    if "timing_results" not in src:
        issues.append("Output filename does not contain 'timing_results'")
    if "faster_precision" not in src:
        issues.append("'faster_precision' field not found")

    record(11, not issues, "; ".join(issues) if issues else "")


def check_12_cleanup(src: str):
    """Verify cleanup between precision runs."""
    issues = []

    if "del pipe" not in src:
        issues.append("'del pipe' not found")
    if "torch.cuda.empty_cache()" not in src:
        issues.append("torch.cuda.empty_cache() not found")

    record(12, not issues, "; ".join(issues) if issues else "")


def check_13_exit_code(src: str):
    """Verify sys.exit logic distinguishing all-failed vs any-succeeded."""
    issues = []

    if "sys.exit" not in src:
        issues.append("sys.exit not found")
    else:
        has_exit_0 = "sys.exit(0)" in src
        has_exit_1 = "sys.exit(1)" in src
        if not has_exit_0:
            issues.append("sys.exit(0) not found (for any-succeeded case)")
        if not has_exit_1:
            issues.append("sys.exit(1) not found (for all-failed case)")

    record(13, not issues, "; ".join(issues) if issues else "")


# ── main ─────────────────────────────────────────────────────────────────────

CHECK_LABELS = {
    1: "Syntax",
    2: "Imports",
    3: "ROCm settings",
    4: "CLI arguments",
    5: "Timing instrumentation",
    6: "GPU memory tracking",
    7: "Precision loop",
    8: "Pipeline API",
    9: "Frame validation",
    10: "Video output format",
    11: "JSON output",
    12: "Cleanup",
    13: "Exit code",
}


def main():
    # Pre-requisite: file exists and is readable
    if not os.path.isfile(TARGET):
        print("FATAL: run_benchmark.py not found")
        sys.exit(1)

    try:
        with open(TARGET, "r") as f:
            src = f.read()
    except OSError as exc:
        print(f"FATAL: run_benchmark.py not found ({exc})")
        sys.exit(1)

    print(f"Inspecting: {TARGET}")
    print(f"Source length: {len(src)} bytes, {len(_lines(src))} lines\n")

    # ── Run all checks ──
    tree = check_1_syntax(src)

    if tree is not None:
        check_2_imports(tree, src)
        check_3_rocm(tree, src)
    else:
        record(2, False, "Skipped (syntax check failed)")
        record(3, False, "Skipped (syntax check failed)")

    check_4_cli(src)
    check_5_timing(src)
    check_6_gpu_memory(src)
    check_7_precision_loop(src)
    check_8_pipeline_api(src)
    check_9_frame_validation(src)
    check_10_video_output(src)
    check_11_json_output(src)
    check_12_cleanup(src)
    check_13_exit_code(src)

    # ── Print per-check details ──
    print("=" * 60)
    print("Per-check details:")
    print("=" * 60)
    for i in range(1, 14):
        passed, detail = results.get(i, (False, "Not executed"))
        status = "PASS" if passed else "FAIL"
        label = CHECK_LABELS[i]
        print(f"\nCheck {i:>2} ({label}): {status}")
        if detail:
            for line in detail.split("\n"):
                print(f"    {line}")

    # ── Summary table ──
    print()
    print("=== Verification Summary ===")
    for i in range(1, 14):
        passed, _ = results.get(i, (False, ""))
        status = "PASS" if passed else "FAIL"
        label = CHECK_LABELS[i]
        tag = f"({label}):"
        print(f"Check {i:<2} {tag:<27} {status}")

    total_passed = sum(1 for p, _ in results.values() if p)
    print("-----------------------------")
    print(f"Total: {total_passed}/13 passed")

    sys.exit(0 if total_passed == 13 else 1)


if __name__ == "__main__":
    main()
