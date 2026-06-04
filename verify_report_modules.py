"""
verify_report_modules.py
========================
Verification script that validates collect_sysinfo.py and write_report.py
are correct and functional.  Prints PASS/FAIL for each of 12 checks and
exits with code 0 if all pass, code 1 otherwise.
"""

import importlib
import os
import sys

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

WORKDIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_MD = "/workspace/output/cosmos_benchmark_results.md"

REQUIRED_SYSINFO_KEYS = [
    "gpu_model",
    "gpu_memory_gb",
    "rocm_version",
    "pytorch_version",
    "python_version",
    "driver_version",
    "pytorch_rocm_arch",
    "hsa_override_gfx_version",
]

REQUIRED_REPORT_STRINGS = [
    "System Information",
    "Timing Results — BF16",
    "Timing Results — FP16",
    "Comparison",
    "Conclusion",
    "/workspace/output/cosmos_bf16.mp4",
    "/workspace/output/cosmos_fp16.mp4",
    "Winner",
]

results: list = []  # list of (label, passed, detail)


def check(label: str, passed: bool, detail: str = "") -> bool:
    status = "PASS" if passed else "FAIL"
    line = f"  [{status}] {label}"
    if detail:
        line += f"  ({detail})"
    print(line)
    results.append((label, passed, detail))
    return passed


# ---------------------------------------------------------------------------
# Make sure the working directory is on sys.path so imports resolve correctly
# ---------------------------------------------------------------------------
if WORKDIR not in sys.path:
    sys.path.insert(0, WORKDIR)

# ===========================================================================
# collect_sysinfo.py checks (1-5)
# ===========================================================================
print("\n=== collect_sysinfo.py checks ===\n")

# ---------------------------------------------------------------------------
# CHECK 1 — collect_sysinfo.py exists
# ---------------------------------------------------------------------------
collect_path = os.path.join(WORKDIR, "collect_sysinfo.py")
check("1. File collect_sysinfo.py exists", os.path.isfile(collect_path))

# ---------------------------------------------------------------------------
# CHECK 2 — module is importable
# ---------------------------------------------------------------------------
collect_sysinfo = None
try:
    collect_sysinfo = importlib.import_module("collect_sysinfo")
    check("2. Module collect_sysinfo is importable", True)
except Exception as exc:
    check("2. Module collect_sysinfo is importable", False, str(exc))

# ---------------------------------------------------------------------------
# CHECK 3 — collect_system_info() is callable and returns a dict
# ---------------------------------------------------------------------------
system_info = None
if collect_sysinfo is not None:
    try:
        fn = getattr(collect_sysinfo, "collect_system_info", None)
        callable_ok = callable(fn)
        result = fn() if callable_ok else None
        is_dict = isinstance(result, dict)
        passed = callable_ok and is_dict
        check(
            "3. collect_sysinfo.collect_system_info() is callable and returns a dict",
            passed,
            f"callable={callable_ok}, returns dict={is_dict}",
        )
        if is_dict:
            system_info = result
    except Exception as exc:
        check(
            "3. collect_sysinfo.collect_system_info() is callable and returns a dict",
            False,
            str(exc),
        )
else:
    check(
        "3. collect_sysinfo.collect_system_info() is callable and returns a dict",
        False,
        "module not imported",
    )

# ---------------------------------------------------------------------------
# CHECK 4 — returned dict contains ALL required keys
# ---------------------------------------------------------------------------
if system_info is not None:
    missing = [k for k in REQUIRED_SYSINFO_KEYS if k not in system_info]
    passed = len(missing) == 0
    check(
        "4. Returned dict contains all required keys",
        passed,
        f"missing={missing}" if missing else f"keys={list(system_info.keys())}",
    )
else:
    check("4. Returned dict contains all required keys", False, "system_info is None")

# ---------------------------------------------------------------------------
# CHECK 5 — no value is None
# ---------------------------------------------------------------------------
if system_info is not None:
    none_keys = [k for k, v in system_info.items() if v is None]
    passed = len(none_keys) == 0
    check(
        "5. No value in returned dict is None",
        passed,
        f"None keys={none_keys}" if none_keys else "all values are non-None",
    )
else:
    check("5. No value in returned dict is None", False, "system_info is None")

# ===========================================================================
# write_report.py checks (6-12)
# ===========================================================================
print("\n=== write_report.py checks ===\n")

# ---------------------------------------------------------------------------
# CHECK 6 — write_report.py exists
# ---------------------------------------------------------------------------
report_path = os.path.join(WORKDIR, "write_report.py")
check("6. File write_report.py exists", os.path.isfile(report_path))

# ---------------------------------------------------------------------------
# CHECK 7 — module is importable
# ---------------------------------------------------------------------------
write_report_mod = None
try:
    write_report_mod = importlib.import_module("write_report")
    check("7. Module write_report is importable", True)
except Exception as exc:
    check("7. Module write_report is importable", False, str(exc))

# ---------------------------------------------------------------------------
# CHECK 8 — write_report() can be called with real system_info + dummy timings
# ---------------------------------------------------------------------------
# Use a safe fallback system_info in case collect_sysinfo failed
_safe_sysinfo = system_info if system_info is not None else {
    "gpu_model": "N/A",
    "gpu_memory_gb": 0.0,
    "rocm_version": "N/A",
    "pytorch_version": "N/A",
    "python_version": "N/A",
    "driver_version": "N/A",
    "pytorch_rocm_arch": "N/A",
    "hsa_override_gfx_version": "N/A",
}

dummy_bf16_timings = {
    "model_loading": 45.12,
    "preprocessing": 2.34,
    "denoising": 120.56,
    "denoising_per_step": 3.44,
    "postprocessing": 5.67,
    "total": 173.69,
}

dummy_fp16_timings = {
    "model_loading": 46.00,
    "preprocessing": 2.40,
    "denoising": 124.10,
    "denoising_per_step": 3.55,
    "postprocessing": 5.80,
    "total": 180.23,
}

report_content = None

if write_report_mod is not None:
    try:
        fn = getattr(write_report_mod, "write_report", None)
        if not callable(fn):
            raise AttributeError("write_report function not found or not callable")
        report_content = fn(
            system_info=_safe_sysinfo,
            bf16_timings=dummy_bf16_timings,
            fp16_timings=dummy_fp16_timings,
            output_path=OUTPUT_MD,
        )
        check(
            "8. write_report.write_report() executes without error",
            True,
            f"returned type={type(report_content).__name__}",
        )
    except Exception as exc:
        check("8. write_report.write_report() executes without error", False, str(exc))
else:
    check(
        "8. write_report.write_report() executes without error",
        False,
        "module not imported",
    )

# ---------------------------------------------------------------------------
# CHECK 9 — output file was created
# ---------------------------------------------------------------------------
file_created = os.path.isfile(OUTPUT_MD)
check(
    f"9. Output file {OUTPUT_MD} was created",
    file_created,
    f"exists={file_created}",
)

# ---------------------------------------------------------------------------
# Read the file for the remaining checks
# ---------------------------------------------------------------------------
md_text = None
if file_created:
    try:
        with open(OUTPUT_MD, "r", encoding="utf-8") as fh:
            md_text = fh.read()
    except Exception as exc:
        print(f"  [ERROR] Could not read output file: {exc}")

# ---------------------------------------------------------------------------
# CHECK 10 — file contains all required strings (including full video paths)
# ---------------------------------------------------------------------------
if md_text is not None:
    missing_strings = [s for s in REQUIRED_REPORT_STRINGS if s not in md_text]
    passed = len(missing_strings) == 0
    check(
        "10. Report contains all required section/keyword strings",
        passed,
        f"missing={missing_strings}" if missing_strings else "all strings found",
    )
else:
    check(
        "10. Report contains all required section/keyword strings",
        False,
        "could not read output file",
    )

# ---------------------------------------------------------------------------
# CHECK 11 — report contains the GPU model string from system_info
# ---------------------------------------------------------------------------
if md_text is not None and _safe_sysinfo is not None:
    gpu_model_value = str(_safe_sysinfo.get("gpu_model", ""))
    # gpu_model of 'N/A' is still a valid non-None fallback — we check it appears
    gpu_in_report = gpu_model_value != "" and gpu_model_value in md_text
    check(
        "11. Report contains the GPU model string from system_info",
        gpu_in_report,
        f"gpu_model={gpu_model_value!r}, found={gpu_in_report}",
    )
else:
    check(
        "11. Report contains the GPU model string from system_info",
        False,
        "no report text or no system_info",
    )

# ---------------------------------------------------------------------------
# CHECK 12 — timing value '45.12' appears formatted in the report
# ---------------------------------------------------------------------------
if md_text is not None:
    timing_str = "45.12"
    found = timing_str in md_text
    check(
        f"12. Timing value '{timing_str}' appears formatted in the report",
        found,
        f"found={found}",
    )
else:
    check(
        "12. Timing value '45.12' appears formatted in the report",
        False,
        "could not read output file",
    )

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
total = len(results)
passed_count = sum(1 for _, ok, _ in results if ok)
failed_count = total - passed_count

print(f"\n{'='*50}")
print(f"  {passed_count}/{total} checks passed", end="")
if failed_count:
    print(f"  ({failed_count} FAILED)")
else:
    print("  — all OK ✓")
print("=" * 50)

sys.exit(0 if failed_count == 0 else 1)
