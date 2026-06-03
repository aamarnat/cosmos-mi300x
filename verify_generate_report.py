"""
verify_generate_report.py
=========================
Comprehensive verification of generate_report.py against synthetic test data.

Checks performed
----------------
1.  Setup synthetic test data (minimal timing_results.json with all required keys)
2.  Run the script → exit code 0
3.  Validate output file exists (cosmos_benchmark_results.md)
4.  Validate all required Markdown sections are present
5.  Validate percentage calculations
6.  Validate explicit units in timing tables
7.  Test failure handling (bf16 has an error key)
8.  Test missing JSON → exit code 1 + stderr message
9.  Syntax check (ast.parse)

Exit code: 0 if every check passes, 1 if any check fails.
"""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ── Working directory is repo root (script lives there) ──────────────────────
REPO_ROOT   = Path(__file__).parent.resolve()
OUTPUTS_DIR = REPO_ROOT / "outputs"
JSON_PATH   = OUTPUTS_DIR / "timing_results.json"
MD_PATH     = REPO_ROOT / "cosmos_benchmark_results.md"
SCRIPT      = REPO_ROOT / "generate_report.py"

PASS = "✅ PASS"
FAIL = "❌ FAIL"

results: list[tuple[str, bool, str]] = []   # (check_name, passed, detail)

def record(name: str, passed: bool, detail: str = ""):
    results.append((name, passed, detail))
    status = PASS if passed else FAIL
    print(f"  {status}  {name}")
    if detail:
        for line in detail.splitlines():
            print(f"         {line}")

def run_script(extra_args: list[str] | None = None, cwd: Path | None = None):
    cmd = [sys.executable, str(SCRIPT)] + (extra_args or [])
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(cwd or REPO_ROOT),
    )

# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATA (happy-path, all keys present)
# ─────────────────────────────────────────────────────────────────────────────
SYNTHETIC_FULL: dict = {
    "system_info": {
        "gpu": {
            "name":           "AMD Instinct MI300X",
            "vram_gb":        192.0,
            "rocm_version":   "6.1.0",
            "driver_version": "6.8.5",
            "gfx_version":    "gfx942",
        },
        "software": {
            "pytorch_version":      "2.3.0+rocm6.1",
            "python_version":       "3.11.9",
            "diffusers_version":    "0.30.0",
            "transformers_version": "4.43.0",
            "flash_attn_version":   "2.6.3",
            "cosmos_git_commit":    "abc1234def5678",
        },
        "host": {
            "ram_gb":   1500.0,
            "hostname": "mi300x-node-01",
        },
    },
    "bf16": {
        "model_load_s":  48.32,
        "preprocess_s":  12.10,
        "denoise_s":     97.43,
        "postprocess_s": 0.87,
        "total_s":       158.72,
        "peak_vram_gb":  145.68,
        "steps_per_second": 0.3591,
        "output_file":   "outputs/output_bf16.mp4",
    },
    "fp16": {
        "model_load_s":  49.01,
        "preprocess_s":  12.55,
        "denoise_s":     103.21,
        "postprocess_s": 0.91,
        "total_s":       165.68,
        "peak_vram_gb":  148.24,
        "steps_per_second": 0.3390,
        "output_file":   "outputs/output_fp16.mp4",
    },
}

# Failure-mode data: bf16 has error, fp16 is intact
SYNTHETIC_BF16_FAIL: dict = {
    "system_info": SYNTHETIC_FULL["system_info"],
    "bf16": {
        "error": "CUDA out of memory after 48.3 s — model load aborted."
    },
    "fp16": SYNTHETIC_FULL["fp16"],
}


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 1 — Syntax check
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 1: Syntax check ──────────────────────────────────────────────")
try:
    src = SCRIPT.read_text()
    ast.parse(src)
    record("python -c 'import ast; ast.parse(...)' succeeds", True)
except SyntaxError as exc:
    record("python -c 'import ast; ast.parse(...)' succeeds", False,
           f"SyntaxError: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 2 — Setup synthetic test data + basic run
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 2: Setup synthetic test data ─────────────────────────────────")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
SYNTHETIC_BACKUP = JSON_PATH.read_text() if JSON_PATH.exists() else None

JSON_PATH.write_text(json.dumps(SYNTHETIC_FULL, indent=2))
record(
    "outputs/timing_results.json written with all required keys",
    JSON_PATH.exists(),
    f"path={JSON_PATH}",
)


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 3 — Run script → exit code 0
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 3: Run generate_report.py ────────────────────────────────────")
proc = run_script()
record(
    "generate_report.py exits with code 0",
    proc.returncode == 0,
    (f"stdout: {proc.stdout.strip()}\n"
     f"stderr: {proc.stderr.strip()}") if proc.returncode != 0 else f"stdout: {proc.stdout.strip()}",
)


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 4 — Output file exists
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 4: Output file exists ─────────────────────────────────────────")
md_exists = MD_PATH.exists()
record(
    f"{MD_PATH.name} created at repo root",
    md_exists,
    f"path={MD_PATH}",
)

md_content = MD_PATH.read_text() if md_exists else ""


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 5 — Required Markdown sections present
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 5: Required Markdown sections ─────────────────────────────────")

REQUIRED_SECTIONS = [
    ("Title heading",
     r"# Cosmos 2\.5 Predict 14B — AMD Instinct MI300X Benchmark Report"),
    ("Generated timestamp line",
     r"Generated:"),
    ("## System Configuration heading",
     r"## System Configuration"),
    ("System table — gpu.name row",
     r"AMD Instinct MI300X"),
    ("System table — gpu.vram_gb row",
     r"VRAM \(GB\)"),
    ("System table — gpu.rocm_version row",
     r"ROCm Version"),
    ("System table — gpu.driver_version row",
     r"Driver Version"),
    ("System table — gpu.gfx_version row",
     r"GFX Architecture"),
    ("System table — software.pytorch_version row",
     r"PyTorch Version"),
    ("System table — software.python_version row",
     r"Python Version"),
    ("System table — software.diffusers_version row",
     r"Diffusers Version"),
    ("System table — software.transformers_version row",
     r"Transformers Version"),
    ("System table — software.flash_attn_version row",
     r"Flash Attention"),
    ("System table — software.cosmos_git_commit row",
     r"Cosmos Git Commit"),
    ("System table — host.ram_gb row",
     r"Host RAM \(GB\)"),
    ("System table — host.hostname row",
     r"Hostname"),
    ("## Benchmark Configuration heading",
     r"## Benchmark Configuration"),
    ("## Results — BF16 heading",
     r"## Results — BF16"),
    ("## Results — FP16 heading",
     r"## Results — FP16"),
    ("## Precision Comparison heading",
     r"## Precision Comparison"),
    ("Precision Comparison ✅ marker present",
     r"✅"),
    ("## ROCm Compatibility Notes heading",
     r"## ROCm Compatibility Notes"),
    ("## Output Files heading",
     r"## Output Files"),
    ("## Reproduction Commands heading",
     r"## Reproduction Commands"),
    ("Reproduction Commands fenced bash block",
     r"```bash"),
    ("## Errors and Warnings heading",
     r"## Errors and Warnings"),
]

for label, pattern in REQUIRED_SECTIONS:
    found = bool(re.search(pattern, md_content))
    record(label, found,
           "" if found else f"Pattern not found: {pattern!r}")


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 6 — Percentage calculations
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 6: Percentage calculations ───────────────────────────────────")

def verify_percentages(precision_label: str, result: dict, content: str) -> list[tuple[str, bool, str]]:
    """
    Find the timing table for precision_label in content and verify that:
    - each stage's % equals stage_time/total_s*100 (±0.2)
    - the sum of stage percentages is ~100%
    """
    checks: list[tuple[str, bool, str]] = []

    total_s = result["total_s"]
    stages  = [
        ("Model Load",  result["model_load_s"]),
        ("Preprocess",  result["preprocess_s"]),
        ("Denoise",     result["denoise_s"]),
        ("Postprocess", result["postprocess_s"]),
    ]

    # Locate the section
    section_pattern = rf"## Results — {precision_label}(.*?)(?=\n## |\Z)"
    m = re.search(section_pattern, content, re.DOTALL | re.IGNORECASE)
    if not m:
        checks.append((f"{precision_label}: timing section found", False, "Section not found"))
        return checks

    section_text = m.group(1)

    for stage_name, stage_time in stages:
        expected_pct = stage_time / total_s * 100
        # Pattern: | Stage | 48.32 | 30.4% |
        row_pattern = rf"\|\s*{re.escape(stage_name)}\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%"
        rm = re.search(row_pattern, section_text)
        if not rm:
            checks.append((
                f"{precision_label}: '{stage_name}' percentage row found",
                False, f"Row pattern not matched: {row_pattern!r}",
            ))
            continue
        actual_pct = float(rm.group(2))
        ok = abs(actual_pct - expected_pct) < 0.2
        checks.append((
            f"{precision_label}: '{stage_name}' pct={actual_pct:.1f}% (expected {expected_pct:.1f}%)",
            ok,
            "" if ok else f"Difference={abs(actual_pct - expected_pct):.3f}",
        ))

    # Sum check — extract all % values in the section
    pct_values = [float(v) for v in re.findall(r"\|\s*([\d.]+)%", section_text)]
    if pct_values:
        total_pct = sum(pct_values)
        ok = abs(total_pct - 100.0) < 1.0
        checks.append((
            f"{precision_label}: stage percentages sum to ~100% (got {total_pct:.1f}%)",
            ok,
            "" if ok else f"Sum={total_pct:.1f}",
        ))

    return checks

for prec_label, prec_key in [("BF16", "bf16"), ("FP16", "fp16")]:
    for check_name, passed, detail in verify_percentages(
        prec_label, SYNTHETIC_FULL[prec_key], md_content
    ):
        record(check_name, passed, detail)


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 7 — Explicit units
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 7: Explicit units ─────────────────────────────────────────────")

unit_checks = [
    ("Timing table header shows 'Time (s)'",
     r"\|\s*Time \(s\)\s*\|"),
    ("VRAM shows 'GB' label",
     r"Peak VRAM \(GB\)"),
    ("Steps/sec shown explicitly",
     r"steps/sec|steps_per_second|Steps/sec|Denoising throughput \(steps/sec\)"),
]
for label, pattern in unit_checks:
    found = bool(re.search(pattern, md_content))
    record(label, found, "" if found else f"Pattern not found: {pattern!r}")


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 8 — Failure handling (bf16 error)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 8: Failure handling (bf16 with error key) ────────────────────")
JSON_PATH.write_text(json.dumps(SYNTHETIC_BF16_FAIL, indent=2))

proc_fail = run_script()
record(
    "generate_report.py exits with code 0 even when bf16 failed",
    proc_fail.returncode == 0,
    f"returncode={proc_fail.returncode}\nstdout={proc_fail.stdout.strip()}\nstderr={proc_fail.stderr.strip()}"
    if proc_fail.returncode != 0 else "",
)

fail_md = MD_PATH.read_text() if MD_PATH.exists() else ""

bf16_error_msg = SYNTHETIC_BF16_FAIL["bf16"]["error"]

# BF16 section shows FAILED
bf16_section_m = re.search(r"## Results — BF16(.*?)(?=\n## |\Z)", fail_md, re.DOTALL)
bf16_section = bf16_section_m.group(1) if bf16_section_m else ""

record(
    "BF16 section shows '**Status: FAILED**'",
    "**Status: FAILED**" in bf16_section,
    f"BF16 section excerpt:\n{bf16_section[:400]}" if "**Status: FAILED**" not in bf16_section else "",
)
record(
    "BF16 section contains the error message in a code block",
    (bf16_error_msg in bf16_section and "```" in bf16_section),
    f"Error msg present: {bf16_error_msg in bf16_section}, code-block present: {'```' in bf16_section}",
)

# FP16 section still shows timing table
fp16_section_m = re.search(r"## Results — FP16(.*?)(?=\n## |\Z)", fail_md, re.DOTALL)
fp16_section = fp16_section_m.group(1) if fp16_section_m else ""

record(
    "FP16 section still shows timing table (not FAILED)",
    ("**Status: FAILED**" not in fp16_section and "| Stage |" in fp16_section),
    f"FP16 section excerpt:\n{fp16_section[:400]}" if "**Status: FAILED**" in fp16_section else "",
)

# Comparison table handles failed precision gracefully
comp_section_m = re.search(r"## Precision Comparison(.*?)(?=\n## |\Z)", fail_md, re.DOTALL)
comp_section = comp_section_m.group(1) if comp_section_m else ""
# Should either skip bf16 or show N/A; must not crash
record(
    "Precision Comparison table present (handles failed bf16 gracefully)",
    bool(comp_section.strip()),
    f"Comparison section:\n{comp_section[:400]}" if not comp_section.strip() else "",
)

# Errors and Warnings section lists the failure
err_section_m = re.search(r"## Errors and Warnings(.*?)(?=\n## |\Z)", fail_md, re.DOTALL)
err_section = err_section_m.group(1) if err_section_m else ""
# Either the error text or 'BF16' should appear there
failure_noted = (
    "BF16" in err_section
    or bf16_error_msg[:30] in err_section
    or "FAILED" in err_section.upper()
    or "error" in err_section.lower()
)
record(
    "Errors and Warnings section notes the bf16 failure",
    failure_noted,
    f"Errors section excerpt:\n{err_section[:400]}" if not failure_noted else "",
)


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 9 — Missing JSON → exit code 1 + stderr error message
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Check 9: Missing JSON → exit code 1 ────────────────────────────────")
JSON_PATH.unlink(missing_ok=True)

proc_miss = run_script()
record(
    "generate_report.py exits with code 1 when JSON is missing",
    proc_miss.returncode == 1,
    f"returncode={proc_miss.returncode}",
)
stderr_has_error = bool(proc_miss.stderr.strip())
record(
    "Error message printed to stderr",
    stderr_has_error,
    f"stderr: {proc_miss.stderr.strip()!r}" if not stderr_has_error else f"stderr: {proc_miss.stderr.strip()!r}",
)


# ─────────────────────────────────────────────────────────────────────────────
# Restore original JSON so repo state is not broken
# ─────────────────────────────────────────────────────────────────────────────
if SYNTHETIC_BACKUP is not None:
    JSON_PATH.write_text(SYNTHETIC_BACKUP)
else:
    # Restore the full synthetic data so subsequent runs work
    JSON_PATH.write_text(json.dumps(SYNTHETIC_FULL, indent=2))

# Re-run once more with the restored full data so cosmos_benchmark_results.md
# is in a clean "happy path" state at the end.
run_script()


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "═" * 70)
print("VERIFICATION SUMMARY")
print("═" * 70)

total  = len(results)
passed = sum(1 for _, ok, _ in results if ok)
failed = total - passed

for name, ok, detail in results:
    status = PASS if ok else FAIL
    print(f"  {status}  {name}")
    if not ok and detail:
        for line in detail.splitlines():
            print(f"         {line}")

print("═" * 70)
print(f"  Passed: {passed}/{total}")
if failed:
    print(f"  Failed: {failed}/{total}")
print("═" * 70)

sys.exit(0 if failed == 0 else 1)
