#!/usr/bin/env python3
"""T037 Verification Script — programmatically verify run_benchmark.sh and generate_report.py."""

import ast
import json
import os
import re
import subprocess
import sys

WORKDIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORKDIR)

passed = 0
failed = 0
results = []


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        status = "PASS"
    else:
        failed += 1
        status = "FAIL"
    results.append((name, status, detail))
    icon = "✅" if condition else "❌"
    print(f"  {icon} {name}" + (f" — {detail}" if detail else ""))


# ═══════════════════════════════════════════════════════════════════
# PART 1: run_benchmark.sh Verification
# ═══════════════════════════════════════════════════════════════════
print("\n══════════════════════════════════════════")
print("  PART 1: run_benchmark.sh Verification")
print("══════════════════════════════════════════\n")

benchmark_path = os.path.join(WORKDIR, "run_benchmark.sh")
with open(benchmark_path, "r") as f:
    benchmark_src = f.read()
benchmark_lines = benchmark_src.splitlines()

# Check 1: bash -n syntax check
result = subprocess.run(
    ["bash", "-n", benchmark_path],
    capture_output=True, text=True
)
check("bash -n run_benchmark.sh (no syntax errors)",
      result.returncode == 0,
      result.stderr.strip() if result.returncode != 0 else "")

# Check 2: shebang
check("Shebang is #!/bin/bash",
      benchmark_lines[0].strip() == "#!/bin/bash")

# Check 3: set -euo pipefail
check("set -euo pipefail is present",
      any("set -euo pipefail" in line for line in benchmark_lines))

# Check 4: --precision fp16 invocation
check("--precision fp16 invocation present",
      "--precision fp16" in benchmark_src)

# Check 5: --precision bf16 invocation
check("--precision bf16 invocation present",
      "--precision bf16" in benchmark_src)

# Check 6: FP16 output video is .mp4
fp16_mp4 = re.search(r'--output-video\s+(\S+\.mp4)', benchmark_src)
fp16_video_match = fp16_mp4 is not None and "fp16" in fp16_mp4.group(1).lower()
check("FP16 output video is .mp4",
      fp16_video_match,
      fp16_mp4.group(1) if fp16_mp4 else "not found")

# Check 7: BF16 output video is .mp4
bf16_mp4_matches = re.findall(r'--output-video\s+(\S+\.mp4)', benchmark_src)
bf16_video_match = any("bf16" in m.lower() for m in bf16_mp4_matches)
check("BF16 output video is .mp4",
      bf16_video_match,
      str(bf16_mp4_matches))

# Check 8: tee run_fp16.log
check("tee run_fp16.log is used",
      "tee run_fp16.log" in benchmark_src)

# Check 9: tee run_bf16.log
check("tee run_bf16.log is used",
      "tee run_bf16.log" in benchmark_src)

# Check 10: generate_report.py called with correct args
check("generate_report.py called with --fp16-log run_fp16.log --bf16-log run_bf16.log",
      "generate_report.py --fp16-log run_fp16.log --bf16-log run_bf16.log" in benchmark_src)


# ═══════════════════════════════════════════════════════════════════
# PART 2: generate_report.py Verification
# ═══════════════════════════════════════════════════════════════════
print("\n══════════════════════════════════════════")
print("  PART 2: generate_report.py Verification")
print("══════════════════════════════════════════\n")

report_py_path = os.path.join(WORKDIR, "generate_report.py")

# Check 11: Python syntax
with open(report_py_path, "r") as f:
    report_src = f.read()
try:
    ast.parse(report_src)
    syntax_ok = True
    syntax_err = ""
except SyntaxError as e:
    syntax_ok = False
    syntax_err = str(e)
check("Python syntax valid (ast.parse)", syntax_ok, syntax_err)

# Create mock log files with DIFFERENT values so winner logic can be validated
# FP16 is faster in all phases
mock_fp16 = (
    'SYSINFO_JSON: {"gpu": "Test GPU", "gpu_memory": "192 GB", "rocm_version": "6.2.3", '
    '"pytorch_version": "2.3.0", "driver_version": "test"}\n'
    'TIMING_JSON: {"section": "model_loading", "wall_s": 10.0, "gpu_ms": 9800.0}\n'
    'TIMING_JSON: {"section": "preprocessing", "wall_s": 1.5, "gpu_ms": 1400.0}\n'
    'TIMING_JSON: {"section": "denoising", "wall_s": 30.0, "gpu_ms": 29500.0}\n'
    'TIMING_JSON: {"section": "postprocessing", "wall_s": 2.0, "gpu_ms": 1900.0}\n'
)

mock_bf16 = (
    'SYSINFO_JSON: {"gpu": "Test GPU", "gpu_memory": "192 GB", "rocm_version": "6.2.3", '
    '"pytorch_version": "2.3.0", "driver_version": "test"}\n'
    'TIMING_JSON: {"section": "model_loading", "wall_s": 11.0, "gpu_ms": 10800.0}\n'
    'TIMING_JSON: {"section": "preprocessing", "wall_s": 1.8, "gpu_ms": 1700.0}\n'
    'TIMING_JSON: {"section": "denoising", "wall_s": 35.0, "gpu_ms": 34200.0}\n'
    'TIMING_JSON: {"section": "postprocessing", "wall_s": 2.5, "gpu_ms": 2400.0}\n'
)

mock_fp16_path = os.path.join(WORKDIR, "mock_fp16.log")
mock_bf16_path = os.path.join(WORKDIR, "mock_bf16.log")
with open(mock_fp16_path, "w") as f:
    f.write(mock_fp16)
with open(mock_bf16_path, "w") as f:
    f.write(mock_bf16)

# Check 12: Run generate_report.py on mock logs
report_output = os.path.join(WORKDIR, "cosmos_benchmark_results.md")
# Remove old report if exists
if os.path.exists(report_output):
    os.remove(report_output)

result = subprocess.run(
    [sys.executable, report_py_path,
     "--fp16-log", mock_fp16_path,
     "--bf16-log", mock_bf16_path,
     "--output", report_output],
    capture_output=True, text=True, cwd=WORKDIR
)
check("generate_report.py runs successfully on mock logs",
      result.returncode == 0,
      result.stderr.strip() if result.returncode != 0 else "")

# Check 13: Output file exists
report_exists = os.path.isfile(report_output)
check("cosmos_benchmark_results.md exists", report_exists)

if not report_exists:
    print("\n❌ Cannot continue — report file was not generated.")
    sys.exit(1)

with open(report_output, "r") as f:
    report_content = f.read()

# Check 14: Title
check('Title "# Cosmos 2.5 Predict 14B" present',
      "# Cosmos 2.5 Predict 14B" in report_content)

# Check 15: System Information section with table
has_sysinfo = "## System Information" in report_content
# Look for a table under system information (| Field | Value |)
has_sysinfo_table = "| Field | Value |" in report_content or "| GPU |" in report_content
check("## System Information section with table",
      has_sysinfo and has_sysinfo_table)

# Check 16: ### FP16 subsection with timing table
fp16_section_idx = report_content.find("### FP16")
has_fp16_section = fp16_section_idx >= 0
# Check for timing table after FP16 heading
if has_fp16_section:
    fp16_section_content = report_content[fp16_section_idx:fp16_section_idx + 500]
    has_fp16_table = "| Phase |" in fp16_section_content and "Wall Time" in fp16_section_content
else:
    has_fp16_table = False
check("### FP16 subsection with timing table",
      has_fp16_section and has_fp16_table)

# Check 17: ### BF16 subsection with timing table
bf16_section_idx = report_content.find("### BF16")
has_bf16_section = bf16_section_idx >= 0
if has_bf16_section:
    bf16_section_content = report_content[bf16_section_idx:bf16_section_idx + 500]
    has_bf16_table = "| Phase |" in bf16_section_content and "Wall Time" in bf16_section_content
else:
    has_bf16_table = False
check("### BF16 subsection with timing table",
      has_bf16_section and has_bf16_table)

# Check 18: ## Comparison section with Winner column
has_comparison = "## Comparison" in report_content
has_winner_col = "| Winner |" in report_content or "Winner" in report_content
check("## Comparison section with Winner column",
      has_comparison and has_winner_col)

# Check 19: ## Recommendation section with percentage
has_recommendation = "## Recommendation" in report_content
has_percentage = bool(re.search(r'\d+\.\d+%', report_content))
check("## Recommendation section with percentage text",
      has_recommendation and has_percentage)

# Check 20: ## Output Videos section
check("## Output Videos section present",
      "## Output Videos" in report_content)

# Check 21: ## Notes section
check("## Notes section present",
      "## Notes" in report_content)

# ═══════════════════════════════════════════════════════════════════
# PART 3: Numerical Verification
# ═══════════════════════════════════════════════════════════════════
print("\n══════════════════════════════════════════")
print("  PART 3: Numerical Verification")
print("══════════════════════════════════════════\n")

# Expected values from mock data
fp16_phases_wall = {"Model Loading": 10.0, "Preprocessing": 1.5, "Denoising": 30.0, "Postprocessing": 2.0}
bf16_phases_wall = {"Model Loading": 11.0, "Preprocessing": 1.8, "Denoising": 35.0, "Postprocessing": 2.5}
fp16_phases_gpu = {"Model Loading": 9800.0, "Preprocessing": 1400.0, "Denoising": 29500.0, "Postprocessing": 1900.0}
bf16_phases_gpu = {"Model Loading": 10800.0, "Preprocessing": 1700.0, "Denoising": 34200.0, "Postprocessing": 2400.0}

fp16_total_wall_expected = sum(fp16_phases_wall.values())  # 43.5
fp16_total_gpu_expected = sum(fp16_phases_gpu.values())    # 42600.0
bf16_total_wall_expected = sum(bf16_phases_wall.values())  # 50.3
bf16_total_gpu_expected = sum(bf16_phases_gpu.values())    # 49100.0

# Parse the total rows from the report
# Look for **Total** rows in the FP16 and BF16 sections
total_rows = re.findall(r'\|\s*\*\*Total\*\*\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|', report_content)

# Check 22-25: Total row sums
if len(total_rows) >= 2:
    fp16_report_wall = float(total_rows[0][0])
    fp16_report_gpu = float(total_rows[0][1])
    bf16_report_wall = float(total_rows[1][0])
    bf16_report_gpu = float(total_rows[1][1])

    check("FP16 Total wall time sum correct",
          abs(fp16_report_wall - fp16_total_wall_expected) < 0.01,
          f"expected {fp16_total_wall_expected:.2f}, got {fp16_report_wall:.2f}")

    check("FP16 Total GPU time sum correct",
          abs(fp16_report_gpu - fp16_total_gpu_expected) < 0.01,
          f"expected {fp16_total_gpu_expected:.2f}, got {fp16_report_gpu:.2f}")

    check("BF16 Total wall time sum correct",
          abs(bf16_report_wall - bf16_total_wall_expected) < 0.01,
          f"expected {bf16_total_wall_expected:.2f}, got {bf16_report_wall:.2f}")

    check("BF16 Total GPU time sum correct",
          abs(bf16_report_gpu - bf16_total_gpu_expected) < 0.01,
          f"expected {bf16_total_gpu_expected:.2f}, got {bf16_report_gpu:.2f}")
else:
    check("FP16 Total wall time sum correct", False, f"Found {len(total_rows)} total rows, expected 2")
    check("FP16 Total GPU time sum correct", False, "")
    check("BF16 Total wall time sum correct", False, "")
    check("BF16 Total GPU time sum correct", False, "")

# Check 26-27: Verify individual phase values match in FP16 section
fp16_content = report_content[fp16_section_idx:bf16_section_idx] if has_fp16_section and has_bf16_section else ""
phase_check_ok = True
for phase, expected_wall in fp16_phases_wall.items():
    expected_gpu = fp16_phases_gpu[phase]
    pattern = rf'\|\s*{re.escape(phase)}\s*\|\s*{re.escape(f"{expected_wall:.2f}")}\s*\|\s*{re.escape(f"{expected_gpu:.2f}")}\s*\|'
    if not re.search(pattern, fp16_content):
        phase_check_ok = False
        break
check("FP16 individual phase values correct in table", phase_check_ok)

bf16_content = report_content[bf16_section_idx:] if has_bf16_section else ""
phase_check_ok_bf16 = True
for phase, expected_wall in bf16_phases_wall.items():
    expected_gpu = bf16_phases_gpu[phase]
    pattern = rf'\|\s*{re.escape(phase)}\s*\|\s*{re.escape(f"{expected_wall:.2f}")}\s*\|\s*{re.escape(f"{expected_gpu:.2f}")}\s*\|'
    if not re.search(pattern, bf16_content):
        phase_check_ok_bf16 = False
        break
check("BF16 individual phase values correct in table", phase_check_ok_bf16)

# Check 28-29: Winner column correctness
# FP16 has lower total (43.5 < 50.3) so FP16 should win Total Wall Time
# FP16 has lower denoising (30.0 < 35.0) so FP16 should win Denoising Wall Time
comparison_idx = report_content.find("## Comparison")
if comparison_idx >= 0:
    # Find the next section after comparison
    next_section = report_content.find("\n## ", comparison_idx + 1)
    comparison_content = report_content[comparison_idx:next_section] if next_section > 0 else report_content[comparison_idx:]

    # Parse comparison table rows
    comp_rows = re.findall(r'\|\s*(.+?)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(\w+)\s*\|', comparison_content)

    total_winner_correct = False
    denoising_winner_correct = False
    for row in comp_rows:
        metric, fp16_val, bf16_val, winner = row
        if "Total" in metric:
            # FP16 is 43.50, BF16 is 50.30 -> FP16 wins
            total_winner_correct = winner == "FP16"
        if "Denoising" in metric:
            # FP16 is 30.00, BF16 is 35.00 -> FP16 wins
            denoising_winner_correct = winner == "FP16"

    check("Winner column: Total Wall Time correctly identifies FP16",
          total_winner_correct,
          f"rows found: {comp_rows}")
    check("Winner column: Denoising Wall Time correctly identifies FP16",
          denoising_winner_correct,
          f"rows found: {comp_rows}")
else:
    check("Winner column: Total Wall Time correctly identifies FP16", False, "No Comparison section found")
    check("Winner column: Denoising Wall Time correctly identifies FP16", False, "")

# Check 30: Recommendation percentage is correct
# pct = |43.5 - 50.3| / max(43.5, 50.3) * 100 = 6.8 / 50.3 * 100 = 13.5%
expected_pct = abs(fp16_total_wall_expected - bf16_total_wall_expected) / max(fp16_total_wall_expected, bf16_total_wall_expected) * 100
pct_match = re.search(r'(\d+\.\d+)%', report_content)
if pct_match:
    reported_pct = float(pct_match.group(1))
    check("Recommendation percentage is correct",
          abs(reported_pct - expected_pct) < 0.1,
          f"expected {expected_pct:.1f}%, got {reported_pct}%")
else:
    check("Recommendation percentage is correct", False, "No percentage found")


# ═══════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════
print("\n══════════════════════════════════════════")
print(f"  SUMMARY: {passed} passed, {failed} failed, {passed + failed} total")
print("══════════════════════════════════════════\n")

# Generate the verification report
report_lines = []
report_lines.append("# T037 Verification Report\n")
report_lines.append(f"**Date:** 2026-06-05  ")
report_lines.append(f"**Branch:** T037  ")
report_lines.append(f"**Scope:** Verification of `run_benchmark.sh` and `generate_report.py` deliverables.\n")
report_lines.append("---\n")

# Group results
report_lines.append("## run_benchmark.sh Verification\n")
report_lines.append("| # | Check | Result |")
report_lines.append("|---|---|---|")
for i, (name, status, detail) in enumerate(results[:10], 1):
    icon = "✅" if status == "PASS" else "❌"
    report_lines.append(f"| {i} | {name} | {icon} {status} |")

report_lines.append("\n## generate_report.py Verification\n")
report_lines.append("| # | Check | Result |")
report_lines.append("|---|---|---|")
for i, (name, status, detail) in enumerate(results[10:21], 11):
    icon = "✅" if status == "PASS" else "❌"
    report_lines.append(f"| {i} | {name} | {icon} {status} |")

report_lines.append("\n## Numerical Verification\n")
report_lines.append("| # | Check | Result | Detail |")
report_lines.append("|---|---|---|---|")
for i, (name, status, detail) in enumerate(results[21:], 22):
    icon = "✅" if status == "PASS" else "❌"
    report_lines.append(f"| {i} | {name} | {icon} {status} | {detail} |")

report_lines.append("")
report_lines.append("---\n")

# Mock log file details
report_lines.append("## Mock Log Files Used\n")
report_lines.append("### mock_fp16.log")
report_lines.append("```")
report_lines.append(mock_fp16.strip())
report_lines.append("```\n")
report_lines.append("### mock_bf16.log")
report_lines.append("```")
report_lines.append(mock_bf16.strip())
report_lines.append("```\n")

# Total row verification
report_lines.append("## Total Row Sum Verification\n")
report_lines.append("| Precision | Expected Wall (s) | Reported | Expected GPU (ms) | Reported |")
report_lines.append("|---|---|---|---|---|")
if len(total_rows) >= 2:
    report_lines.append(
        f"| FP16 | {fp16_total_wall_expected:.2f} | {float(total_rows[0][0]):.2f} "
        f"| {fp16_total_gpu_expected:.2f} | {float(total_rows[0][1]):.2f} |"
    )
    report_lines.append(
        f"| BF16 | {bf16_total_wall_expected:.2f} | {float(total_rows[1][0]):.2f} "
        f"| {bf16_total_gpu_expected:.2f} | {float(total_rows[1][1]):.2f} |"
    )

report_lines.append("\n---\n")
report_lines.append(f"## Summary\n")
report_lines.append(f"**{passed}/{passed + failed} checks passed.** " +
                     ("Both deliverables are fully verified. ✅" if failed == 0
                      else f"{failed} check(s) failed. ❌"))

verification_report = "\n".join(report_lines) + "\n"

with open(os.path.join(WORKDIR, "T037_VERIFICATION_REPORT.md"), "w") as f:
    f.write(verification_report)

print(f"Verification report written to T037_VERIFICATION_REPORT.md")

if failed > 0:
    sys.exit(1)
