#!/usr/bin/env python3
"""
verify_outputs.py
=================
Read-only post-run verification for run_cosmos.sh outputs.

Checks (all reported as PASS / FAIL):
  1. File existence and non-zero size for every expected artefact.
  2. Full contents of cosmos_benchmark_results.md printed + validated:
       a. Contains real timing numbers (not 0.0 or N/A placeholders).
       b. Contains per-step denoising times for all 35 steps, BF16 and FP16.
       c. Contains the GPU device name from torch.cuda.get_device_name(0).
  3. cosmos_benchmark_results.json is valid JSON with timing data.
  4. ls -lh listing of all output files.

Exit code: 0 if all checks pass, 1 if any check fails.
"""

import json
import os
import re
import subprocess
import sys

# ── ANSI helpers ──────────────────────────────────────────────────────────────
BOLD    = "\033[1m"
GREEN   = "\033[1;32m"
RED     = "\033[1;31m"
CYAN    = "\033[1;36m"
YELLOW  = "\033[1;33m"
RESET   = "\033[0m"

def banner(msg: str) -> None:
    width = 72
    pad = max(0, (width - len(msg) - 2) // 2)
    print(f"\n{CYAN}" + "═" * width)
    print(f"{' ' * pad}{BOLD} {msg} {CYAN}{' ' * pad}")
    print("═" * width + RESET + "\n")

def ok(label: str) -> None:
    print(f"  {GREEN}[PASS]{RESET}  {label}")

def fail(label: str) -> None:
    print(f"  {RED}[FAIL]{RESET}  {label}")

def info(msg: str) -> None:
    print(f"  {YELLOW}[INFO]{RESET}  {msg}")

# ── Locate the output directory ───────────────────────────────────────────────
# run_cosmos.sh writes all artefacts to  <repo-root>/output/
# but the benchmark script also writes to its CWD (which may be the repo root
# itself in some invocations).  We search both.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CANDIDATE_DIRS = [
    os.path.join(SCRIPT_DIR, "output"),
    SCRIPT_DIR,
]

EXPECTED_FILES = [
    "cosmos_benchmark_results.md",
    "cosmos_benchmark_results.json",
    "cosmos_output_bf16_5fps.mp4",
    "cosmos_output_bf16_16fps.mp4",
    "cosmos_output_fp16_5fps.mp4",
    "cosmos_output_fp16_16fps.mp4",
    "cosmos_first_frame_bf16.png",
    "cosmos_last_frame_bf16.png",
    "cosmos_first_frame_fp16.png",
    "cosmos_last_frame_fp16.png",
]


def locate_file(filename: str) -> str | None:
    """Return the first path at which `filename` exists (non-zero), else None."""
    for d in CANDIDATE_DIRS:
        p = os.path.join(d, filename)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


# ════════════════════════════════════════════════════════════════════════════
# CHECK 1 — File existence and non-zero size
# ════════════════════════════════════════════════════════════════════════════
banner("CHECK 1 — File existence and non-zero size")

all_files_ok = True
found_paths: dict[str, str] = {}      # filename → absolute path

for fname in EXPECTED_FILES:
    path = locate_file(fname)
    if path is None:
        fail(f"{fname}  ← NOT FOUND or zero bytes")
        all_files_ok = False
    else:
        size = os.path.getsize(path)
        ok(f"{fname}  ({size:,} bytes)  [{path}]")
        found_paths[fname] = path

if all_files_ok:
    print(f"\n  {GREEN}{BOLD}All {len(EXPECTED_FILES)} expected files present and non-empty.{RESET}")
else:
    missing = len(EXPECTED_FILES) - len(found_paths)
    print(f"\n  {RED}{BOLD}{missing} file(s) missing or empty.{RESET}")


# ════════════════════════════════════════════════════════════════════════════
# CHECK 2 — cosmos_benchmark_results.md  (print + validate)
# ════════════════════════════════════════════════════════════════════════════
banner("CHECK 2 — Contents of cosmos_benchmark_results.md")

MD_FILE = "cosmos_benchmark_results.md"
md_check_ok = True

if MD_FILE not in found_paths:
    fail(f"{MD_FILE} was not found — skipping content checks.")
    md_check_ok = False
else:
    md_path = found_paths[MD_FILE]
    with open(md_path, encoding="utf-8") as fh:
        md_text = fh.read()

    # ── Print full contents ──────────────────────────────────────────────────
    print(f"{CYAN}── Full contents of {md_path} ──{RESET}\n")
    print(md_text)
    print(f"{CYAN}── End of file ──{RESET}\n")

    # ── 2a: Real timing numbers (not 0.0 or N/A) ────────────────────────────
    #  We look for numeric patterns like "XX.XXX s" or "X.XXXX s" in the table
    #  rows and verify none are 0.0 and "N/A" does not appear.
    timing_values = re.findall(
        r"\|\s*(?:Pipeline load|Input preprocessing|Total inference|File save|Throughput)\s*.*?\|\s*([\d.]+)",
        md_text
    )
    has_na        = "N/A" in md_text.upper()
    zero_timings  = [v for v in timing_values if float(v) == 0.0]

    if has_na:
        fail("2a — MD contains 'N/A' placeholder(s).")
        md_check_ok = False
    elif zero_timings:
        fail(f"2a — MD contains zero-value timing(s): {zero_timings}")
        md_check_ok = False
    elif not timing_values:
        fail("2a — Could not find any timing numbers in MD tables (unexpected format).")
        md_check_ok = False
    else:
        ok(f"2a — Real timing numbers present; {len(timing_values)} values found, none are 0.0 or N/A.")

    # ── 2b: 35 per-step rows for BOTH BF16 and FP16 sections ────────────────
    # Strategy: find the BF16 and FP16 per-step sections by their headings,
    # then count step-table rows (lines matching "| <number> | <decimal> |").
    step_row_re = re.compile(r"^\|\s*\d+\s*\|\s*[\d.]+\s*\|", re.MULTILINE)

    # Split on section headings to isolate BF16 vs FP16 blocks
    bf16_match = re.search(r"## BF16 Run(.*?)## FP16 Run", md_text, re.DOTALL)
    fp16_match = re.search(r"## FP16 Run(.*?)(?:## BF16 vs FP16|$)", md_text, re.DOTALL)

    def count_step_rows(section_text: str) -> int:
        return len(step_row_re.findall(section_text))

    bf16_steps = count_step_rows(bf16_match.group(1)) if bf16_match else 0
    fp16_steps = count_step_rows(fp16_match.group(1)) if fp16_match else 0

    for precision, count in (("BF16", bf16_steps), ("FP16", fp16_steps)):
        if count == 35:
            ok(f"2b — {precision} section: exactly 35 per-step denoising rows found.")
        elif count == 0:
            fail(f"2b — {precision} section: 0 step rows found (section not detected or empty).")
            md_check_ok = False
        else:
            fail(f"2b — {precision} section: expected 35 step rows, found {count}.")
            md_check_ok = False

    # ── 2c: GPU device name ──────────────────────────────────────────────────
    # The MD should contain a GPU name string.  Common MI300X names from
    # torch.cuda.get_device_name(0):
    #   "AMD Instinct MI300X"
    # We accept any non-empty GPU name token in the System Information table.
    gpu_name_re = re.compile(r"\|\s*GPU name\s*\|\s*(.+?)\s*\|", re.IGNORECASE)
    gpu_match = gpu_name_re.search(md_text)

    if not gpu_match:
        fail("2c — MD does not contain a 'GPU name' row in the System Information table.")
        md_check_ok = False
    else:
        gpu_name = gpu_match.group(1).strip()
        if gpu_name in ("", "N/A", "Unknown", "unknown"):
            fail(f"2c — GPU name is a placeholder: '{gpu_name}'")
            md_check_ok = False
        else:
            ok(f"2c — GPU device name present: '{gpu_name}'")

if md_check_ok:
    print(f"\n  {GREEN}{BOLD}CHECK 2: All markdown validations passed.{RESET}")
else:
    print(f"\n  {RED}{BOLD}CHECK 2: One or more markdown validations FAILED.{RESET}")


# ════════════════════════════════════════════════════════════════════════════
# CHECK 3 — cosmos_benchmark_results.json (valid JSON + timing data)
# ════════════════════════════════════════════════════════════════════════════
banner("CHECK 3 — Validate cosmos_benchmark_results.json")

JSON_FILE = "cosmos_benchmark_results.json"
json_check_ok = True

if JSON_FILE not in found_paths:
    fail(f"{JSON_FILE} was not found — skipping JSON checks.")
    json_check_ok = False
else:
    json_path = found_paths[JSON_FILE]
    try:
        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)
        ok("3a — JSON parses successfully (no syntax errors).")
    except json.JSONDecodeError as exc:
        fail(f"3a — JSON decode error: {exc}")
        json_check_ok = False
        data = None

    if data is not None:
        # 3b: top-level keys
        required_keys = {"generated_at_utc", "system_info", "benchmark_config", "runs"}
        missing_keys  = required_keys - set(data.keys())
        if missing_keys:
            fail(f"3b — JSON missing top-level keys: {missing_keys}")
            json_check_ok = False
        else:
            ok(f"3b — JSON has all required top-level keys: {sorted(required_keys)}")

        # 3c: runs array — two entries (bf16 + fp16), each with timing fields
        runs = data.get("runs", [])
        if len(runs) != 2:
            fail(f"3c — Expected 2 run entries in 'runs', found {len(runs)}.")
            json_check_ok = False
        else:
            ok(f"3c — JSON 'runs' array contains exactly 2 entries.")
            timing_fields = ["load_time_s", "prep_time_s", "inference_time_s", "save_time_s"]
            for run in runs:
                precision = run.get("precision", "?")
                bad_fields = []
                for field in timing_fields:
                    val = run.get(field)
                    if val is None or val == 0.0:
                        bad_fields.append(field)
                if bad_fields:
                    fail(f"3c — {precision} run has zero/missing timing fields: {bad_fields}")
                    json_check_ok = False
                else:
                    ok(f"3c — {precision} run: all timing fields present and non-zero "
                       f"(inference={run['inference_time_s']} s).")

                # 3d: step_times_s length
                steps = run.get("step_times_s", [])
                if len(steps) == 35:
                    ok(f"3d — {precision} run: step_times_s has exactly 35 entries.")
                else:
                    fail(f"3d — {precision} run: step_times_s has {len(steps)} entries (expected 35).")
                    json_check_ok = False

                # 3e: no step is exactly 0.0
                zero_steps = [i + 1 for i, v in enumerate(steps) if v == 0.0]
                if zero_steps:
                    fail(f"3e — {precision} run: zero step times at steps {zero_steps}.")
                    json_check_ok = False
                else:
                    ok(f"3e — {precision} run: no zero step times.")

        # 3f: GPU name in system_info
        sys_info  = data.get("system_info", {})
        gpu_name  = sys_info.get("GPU name", "")
        if gpu_name and gpu_name not in ("", "N/A", "Unknown"):
            ok(f"3f — JSON system_info 'GPU name': '{gpu_name}'")
        else:
            fail(f"3f — JSON system_info 'GPU name' is missing or a placeholder: '{gpu_name}'")
            json_check_ok = False

if json_check_ok:
    print(f"\n  {GREEN}{BOLD}CHECK 3: All JSON validations passed.{RESET}")
else:
    print(f"\n  {RED}{BOLD}CHECK 3: One or more JSON validations FAILED.{RESET}")


# ════════════════════════════════════════════════════════════════════════════
# CHECK 4 — ls -lh listing of all output files
# ════════════════════════════════════════════════════════════════════════════
banner("CHECK 4 — ls -lh output file listing")

# Collect unique directories that contain our expected files.
unique_dirs: set[str] = set()
for path in found_paths.values():
    unique_dirs.add(os.path.dirname(path))

# Also include any candidate directory that exists (even if empty).
for d in CANDIDATE_DIRS:
    if os.path.isdir(d):
        unique_dirs.add(d)

ls_ok = True
for d in sorted(unique_dirs):
    print(f"{CYAN}── {d} ──{RESET}")
    result = subprocess.run(["ls", "-lh", d], capture_output=True, text=True)
    if result.returncode == 0:
        print(result.stdout)
    else:
        fail(f"ls -lh {d} failed: {result.stderr.strip()}")
        ls_ok = False

if ls_ok:
    print(f"  {GREEN}{BOLD}CHECK 4: Directory listing complete.{RESET}")
else:
    print(f"  {RED}{BOLD}CHECK 4: Directory listing encountered errors.{RESET}")


# ════════════════════════════════════════════════════════════════════════════
# Final summary
# ════════════════════════════════════════════════════════════════════════════
banner("VERIFICATION SUMMARY")

results = {
    "CHECK 1 — File existence & non-zero size": all_files_ok,
    "CHECK 2 — Markdown contents & validation": md_check_ok,
    "CHECK 3 — JSON validity & timing data":    json_check_ok,
    "CHECK 4 — ls -lh listing":                 ls_ok,
}

overall = True
for label, passed in results.items():
    if passed:
        ok(label)
    else:
        fail(label)
        overall = False

print()
if overall:
    print(f"  {GREEN}{BOLD}✔  ALL CHECKS PASSED{RESET}")
    sys.exit(0)
else:
    print(f"  {RED}{BOLD}✘  ONE OR MORE CHECKS FAILED{RESET}")
    sys.exit(1)
