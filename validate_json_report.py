#!/usr/bin/env python3
"""
validate_json_report.py — Validates cosmos_benchmark_results.json

Checks:
  1. File parses as valid JSON.
  2. Prints top-level keys.
  3. Required top-level sections exist: system_info, bf16 section, fp16 section.
  4. system_info contains a non-empty GPU name/model string.
  5. bf16 and fp16 sections contain a positive numeric inference/total time.
  6. No placeholder strings (TODO, N/A, placeholder, TBD) anywhere in string values.
  7. Prints 'JSON validation PASSED' on full success.
"""

import json
import sys
import os

REPORT_FILE = "cosmos_benchmark_results.json"
PLACEHOLDER_PATTERNS = ("TODO", "N/A", "placeholder", "TBD")

FAILED = 0


def fail(msg: str) -> None:
    """Print a failure message to stderr and increment the global failure counter."""
    global FAILED
    print(f"FAIL: {msg}", file=sys.stderr)
    FAILED += 1


# ---------------------------------------------------------------------------
# 1. Parse JSON
# ---------------------------------------------------------------------------
if not os.path.isfile(REPORT_FILE):
    print(f"FAIL: File not found: {REPORT_FILE}", file=sys.stderr)
    sys.exit(1)

try:
    with open(REPORT_FILE, "r") as fh:
        data = json.load(fh)
except json.JSONDecodeError as exc:
    print(f"FAIL: JSON parse error — {exc}", file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
# 2. Print top-level keys
# ---------------------------------------------------------------------------
top_keys = list(data.keys())
print(f"JSON OK: {top_keys}")

# ---------------------------------------------------------------------------
# 3. Confirm required top-level keys
# ---------------------------------------------------------------------------
# system_info
if "system_info" not in data:
    fail("Missing top-level key 'system_info'")

# bf16 section — accept a key named 'bf16', 'bf16_results', or containing 'bf16'
def find_precision_section(d: dict, precision: str):
    """Return the section dict for a given precision label, or None."""
    # Direct key match
    if precision in d:
        return d[precision]
    # Key containing precision label
    for k, v in d.items():
        if precision in k:
            return v
    # 'results' list containing items with precision_name == precision
    results = d.get("results")
    if isinstance(results, list):
        for item in results:
            if isinstance(item, dict) and item.get("precision_name") == precision:
                return item
    return None

bf16_section = find_precision_section(data, "bf16")
fp16_section = find_precision_section(data, "fp16")

if bf16_section is None:
    fail("Missing bf16 section (expected a key containing 'bf16' or a results entry with precision_name='bf16')")

if fp16_section is None:
    fail("Missing fp16 section (expected a key containing 'fp16' or a results entry with precision_name='fp16')")

# ---------------------------------------------------------------------------
# 4. Verify GPU key inside system_info
# ---------------------------------------------------------------------------
system_info = data.get("system_info", {})
gpu_value = None
for candidate in ("gpu", "gpu_model", "gpu_name"):
    if candidate in system_info:
        gpu_value = system_info[candidate]
        break

if gpu_value is None:
    fail("system_info is missing a GPU key ('gpu', 'gpu_model', or 'gpu_name')")
elif not isinstance(gpu_value, str) or not gpu_value.strip():
    fail(f"system_info GPU key exists but is not a non-empty string: {gpu_value!r}")
else:
    print(f"  system_info GPU: {gpu_value!r}")

# ---------------------------------------------------------------------------
# 5. Verify positive numeric inference/total time in bf16 and fp16 sections
# ---------------------------------------------------------------------------
TIME_KEYS = ("total_time", "total_inference_time", "inference_time_s", "inference_time")

def get_time_value(section: dict | None, precision_label: str):
    """Extract and validate a positive numeric time value from a section dict."""
    if not isinstance(section, dict):
        fail(f"{precision_label}: section is not a dict, cannot check time value")
        return
    for key in TIME_KEYS:
        if key in section:
            val = section[key]
            if not isinstance(val, (int, float)):
                fail(f"{precision_label}: '{key}' is not numeric: {val!r}")
            elif val <= 0:
                fail(f"{precision_label}: '{key}' must be > 0, got {val}")
            else:
                print(f"  {precision_label} '{key}': {val}")
            return  # found the key — stop looking
    fail(
        f"{precision_label}: no time key found among {TIME_KEYS} in section keys: {list(section.keys())}"
    )

if bf16_section is not None:
    get_time_value(bf16_section, "bf16")
if fp16_section is not None:
    get_time_value(fp16_section, "fp16")

# ---------------------------------------------------------------------------
# 6. Recursive placeholder scan
# ---------------------------------------------------------------------------
def scan_for_placeholders(obj, path: str = "root") -> None:
    """Recursively walk obj; fail on any string matching a placeholder pattern."""
    if isinstance(obj, str):
        upper = obj.upper()
        for pat in PLACEHOLDER_PATTERNS:
            if pat.upper() in upper:
                fail(f"Placeholder pattern '{pat}' found at {path}: {obj!r}")
                break  # report once per string value
    elif isinstance(obj, dict):
        for k, v in obj.items():
            scan_for_placeholders(v, path=f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            scan_for_placeholders(item, path=f"{path}[{i}]")

scan_for_placeholders(data)

# ---------------------------------------------------------------------------
# Final verdict
# ---------------------------------------------------------------------------
if FAILED > 0:
    print(f"\nJSON validation FAILED ({FAILED} error(s) detected).", file=sys.stderr)
    sys.exit(1)

print("\nJSON validation PASSED")
