#!/usr/bin/env python3
"""
verify_system_info.py — Programmatic verification of system_info.py against
all success criteria.  Writes results to verification_report.md and prints
live PASS/FAIL status to stdout.

Exit code 0 = all checks passed; exit code 1 = at least one failure.
"""

import ast
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SYSTEM_INFO_PATH = os.path.join(SCRIPT_DIR, "system_info.py")
REPORT_PATH = os.path.join(SCRIPT_DIR, "verification_report.md")
PYTHON = sys.executable  # use the same interpreter

# Expected schema
EXPECTED_TOP_KEYS = {"gpu", "software", "host"}
EXPECTED_GPU_KEYS = {"name", "count", "vram_gb", "rocm_version", "driver_version", "gfx_version"}
EXPECTED_SOFTWARE_KEYS = {
    "pytorch_version", "python_version", "diffusers_version",
    "transformers_version", "torchvision_version", "flash_attn_version",
    "cosmos_git_commit", "rocm_smi_summary",
}
EXPECTED_HOST_KEYS = {"os", "kernel", "cpu_model", "ram_gb", "hostname"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class CheckResult:
    def __init__(self, number, name, passed, details=""):
        self.number = number
        self.name = name
        self.passed = passed
        self.details = details
        self.elapsed = 0.0  # seconds


def _run_check(number, name, fn):
    """Run *fn*() -> (passed: bool, details: str), wrapping in try/except."""
    t0 = time.monotonic()
    try:
        passed, details = fn()
    except Exception:
        passed = False
        details = f"Unhandled exception:\n```\n{traceback.format_exc()}```"
    elapsed = time.monotonic() - t0
    result = CheckResult(number, name, passed, details)
    result.elapsed = elapsed
    tag = "PASS" if passed else "FAIL"
    print(f"  [{tag}] Check {number}: {name}")
    return result


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

commands_used: list[str] = []  # collect shell commands for the report


def check_file_exists():
    """Check 1: system_info.py exists at repo root."""
    exists = os.path.isfile(SYSTEM_INFO_PATH)
    if exists:
        return True, f"`system_info.py` found at `{SYSTEM_INFO_PATH}`."
    return False, f"`system_info.py` NOT found at `{SYSTEM_INFO_PATH}`."


def check_importability():
    """Check 2: import & call via subprocess."""
    cmd_str = (
        f'{PYTHON} -c '
        '"from system_info import collect_system_info; '
        'info = collect_system_info(); print(type(info))"'
    )
    commands_used.append(cmd_str)
    proc = subprocess.run(
        [PYTHON, "-c",
         "from system_info import collect_system_info; "
         "info = collect_system_info(); print(type(info))"],
        capture_output=True, text=True, timeout=120,
        cwd=SCRIPT_DIR,
    )
    stdout = proc.stdout.strip()
    if proc.returncode != 0:
        return False, (
            f"Exit code {proc.returncode}.\n\nstdout:\n```\n{proc.stdout}```\n\n"
            f"stderr:\n```\n{proc.stderr}```"
        )
    if "<class 'dict'>" not in stdout:
        return False, f"stdout did not contain `<class 'dict'>`.  Got: `{stdout}`"
    return True, f"Exit code 0; stdout contains `<class 'dict'>`."


def check_schema():
    """Check 3: schema completeness."""
    # Import locally so that any import-time side-effects don't crash us
    # before we even reach this check.
    sys.path.insert(0, SCRIPT_DIR)
    from system_info import collect_system_info  # type: ignore
    info = collect_system_info()

    issues = []
    top = set(info.keys())
    if top != EXPECTED_TOP_KEYS:
        issues.append(f"Top-level keys: expected {sorted(EXPECTED_TOP_KEYS)}, got {sorted(top)}.")

    for section, expected in [
        ("gpu", EXPECTED_GPU_KEYS),
        ("software", EXPECTED_SOFTWARE_KEYS),
        ("host", EXPECTED_HOST_KEYS),
    ]:
        if section in info:
            actual = set(info[section].keys())
            if actual != expected:
                missing = expected - actual
                extra = actual - expected
                issues.append(
                    f"`{section}` keys mismatch — missing: {sorted(missing)}, extra: {sorted(extra)}."
                )
        else:
            issues.append(f"Section `{section}` missing entirely.")

    if issues:
        return False, " ".join(issues)
    return True, "All sections and keys match expected schema."


def check_no_none():
    """Check 4: no None values."""
    sys.path.insert(0, SCRIPT_DIR)
    from system_info import collect_system_info  # type: ignore
    info = collect_system_info()

    nones = []

    def _walk(obj, prefix=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{prefix}.{k}" if prefix else k)
        elif obj is None:
            nones.append(prefix)

    _walk(info)
    if nones:
        return False, f"None values found at: {', '.join(f'`{p}`' for p in nones)}."
    return True, "No None values found."


def check_types():
    """Check 5: type checks."""
    sys.path.insert(0, SCRIPT_DIR)
    from system_info import collect_system_info  # type: ignore
    info = collect_system_info()

    issues = []

    def _assert_type(path, value, expected):
        if not isinstance(value, expected):
            issues.append(f"`{path}` is `{type(value).__name__}`, expected `{expected.__name__}`.")

    _assert_type("gpu.count", info["gpu"]["count"], int)
    _assert_type("gpu.vram_gb", info["gpu"]["vram_gb"], float)
    _assert_type("host.ram_gb", info["host"]["ram_gb"], float)

    # All other leaf values must be str
    for section_name, section in info.items():
        if isinstance(section, dict):
            for key, val in section.items():
                path = f"{section_name}.{key}"
                if path in ("gpu.count", "gpu.vram_gb", "host.ram_gb"):
                    continue
                _assert_type(path, val, str)

    if issues:
        return False, " ".join(issues)
    return True, "All type assertions passed."


def check_subprocess_safety():
    """Check 6: static analysis of subprocess.run calls."""
    with open(SYSTEM_INFO_PATH, "r") as fh:
        source = fh.read()

    lines = source.splitlines()
    issues = []

    # Find all subprocess.run( calls with their starting line numbers.
    # We'll gather the full call text by finding the matching parentheses.
    call_spans: list[tuple[int, str]] = []  # (1-based line number, call text)

    for i, line in enumerate(lines):
        # Detect the start of a subprocess.run( call
        if "subprocess.run(" in line:
            # Gather lines until parens balance
            paren_depth = 0
            call_lines = []
            for j in range(i, len(lines)):
                call_lines.append(lines[j])
                paren_depth += lines[j].count("(") - lines[j].count(")")
                if paren_depth <= 0:
                    break
            call_text = "\n".join(call_lines)
            call_spans.append((i + 1, call_text))

    required_params = [
        ("timeout=", "missing `timeout=`"),
        ("capture_output=True", "missing `capture_output=True`"),
        ("text=True", "missing `text=True`"),
    ]

    for lineno, call_text in call_spans:
        for token, msg in required_params:
            if token not in call_text:
                issues.append(f"Line {lineno}: {msg}. Snippet: `{lines[lineno-1].strip()}`")

    # Check that every subprocess.run is inside a try block.
    # Strategy: walk the AST and check parent nodes.
    tree = ast.parse(source)

    class TryChecker(ast.NodeVisitor):
        def __init__(self):
            self.problems = []
            self._in_try = False

        def visit_Try(self, node):
            old = self._in_try
            self._in_try = True
            self.generic_visit(node)
            self._in_try = old

        # Python 3.11+ uses TryStar for try/except*, but also keep Try
        def visit_Call(self, node):
            if (isinstance(node.func, ast.Attribute)
                    and node.func.attr == "run"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "subprocess"):
                if not self._in_try:
                    self.problems.append(node.lineno)
            # Also handle calls via the _run helper (which itself wraps in try)
            self.generic_visit(node)

    checker = TryChecker()
    # We need a smarter approach: walk with parent context.
    # Re-implement with parent tracking.
    def _check_try_wrapping(source_text):
        tree2 = ast.parse(source_text)
        # Annotate parents
        for node in ast.walk(tree2):
            for child in ast.iter_child_nodes(node):
                child._parent = node  # type: ignore[attr-defined]

        problems = []
        for node in ast.walk(tree2):
            if isinstance(node, ast.Call):
                if (isinstance(node.func, ast.Attribute)
                        and node.func.attr == "run"
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "subprocess"):
                    # Walk up to see if any ancestor is an ast.Try body
                    cur = node
                    wrapped = False
                    while hasattr(cur, "_parent"):
                        cur = cur._parent  # type: ignore[attr-defined]
                        if isinstance(cur, ast.Try):
                            wrapped = True
                            break
                        # Python 3.11+
                        if hasattr(ast, "TryStar") and isinstance(cur, ast.TryStar):
                            wrapped = True
                            break
                    if not wrapped:
                        problems.append(node.lineno)
        return problems

    unwrapped_lines = _check_try_wrapping(source)
    for lineno in unwrapped_lines:
        issues.append(
            f"Line {lineno}: `subprocess.run(` not wrapped in a `try` block. "
            f"Snippet: `{lines[lineno-1].strip()}`"
        )

    if issues:
        return False, " | ".join(issues)
    return True, f"All {len(call_spans)} `subprocess.run(` calls pass static analysis."


def check_standalone_execution():
    """Check 7: run system_info.py as standalone."""
    cmd_str = f"{PYTHON} system_info.py"
    commands_used.append(cmd_str)
    proc = subprocess.run(
        [PYTHON, SYSTEM_INFO_PATH],
        capture_output=True, text=True, timeout=120,
        cwd=SCRIPT_DIR,
    )
    if proc.returncode != 0:
        return False, (
            f"Exit code {proc.returncode}.\n\nstderr:\n```\n{proc.stderr}```"
        )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return False, f"Output is not valid JSON: {exc}. First 500 chars: `{proc.stdout[:500]}`"

    top = set(data.keys())
    if top != EXPECTED_TOP_KEYS:
        return False, f"Top-level keys mismatch: expected {sorted(EXPECTED_TOP_KEYS)}, got {sorted(top)}."
    return True, "Exit code 0, valid JSON, correct top-level schema."


def check_docstring():
    """Check 8: module-level docstring or comments listing commands."""
    with open(SYSTEM_INFO_PATH, "r") as fh:
        source = fh.read()

    tree = ast.parse(source)
    docstring = ast.get_docstring(tree)

    # Check for docstring that references shell commands
    has_docstring = docstring is not None
    # We also accept comments at the top listing commands
    has_command_listing = False
    command_keywords = ["rocm-smi", "lscpu", "uname", "git rev-parse", "cat /opt/rocm", "python -c"]

    search_text = docstring or ""
    # Also search top-of-file comments
    for line in source.splitlines()[:40]:
        if line.strip().startswith("#"):
            search_text += " " + line

    found = [kw for kw in command_keywords if kw in search_text]
    has_command_listing = len(found) >= 3  # at least 3 commands documented

    if has_docstring and has_command_listing:
        return True, f"Module docstring present with {len(found)} documented commands."
    if not has_docstring:
        return False, "No module-level docstring found."
    return False, f"Docstring exists but only {len(found)} command(s) documented (need ≥ 3)."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  system_info.py Verification")
    print("=" * 60)
    print()

    timestamp = datetime.now(timezone.utc).isoformat()

    checks = [
        (1, "File exists", check_file_exists),
        (2, "Importability", check_importability),
        (3, "Schema completeness", check_schema),
        (4, "No None values", check_no_none),
        (5, "Type checks", check_types),
        (6, "Subprocess safety — static analysis", check_subprocess_safety),
        (7, "Standalone execution", check_standalone_execution),
        (8, "Docstring / commands documentation", check_docstring),
    ]

    results: list[CheckResult] = []
    for num, name, fn in checks:
        r = _run_check(num, name, fn)
        results.append(r)

    passed_count = sum(1 for r in results if r.passed)
    total = len(results)
    all_passed = passed_count == total

    print()
    if all_passed:
        print(f"  ✅  {passed_count}/{total} checks passed.")
    else:
        print(f"  ❌  {passed_count}/{total} checks passed — see failures below.")
        for r in results:
            if not r.passed:
                print(f"       FAIL #{r.number} ({r.name}): {r.details[:120]}")
    print()

    # ------------------------------------------------------------------
    # Build Markdown report
    # ------------------------------------------------------------------
    md = []
    md.append("# system_info.py Verification Report\n")
    md.append(f"**Timestamp:** {timestamp}\n")
    md.append(f"**Python:** `{PYTHON}`\n")

    # Commands used
    md.append("\n## Commands Used\n")
    md.append("The following shell commands were executed during verification:\n")
    md.append("```bash")
    for cmd in commands_used:
        md.append(cmd)
    md.append("```\n")

    # Results table
    md.append("## Results\n")
    md.append("| # | Check | Result | Details |")
    md.append("|---|-------|--------|---------|")
    for r in results:
        tag = "PASS ✅" if r.passed else "FAIL ❌"
        # Escape pipes in details for the table
        safe_details = r.details.replace("\n", " ").replace("|", "\\|")
        md.append(f"| {r.number} | {r.name} | {tag} | {safe_details} |")
    md.append("")

    # Failures / fallbacks
    failures = [r for r in results if not r.passed]
    md.append("## Failures and Fallbacks\n")
    if not failures:
        md.append("No failures or fallbacks occurred.\n")
    else:
        for r in failures:
            md.append(f"### Check {r.number}: {r.name}\n")
            md.append(f"{r.details}\n")

    # Timing table
    md.append("## Timing\n")
    md.append("| # | Check | Duration (seconds) |")
    md.append("|---|-------|--------------------|")
    for r in results:
        md.append(f"| {r.number} | {r.name} | {r.elapsed:.2f} s |")
    md.append("")

    # Summary
    md.append("## Summary\n")
    if all_passed:
        md.append(f"**{passed_count}/{total} checks passed.**\n")
    else:
        md.append(f"**{passed_count}/{total} checks passed — see failures above.**\n")

    report_text = "\n".join(md)
    with open(REPORT_PATH, "w") as fh:
        fh.write(report_text)
    print(f"  Report written to {REPORT_PATH}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
