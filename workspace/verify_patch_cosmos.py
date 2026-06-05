#!/usr/bin/env python3
"""
verify_patch_cosmos.py — Comprehensive validation of patch_cosmos.py and sitecustomize.py.

Checks:
  Section A: patch_cosmos.py static checks (A1-A7)
  Section B: sitecustomize.py static checks (B1-B6)
  Section C: Dry-run idempotency (C1-C7, only if A1-A6 all passed)

Exit code: 0 if all checks pass, 1 if any fail.
"""

import os
import sys
import re
import py_compile
import subprocess
import tempfile
import shutil
import textwrap

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PATCH_COSMOS_PY = "/workspace/patch_cosmos.py"
SITECUSTOMIZE_PY = "/workspace/sitecustomize.py"

# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

_results = []  # list of (check_id, passed, detail)


def check(check_id, passed, detail=""):
    """Record and print a single check result."""
    status = "PASS" if passed else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"{check_id} {status}{suffix}")
    _results.append((check_id, passed, detail))
    return passed


# ═══════════════════════════════════════════════════════════════════════════
# SECTION A: patch_cosmos.py static checks
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  SECTION A: patch_cosmos.py static checks")
print("=" * 70)

# A1: Assert /workspace/patch_cosmos.py exists
a1 = check("A1", os.path.isfile(PATCH_COSMOS_PY),
            f"{PATCH_COSMOS_PY} exists" if os.path.isfile(PATCH_COSMOS_PY) else f"{PATCH_COSMOS_PY} NOT FOUND")

# A2: py_compile succeeds
a2 = False
if a1:
    try:
        _a2_tmp = tempfile.NamedTemporaryFile(suffix=".pyc", delete=False)
        _a2_tmp.close()
        py_compile.compile(PATCH_COSMOS_PY, cfile=_a2_tmp.name, doraise=True)
        os.unlink(_a2_tmp.name)
        a2 = check("A2", True, "py_compile succeeded")
    except py_compile.PyCompileError as exc:
        a2 = check("A2", False, str(exc))
else:
    a2 = check("A2", False, "skipped — file not found")

# Read the file text for subsequent checks
patch_source = ""
if a1:
    with open(PATCH_COSMOS_PY, "r", encoding="utf-8") as fh:
        patch_source = fh.read()

# A3: Check for each required function definition
a3_funcs = [
    "apply_device_patches",
    "apply_import_redirection_patches",
    "apply_flash_attn_patches",
    "apply_distributed_patches",
]
a3_all = True
for fn_name in a3_funcs:
    pattern = f"def {fn_name}("
    found = pattern in patch_source
    if not found:
        # Also check for close variants (e.g., apply_flash_attention_patches
        # counts for apply_flash_attn_patches)
        if fn_name == "apply_flash_attn_patches":
            alt = "def apply_flash_attention_patches("
            found = alt in patch_source
    ok = check("A3", found, f"def {fn_name}( {'found' if found else 'NOT found'}")
    if not ok:
        a3_all = False

# A4: Assert PATCHED-ROCM appears at least 8 times
count_patched_rocm = patch_source.count("PATCHED-ROCM")
a4 = check("A4", count_patched_rocm >= 8,
            f"PATCHED-ROCM appears {count_patched_rocm} times (need >= 8)")

# A5: Assert if __name__ and main() both appear
has_if_name = "if __name__" in patch_source
has_main = "main()" in patch_source
a5 = check("A5", has_if_name and has_main,
            f"if __name__: {has_if_name}, main(): {has_main}")

# A6: Assert re.sub( or .replace( appears at least once
has_re_sub = "re.sub(" in patch_source or ".subn(" in patch_source or ".sub(" in patch_source
has_replace = ".replace(" in patch_source
a6 = check("A6", has_re_sub or has_replace,
            f"re.sub/subn: {has_re_sub}, .replace: {has_replace}")

# A7: Assert every open( with mode 'w' has a matching open( with mode 'r'
#     for the same variable/path within 10 lines above.
#     Simplified: extract the first argument (variable name) from each open('w')
#     call and verify that the same variable appears in an open('r') call
#     somewhere above it in the file (within the same function scope).
a7_passed = True
if patch_source:
    lines = patch_source.splitlines()
    # Pattern to find open(..., 'w') and capture the first arg (variable/path)
    write_open_pattern = re.compile(
        r"""open\s*\(\s*(\w+)\s*,\s*['"]w['"]"""
    )
    read_open_pattern_template = r"""open\s*\(\s*{}\s*,\s*['"]r['"]"""

    for i, line in enumerate(lines):
        m = write_open_pattern.search(line)
        if m:
            var_name = m.group(1)
            # Look for a matching open(var_name, 'r') anywhere above this line
            # (within the same function — approximated by searching all lines above)
            read_pattern = re.compile(read_open_pattern_template.format(re.escape(var_name)))
            found_read = False
            for j in range(0, i):
                if read_pattern.search(lines[j]):
                    found_read = True
                    break
            if not found_read:
                a7_passed = False
                break
else:
    a7_passed = False

a7 = check("A7", a7_passed,
            "every open('w') has matching open('r') for same variable above"
            if a7_passed else "found open('w') without matching open('r') for same variable")

# Track whether A1-A6 all passed for Section C gate
a1_a6_all_passed = all([a1, a2, a3_all, a4, a5, a6])


# ═══════════════════════════════════════════════════════════════════════════
# SECTION B: sitecustomize.py static checks
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  SECTION B: sitecustomize.py static checks")
print("=" * 70)

# B1: Assert /workspace/sitecustomize.py exists
b1 = check("B1", os.path.isfile(SITECUSTOMIZE_PY),
            f"{SITECUSTOMIZE_PY} exists" if os.path.isfile(SITECUSTOMIZE_PY) else f"{SITECUSTOMIZE_PY} NOT FOUND")

# B2: py_compile succeeds
b2 = False
if b1:
    try:
        _b2_tmp = tempfile.NamedTemporaryFile(suffix=".pyc", delete=False)
        _b2_tmp.close()
        py_compile.compile(SITECUSTOMIZE_PY, cfile=_b2_tmp.name, doraise=True)
        os.unlink(_b2_tmp.name)
        b2 = check("B2", True, "py_compile succeeded")
    except py_compile.PyCompileError as exc:
        b2 = check("B2", False, str(exc))
else:
    b2 = check("B2", False, "skipped — file not found")

# Read sitecustomize source
site_source = ""
if b1:
    with open(SITECUSTOMIZE_PY, "r", encoding="utf-8") as fh:
        site_source = fh.read()

# B3: Check for each required module string
b3_modules = [
    "transformer_engine",
    "apex",
    "megatron",
    "megatron.core",
    "apex.normalization",
    "apex.optimizers",
    "transformer_engine.pytorch",
    "transformer_engine.pytorch.attention",
]
for mod in b3_modules:
    found = mod in site_source
    check("B3", found, f"'{mod}' {'found' if found else 'NOT found'}")

# B4: Assert sys.modules appears
b4 = check("B4", "sys.modules" in site_source,
            "sys.modules found" if "sys.modules" in site_source else "sys.modules NOT found")

# B5: Assert stderr appears
b5 = check("B5", "stderr" in site_source,
            "stderr found" if "stderr" in site_source else "stderr NOT found")

# B6: Run python -c "import sitecustomize" with PYTHONPATH=/workspace
b6 = False
if b1:
    env_b6 = dict(os.environ)
    env_b6["PYTHONPATH"] = "/workspace"
    try:
        result_b6 = subprocess.run(
            [sys.executable, "-c", "import sitecustomize"],
            env=env_b6,
            capture_output=True,
            text=True,
            timeout=30,
        )
        stderr_b6 = result_b6.stderr.strip()
        if result_b6.returncode == 0:
            b6 = check("B6", True, f"returncode=0, stderr: {stderr_b6}")
        else:
            # PASS if returncode!=0 but stderr contains ImportError or ModuleNotFoundError
            has_import_err = ("ImportError" in stderr_b6 or "ModuleNotFoundError" in stderr_b6)
            b6 = check("B6", has_import_err,
                        f"returncode={result_b6.returncode}, stderr: {stderr_b6}")
    except subprocess.TimeoutExpired:
        b6 = check("B6", False, "subprocess timed out")
    except Exception as exc:
        b6 = check("B6", False, f"subprocess error: {exc}")
else:
    b6 = check("B6", False, "skipped — file not found")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION C: Dry-run idempotency (only if A1-A6 all passed)
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  SECTION C: Dry-run idempotency")
print("=" * 70)

if not a1_a6_all_passed:
    print("  SKIPPED — A1-A6 did not all pass")
    check("C1", False, "skipped — A1-A6 prerequisite not met")
    check("C2", False, "skipped — A1-A6 prerequisite not met")
    check("C3", False, "skipped — A1-A6 prerequisite not met")
    check("C4", False, "skipped — A1-A6 prerequisite not met")
    check("C5", False, "skipped — A1-A6 prerequisite not met")
    check("C6", False, "skipped — A1-A6 prerequisite not met")
    check("C7", False, "skipped — A1-A6 prerequisite not met")
else:
    tmpdir = tempfile.mkdtemp(prefix="verify_patch_cosmos_")

    # C1: Create tempdir with 3 files
    model_py = os.path.join(tmpdir, "model.py")
    attn_py = os.path.join(tmpdir, "attn.py")
    dist_py = os.path.join(tmpdir, "dist.py")

    model_content = 'device = torch.device("cuda")\nmodel.to("cuda")\n'
    attn_content = 'from flash_attn import flash_attn_func\nout = flash_attn_func(q, k, v)\n'
    dist_content = 'init_process_group(backend="nccl")\nimport transformer_engine\n'

    try:
        with open(model_py, "w", encoding="utf-8") as fh:
            fh.write(model_content)
        with open(attn_py, "w", encoding="utf-8") as fh:
            fh.write(attn_content)
        with open(dist_py, "w", encoding="utf-8") as fh:
            fh.write(dist_content)

        c1 = check("C1", True,
                    f"created {model_py}, {attn_py}, {dist_py}")
    except Exception as exc:
        c1 = check("C1", False, f"failed to create files: {exc}")

    # C2: Run python /workspace/patch_cosmos.py with COSMOS_ROOT={tmpdir}
    env_c = dict(os.environ)
    env_c["COSMOS_ROOT"] = tmpdir
    try:
        result_c2 = subprocess.run(
            [sys.executable, PATCH_COSMOS_PY, "--apply", "--cosmos-root", tmpdir],
            env=env_c,
            capture_output=True,
            text=True,
            timeout=60,
        )
        c2_out = result_c2.stdout + result_c2.stderr
        c2 = check("C2", result_c2.returncode == 0,
                    f"exit code {result_c2.returncode}")
        print(f"  C2 stdout+stderr:\n{textwrap.indent(c2_out.rstrip(), '    ')}")
    except subprocess.TimeoutExpired:
        c2 = check("C2", False, "subprocess timed out")
        c2_out = ""
    except Exception as exc:
        c2 = check("C2", False, f"subprocess error: {exc}")
        c2_out = ""

    # C3: Read each file; assert PATCHED-ROCM appears in at least one
    found_patched_in = []
    for fpath in [model_py, attn_py, dist_py]:
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8") as fh:
                content = fh.read()
            if "PATCHED-ROCM" in content:
                found_patched_in.append(os.path.basename(fpath))
    c3 = check("C3", len(found_patched_in) > 0,
                f"PATCHED-ROCM found in: {found_patched_in}")

    # C4: Check no line contains device="cuda" or device='cuda' WITHOUT PATCHED-ROCM on same line
    c4_violations = []
    for fpath in [model_py, attn_py, dist_py]:
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8") as fh:
                file_lines = fh.readlines()
            fname = os.path.basename(fpath)
            for lineno, line in enumerate(file_lines, 1):
                if re.search(r'''device\s*=\s*['"]cuda['"]''', line):
                    if "PATCHED-ROCM" not in line:
                        c4_violations.append(f"{fname}:{lineno}: {line.rstrip()}")
    c4 = check("C4", len(c4_violations) == 0,
                f"violations: {c4_violations}" if c4_violations else "no unpatched device='cuda' lines")

    # C5: Run patch_cosmos.py AGAIN with same env. Assert exit code 0.
    try:
        result_c5 = subprocess.run(
            [sys.executable, PATCH_COSMOS_PY, "--apply", "--cosmos-root", tmpdir],
            env=env_c,
            capture_output=True,
            text=True,
            timeout=60,
        )
        c5 = check("C5", result_c5.returncode == 0,
                    f"exit code {result_c5.returncode}")
    except subprocess.TimeoutExpired:
        c5 = check("C5", False, "subprocess timed out")
        result_c5 = None
    except Exception as exc:
        c5 = check("C5", False, f"subprocess error: {exc}")
        result_c5 = None

    # C6: Capture stdout+stderr of second run. Assert "already patched" or zero files modified.
    if result_c5 is not None:
        c6_out = result_c5.stdout + result_c5.stderr
        c6_lower = c6_out.lower()
        idempotency_signals = [
            "already patched",
            "already applied",
            "no patches needed",
            "0 change",
            "skip",
            "already",
        ]
        c6_ok = any(sig in c6_lower for sig in idempotency_signals)
        c6 = check("C6", c6_ok,
                    f"idempotency signal found" if c6_ok else "no idempotency signal found")
        print(f"  C6 stdout+stderr:\n{textwrap.indent(c6_out.rstrip(), '    ')}")
    else:
        c6 = check("C6", False, "skipped — second run failed")

    # C7: shutil.rmtree(tmpdir)
    try:
        shutil.rmtree(tmpdir)
        c7 = check("C7", True, f"cleaned up {tmpdir}")
    except Exception as exc:
        c7 = check("C7", False, f"cleanup failed: {exc}")


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  SUMMARY")
print("=" * 70)

print(f"\n  {'Check ID':<10} {'Result':<8}")
print(f"  {'--------':<10} {'------':<8}")
for check_id, passed, detail in _results:
    status = "PASS" if passed else "FAIL"
    print(f"  {check_id:<10} {status:<8}")

total = len(_results)
passed_count = sum(1 for _, p, _ in _results if p)
failed_count = total - passed_count

print(f"\n  Total:  {total}")
print(f"  Passed: {passed_count}")
print(f"  Failed: {failed_count}")

if failed_count > 0:
    print("\n  *** OVERALL: FAIL ***")
    sys.exit(1)
else:
    print("\n  *** OVERALL: PASS ***")
    sys.exit(0)
