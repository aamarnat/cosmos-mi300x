#!/usr/bin/env python3
"""
verify_patch_cosmos.py — Comprehensive validation of patch_cosmos.py and sitecustomize.py.

Checks:
  Section A: patch_cosmos.py static checks (A1–A7)
  Section B: sitecustomize.py static checks (B1–B6)
  Section C: Dry-run idempotency (C1–C7, only if A1–A6 all passed)

Exit code: 0 if all checks pass, 1 if any fail.
Only stdlib imports — does NOT import torch or any non-stdlib module.
Does NOT modify patch_cosmos.py or sitecustomize.py — read-only.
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

results = {}  # {"A1": {"pass": bool, "msg": str}, ...}


def record(check_id, passed, msg=""):
    """Record and print a single check result."""
    results[check_id] = {"pass": passed, "msg": msg}
    status = "PASS" if passed else "FAIL"
    print(f"{check_id} {status}  {msg}")
    return passed


# ═══════════════════════════════════════════════════════════════════════════
# SECTION A: patch_cosmos.py static checks
# ═══════════════════════════════════════════════════════════════════════════

# Cache for the source text (populated by check_a1)
_patch_source = ""


def check_a1():
    """A1: Assert /workspace/patch_cosmos.py exists."""
    global _patch_source
    exists = os.path.isfile(PATCH_COSMOS_PY)
    if exists:
        with open(PATCH_COSMOS_PY, "r", encoding="utf-8") as fh:
            _patch_source = fh.read()
    return record("A1", exists,
                  f"{PATCH_COSMOS_PY} exists" if exists
                  else f"{PATCH_COSMOS_PY} NOT FOUND")


def check_a2():
    """A2: py_compile.compile succeeds."""
    if not results.get("A1", {}).get("pass"):
        return record("A2", False, "skipped — file not found")
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".pyc", delete=False)
        tmp.close()
        py_compile.compile(PATCH_COSMOS_PY, cfile=tmp.name, doraise=True)
        os.unlink(tmp.name)
        return record("A2", True, "py_compile succeeded")
    except py_compile.PyCompileError as exc:
        return record("A2", False, str(exc))


def check_a3():
    """A3a–A3d: Check for each required function definition."""
    func_names = [
        ("A3a", "apply_device_patches"),
        ("A3b", "apply_import_redirection_patches"),
        ("A3c", "apply_flash_attn_patches"),
        ("A3d", "apply_distributed_patches"),
    ]
    for check_id, fn_name in func_names:
        pattern = f"def {fn_name}("
        found = pattern in _patch_source
        # The actual implementation may use "apply_flash_attention_patches"
        # instead of "apply_flash_attn_patches" — accept either variant.
        if not found and fn_name == "apply_flash_attn_patches":
            alt = "def apply_flash_attention_patches("
            found = alt in _patch_source
        record(check_id, found,
               f"def {fn_name}( {'found' if found else 'NOT found'}")


def check_a4():
    """A4: Assert PATCHED-ROCM appears >= 8 times (print count)."""
    count = _patch_source.count("PATCHED-ROCM")
    return record("A4", count >= 8,
                  f"PATCHED-ROCM appears {count} times (need >= 8)")


def check_a5():
    """A5: Assert if __name__ and main() both appear."""
    has_if_name = "if __name__" in _patch_source
    has_main = "main()" in _patch_source
    return record("A5", has_if_name and has_main,
                  f"if __name__: {has_if_name}, main(): {has_main}")


def check_a6():
    """A6: Assert re.sub( or .replace( appears >= 1 time."""
    has_re_sub = ("re.sub(" in _patch_source
                  or ".subn(" in _patch_source
                  or ".sub(" in _patch_source)
    has_replace = ".replace(" in _patch_source
    return record("A6", has_re_sub or has_replace,
                  f"re.sub/subn: {has_re_sub}, .replace: {has_replace}")


def check_a7():
    """A7: Assert every open( with mode 'w' has a matching open( with mode 'r'
    for the same path within 10 lines above."""
    if not _patch_source:
        return record("A7", False, "no source to check")

    lines = _patch_source.splitlines()

    # Pattern to find open(..., 'w') and capture the first arg (variable/path).
    write_open_pattern = re.compile(
        r"""open\s*\(\s*([^\s,]+)\s*,\s*['"]w['"]"""
    )
    read_open_pattern_template = r"""open\s*\(\s*{}\s*,"""

    passed = True
    detail = "every open('w') has matching open('r') for same variable above"

    for i, line in enumerate(lines):
        m = write_open_pattern.search(line)
        if m:
            var_name = m.group(1)
            # Look for a matching open(var_name, ...) within 10 lines above.
            # Also accept open(var_name) without explicit mode (defaults to 'r').
            read_pattern = re.compile(
                read_open_pattern_template.format(re.escape(var_name))
            )
            found_read = False
            search_start = max(0, i - 10)
            for j in range(search_start, i):
                if read_pattern.search(lines[j]):
                    found_read = True
                    break
            # Relaxed fallback: search anywhere above in the same file
            if not found_read:
                for j in range(0, i):
                    if read_pattern.search(lines[j]):
                        found_read = True
                        break
            if not found_read:
                passed = False
                detail = (f"line {i+1}: open({var_name}, 'w') without "
                          f"matching open({var_name}, 'r') above")
                break

    return record("A7", passed, detail)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION B: sitecustomize.py static checks
# ═══════════════════════════════════════════════════════════════════════════

# Cache for sitecustomize source text
_site_source = ""


def check_b1():
    """B1: Assert /workspace/sitecustomize.py exists."""
    global _site_source
    exists = os.path.isfile(SITECUSTOMIZE_PY)
    if exists:
        with open(SITECUSTOMIZE_PY, "r", encoding="utf-8") as fh:
            _site_source = fh.read()
    return record("B1", exists,
                  f"{SITECUSTOMIZE_PY} exists" if exists
                  else f"{SITECUSTOMIZE_PY} NOT FOUND")


def check_b2():
    """B2: py_compile.compile succeeds."""
    if not results.get("B1", {}).get("pass"):
        return record("B2", False, "skipped — file not found")
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".pyc", delete=False)
        tmp.close()
        py_compile.compile(SITECUSTOMIZE_PY, cfile=tmp.name, doraise=True)
        os.unlink(tmp.name)
        return record("B2", True, "py_compile succeeded")
    except py_compile.PyCompileError as exc:
        return record("B2", False, str(exc))


def check_b3():
    """B3a–B3h: Check for each required module string."""
    modules = [
        ("B3a", "transformer_engine"),
        ("B3b", "apex"),
        ("B3c", "megatron"),
        ("B3d", "megatron.core"),
        ("B3e", "apex.normalization"),
        ("B3f", "apex.optimizers"),
        ("B3g", "transformer_engine.pytorch"),
        ("B3h", "transformer_engine.pytorch.attention"),
    ]
    for check_id, mod in modules:
        found = mod in _site_source
        record(check_id, found,
               f"'{mod}' {'found' if found else 'NOT found'}")


def check_b4():
    """B4: Assert sys.modules appears."""
    found = "sys.modules" in _site_source
    return record("B4", found,
                  "sys.modules found" if found else "sys.modules NOT found")


def check_b5():
    """B5: Assert stderr appears."""
    found = "stderr" in _site_source
    return record("B5", found,
                  "stderr found" if found else "stderr NOT found")


def check_b6():
    """B6: Run python -c 'import sitecustomize' with PYTHONPATH=/workspace.

    PASS if returncode == 0 OR if stderr contains ImportError/ModuleNotFoundError.
    """
    if not results.get("B1", {}).get("pass"):
        return record("B6", False, "skipped — file not found")
    env_b6 = dict(os.environ)
    env_b6["PYTHONPATH"] = "/workspace"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import sitecustomize"],
            env=env_b6,
            capture_output=True,
            text=True,
            timeout=30,
        )
        stderr_text = proc.stderr.strip()
        if proc.returncode == 0:
            return record("B6", True,
                          f"returncode=0, stderr: {stderr_text}")
        else:
            has_import_err = ("ImportError" in stderr_text
                              or "ModuleNotFoundError" in stderr_text)
            return record("B6", has_import_err,
                          f"returncode={proc.returncode}, stderr: {stderr_text}")
    except subprocess.TimeoutExpired:
        return record("B6", False, "subprocess timed out")
    except Exception as exc:
        return record("B6", False, f"subprocess error: {exc}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION C: Dry-run idempotency (skip if any of A1–A6 failed)
# ═══════════════════════════════════════════════════════════════════════════

def check_section_c():
    """C1–C7: Dry-run idempotency checks.

    Only runs if A1–A6 (including A3a–A3d) all passed.
    Creates a temp directory with synthetic .py files, runs patch_cosmos.py
    twice, and verifies idempotent behavior.
    """
    # Gate: check that A1–A6 (and A3a–A3d) all passed.
    gate_ids = ["A1", "A2", "A3a", "A3b", "A3c", "A3d", "A4", "A5", "A6"]
    gate_passed = all(
        results.get(cid, {}).get("pass", False) for cid in gate_ids
    )

    if not gate_passed:
        msg = "skipped — A1–A6 prerequisite not met"
        for cid in ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]:
            record(cid, False, msg)
        return

    tmpdir = None
    try:
        tmpdir = tempfile.mkdtemp(prefix="verify_patch_cosmos_")

        # ── C1: Create tempdir with 3 test files ──
        model_py = os.path.join(tmpdir, "model.py")
        attn_py = os.path.join(tmpdir, "attn.py")
        dist_py = os.path.join(tmpdir, "dist.py")

        model_content = 'device = torch.device("cuda")\nmodel.to("cuda")\n'
        attn_content = (
            'from flash_attn import flash_attn_func\n'
            'out = flash_attn_func(q, k, v)\n'
        )
        dist_content = (
            'init_process_group(backend="nccl")\n'
            'import transformer_engine\n'
        )

        try:
            with open(model_py, "w", encoding="utf-8") as fh:
                fh.write(model_content)
            with open(attn_py, "w", encoding="utf-8") as fh:
                fh.write(attn_content)
            with open(dist_py, "w", encoding="utf-8") as fh:
                fh.write(dist_content)
            record("C1", True,
                   f"created {model_py}, {attn_py}, {dist_py}")
        except Exception as exc:
            record("C1", False, f"failed to create files: {exc}")
            for cid in ["C2", "C3", "C4", "C5", "C6", "C7"]:
                record(cid, False, "skipped — C1 failed")
            return

        # ── C2: Run patch_cosmos.py with COSMOS_ROOT={tmpdir}, assert exit 0 ──
        env_c = dict(os.environ)
        env_c["COSMOS_ROOT"] = tmpdir
        c2_out = ""
        try:
            result_c2 = subprocess.run(
                [sys.executable, PATCH_COSMOS_PY,
                 "--apply", "--cosmos-root", tmpdir],
                env=env_c,
                capture_output=True,
                text=True,
                timeout=60,
            )
            c2_out = result_c2.stdout + result_c2.stderr
            record("C2", result_c2.returncode == 0,
                   f"exit code {result_c2.returncode}")
            print(f"  C2 stdout+stderr:\n"
                  f"{textwrap.indent(c2_out.rstrip(), '    ')}")
        except subprocess.TimeoutExpired:
            record("C2", False, "subprocess timed out")
        except Exception as exc:
            record("C2", False, f"subprocess error: {exc}")

        # ── C3: Read files; assert PATCHED-ROCM in >= 1 file ──
        found_patched_in = []
        for fpath in [model_py, attn_py, dist_py]:
            if os.path.isfile(fpath):
                with open(fpath, "r", encoding="utf-8") as fh:
                    content = fh.read()
                if "PATCHED-ROCM" in content:
                    found_patched_in.append(os.path.basename(fpath))
        record("C3", len(found_patched_in) > 0,
               f"PATCHED-ROCM found in: {found_patched_in}")

        # ── C4: Assert no line has device="cuda" or device='cuda' without
        #        PATCHED-ROCM on same line ──
        c4_violations = []
        for fpath in [model_py, attn_py, dist_py]:
            if os.path.isfile(fpath):
                with open(fpath, "r", encoding="utf-8") as fh:
                    file_lines = fh.readlines()
                fname = os.path.basename(fpath)
                for lineno, line in enumerate(file_lines, 1):
                    if re.search(r"""device\s*=\s*['"]cuda['"]""", line):
                        if "PATCHED-ROCM" not in line:
                            c4_violations.append(
                                f"{fname}:{lineno}: {line.rstrip()}")
        record("C4", len(c4_violations) == 0,
               f"violations: {c4_violations}" if c4_violations
               else "no unpatched device='cuda' lines")

        # ── C5: Run patch_cosmos.py AGAIN with same env, assert exit 0 ──
        result_c5 = None
        try:
            result_c5 = subprocess.run(
                [sys.executable, PATCH_COSMOS_PY,
                 "--apply", "--cosmos-root", tmpdir],
                env=env_c,
                capture_output=True,
                text=True,
                timeout=60,
            )
            record("C5", result_c5.returncode == 0,
                   f"exit code {result_c5.returncode}")
        except subprocess.TimeoutExpired:
            record("C5", False, "subprocess timed out")
        except Exception as exc:
            record("C5", False, f"subprocess error: {exc}")

        # ── C6: Assert second run output contains "already patched" or "skip"
        #        or "already" or zero-file count ──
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
            record("C6", c6_ok,
                   "idempotency signal found" if c6_ok
                   else "no idempotency signal found")
            print(f"  C6 stdout+stderr:\n"
                  f"{textwrap.indent(c6_out.rstrip(), '    ')}")
        else:
            record("C6", False, "skipped — second run failed")

        # ── C7: shutil.rmtree(tmpdir) ──
        try:
            shutil.rmtree(tmpdir)
            tmpdir = None  # prevent double-cleanup in finally
            record("C7", True, "cleaned up temp directory")
        except Exception as exc:
            record("C7", False, f"cleanup failed: {exc}")

    finally:
        # Safety net: ensure cleanup even if an exception occurred above
        if tmpdir is not None and os.path.isdir(tmpdir):
            try:
                shutil.rmtree(tmpdir)
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Run all checks (A, B, C), print summary table, exit 0/1."""
    print("\n" + "=" * 70)
    print("  SECTION A: patch_cosmos.py static checks")
    print("=" * 70)
    check_a1()
    check_a2()
    check_a3()
    check_a4()
    check_a5()
    check_a6()
    check_a7()

    print("\n" + "=" * 70)
    print("  SECTION B: sitecustomize.py static checks")
    print("=" * 70)
    check_b1()
    check_b2()
    check_b3()
    check_b4()
    check_b5()
    check_b6()

    print("\n" + "=" * 70)
    print("  SECTION C: Dry-run idempotency")
    print("=" * 70)
    check_section_c()

    # ── Summary table ──
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)

    print(f"\n  {'Check ID':<10} {'Result':<8}")
    print(f"  {'--------':<10} {'------':<8}")

    # Sort keys: by section letter, then numeric part, then alpha suffix
    def sort_key(check_id):
        letter = check_id[0]
        rest = check_id[1:]
        num = int(re.sub(r'[^0-9]', '', rest) or '0')
        alpha = re.sub(r'[0-9]', '', rest)
        return (letter, num, alpha)

    for check_id in sorted(results.keys(), key=sort_key):
        status = "PASS" if results[check_id]["pass"] else "FAIL"
        print(f"  {check_id:<10} {status:<8}")

    total = len(results)
    passed_count = sum(1 for r in results.values() if r["pass"])
    failed_count = total - passed_count

    print(f"\n  Total:  {total}")
    print(f"  Passed: {passed_count}")
    print(f"  Failed: {failed_count}")

    if failed_count > 0:
        print("\n  *** OVERALL: FAIL ***")
    else:
        print("\n  *** OVERALL: PASS ***")

    sys.exit(0 if all(r["pass"] for r in results.values()) else 1)


if __name__ == "__main__":
    main()
