#!/usr/bin/env python3
"""
scripts/verify_run_inference.py
================================
Static analysis and structural verification of scripts/run_inference.py.

Performs 10 checks and prints PASS/FAIL for each.
Exits 0 only if ALL checks pass.

Usage
-----
    python scripts/verify_run_inference.py
"""

from __future__ import annotations

import ast
import os
import re
import sys
import textwrap

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_inference.py")

_PASS = "PASS"
_FAIL = "FAIL"


def _result(check_num: int, description: str, ok: bool, detail: str = "") -> bool:
    """Print a single check result and return its pass/fail boolean."""
    status = _PASS if ok else _FAIL
    msg = f"[{status}] Check {check_num:02d}: {description}"
    if detail:
        indent = " " * 11
        detail_lines = textwrap.wrap(detail, width=72)
        msg += "\n" + "\n".join(indent + ln for ln in detail_lines)
    print(msg)
    return ok


# ---------------------------------------------------------------------------
# AST visitor helpers
# ---------------------------------------------------------------------------


class _ArgparseArgCollector(ast.NodeVisitor):
    """Collect dest names of argparse add_argument() calls."""

    def __init__(self):
        self.args: set[str] = set()

    def visit_Call(self, node: ast.Call):  # noqa: N802
        # Match parser.add_argument(...) or p.add_argument(...)
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    name = arg.value.lstrip("-").replace("-", "_")
                    self.args.add(name)
            # Also look at keyword 'dest'
            for kw in node.keywords:
                if kw.arg == "dest" and isinstance(kw.value, ast.Constant):
                    self.args.add(kw.value.value)
        self.generic_visit(node)


class _ReturnDictKeyCollector(ast.NodeVisitor):
    """Find all dict keys returned (directly or via a named variable) from a
    named function.

    Handles two patterns:
      1. ``return {"key": val, ...}``  — inline dict literal in return.
      2. ``result = {"key": val, ...}; ...; return result``  — dict assigned to
         a local variable that is then returned.
    """

    def __init__(self, func_name: str):
        self.func_name = func_name
        self._inside = False
        # Maps variable name -> set of string keys from dict literals.
        self._local_dicts: dict[str, set[str]] = {}
        self.key_sets: list[set[str]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef):  # noqa: N802
        if node.name == self.func_name:
            old_inside = self._inside
            old_local = self._local_dicts
            self._inside = True
            self._local_dicts = {}
            self.generic_visit(node)
            self._inside = old_inside
            self._local_dicts = old_local
        else:
            self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign):  # noqa: N802
        """Record dict literals assigned to simple names inside the function."""
        if self._inside and isinstance(node.value, ast.Dict):
            keys = set()
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.add(k.value)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    # Merge with any previously recorded keys for this var.
                    existing = self._local_dicts.get(target.id, set())
                    self._local_dicts[target.id] = existing | keys
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return):  # noqa: N802
        if self._inside and node.value is not None:
            if isinstance(node.value, ast.Dict):
                # Inline dict literal: ``return {"key": val}``
                keys = set()
                for k in node.value.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        keys.add(k.value)
                self.key_sets.append(keys)
            elif isinstance(node.value, ast.Name):
                # Named variable: ``return result`` — look up in local_dicts.
                var_name = node.value.id
                if var_name in self._local_dicts:
                    self.key_sets.append(self._local_dicts[var_name])
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# Individual check implementations
# ---------------------------------------------------------------------------


def check_01_file_exists(source: str) -> tuple[bool, str]:
    """Check 1: File exists and is non-empty."""
    if not os.path.isfile(TARGET):
        return False, f"File not found: {TARGET}"
    size = os.path.getsize(TARGET)
    if size == 0:
        return False, "File is empty (0 bytes)."
    return True, f"File exists and is {size} bytes."


def check_02_cli_args(source: str, tree: ast.AST) -> tuple[bool, str]:
    """Check 2: argparse defines all required arguments."""
    required = {
        "image",
        "output_dir",
        "precision",
        "num_frames",
        "dt",
        "cosmos_src",
        "checkpoint_dir",
    }
    collector = _ArgparseArgCollector()
    collector.visit(tree)
    found = collector.args
    missing = required - found
    if missing:
        return False, f"Missing argparse args: {sorted(missing)}"
    return True, f"All required argparse args found: {sorted(required)}"


def _get_string_literal_linenos(tree: ast.AST) -> set[int]:
    """Return the set of all line numbers that belong to string-literal nodes
    (module/class/function docstrings and stand-alone string constants).

    These lines must be excluded from pattern-based code searches to avoid
    false positives caused by code examples embedded in docstrings.
    """
    literal_lines: set[int] = set()
    for node in ast.walk(tree):
        # ast.Expr wrapping a Constant whose value is a str = a string statement.
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                end = getattr(node, "end_lineno", node.lineno)
                for ln in range(node.lineno, end + 1):
                    literal_lines.add(ln)
    return literal_lines


def check_03_timing_guards(source: str, tree: ast.AST) -> tuple[bool, str]:
    """Check 3: torch.cuda.synchronize() before every time.perf_counter() call.

    Rules:
    - Exactly 4 timed phases (4 t0 = time.perf_counter() + 4 elapsed = time.perf_counter() - t0).
    - Each phase has sync-before-start and sync-before-stop = 8 synchronize calls.
    """
    # We work with the raw source for order-sensitive checks.
    lines = source.splitlines()

    # Identify line numbers that are inside string literals (e.g. docstrings with
    # code examples) so we do not count them as real executable code.
    string_linenos = _get_string_literal_linenos(tree)

    # Tokenise relevant calls by line number (1-based), skipping string literals.
    sync_lines: list[int] = []
    perf_lines: list[int] = []

    for lineno, line in enumerate(lines, start=1):
        if lineno in string_linenos:
            continue
        stripped = line.strip()
        if "torch.cuda.synchronize()" in stripped:
            sync_lines.append(lineno)
        if "time.perf_counter()" in stripped:
            perf_lines.append(lineno)

    # Count t0 assignments and elapsed calculations.
    t0_lines = [ln for ln in perf_lines if "t0" in lines[ln - 1] and "=" in lines[ln - 1]
                and "- t0" not in lines[ln - 1]]
    elapsed_lines = [ln for ln in perf_lines if "- t0" in lines[ln - 1]]

    num_phases = len(t0_lines)
    num_elapsed = len(elapsed_lines)

    errors = []

    if num_phases != 4:
        errors.append(f"Expected 4 timed phases (t0 = time.perf_counter()), found {num_phases}.")
    if num_elapsed != 4:
        errors.append(f"Expected 4 elapsed = perf_counter() - t0, found {num_elapsed}.")

    total_sync = len(sync_lines)
    if total_sync < 8:
        errors.append(
            f"Expected at least 8 torch.cuda.synchronize() calls in timing "
            f"contexts, found {total_sync}."
        )

    # Verify that immediately before each t0 line there is a synchronize call
    # (within 3 lines above, allowing for blank/comment lines).
    for t0_ln in t0_lines:
        window_start = max(0, t0_ln - 4)
        window = "\n".join(lines[window_start : t0_ln - 1])
        if "torch.cuda.synchronize()" not in window:
            errors.append(
                f"No synchronize() found immediately before t0 = perf_counter() "
                f"at line {t0_ln}."
            )

    # Verify that immediately before each elapsed line there is a synchronize call.
    for el_ln in elapsed_lines:
        window_start = max(0, el_ln - 4)
        window = "\n".join(lines[window_start : el_ln - 1])
        if "torch.cuda.synchronize()" not in window:
            errors.append(
                f"No synchronize() found immediately before elapsed = "
                f"perf_counter() - t0 at line {el_ln}."
            )

    if errors:
        return False, " | ".join(errors)

    return True, (
        f"4 timed phases found; {total_sync} synchronize() calls "
        f"with correct sync-before-start and sync-before-stop patterns."
    )


def check_04_no_hardcoded_timings(source: str, tree: ast.AST) -> tuple[bool, str]:
    """Check 4: No hardcoded float literals assigned to timing variables."""
    timing_vars = {"t_load", "t_preprocess", "t_denoise", "t_postprocess", "t_total"}
    violations = []

    class _AssignChecker(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign):  # noqa: N802
            for target in node.targets:
                name = None
                if isinstance(target, ast.Name):
                    name = target.id
                if name in timing_vars:
                    # Check if the value is a literal float/int (hardcoded).
                    if isinstance(node.value, (ast.Constant,)) and isinstance(
                        node.value.value, (int, float)
                    ):
                        violations.append(
                            f"Line {node.lineno}: '{name}' assigned hardcoded "
                            f"literal {node.value.value!r}."
                        )
            self.generic_visit(node)

    _AssignChecker().visit(tree)

    if violations:
        return False, " | ".join(violations)

    # Also verify that all timing vars derive from perf_counter.
    # We'll check that "t_load", "t_preprocess", "t_denoise", "t_postprocess"
    # each appear in an expression involving "time.perf_counter()" in source.
    for var in ("t_load", "t_preprocess", "t_denoise", "t_postprocess"):
        # Look for: var = time.perf_counter() - ... OR var = ... perf_counter() ...
        pattern = rf"{re.escape(var)}\s*=.*perf_counter\(\)"
        if not re.search(pattern, source):
            violations.append(
                f"'{var}' is never assigned from time.perf_counter() expression."
            )

    if violations:
        return False, " | ".join(violations)

    return True, "No hardcoded float literals assigned to timing variables; all derive from perf_counter()."


def check_05_shim_before_cosmos(source: str, tree: ast.AST) -> tuple[bool, str]:
    """Check 5: Shim installation appears before Cosmos module imports."""
    lines = source.splitlines()

    # Find the line of install_shims() call inside run_inference_single.
    shim_call_lines: list[int] = []
    cosmos_import_lines: list[int] = []

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if "install_shims(" in stripped:
            shim_call_lines.append(lineno)
        # cosmos_predict1 or cosmos imports
        if re.search(r"(from|import)\s+cosmos", stripped):
            cosmos_import_lines.append(lineno)

    # Also look for the definition of install_shims to confirm it installs
    # apex, flash_attn, and te shims.
    shim_keywords = ["apex", "flash_attn", "transformer_engine"]
    missing_shim_keywords = []
    for kw in shim_keywords:
        if kw not in source:
            missing_shim_keywords.append(kw)

    if missing_shim_keywords:
        return False, (
            f"Shim installation function missing references to: "
            f"{missing_shim_keywords}"
        )

    if not shim_call_lines:
        return False, "install_shims() is never called."

    # If there are cosmos imports that are NOT inside helper functions
    # (i.e., top-level), they must come after install_shims definition.
    # The key invariant: inside run_inference_single, install_shims is called
    # as the FIRST substantive statement before any cosmos import.
    # We verify install_shims call appears before any cosmos import in the file.
    if cosmos_import_lines:
        first_cosmos = min(cosmos_import_lines)
        last_shim_call = max(shim_call_lines)
        # The shim function must be defined before first cosmos import,
        # and the shim must be called before cosmos imports inside the function.
        # We check: install_shims call < first cosmos import line at file scope
        # OR cosmos imports are only inside try/except inside helper functions.
        # Since all cosmos imports in this file are inside helper functions,
        # and install_shims is called at the top of run_inference_single before
        # those helpers are called — this is the key structural guarantee.
        # We verify install_shims call exists inside run_inference_single
        # before the _load_model / _preprocess / etc. calls.
        func_lines = []
        in_func = False
        for lineno, line in enumerate(lines, start=1):
            if "def run_inference_single(" in line:
                in_func = True
            if in_func:
                func_lines.append((lineno, line))
                if lineno > 1 and line.strip().startswith("def ") and lineno > (
                    next(l for l, ln in enumerate(lines, start=1) if "def run_inference_single(" in ln) + 1
                ):
                    break

        # Find install_shims call within run_inference_single.
        shim_in_func = [
            ln for ln, l in func_lines if "install_shims(" in l
        ]
        if not shim_in_func:
            return False, (
                "install_shims() is not called inside run_inference_single()."
            )

        # Confirm install_shims is called before _load_model (Cosmos model load).
        load_in_func = [
            ln for ln, l in func_lines if "_load_model(" in l
        ]
        if load_in_func and shim_in_func:
            if min(shim_in_func) > min(load_in_func):
                return False, (
                    f"install_shims() (line {min(shim_in_func)}) appears AFTER "
                    f"_load_model() (line {min(load_in_func)}) in run_inference_single."
                )

    return True, (
        "install_shims() is called at the top of run_inference_single() "
        "before any Cosmos model loading; shim code covers apex, flash_attn, "
        "and transformer_engine."
    )


def check_06_precision_handling(source: str, tree: ast.AST) -> tuple[bool, str]:
    """Check 6: Code handles both bf16 and fp16 — torch.bfloat16, torch.float16,
    and torch.autocast usage."""
    missing = []
    if "torch.bfloat16" not in source:
        missing.append("torch.bfloat16")
    if "torch.float16" not in source:
        missing.append("torch.float16")
    if "torch.autocast" not in source:
        missing.append("torch.autocast")
    if '"bf16"' not in source and "'bf16'" not in source:
        missing.append("'bf16' string literal")
    if '"fp16"' not in source and "'fp16'" not in source:
        missing.append("'fp16' string literal")

    if missing:
        return False, f"Missing precision handling elements: {missing}"

    return True, (
        "torch.bfloat16, torch.float16, torch.autocast, 'bf16', and 'fp16' "
        "all present."
    )


def check_07_mp4_output(source: str, tree: ast.AST) -> tuple[bool, str]:
    """Check 7: Code saves output as MP4 and uses the correct filename pattern."""
    errors = []

    # Check for imageio or PyAV usage.
    has_imageio = "imageio" in source
    has_pyav = 'import av' in source or 'av.open' in source or 'av.VideoFrame' in source

    if not has_imageio and not has_pyav:
        errors.append("Neither imageio nor PyAV (av) found in source.")

    # Check for the MP4 filename pattern.
    pattern = r"cosmos_output_\{?precision"
    if not re.search(pattern, source):
        # Try simpler check for the literal string pattern.
        if "cosmos_output_" not in source or ".mp4" not in source:
            errors.append(
                "Filename pattern 'cosmos_output_{precision}.mp4' not found."
            )

    # Verify .mp4 extension used.
    if ".mp4" not in source:
        errors.append("'.mp4' extension not referenced in source.")

    if errors:
        return False, " | ".join(errors)

    writers_found = []
    if has_imageio:
        writers_found.append("imageio")
    if has_pyav:
        writers_found.append("PyAV (av)")

    return True, (
        f"MP4 output via {writers_found}; "
        f"'cosmos_output_{{precision}}.mp4' filename pattern present."
    )


def check_08_return_dict(source: str, tree: ast.AST) -> tuple[bool, str]:
    """Check 8: run_inference (or run_inference_single) returns a dict with
    required keys."""
    required_keys = {
        "precision",
        "t_load",
        "t_preprocess",
        "t_denoise",
        "t_postprocess",
        "t_total",
        "output_video",
    }

    # Check run_inference_single (the function that builds the per-run result).
    collector = _ReturnDictKeyCollector("run_inference_single")
    collector.visit(tree)

    all_found_keys: set[str] = set()
    for key_set in collector.key_sets:
        all_found_keys |= key_set

    missing = required_keys - all_found_keys
    if missing:
        # Also scan run_inference in case the dict is built there.
        collector2 = _ReturnDictKeyCollector("run_inference")
        collector2.visit(tree)
        for key_set in collector2.key_sets:
            all_found_keys |= key_set
        missing = required_keys - all_found_keys

    if missing:
        return False, (
            f"run_inference_single() return dict missing keys: {sorted(missing)}. "
            f"Found: {sorted(all_found_keys)}"
        )

    return True, (
        f"run_inference_single() returns dict with all required keys: "
        f"{sorted(required_keys)}"
    )


def check_09_nonzero_exit(source: str, tree: ast.AST) -> tuple[bool, str]:
    """Check 9: __main__ block uses sys.exit(1) on exception."""
    # Find the __main__ block.
    main_match = re.search(
        r'if\s+__name__\s*==\s*["\']__main__["\']\s*:(.*)',
        source,
        re.DOTALL,
    )
    if not main_match:
        return False, "No __main__ block found."

    main_body = main_match.group(1)

    # Check for sys.exit(1) inside an except clause within __main__.
    has_exit_1 = bool(re.search(r"sys\.exit\s*\(\s*1\s*\)", main_body))
    has_except = "except" in main_body

    if not has_except:
        return False, "__main__ block has no except clause."
    if not has_exit_1:
        return False, "__main__ except block does not call sys.exit(1)."

    return True, "__main__ block has except clause with sys.exit(1)."


def check_10_syntax(source: str) -> tuple[bool, str]:
    """Check 10: Valid Python syntax (ast.parse succeeds)."""
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"
    return True, "File parses without syntax errors."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    print("=" * 70)
    print(f"Verifying: {TARGET}")
    print("=" * 70)
    print()

    # Read source (needed for almost every check).
    try:
        with open(TARGET, "r", encoding="utf-8") as fh:
            source = fh.read()
    except FileNotFoundError:
        source = ""

    # Parse AST (needed for structural checks; may fail if file missing/broken).
    try:
        tree = ast.parse(source) if source else ast.parse("")
    except SyntaxError:
        tree = ast.parse("")  # Will be caught by check_10.

    results: list[bool] = []

    # --- Check 01: File exists ---
    ok, detail = check_01_file_exists(source)
    results.append(_result(1, "File exists and is non-empty", ok, detail))

    # --- Check 02: CLI args ---
    ok, detail = check_02_cli_args(source, tree)
    results.append(_result(2, "argparse defines all required arguments", ok, detail))

    # --- Check 03: Timing guards ---
    ok, detail = check_03_timing_guards(source, tree)
    results.append(
        _result(3, "torch.cuda.synchronize() before every time.perf_counter()", ok, detail)
    )

    # --- Check 04: No hardcoded timings ---
    ok, detail = check_04_no_hardcoded_timings(source, tree)
    results.append(_result(4, "No hardcoded float literals for timing variables", ok, detail))

    # --- Check 05: Shim installation order ---
    ok, detail = check_05_shim_before_cosmos(source, tree)
    results.append(_result(5, "Shim installation before Cosmos imports", ok, detail))

    # --- Check 06: Precision handling ---
    ok, detail = check_06_precision_handling(source, tree)
    results.append(_result(6, "Handles both bf16 and fp16 modes", ok, detail))

    # --- Check 07: MP4 output ---
    ok, detail = check_07_mp4_output(source, tree)
    results.append(
        _result(7, "Saves output as MP4 with cosmos_output_{precision}.mp4 pattern", ok, detail)
    )

    # --- Check 08: Return dict ---
    ok, detail = check_08_return_dict(source, tree)
    results.append(
        _result(
            8,
            "run_inference returns dict with required keys",
            ok,
            detail,
        )
    )

    # --- Check 09: Non-zero exit on failure ---
    ok, detail = check_09_nonzero_exit(source, tree)
    results.append(_result(9, "__main__ block uses sys.exit(1) on exception", ok, detail))

    # --- Check 10: Syntax ---
    ok, detail = check_10_syntax(source)
    results.append(_result(10, "Valid Python syntax (ast.parse succeeds)", ok, detail))

    # --- Summary ---
    print()
    print("=" * 70)
    passed = sum(results)
    total = len(results)
    print(f"Summary: {passed}/{total} checks passed.")

    if passed == total:
        print("ALL CHECKS PASSED ✓")
        print("=" * 70)
        return 0
    else:
        failed = [i + 1 for i, ok in enumerate(results) if not ok]
        print(f"FAILED checks: {failed}")
        print("=" * 70)
        return 1


if __name__ == "__main__":
    sys.exit(main())
