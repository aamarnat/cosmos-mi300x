#!/usr/bin/env python3
"""
verify_patch_cosmos.py — Validation harness for patch_cosmos.py and sitecustomize.py.

Checks:
  1. Static checks on patch_cosmos.py
  2. Static checks on sitecustomize.py
  3. Dry-run idempotency test (patch → verify → re-patch → verify idempotency)

Exit code: 0 if all checks pass, 1 if any fail.
"""

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import py_compile

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
PATCH_COSMOS_PY = os.path.join(WORKSPACE, "patch_cosmos.py")
SITECUSTOMIZE_PY = os.path.join(WORKSPACE, "sitecustomize.py")

# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

_results: list[tuple[str, bool, str]] = []   # (label, passed, detail)
_any_fail = False


def check(label: str, passed: bool, detail: str = "") -> bool:
    global _any_fail
    status = "PASS" if passed else "FAIL"
    if not passed:
        _any_fail = True
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{status}] {label}{suffix}")
    _results.append((label, passed, detail))
    return passed


def section(title: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


# ===========================================================================
# 1. Static checks on patch_cosmos.py
# ===========================================================================

section("1. Static checks on patch_cosmos.py")

# 1a — File exists
check(
    "patch_cosmos.py exists",
    os.path.isfile(PATCH_COSMOS_PY),
    PATCH_COSMOS_PY,
)

if os.path.isfile(PATCH_COSMOS_PY):
    with open(PATCH_COSMOS_PY, encoding="utf-8") as fh:
        patch_source = fh.read()

    # 1b — Valid Python (py_compile)
    try:
        py_compile.compile(PATCH_COSMOS_PY, doraise=True)
        check("patch_cosmos.py compiles without errors", True)
    except py_compile.PyCompileError as exc:
        check("patch_cosmos.py compiles without errors", False, str(exc))

    # 1c — Contains all 4 required function definitions
    required_functions = [
        "apply_device_patches",
        "apply_import_redirection_patches",
        "apply_flash_attention_patches",   # spec also accepts apply_flash_attn_patches
        "apply_distributed_patches",
    ]
    # Also accept the alias names from the spec
    spec_aliases = {
        "apply_flash_attention_patches": "apply_flash_attn_patches",
    }
    try:
        tree = ast.parse(patch_source)
        defined_funcs = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        for fn in required_functions:
            alias = spec_aliases.get(fn)
            found = fn in defined_funcs or (alias and alias in defined_funcs)
            check(
                f"Function '{fn}' defined",
                found,
                f"found: {fn in defined_funcs}"
                + (f" or alias '{alias}': {alias in defined_funcs}" if alias else ""),
            )
    except SyntaxError as exc:
        check("AST parse for function definitions", False, str(exc))

    # 1d — Idempotency logic: sentinel PATCHED-ROCM used in guard conditions
    # Look for patterns like: if SENTINEL in ... / _FLASH_ATTN_SENTINEL in /
    # _NCCL_SENTINEL in / _IMPORT_REDIRECT_SENTINEL in
    sentinel_guard_patterns = [
        r"SENTINEL\s+in\s+",
        r"PATCHED-ROCM.*in\s+",
        r"_FLASH_ATTN_SENTINEL\s+in\s+",
        r"_NCCL_SENTINEL\s+in\s+",
        r"_IMPORT_REDIRECT_SENTINEL\s+in\s+",
        r'"# PATCHED-ROCM[^"]*"\s+in\s+',
        r"'# PATCHED-ROCM[^']*'\s+in\s+",
    ]
    guard_found = any(re.search(pat, patch_source) for pat in sentinel_guard_patterns)
    check(
        "Idempotency guard uses PATCHED-ROCM sentinel in conditions",
        guard_found,
        "searched for sentinel-in-guard patterns",
    )

    # 1e — Contains logging/print statements for each patch category
    # device, import-redirect, flash_attn, distributed
    # patch_logger.record() calls internally emit log.info via PatchLogger.record()
    category_log_patterns = {
        "device": [
            r"log\.(info|debug|warning).*device",
            r"print.*device",
            r"patch_logger\.record.*device",
            r"category.*device",
        ],
        "import-redirect": [
            r"log\.(info|debug|warning).*import.redirect",
            r"log\.(info|debug|warning).*shim",
            r"log\.(info|debug|warning).*TE\s*/\s*Apex",
            r"patch_logger\.record.*shim",
            r"patch_logger\.record.*import",
            r"category.*import",
        ],
        "flash_attn": [
            r"log\.(info|debug|warning).*flash_attn",
            r"log\.(info|debug|warning).*flash.attn",
            r"patch_logger\.record.*flash",
            r"category.*flash",
        ],
        "distributed": [
            r"log\.(info|debug|warning).*nccl",
            r"log\.(info|debug|warning).*distributed",
            r"log\.(info|debug|warning).*gloo",
            r"patch_logger\.record.*nccl",
            r"patch_logger\.record.*dist",
            r"category.*distributed",
        ],
    }

    for cat, pats in category_log_patterns.items():
        found = any(re.search(p, patch_source, re.IGNORECASE) for p in pats)
        check(
            f"Logging/record statement present for category '{cat}'",
            found,
        )

    # 1f — Has `if __name__ == '__main__': main()` entry point
    entrypoint_patterns = [
        r"""if\s+__name__\s*==\s*['"]__main__['"]\s*:\s*\n\s*main\(\)""",
        r"""if\s+__name__\s*==\s*'__main__'\s*:\s*main\(\)""",
        r"""if\s+__name__\s*==\s*"__main__"\s*:\s*main\(\)""",
    ]
    has_entrypoint = any(re.search(p, patch_source) for p in entrypoint_patterns)
    check(
        "Has `if __name__ == '__main__': main()` entry point",
        has_entrypoint,
    )

    # 1g — Uses re.sub or str.replace (never writes files without reading first)
    uses_re_sub = bool(re.search(r"re\.sub\b|\.sub\(|\.subn\(", patch_source))
    uses_str_replace = bool(re.search(r"\.replace\(", patch_source))
    check(
        "Uses re.sub / str.replace / subn for substitutions",
        uses_re_sub or uses_str_replace,
        f"re.sub/subn: {uses_re_sub}, str.replace: {uses_str_replace}",
    )

    # 1h — Verify files are read before write (open for 'r' before 'w')
    has_read_open = bool(re.search(r'open\([^)]+["\']r["\']', patch_source))
    has_write_open = bool(re.search(r'open\([^)]+["\']w["\']', patch_source))
    read_before_write = has_read_open and has_write_open
    check(
        "Reads files before writing (open 'r' and 'w' both present)",
        read_before_write,
        f"has read-open: {has_read_open}, has write-open: {has_write_open}",
    )

    # 1i — Every replacement includes a # PATCHED-ROCM comment (≥ 8 occurrences)
    sentinel_occurrences = len(re.findall(r"PATCHED-ROCM", patch_source))
    check(
        "PATCHED-ROCM sentinel appears >= 8 times (in replacement strings)",
        sentinel_occurrences >= 8,
        f"found {sentinel_occurrences} occurrences",
    )

    # 1j — Verify the patch-file approach: patch_cosmos.py operates as a patch script
    #       that reads existing files, applies regex/string substitutions, and writes back.
    #       It must NOT contain raw file creation (writing from scratch without reading).
    #       Check: open('w') only appears inside a conditional block where content was read first.
    #       Simplified: verify open('r') appears before open('w') in the source code.
    read_pos = patch_source.find("open(")
    if read_pos >= 0:
        # Find all open calls, verify reads come before writes in patch_file()
        read_opens = [m.start() for m in re.finditer(r'open\([^)]+["\']r["\']', patch_source)]
        write_opens = [m.start() for m in re.finditer(r'open\([^)]+["\']w["\']', patch_source)]
        patch_file_approach = len(read_opens) > 0 and len(write_opens) > 0
        if patch_file_approach and read_opens and write_opens:
            patch_file_approach = min(read_opens) < min(write_opens)
    else:
        patch_file_approach = False
    check(
        "Patch-file approach: reads source files before writing patched output",
        patch_file_approach,
        "open('r') precedes open('w') in source",
    )

    # 1k — Verify CUDA->HIP comments: each replacement string containing PATCHED-ROCM
    #       should also contain a comment explaining the CUDA→HIP reason.
    #       We look for PATCHED-ROCM occurrences in string literals / f-strings and check
    #       they have explanatory text (not just bare sentinel).
    patched_rocm_lines = [
        line.strip()
        for line in patch_source.splitlines()
        if "PATCHED-ROCM" in line
        and not line.strip().startswith("#")  # skip pure comment definitions
        and not line.strip().startswith("SENTINEL")  # skip constant defs
    ]
    # Each replacement line with PATCHED-ROCM should have descriptive text after the sentinel
    lines_with_explanation = [
        line for line in patched_rocm_lines
        if re.search(r"PATCHED-ROCM[^'\"]*\w{3,}", line)  # at least 3 chars of explanation
    ]
    check(
        "CUDA->HIP comments: PATCHED-ROCM sentinel lines include explanatory text",
        len(lines_with_explanation) >= 4,
        f"found {len(lines_with_explanation)} lines with explanations out of {len(patched_rocm_lines)} sentinel lines",
    )

else:
    # Skip subsequent checks if file not found
    for label in [
        "patch_cosmos.py compiles without errors",
        "Function 'apply_device_patches' defined",
        "Function 'apply_import_redirection_patches' defined",
        "Function 'apply_flash_attention_patches' defined",
        "Function 'apply_distributed_patches' defined",
        "Idempotency guard uses PATCHED-ROCM sentinel in conditions",
        "Logging/record statement present for category 'device'",
        "Logging/record statement present for category 'import-redirect'",
        "Logging/record statement present for category 'flash_attn'",
        "Logging/record statement present for category 'distributed'",
        "Has `if __name__ == '__main__': main()` entry point",
        "Uses re.sub / str.replace / subn for substitutions",
        "Reads files before writing (open 'r' and 'w' both present)",
        "PATCHED-ROCM sentinel appears >= 8 times (in replacement strings)",
        "Patch-file approach: reads source files before writing patched output",
        "CUDA->HIP comments: PATCHED-ROCM sentinel lines include explanatory text",
    ]:
        check(label, False, "skipped -- file not found")


# ===========================================================================
# 2. Static checks on sitecustomize.py
# ===========================================================================

section("2. Static checks on sitecustomize.py")

# 2a — File exists
check(
    "sitecustomize.py exists at /workspace/sitecustomize.py",
    os.path.isfile(SITECUSTOMIZE_PY),
    SITECUSTOMIZE_PY,
)

if os.path.isfile(SITECUSTOMIZE_PY):
    with open(SITECUSTOMIZE_PY, encoding="utf-8") as fh:
        site_source = fh.read()

    # 2b — Valid Python
    try:
        py_compile.compile(SITECUSTOMIZE_PY, doraise=True)
        check("sitecustomize.py compiles without errors", True)
    except py_compile.PyCompileError as exc:
        check("sitecustomize.py compiles without errors", False, str(exc))

    # 2c — Contains all required module paths
    required_module_paths = [
        "transformer_engine",
        "apex",
        "megatron",
        "megatron.core",
        "apex.normalization",
        "apex.optimizers",
        "transformer_engine.pytorch",
        "transformer_engine.pytorch.attention",
    ]
    for mod_path in required_module_paths:
        check(
            f"Required module path '{mod_path}' present",
            mod_path in site_source,
        )

    # 2d — Uses sys.modules for injection
    uses_sys_modules = bool(re.search(r"sys\.modules\b", site_source))
    check(
        "Uses sys.modules for injection",
        uses_sys_modules,
    )

    # 2e — Has stderr print statement for injection notification
    has_stderr_print = bool(
        re.search(r"print\s*\(.*file\s*=\s*sys\.stderr", site_source)
    )
    check(
        "Has stderr print statement for injection notification",
        has_stderr_print,
    )

    # 2f — Safe to import in a subprocess (exit code 0, ImportError from missing shim allowed)
    # We run a subprocess with the workspace dir prepended to PYTHONPATH so
    # Python auto-loads sitecustomize.py at interpreter startup.
    env_for_import = dict(os.environ)
    existing_pp = env_for_import.get("PYTHONPATH", "")
    env_for_import["PYTHONPATH"] = WORKSPACE + ((":" + existing_pp) if existing_pp else "")
    result = subprocess.run(
        [sys.executable, "-c", "import sys; print('ok', file=sys.stderr)"],
        env=env_for_import,
        capture_output=True,
        text=True,
        timeout=30,
    )
    # exit code 0 means safe to import (ImportError from missing shim is caught internally)
    check(
        "sitecustomize.py is safe to import (subprocess exit code 0)",
        result.returncode == 0,
        f"exit code {result.returncode}"
        + (f", stderr: {result.stderr[:200]}" if result.returncode != 0 else ""),
    )

else:
    for label in [
        "sitecustomize.py compiles without errors",
        "Required module path 'transformer_engine' present",
        "Required module path 'apex' present",
        "Required module path 'megatron' present",
        "Required module path 'megatron.core' present",
        "Required module path 'apex.normalization' present",
        "Required module path 'apex.optimizers' present",
        "Required module path 'transformer_engine.pytorch' present",
        "Required module path 'transformer_engine.pytorch.attention' present",
        "Uses sys.modules for injection",
        "Has stderr print statement for injection notification",
        "sitecustomize.py is safe to import (subprocess exit code 0)",
    ]:
        check(label, False, "skipped -- file not found")


# ===========================================================================
# 3. Dry-run idempotency test
# ===========================================================================

section("3. Dry-run idempotency test")

if not os.path.isfile(PATCH_COSMOS_PY):
    check("Idempotency test (all sub-checks)", False, "patch_cosmos.py not found")
else:
    # --- Create temporary directory with mock .py files containing known CUDA patterns ---
    tmpdir = tempfile.mkdtemp(prefix="verify_patch_cosmos_")
    cosmos_root = os.path.join(tmpdir, "Cosmos")
    os.makedirs(cosmos_root)

    mock_files = {
        "device_test.py": textwrap.dedent("""\
            import torch

            def setup():
                dev = torch.device('cuda')
                model = MyModel().cuda()
                x = x.to(device='cuda')
                return dev, model, x
        """),
        "flash_test.py": textwrap.dedent("""\
            from flash_attn import flash_attn_func
            from flash_attn.ops.triton_ops import flash_attn_varlen_func

            def run_attention(q, k, v):
                return flash_attn_func(q, k, v)
        """),
        "dist_test.py": textwrap.dedent("""\
            import torch.distributed as dist

            def init_dist():
                dist.init_process_group(backend='nccl')

            def init_dist2():
                dist.init_process_group(backend="nccl", world_size=4)
        """),
        "import_test.py": textwrap.dedent("""\
            import sys
            import transformer_engine
            from apex import normalization

            def setup():
                pass
        """),
        "combined_test.py": textwrap.dedent("""\
            import torch
            import transformer_engine
            from flash_attn import flash_attn_func
            import torch.distributed as dist

            def run():
                dev = torch.device('cuda')
                dist.init_process_group(backend='nccl')
                return flash_attn_func(q, k, v)
        """),
    }

    for filename, content in mock_files.items():
        fpath = os.path.join(cosmos_root, filename)
        with open(fpath, "w", encoding="utf-8") as fh:
            fh.write(content)

    try:
        # --- First run: apply patches ---
        result1 = subprocess.run(
            [sys.executable, PATCH_COSMOS_PY, "--apply", "--cosmos-root", cosmos_root],
            capture_output=True,
            text=True,
            timeout=60,
        )

        check(
            "First patch run exits with code 0",
            result1.returncode == 0,
            f"exit code {result1.returncode}"
            + (f", stderr: {result1.stderr[:300]}" if result1.returncode != 0 else ""),
        )

        # --- Verify sentinels are present in patched files ---
        sentinel = "# PATCHED-ROCM"
        patched_files_with_sentinel: list[str] = []
        for filename in mock_files:
            fpath = os.path.join(cosmos_root, filename)
            with open(fpath, encoding="utf-8") as fh:
                patched_content = fh.read()
            if sentinel in patched_content:
                patched_files_with_sentinel.append(filename)

        check(
            "Sentinel PATCHED-ROCM present in patched files",
            len(patched_files_with_sentinel) > 0,
            f"sentinel found in: {patched_files_with_sentinel}",
        )

        # Verify specific files contain sentinels
        for test_file in ["device_test.py", "flash_test.py", "dist_test.py"]:
            fpath = os.path.join(cosmos_root, test_file)
            with open(fpath, encoding="utf-8") as fh:
                patched = fh.read()
            check(
                f"{test_file} contains PATCHED-ROCM sentinel after first run",
                sentinel in patched,
            )

        # Snapshot file contents after first run
        snapshots_after_first: dict[str, str] = {}
        for filename in mock_files:
            fpath = os.path.join(cosmos_root, filename)
            with open(fpath, encoding="utf-8") as fh:
                snapshots_after_first[filename] = fh.read()

        # --- Second run: re-apply patches (idempotency check) ---
        result2 = subprocess.run(
            [sys.executable, PATCH_COSMOS_PY, "--apply", "--cosmos-root", cosmos_root],
            capture_output=True,
            text=True,
            timeout=60,
        )

        check(
            "Second patch run exits with code 0",
            result2.returncode == 0,
            f"exit code {result2.returncode}",
        )

        # Verify second run reports 'already patched' / applies zero new patches
        combined_output2 = (result2.stdout + result2.stderr).lower()
        idempotency_keywords = [
            "no patches needed",
            "already applied",
            "0 change",
            "already patched",
            "already",
        ]
        idempotency_reported = any(kw in combined_output2 for kw in idempotency_keywords)
        check(
            "Second run reports 'already patched' / zero new patches",
            idempotency_reported,
            f"output snippet: {combined_output2[:300]}",
        )

        # Verify file contents are identical after second run (true idempotency)
        all_identical = True
        differing = []
        for filename in mock_files:
            fpath = os.path.join(cosmos_root, filename)
            with open(fpath, encoding="utf-8") as fh:
                after_second = fh.read()
            if after_second != snapshots_after_first[filename]:
                all_identical = False
                differing.append(filename)

        check(
            "File contents identical after first and second run (true idempotency)",
            all_identical,
            f"differing files: {differing}" if differing else "all files match",
        )

        # --- Verify no bare device='cuda' or device="cuda" without sentinel ---
        # After patching, every line containing device='cuda' or device="cuda"
        # must also carry the PATCHED-ROCM sentinel on the same line.
        bare_cuda_found = []
        for filename in mock_files:
            fpath = os.path.join(cosmos_root, filename)
            with open(fpath, encoding="utf-8") as fh:
                content_lines = fh.readlines()
            for lineno, line in enumerate(content_lines, 1):
                if re.search(r"""device\s*=\s*['"]cuda['"]""", line):
                    if sentinel not in line:
                        bare_cuda_found.append(f"{filename}:{lineno}: {line.rstrip()}")

        check(
            "No bare device='cuda'/device=\"cuda\" without PATCHED-ROCM sentinel",
            len(bare_cuda_found) == 0,
            f"found: {bare_cuda_found}" if bare_cuda_found else "none found",
        )

        # --- Verify no bare torch.device('cuda') without sentinel ---
        bare_torch_device_found = []
        for filename in mock_files:
            fpath = os.path.join(cosmos_root, filename)
            with open(fpath, encoding="utf-8") as fh:
                content_lines = fh.readlines()
            for lineno, line in enumerate(content_lines, 1):
                if re.search(r"""torch\.device\s*\(\s*['"]cuda['"]\s*\)""", line):
                    if sentinel not in line:
                        bare_torch_device_found.append(
                            f"{filename}:{lineno}: {line.rstrip()}"
                        )

        check(
            "No bare torch.device('cuda') without PATCHED-ROCM sentinel after patching",
            len(bare_torch_device_found) == 0,
            f"found: {bare_torch_device_found}" if bare_torch_device_found else "none found",
        )

        # --- Verify nccl backend was patched with fallback ---
        dist_fpath = os.path.join(cosmos_root, "dist_test.py")
        with open(dist_fpath, encoding="utf-8") as fh:
            dist_final = fh.read()
        nccl_patched = "gloo" in dist_final or "is_available" in dist_final
        check(
            "dist_test.py: nccl backend was replaced with fallback",
            nccl_patched,
            "expected 'gloo' or 'is_available' in patched content",
        )

        # --- Verify flash_attn imports were wrapped in try/except ---
        flash_fpath = os.path.join(cosmos_root, "flash_test.py")
        with open(flash_fpath, encoding="utf-8") as fh:
            flash_final = fh.read()
        flash_wrapped = "try:" in flash_final and "except ImportError" in flash_final
        check(
            "flash_test.py: flash_attn imports wrapped in try/except",
            flash_wrapped,
            "expected 'try:' and 'except ImportError' in patched content",
        )

        # --- Verify import redirection block was injected ---
        import_fpath = os.path.join(cosmos_root, "import_test.py")
        with open(import_fpath, encoding="utf-8") as fh:
            import_final = fh.read()
        redirect_injected = (
            "cosmos_rocm_shim" in import_final or "import-redirect" in import_final
        )
        check(
            "import_test.py: import redirection block was injected",
            redirect_injected,
            "expected 'cosmos_rocm_shim' or 'import-redirect' in patched content",
        )

        # --- Verify each PATCHED-ROCM sentinel line has a CUDA->HIP explanation ---
        # Check all patched output files: every line with PATCHED-ROCM should have
        # explanatory text after the sentinel (not just bare "# PATCHED-ROCM").
        unexplained_sentinel_lines = []
        for filename in mock_files:
            fpath = os.path.join(cosmos_root, filename)
            with open(fpath, encoding="utf-8") as fh:
                content_lines = fh.readlines()
            for lineno, line in enumerate(content_lines, 1):
                if "PATCHED-ROCM" in line:
                    # After "PATCHED-ROCM" there should be a colon and explanation
                    # e.g. "# PATCHED-ROCM: device-aware abstraction"
                    after_sentinel = line.split("PATCHED-ROCM", 1)[1]
                    # Accept ": <text>" or direct explanatory text
                    # Use \S+ (non-whitespace) not \w+ since explanation may
                    # start with punctuation like ".cuda()"
                    has_explanation = bool(
                        re.search(r"[:\-]\s*\S+", after_sentinel)
                    )
                    if not has_explanation:
                        unexplained_sentinel_lines.append(
                            f"{filename}:{lineno}: {line.rstrip()}"
                        )

        check(
            "All PATCHED-ROCM sentinel lines in output have CUDA->HIP explanations",
            len(unexplained_sentinel_lines) == 0,
            f"unexplained: {unexplained_sentinel_lines}"
            if unexplained_sentinel_lines
            else "all sentinel lines have explanations",
        )

        # --- Verify import torch idempotency: no duplicate 'import torch' lines ---
        # This checks that the idempotency fix for import torch prepend works:
        # running twice should NOT produce duplicate 'import torch' lines.
        for filename in mock_files:
            fpath = os.path.join(cosmos_root, filename)
            with open(fpath, encoding="utf-8") as fh:
                final_content = fh.read()
            import_torch_count = len(
                re.findall(r"^\s*import torch\b", final_content, re.MULTILINE)
            )
            if import_torch_count > 1:
                # Only flag if more than 1 standalone 'import torch' (not 'import torch.xxx')
                standalone = len(
                    re.findall(r"^import torch\s*(?:#.*)?$", final_content, re.MULTILINE)
                )
                check(
                    f"{filename}: no duplicate 'import torch' after idempotent runs",
                    standalone <= 1,
                    f"found {standalone} standalone 'import torch' lines",
                )

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

# ===========================================================================
# Summary
# ===========================================================================

section("Summary")
total = len(_results)
passed = sum(1 for _, p, _ in _results if p)
failed = total - passed

print(f"\n  Total checks : {total}")
print(f"  Passed       : {passed}")
print(f"  Failed       : {failed}")
print()

if _any_fail:
    print("  *** OVERALL: FAIL ***")
    print()
    print("  Failed checks:")
    for label, passed_flag, detail in _results:
        if not passed_flag:
            suffix = f"  ({detail})" if detail else ""
            print(f"    [FAIL] {label}{suffix}")
    sys.exit(1)
else:
    print("  *** OVERALL: PASS ***")
    sys.exit(0)
