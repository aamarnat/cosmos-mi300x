#!/usr/bin/env python3
"""Verification script for generate_input_image.py and its output."""
import ast
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(REPO_ROOT, "generate_input_image.py")
README = os.path.join(REPO_ROOT, "assets", "README.md")
OUTPUT = os.path.join(REPO_ROOT, "assets", "ball_on_table.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
ALLOWED_EXTERNAL = {"PIL", "numpy", "np"}
STDLIB = {
    "os", "sys", "io", "re", "math", "json", "pathlib", "shutil",
    "typing", "collections", "functools", "itertools", "operator",
    "abc", "copy", "dataclasses", "enum", "hashlib", "struct",
    "argparse", "logging", "unittest", "textwrap", "string",
    "subprocess", "tempfile", "glob", "fnmatch", "stat",
    "datetime", "time", "calendar", "random", "secrets",
    "contextlib", "warnings", "traceback", "inspect", "ast",
    "__future__", "csv", "pprint", "signal", "threading",
    "multiprocessing", "concurrent", "socket", "http", "urllib",
    "ctypes", "array", "bisect", "heapq", "numbers", "decimal",
    "fractions", "statistics", "cmath", "codecs", "locale",
    "unicodedata", "difflib", "tokenize", "keyword", "token",
    "dis", "importlib", "pkgutil", "builtins", "types",
    "weakref", "gc", "atexit", "queue", "select", "selectors",
}

results = []
captured_stdout = ""


def record(name, passed, expected=None, got=None):
    results.append((name, passed, expected, got))
    if passed:
        print(f"PASS: {name}")
    else:
        print(f"FAIL: {name} — expected {expected}, got {got}")


# 1. file_exists
record("file_exists", os.path.isfile(SCRIPT), "file to exist", "missing")

# 2. assets_readme_exists
record("assets_readme_exists", os.path.isfile(README), "file to exist", "missing")

# 3. script_runs
try:
    proc = subprocess.run(
        [sys.executable, SCRIPT],
        capture_output=True, text=True, timeout=30, cwd=REPO_ROOT,
    )
    script_ok = proc.returncode == 0
    captured_stdout = proc.stdout
    if not script_ok:
        record("script_runs", False, "exit code 0",
               f"exit code {proc.returncode}; stderr: {proc.stderr.strip()}")
    else:
        record("script_runs", True)
except subprocess.TimeoutExpired:
    record("script_runs", False, "exit code 0", "timeout after 30s")
except Exception as e:
    record("script_runs", False, "exit code 0", str(e))

# 4. imports_clean
if os.path.isfile(SCRIPT):
    with open(SCRIPT, "r") as f:
        tree = ast.parse(f.read(), filename=SCRIPT)
    externals = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                externals.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            externals.add(node.module.split(".")[0])
    bad = (externals - STDLIB) - ALLOWED_EXTERNAL
    record("imports_clean", len(bad) == 0,
           "only PIL/numpy external", f"found disallowed {bad}")
else:
    record("imports_clean", False, "script to exist", "missing")

# 5. output_exists
output_exists = os.path.isfile(OUTPUT)
record("output_exists", output_exists, "file to exist", "missing")

# 6. output_nonzero
if output_exists:
    sz = os.path.getsize(OUTPUT)
    record("output_nonzero", sz > 0, "> 0 bytes", f"{sz} bytes")
else:
    record("output_nonzero", False, "> 0 bytes", "file missing")

# 7. png_magic_bytes
if output_exists:
    with open(OUTPUT, "rb") as f:
        header = f.read(8)
    record("png_magic_bytes", header == PNG_MAGIC,
           repr(PNG_MAGIC), repr(header))
else:
    record("png_magic_bytes", False, repr(PNG_MAGIC), "file missing")

# 8. image_size  &  9. image_mode
if output_exists:
    from PIL import Image
    img = Image.open(OUTPUT)
    record("image_size", img.size == (1280, 720), "(1280, 720)", str(img.size))
    record("image_mode", img.mode == "RGB", "RGB", img.mode)
else:
    record("image_size", False, "(1280, 720)", "file missing")
    record("image_mode", False, "RGB", "file missing")

# 10. stdout_message
expected_sub = "Generated assets/ball_on_table.png"
record("stdout_message", expected_sub in captured_stdout,
       f"stdout containing '{expected_sub}'",
       repr(captured_stdout.strip()))

# Summary
passed = sum(1 for _, ok, *_ in results if ok)
failed = len(results) - passed
print(f"\nSummary: {passed}/{len(results)} passed, {failed} failed")
if failed:
    names = [name for name, ok, *_ in results if not ok]
    print("Failed checks: " + ", ".join(names))
    sys.exit(1)
