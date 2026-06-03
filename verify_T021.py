#!/usr/bin/env python3
"""
T021 Verification Script
Checks all success criteria for the ticket.
Run from the repo root:  python verify_T021.py
"""
import os
import re
import sys
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))
failures = []
passes = []


def ok(msg):
    passes.append(msg)
    print(f"[PASS] {msg}")


def fail(msg):
    failures.append(msg)
    print(f"[FAIL] {msg}", file=sys.stderr)


# ── Step 1: generate_input_image.py exists at repo root ─────────────────────
p = os.path.join(BASE, "generate_input_image.py")
if os.path.isfile(p):
    ok(f"Step 1 – generate_input_image.py exists ({os.path.getsize(p)} bytes)")
else:
    fail("Step 1 – generate_input_image.py NOT found at repo root")

# ── Step 2: assets/README.md exists with expected content ───────────────────
readme = os.path.join(BASE, "assets", "README.md")
if os.path.isfile(readme):
    content = open(readme).read()
    expected_fragments = ["ball_on_table.png", "1280x720", "RGB PNG", "generate_input_image.py"]
    missing = [f for f in expected_fragments if f not in content]
    if missing:
        fail(f"Step 2 – assets/README.md is missing expected fragments: {missing}")
    else:
        ok("Step 2 – assets/README.md present with all expected content")
else:
    fail("Step 2 – assets/README.md NOT found")

# ── Step 3: Run the script, confirm exit code 0 ─────────────────────────────
result = subprocess.run(
    [sys.executable, os.path.join(BASE, "generate_input_image.py")],
    capture_output=True,
    text=True,
    cwd=BASE,
)
print(f"[INFO] Step 3 – Script exit code: {result.returncode}")
print(f"[INFO] Step 3 – Script stdout: {result.stdout.strip()!r}")
if result.stderr.strip():
    print(f"[INFO] Step 3 – Script stderr: {result.stderr.strip()!r}", file=sys.stderr)

if result.returncode == 0:
    ok("Step 3 – Script exited with code 0")
else:
    fail(f"Step 3 – Script exited with non-zero code {result.returncode}; stderr={result.stderr.strip()!r}")

# ── Step 4: Validate imports (only Pillow + numpy allowed) ──────────────────
if os.path.isfile(p):
    src = open(p).read()
    import_lines = [l.strip() for l in src.splitlines()
                    if re.match(r'^(import|from)\s+', l.strip())]
    STDLIB = {
        "os", "sys", "re", "math", "pathlib", "io", "struct", "collections",
        "itertools", "functools", "typing", "abc", "copy", "json", "time",
        "datetime", "random", "string", "subprocess", "shutil", "glob",
        "argparse", "logging", "warnings", "traceback", "inspect", "textwrap",
        "hashlib", "base64", "unittest", "contextlib", "dataclasses", "enum",
        "types", "weakref", "gc", "platform", "socket", "threading",
        "multiprocessing", "queue", "heapq", "bisect", "array", "decimal",
        "fractions", "statistics", "csv", "configparser", "pprint", "ast",
    }
    ALLOWED_EXTERNAL = {"numpy", "PIL"}
    bad = []
    for line in import_lines:
        m = re.match(r'^(?:import|from)\s+(\w+)', line)
        if m:
            pkg = m.group(1)
            if pkg not in STDLIB and pkg not in ALLOWED_EXTERNAL:
                bad.append(line)

    print(f"[INFO] Step 4 – Import lines: {import_lines}")
    if bad:
        fail(f"Step 4 – Disallowed external imports found: {bad}")
    else:
        ok("Step 4 – Only Pillow (PIL) and numpy imported (plus stdlib)")

# ── Step 5: Validate output image ───────────────────────────────────────────
png_path = os.path.join(BASE, "assets", "ball_on_table.png")
if os.path.isfile(png_path):
    fsize = os.path.getsize(png_path)

    # 5a: non-empty
    if fsize > 0:
        ok(f"Step 5a – assets/ball_on_table.png is non-empty ({fsize} bytes)")
    else:
        fail("Step 5a – assets/ball_on_table.png is 0 bytes")

    # 5b: PNG magic bytes
    with open(png_path, "rb") as fh:
        magic = fh.read(8)
    expected_magic = b'\x89PNG\r\n\x1a\n'
    if magic == expected_magic:
        ok(f"Step 5b – PNG magic bytes correct ({magic!r})")
    else:
        fail(f"Step 5b – Bad magic bytes: {magic!r} (expected {expected_magic!r})")

    # 5c + 5d: Pillow open, size, mode
    from PIL import Image
    img = Image.open(png_path)

    if img.size == (1280, 720):
        ok(f"Step 5c – img.size == {img.size}")
    else:
        fail(f"Step 5c – Wrong size: {img.size} (expected (1280, 720))")

    if img.mode == "RGB":
        ok(f"Step 5d – img.mode == '{img.mode}'")
    else:
        fail(f"Step 5d – Wrong mode: '{img.mode}' (expected 'RGB')")
else:
    fail("Step 5 – assets/ball_on_table.png NOT found")

# ── Step 6: stdout contains expected assertion line ─────────────────────────
expected_stdout = "Generated assets/ball_on_table.png — (1280, 720), RGB"
actual_stdout = result.stdout.strip() if "result" in dir() else ""
if expected_stdout in actual_stdout:
    ok(f"Step 6 – stdout contains expected line: {expected_stdout!r}")
else:
    fail(
        f"Step 6 – stdout does NOT contain expected line.\n"
        f"  Expected: {expected_stdout!r}\n"
        f"  Actual:   {actual_stdout!r}"
    )

# ── Summary ─────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print(f"  Passed: {len(passes)}")
print(f"  Failed: {len(failures)}")
print("=" * 60)
if failures:
    print("\nFAILURES:")
    for f in failures:
        print(f"  ✗ {f}")
    sys.exit(1)
else:
    print("\n✓ All verification checks passed!")
    sys.exit(0)
