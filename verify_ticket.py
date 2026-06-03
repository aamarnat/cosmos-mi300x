#!/usr/bin/env python3
"""
Verification script for the T021 ticket.

Checks every success criterion and reports pass/fail for each step.
Exits with code 0 only if ALL checks pass.
"""

import os
import re
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))

# ── Helpers ────────────────────────────────────────────────────────────────────

failures: list[str] = []
passes:   list[str] = []


def ok(msg: str) -> None:
    print(f"  ✅  {msg}")
    passes.append(msg)


def fail(msg: str) -> None:
    print(f"  ❌  {msg}")
    failures.append(msg)


# ── Step 1: generate_input_image.py exists ─────────────────────────────────────

print("\n── Step 1: Check generate_input_image.py exists ──────────────────────────")
script_path = os.path.join(BASE, "generate_input_image.py")
if os.path.isfile(script_path):
    ok("Step 1 – generate_input_image.py found at repo root")
else:
    fail(f"Step 1 – generate_input_image.py NOT found at {script_path}")

# ── Step 2: assets/README.md exists and has expected content ───────────────────

print("\n── Step 2: Check assets/README.md ────────────────────────────────────────")
readme_path = os.path.join(BASE, "assets", "README.md")
if os.path.isfile(readme_path):
    content = open(readme_path).read()
    required_phrases = [
        "ball_on_table.png",
        "1280x720",
        "RGB PNG",
        "generate_input_image.py",
    ]
    missing = [p for p in required_phrases if p not in content]
    if missing:
        fail(f"Step 2 – assets/README.md is present but missing expected phrases: {missing}")
    else:
        ok("Step 2 – assets/README.md present with all expected content")
else:
    fail(f"Step 2 – assets/README.md NOT found at {readme_path}")

# ── Step 3: Run the script and confirm exit code 0 ─────────────────────────────

print("\n── Step 3: Run generate_input_image.py ───────────────────────────────────")
script_stdout = ""
if os.path.isfile(script_path):
    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=True,
        text=True,
        cwd=BASE,
    )
    script_stdout = result.stdout
    if result.returncode == 0:
        ok(f"Step 3 – script exited with code 0")
    else:
        fail(
            f"Step 3 – script exited with code {result.returncode}\n"
            f"    stdout: {result.stdout.strip()}\n"
            f"    stderr: {result.stderr.strip()}"
        )
else:
    fail("Step 3 – skipped (generate_input_image.py not present)")

# ── Step 3b: Validate generated image (addresses reviewer feedback) ─────────────

print("\n── Step 3b: Validate generated image ─────────────────────────────────────")
img_path = os.path.join(BASE, "assets", "ball_on_table.png")
if os.path.isfile(img_path):
    try:
        from PIL import Image as _PIL_Image  # local import avoids name collision
        with _PIL_Image.open(img_path) as img:
            img_size = img.size
            img_mode = img.mode
        file_bytes = os.path.getsize(img_path)
        if img_size == (1280, 720) and img_mode == "RGB":
            ok(
                f"Step 3b – ball_on_table.png is valid 1280x720 RGB PNG "
                f"({file_bytes:,} bytes)"
            )
        else:
            fail(
                f"Step 3b – ball_on_table.png has unexpected size/mode: "
                f"{img_size} {img_mode}"
            )
    except Exception as exc:
        fail(f"Step 3b – could not open ball_on_table.png with Pillow: {exc}")
else:
    fail("Step 3b – assets/ball_on_table.png was NOT created by the script")

# ── Step 4: Validate imports (only Pillow and numpy allowed) ──────────────────

print("\n── Step 4: Validate imported packages ────────────────────────────────────")
ALLOWED_EXTERNAL = {"PIL", "numpy", "np"}  # PIL = Pillow
if os.path.isfile(script_path):
    source = open(script_path).read()
    # Match lines like:  import X, from X import Y, from X.Y import Z
    import_lines = [
        line.strip()
        for line in source.splitlines()
        if re.match(r"^\s*(import|from)\s+", line)
    ]
    # Collect top-level package names being imported
    external_imports: set[str] = set()
    stdlib_modules = {
        "os", "sys", "re", "math", "subprocess", "pathlib", "typing",
        "collections", "itertools", "functools", "io", "json", "time",
        "datetime", "abc", "copy", "random", "struct", "warnings",
        "__future__",
    }
    for line in import_lines:
        m = re.match(r"^\s*(?:from\s+(\S+)|import\s+(\S+))", line)
        if m:
            pkg = (m.group(1) or m.group(2)).split(".")[0]
            if pkg not in stdlib_modules:
                external_imports.add(pkg)

    disallowed = external_imports - ALLOWED_EXTERNAL
    if disallowed:
        fail(
            f"Step 4 – disallowed external imports found: {sorted(disallowed)}\n"
            f"    Only 'Pillow' (PIL) and 'numpy' are permitted."
        )
    else:
        ok(
            f"Step 4 – only permitted packages imported: "
            f"{sorted(external_imports)}"
        )
else:
    fail("Step 4 – skipped (generate_input_image.py not present)")

# ── Step 5: Validate output image (magic bytes, size, mode, file size) ─────────

print("\n── Step 5: Validate assets/ball_on_table.png ─────────────────────────────")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

if os.path.isfile(img_path):
    # 5a – magic bytes
    with open(img_path, "rb") as fh:
        header = fh.read(8)
    if header == PNG_MAGIC:
        ok("Step 5a – magic bytes confirm valid PNG file")
    else:
        fail(f"Step 5a – unexpected magic bytes: {header!r} (expected {PNG_MAGIC!r})")

    # 5b – file size > 0
    file_bytes = os.path.getsize(img_path)
    if file_bytes > 0:
        ok(f"Step 5b – file is non-empty ({file_bytes:,} bytes)")
    else:
        fail("Step 5b – file size is 0 bytes")

    # 5c – Pillow size and mode
    try:
        from PIL import Image as _PIL_Image2
        with _PIL_Image2.open(img_path) as img:
            pil_size = img.size
            pil_mode = img.mode
        if pil_size == (1280, 720):
            ok(f"Step 5c – img.size == (1280, 720) ✓")
        else:
            fail(f"Step 5c – img.size is {pil_size}, expected (1280, 720)")

        if pil_mode == "RGB":
            ok("Step 5d – img.mode == 'RGB' ✓")
        else:
            fail(f"Step 5d – img.mode is {pil_mode!r}, expected 'RGB'")
    except Exception as exc:
        fail(f"Step 5c/5d – Pillow could not open the image: {exc}")
else:
    fail(
        f"Step 5 – assets/ball_on_table.png does not exist at {img_path}; "
        "skipping sub-checks"
    )

# ── Step 6: Check expected stdout line ─────────────────────────────────────────

print("\n── Step 6: Check script stdout ───────────────────────────────────────────")
EXPECTED_STDOUT = "Generated assets/ball_on_table.png — (1280, 720), RGB"
if EXPECTED_STDOUT in script_stdout:
    ok(f"Step 6 – stdout contains expected line: {EXPECTED_STDOUT!r}")
else:
    actual = script_stdout.strip() or "(empty)"
    fail(
        f"Step 6 – expected stdout to contain:\n"
        f"    {EXPECTED_STDOUT!r}\n"
        f"  but got:\n"
        f"    {actual!r}"
    )

# ── Summary ────────────────────────────────────────────────────────────────────

print("\n══════════════════════════════════════════════════════════════════════════")
print(f"  Passed: {len(passes)}   Failed: {len(failures)}")
if failures:
    print("\nFailed checks:")
    for f_msg in failures:
        print(f"  • {f_msg}")
    print()
    sys.exit(1)
else:
    print("  All verification checks passed. ✅")
    print()
    sys.exit(0)
