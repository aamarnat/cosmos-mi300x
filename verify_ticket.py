#!/usr/bin/env python3
"""
Verification script for T021.

Part A: Validates generate_input_image.py and its output.
Part B: Enforces five team rules against any pipeline scripts in the repo.

Exit 0 if all non-skipped checks pass, 1 otherwise.
"""

import ast
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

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
    "zlib", "gzip", "bz2", "lzma", "zipfile", "tarfile",
    "configparser", "tomllib", "netrc", "plistlib",
    "platform", "sysconfig", "site", "code", "codeop",
    "compileall", "py_compile", "pdb", "profile", "pstats",
    "timeit", "cProfile", "trace", "tracemalloc",
    "distutils", "venv", "ensurepip", "zipimport",
    "pickle", "shelve", "dbm", "sqlite3",
    "xml", "html", "email", "mailbox",
    "mimetypes", "base64", "binascii", "quopri", "uu",
    "ssl", "socketserver", "xmlrpc", "ipaddress",
    "smtplib", "poplib", "imaplib", "ftplib", "nntplib",
    "telnetlib", "uuid", "cgi", "cgitb", "wsgiref",
    "posixpath", "ntpath", "linecache", "reprlib",
    "rlcompleter", "readline", "tty", "termios", "curses",
    "getpass", "getopt", "fileinput", "filecmp",
    "resource", "syslog", "aifc", "sunau", "wave",
    "chunk", "colorsys", "imghdr", "sndhdr",
    "turtle", "cmd", "shlex", "sched",
    "typing_extensions", "_thread", "errno", "faulthandler",
    "posix", "nt", "msvcrt", "winreg", "winsound",
    "mmap", "contextvars", "runpy",
}

_PIPELINE_KEYWORDS = ("pipeline", "inference", "generate_video", "denoise",
                       "diffusion")
_SKIP_FILES = {"generate_input_image.py", "verify_ticket.py"}

PART_B_CHECKS = [
    "pipeline_stage_timing",
    "output_validation",
    "precision_modes_same_script",
    "gpu_memory_reporting",
    "video_output_format",
]

# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

# Each entry: (status, name, detail)  where status is PASS / FAIL / SKIP
results: list = []


def pass_(name: str) -> None:
    results.append(("PASS", name, ""))
    print(f"PASS: {name}")


def fail_(name: str, expected: str, got: str) -> None:
    results.append(("FAIL", name, f"expected {expected}, got {got}"))
    print(f"FAIL: {name} — expected {expected}, got {got}")


def skip_(name: str, reason: str) -> None:
    results.append(("SKIP", name, reason))
    print(f"SKIP: {name} — {reason}")


# ===================================================================
# Part A — Input image generation checks
# ===================================================================

def run_part_a() -> None:
    global captured_stdout
    captured_stdout = ""

    # 1. file_exists
    if os.path.isfile(SCRIPT):
        pass_("file_exists")
    else:
        fail_("file_exists", "file to exist", "missing")

    # 2. assets_readme_exists
    if os.path.isfile(README):
        pass_("assets_readme_exists")
    else:
        fail_("assets_readme_exists", "file to exist", "missing")

    # 3. script_runs
    script_ok = False
    if os.path.isfile(SCRIPT):
        try:
            proc = subprocess.run(
                [sys.executable, SCRIPT],
                capture_output=True, text=True, timeout=30, cwd=REPO_ROOT,
            )
            captured_stdout = proc.stdout
            if proc.returncode == 0:
                pass_("script_runs")
                script_ok = True
            else:
                fail_("script_runs", "exit code 0",
                      f"exit code {proc.returncode}; "
                      f"stderr: {proc.stderr.strip()[:300]}")
        except subprocess.TimeoutExpired:
            fail_("script_runs", "exit code 0", "timeout after 30s")
        except Exception as exc:
            fail_("script_runs", "exit code 0", str(exc))
    else:
        fail_("script_runs", "exit code 0",
              "script missing — cannot run")

    # 4. imports_clean
    if os.path.isfile(SCRIPT):
        try:
            with open(SCRIPT, "r", encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=SCRIPT)
            externals: set = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        externals.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    externals.add(node.module.split(".")[0])
            bad = (externals - STDLIB) - ALLOWED_EXTERNAL
            if len(bad) == 0:
                pass_("imports_clean")
            else:
                fail_("imports_clean", "only PIL/numpy external",
                      f"found disallowed {sorted(bad)}")
        except Exception as exc:
            fail_("imports_clean", "parseable imports", str(exc))
    else:
        fail_("imports_clean", "script to exist", "missing")

    # 5. output_exists
    output_exists = os.path.isfile(OUTPUT)
    if output_exists:
        pass_("output_exists")
    else:
        fail_("output_exists", "file to exist", "missing")

    # 6. output_nonzero
    if output_exists:
        sz = os.path.getsize(OUTPUT)
        if sz > 0:
            pass_("output_nonzero")
        else:
            fail_("output_nonzero", "> 0 bytes", f"{sz} bytes")
    else:
        fail_("output_nonzero", "> 0 bytes", "file missing")

    # 7. png_magic_bytes
    if output_exists:
        with open(OUTPUT, "rb") as fh:
            header = fh.read(8)
        if header == PNG_MAGIC:
            pass_("png_magic_bytes")
        else:
            fail_("png_magic_bytes", repr(PNG_MAGIC), repr(header))
    else:
        fail_("png_magic_bytes", repr(PNG_MAGIC), "file missing")

    # 8. image_size  &  9. image_mode
    if output_exists:
        try:
            from PIL import Image
            img = Image.open(OUTPUT)
            if img.size == (1280, 720):
                pass_("image_size")
            else:
                fail_("image_size", "(1280, 720)", str(img.size))
            if img.mode == "RGB":
                pass_("image_mode")
            else:
                fail_("image_mode", "RGB", img.mode)
        except ImportError:
            fail_("image_size", "Pillow importable", "ImportError")
            fail_("image_mode", "Pillow importable", "ImportError")
    else:
        fail_("image_size", "(1280, 720)", "file missing")
        fail_("image_mode", "RGB", "file missing")

    # 10. stdout_message
    expected_sub = "Generated assets/ball_on_table.png"
    if expected_sub in captured_stdout:
        pass_("stdout_message")
    else:
        fail_("stdout_message",
              f"stdout containing '{expected_sub}'",
              repr(captured_stdout.strip()[:300]))


# ===================================================================
# Part B — Team rule compliance checks
# ===================================================================

def _is_pipeline_script(filename: str) -> bool:
    """Return True if *filename* looks like a pipeline script."""
    if filename in _SKIP_FILES:
        return False
    if not filename.endswith(".py"):
        return False
    lower = filename.lower()
    return any(kw in lower for kw in _PIPELINE_KEYWORDS)


def _find_pipeline_scripts() -> list:
    """Return sorted paths to pipeline scripts at repo root."""
    scripts = []
    try:
        for entry in os.listdir(REPO_ROOT):
            if _is_pipeline_script(entry):
                scripts.append(os.path.join(REPO_ROOT, entry))
    except OSError:
        pass
    return sorted(scripts)


def check_pipeline_stage_timing(source: str, basename: str) -> None:
    """Check 11: pipeline_stage_timing.

    Verify the source contains calls to perf_counter() surrounding each
    of the four stages: load, preprocess, denoise, postprocess.
    At minimum perf_counter must appear >= 8 times (start + end for 4 stages).
    """
    name = "pipeline_stage_timing"
    count = source.count("perf_counter")
    stages_present = []
    for stage in ("load", "preprocess", "denoise", "postprocess"):
        if stage.lower() in source.lower():
            stages_present.append(stage)

    detail = (f"searched {basename}; "
              f"perf_counter appears {count} time(s); "
              f"stage names found: {stages_present}")
    print(f"       [detail] {detail}")

    if count >= 8:
        pass_(name)
    else:
        fail_(name,
              "perf_counter >= 8 occurrences (start+end for 4 stages)",
              f"{count} occurrences. {detail}")


def check_output_validation(source: str, basename: str) -> None:
    """Check 12: output_validation.

    The pipeline script must contain validation logic that checks:
      (a) frame count / length
      (b) resolution / size
      (c) file integrity / file exists
    """
    name = "output_validation"
    lower = source.lower()

    has_frame = any(kw in lower for kw in (
        "frame_count", "num_frames", "n_frames", "len(frames",
        "len(video", "frame count", "nframes", "total_frames",
        "frames)", ".shape[0]",
    ))
    has_resolution = any(kw in lower for kw in (
        "resolution", "width", "height", ".size", ".shape",
        "1280", "720", "frame_size", "img_size",
    ))
    has_integrity = any(kw in lower for kw in (
        "os.path.exists", "os.path.isfile", "file_exists",
        "path.exists", "integrity", "getsize", "os.path.getsize",
        "open(", "isfile",
    ))

    found = []
    missing = []
    if has_frame:
        found.append("frame-count")
    else:
        missing.append("frame-count check")
    if has_resolution:
        found.append("resolution")
    else:
        missing.append("resolution check")
    if has_integrity:
        found.append("file-integrity")
    else:
        missing.append("file-integrity check")

    detail = f"searched {basename}; found: {found}; missing: {missing}"
    print(f"       [detail] {detail}")

    if len(found) >= 3:
        pass_(name)
    else:
        fail_(name,
              "all 3 validation types (frame-count, resolution, file-integrity)",
              f"{len(found)}/3 present. {detail}")


def check_precision_modes(source: str, basename: str) -> None:
    """Check 13: precision_modes_same_script.

    The pipeline script must reference both FP16 and BF16 in the same file.
    """
    name = "precision_modes_same_script"
    lower = source.lower()

    has_fp16 = ("float16" in lower) or ("fp16" in lower)
    has_bf16 = ("bfloat16" in lower) or ("bf16" in lower)

    detail = (f"searched {basename}; "
              f"float16/fp16 present: {has_fp16}; "
              f"bfloat16/bf16 present: {has_bf16}")
    print(f"       [detail] {detail}")

    if has_fp16 and has_bf16:
        pass_(name)
    else:
        missing_items = []
        if not has_fp16:
            missing_items.append("float16/fp16")
        if not has_bf16:
            missing_items.append("bfloat16/bf16")
        fail_(name,
              "both FP16 and BF16 references in same file",
              f"missing {missing_items}. {detail}")


def check_gpu_memory_reporting(source: str, basename: str) -> None:
    """Check 14: gpu_memory_reporting.

    The pipeline script must report both peak and average GPU memory usage
    per pipeline stage.
    """
    name = "gpu_memory_reporting"
    lower = source.lower()

    has_peak = (
        "max_memory_allocated" in source
        or "memory_stats" in source
        or "peak" in lower
    )
    has_average = any(kw in lower for kw in ("average", "avg", "mean"))
    has_memory_ctx = any(kw in lower for kw in (
        "memory", "mem_", "gpu_mem", "vram",
    ))

    detail = (f"searched {basename}; "
              f"peak-memory indicator: {has_peak}; "
              f"average-memory indicator: {has_average}; "
              f"memory context keywords: {has_memory_ctx}")
    print(f"       [detail] {detail}")

    if has_peak and has_average and has_memory_ctx:
        pass_(name)
    else:
        missing_items = []
        if not has_peak:
            missing_items.append("peak memory reporting (max_memory_allocated/memory_stats/peak)")
        if not has_average:
            missing_items.append("average memory reporting (average/avg/mean)")
        if not has_memory_ctx:
            missing_items.append("memory-related context keywords")
        fail_(name,
              "peak + average GPU memory reporting per stage",
              f"missing: {missing_items}. {detail}")


def check_video_output_format(source: str, basename: str) -> None:
    """Check 15: video_output_format.

    The pipeline script must save video output in MP4 or WebM format.
    Also verify any existing output video files use MP4 or WebM extensions.
    """
    name = "video_output_format"
    lower = source.lower()

    has_mp4 = ".mp4" in lower
    has_webm = ".webm" in lower
    has_format_ref = has_mp4 or has_webm

    # Check for disallowed video files in output/ or assets/
    bad_files = []
    for check_dir_name in ("output", "assets"):
        dirpath = os.path.join(REPO_ROOT, check_dir_name)
        if os.path.isdir(dirpath):
            for fname in os.listdir(dirpath):
                _, ext = os.path.splitext(fname.lower())
                if ext in (".avi", ".mov", ".mkv", ".wmv", ".flv", ".gif"):
                    bad_files.append(os.path.join(check_dir_name, fname))

    detail = (f"searched {basename}; "
              f".mp4 reference: {has_mp4}; .webm reference: {has_webm}; "
              f"non-mp4/webm video files: {bad_files if bad_files else 'none'}")
    print(f"       [detail] {detail}")

    if bad_files:
        fail_(name,
              "only MP4/WebM video outputs",
              f"found disallowed video files: {bad_files}. {detail}")
    elif has_format_ref:
        pass_(name)
    else:
        fail_(name,
              ".mp4 or .webm reference in source",
              f"neither found. {detail}")


def run_part_b() -> None:
    """Run all Part B checks."""
    scripts = _find_pipeline_scripts()

    if not scripts:
        for check_name in PART_B_CHECKS:
            skip_(check_name, "no pipeline scripts found in repo yet")
        return

    # For each pipeline script, run all five checks.
    # If there are multiple scripts we run checks per script.
    for script_path in scripts:
        basename = os.path.basename(script_path)
        print(f"\n--- Checking pipeline script: {basename} ---")
        try:
            with open(script_path, "r", encoding="utf-8") as fh:
                source = fh.read()
        except Exception as exc:
            for check_name in PART_B_CHECKS:
                fail_(check_name, "readable file", f"error reading {basename}: {exc}")
            continue

        check_pipeline_stage_timing(source, basename)
        check_output_validation(source, basename)
        check_precision_modes(source, basename)
        check_gpu_memory_reporting(source, basename)
        check_video_output_format(source, basename)


# ===================================================================
# Main
# ===================================================================

def main() -> int:
    print("=" * 60)
    print("Part A — Input image generation checks")
    print("=" * 60)
    run_part_a()

    print()
    print("=" * 60)
    print("Part B — Team rule compliance checks")
    print("=" * 60)
    run_part_b()

    # --- Summary ---
    passed = sum(1 for s, _, _ in results if s == "PASS")
    failed = sum(1 for s, _, _ in results if s == "FAIL")
    skipped = sum(1 for s, _, _ in results if s == "SKIP")
    total = len(results)

    print()
    print(f"Summary: {passed}/{total} passed, {failed} failed, {skipped} skipped")

    if failed:
        failed_names = [n for s, n, _ in results if s == "FAIL"]
        print("Failed checks:")
        for fn in failed_names:
            print(f"  - {fn}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
