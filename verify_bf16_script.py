#!/usr/bin/env python3
"""Programmatic verification of run_inference_bf16.py (read-only)."""

import argparse
import subprocess
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify run_inference_bf16.py")
    ap.add_argument("--target", required=True, help="Path to the script under test")
    opts = ap.parse_args()

    target = opts.target

    # Read source text once
    with open(target, "r") as fh:
        source = fh.read()
    lines = source.splitlines()

    passed = 0
    failed = 0

    def check(name: str, ok: bool, reason: str = "") -> None:
        nonlocal passed, failed
        if ok:
            print(f"[PASS] {name}")
            passed += 1
        else:
            print(f"[FAIL] {name}: {reason}")
            failed += 1

    # ── Subprocess checks ────────────────────────────────────────────────

    # 1. syntax
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", target],
        capture_output=True, text=True,
    )
    check("syntax", result.returncode == 0,
          result.stderr.strip() if result.returncode else "")

    # 2. lint (non-fatal, always PASS — warnings printed for info only)
    lint = subprocess.run(
        ["flake8", target, "--max-line-length=120"],
        capture_output=True, text=True,
    )
    if lint.stdout.strip():
        for ln in lint.stdout.strip().splitlines():
            print(f"  [lint] {ln}")
    check("lint", True)

    # 3. dry_run_help
    help_result = subprocess.run(
        [sys.executable, target, "--help"],
        capture_output=True, text=True,
    )
    help_ok = (
        help_result.returncode == 0
        and "--model-path" in help_result.stdout
        and "--input" in help_result.stdout
        and "--output" in help_result.stdout
    )
    missing = [a for a in ("--model-path", "--input", "--output")
               if a not in help_result.stdout] if help_result.returncode == 0 else []
    reason = (
        help_result.stderr.strip() if help_result.returncode != 0
        else f"missing in --help output: {missing}" if missing else ""
    )
    check("dry_run_help", help_ok, reason)

    # ── Source-text checks ───────────────────────────────────────────────

    # 4. no_fp16
    check("no_fp16", "torch.float16" not in source,
          "torch.float16 found in source")

    # 5. has_bf16
    bf16_count = source.count("torch.bfloat16")
    check("has_bf16", bf16_count >= 1,
          f"torch.bfloat16 appears {bf16_count} time(s), need >=1")

    # 6. default_outputs
    has_mp4 = "output_bf16.mp4" in source
    has_json = "timing_bf16.json" in source
    check("default_outputs", has_mp4 and has_json,
          f"output_bf16.mp4={'found' if has_mp4 else 'MISSING'}, "
          f"timing_bf16.json={'found' if has_json else 'MISSING'}")

    # 7. bf16_guard
    check("bf16_guard",
          "assert torch.cuda.is_bf16_supported()" in source,
          "assert torch.cuda.is_bf16_supported() not found")

    # 8. info_banner
    check("info_banner",
          "[INFO] Running in BF16 mode" in source,
          "'[INFO] Running in BF16 mode' not found")

    # 9. hip_import
    check("hip_import",
          "import hip_compat" in source,
          "'import hip_compat' not found")

    # 10. perf_counter
    perf_count = source.count("time.perf_counter()")
    check("perf_counter", perf_count >= 2,
          f"found {perf_count} occurrence(s), need >=2")

    # 11. gpu_sync
    sync_count = source.count("torch.cuda.synchronize()")
    check("gpu_sync", sync_count >= 2,
          f"found {sync_count} occurrence(s), need >=2")

    # 12. no_hardcoded_paths
    hardcoded = [p for p in ("/home/", "/mnt/", "/opt/") if p in source]
    check("no_hardcoded_paths", len(hardcoded) == 0,
          f"found hardcoded paths: {hardcoded}")

    # 13. cli_args
    cli_present = all(a in source for a in ("--model-path", "--input", "--output"))
    cli_missing = [a for a in ("--model-path", "--input", "--output")
                   if a not in source]
    check("cli_args", cli_present,
          f"missing in source: {cli_missing}")

    # 14. line_limit
    check("line_limit", len(lines) <= 150,
          f"file has {len(lines)} lines (limit 150)")

    # ── Summary ──────────────────────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 50}")
    print(f"{passed}/{total} checks passed")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
