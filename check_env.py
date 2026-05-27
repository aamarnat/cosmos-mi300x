#!/usr/bin/env python3
"""Environment sanity checks for Cosmos 2.5 MI300X benchmark."""

import os
import re
import subprocess
import sys

results: list[tuple[str, bool, str]] = []


def record(name: str, passed: bool, detail: str = "") -> None:
    tag = "[PASS]" if passed else "[FAIL]"
    print(f"{tag} {name}" + (f": {detail}" if detail else ""))
    results.append((name, passed, detail))


def main() -> None:
    # ------------------------------------------------------------------
    # Check 1 – Python version (always passes)
    # ------------------------------------------------------------------
    version_string = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    record("Python version", True, version_string)

    # ------------------------------------------------------------------
    # Check 2 – PyTorch version + HIP marker
    # ------------------------------------------------------------------
    try:
        import torch  # noqa: PLC0415

        version = torch.__version__
        hip = torch.version.hip          # None when not a ROCm build
        passed = hip is not None
        record("PyTorch + HIP", passed, f"torch {version}, HIP {hip}")
    except ImportError:
        record("PyTorch + HIP", False, "torch not installed")

    # ------------------------------------------------------------------
    # Check 3 – ROCm version
    # ------------------------------------------------------------------
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    rocm_version: str | None = None

    # Attempt 1: rocminfo
    if rocm_version is None:
        try:
            out = subprocess.check_output(
                [os.path.join(rocm_path, "bin", "rocminfo")],
                text=True,
                stderr=subprocess.STDOUT,
            )
            m = re.search(r"Runtime Version:\s+(.+)", out)
            if m:
                rocm_version = m.group(1).strip()
        except Exception:
            pass

    # Attempt 2: rocm-smi --version
    if rocm_version is None:
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--version"],
                text=True,
                stderr=subprocess.STDOUT,
            )
            m = re.search(r"(\d+\.\d+[\.\d]*)", out)
            if m:
                rocm_version = m.group(1)
        except Exception:
            pass

    record("ROCm version", rocm_version is not None, rocm_version or "not detected")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{passed}/{total} checks passed.")
    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
