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
    # Check 4 – GPU name, VRAM, driver version
    # ------------------------------------------------------------------
    try:
        import torch as _torch  # noqa: PLC0415

        if not _torch.cuda.is_available():
            raise RuntimeError("no CUDA/ROCm device visible")

        props = _torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gb = round(props.total_memory / 1024 ** 3, 1)

        driver_version = "unknown"
        try:
            smi_out = subprocess.check_output(
                ["rocm-smi", "--showdriverversion"],
                text=True,
                stderr=subprocess.STDOUT,
            )
            dm = re.search(r"Driver version:\s*(\S+)", smi_out, re.IGNORECASE)
            if dm:
                driver_version = dm.group(1)
            else:
                dm = re.search(r"(\d[\d.]+)", smi_out)
                if dm:
                    driver_version = dm.group(1)
        except Exception:
            pass

        record(
            "GPU info",
            True,
            f"{gpu_name}, {vram_gb} GB, driver: {driver_version}",
        )
    except Exception as exc:
        record("GPU info", False, str(exc))

    # ------------------------------------------------------------------
    # Check 5 – torch.cuda.is_available()
    # ------------------------------------------------------------------
    try:
        import torch as _torch  # noqa: PLC0415, F811

        cuda_available = _torch.cuda.is_available()
    except ImportError:
        cuda_available = False

    record("torch.cuda.is_available()", cuda_available, str(cuda_available))

    # ------------------------------------------------------------------
    # Check 6 – GPU compute sanity (1 GB tensor + matmul)
    # ------------------------------------------------------------------
    try:
        import torch as _torch  # noqa: PLC0415, F811

        if not _torch.cuda.is_available():
            record("GPU compute sanity", False, "torch.cuda.is_available() is False — skipped")
        else:
            try:
                # Allocate a 1 GB tensor: 256 * 1024 * 1024 * 4 bytes = 1 GB
                big = _torch.empty(256, 1024, 1024, dtype=_torch.float32, device="cuda")

                # Two smaller square matrices for matmul
                a = _torch.rand(1024, 1024, dtype=_torch.float32, device="cuda")
                b = _torch.rand(1024, 1024, dtype=_torch.float32, device="cuda")
                c = _torch.matmul(a, b)

                finite = _torch.isfinite(c).all().item()

                del big, a, b, c
                _torch.cuda.empty_cache()

                record("GPU compute sanity", finite,
                       "1 GB alloc + matmul finite" if finite else "matmul produced non-finite values")
            except Exception as exc:
                record("GPU compute sanity", False, str(exc))
    except ImportError:
        record("GPU compute sanity", False, "torch not installed")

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
