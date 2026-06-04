#!/usr/bin/env python3
"""Collect system / environment info and write outputs/system_info.json."""

import json
import platform
import subprocess
import sys
from pathlib import Path


def run(cmd, default="N/A"):
    """Run a shell command; return stripped stdout or *default* on any error."""
    try:
        return (
            subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return default


def main():
    import importlib.metadata

    import torch

    # ── Step 3a — Capture the canonical PyTorch version ONCE ────────────
    # torch.version.__version__ and torch.__version__ are the same object;
    # we use torch.__version__ because it is the public API that exists in
    # every PyTorch release (torch.version.version was added later and may
    # not be present in all builds).
    pytorch_version = torch.__version__  # e.g. "2.11.0+cpu"

    # ── GPU ──────────────────────────────────────────────────────────────
    gpu_available = torch.cuda.is_available()
    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram = round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 1
        )
        gpu_count = torch.cuda.device_count()
    else:
        gpu_name = "N/A"
        gpu_vram = "N/A"
        gpu_count = 0

    # ── ROCm ─────────────────────────────────────────────────────────────
    hip_version_raw = getattr(torch.version, "hip", None)
    hip_version = hip_version_raw if hip_version_raw is not None else "N/A"

    rocm_version_path = Path("/opt/rocm/.info/version")
    if rocm_version_path.exists():
        try:
            rocm_version = rocm_version_path.read_text().strip()
        except Exception:
            rocm_version = "N/A"
    else:
        rocm_version = run(
            "rocminfo 2>/dev/null | grep -m1 'ROCm Runtime' | awk '{print $NF}'"
        )

    driver_version = run(
        "rocm-smi --showdriverversion "
        "| grep -oP 'Driver version:\\s*\\K\\S+'"
    )
    amdgpu_version = run(
        "modinfo amdgpu 2>/dev/null | grep -m1 '^version:' | awk '{print $2}'"
    )

    # ── PyTorch ──────────────────────────────────────────────────────────
    cuda_version = getattr(torch.version, "cuda", None)

    # ── Packages ─────────────────────────────────────────────────────────
    pkg_names = [
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "huggingface-hub",
        "numpy",
        "imageio",
        "Pillow",
        "einops",
    ]
    packages = {"python": sys.version}
    for p in pkg_names:
        try:
            packages[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            packages[p] = "N/A"
        except Exception:
            packages[p] = "N/A"

    # ── Hardware ─────────────────────────────────────────────────────────
    cpu_model = "N/A"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass

    ram_gb = 0.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    mem_kb = int(line.split()[1])
                    ram_gb = round(mem_kb / 1024 / 1024, 1)
                    break
    except Exception:
        pass

    # ── Anomaly detection ────────────────────────────────────────────────
    anomalies: list[str] = []

    # Check: GPU not detected
    if gpu_count == 0 or gpu_name == "N/A":
        anomalies.append(
            f"GPU not detected (count={gpu_count}, name={gpu_name}). "
            f"The cosmos section references 'sdpa (torch SDPA → AMD CK kernels)' "
            f"which implies GPU/ROCm execution, but no GPU is visible to PyTorch in "
            f"this environment. This is expected when collecting system info outside "
            f"the ROCm Docker container."
        )

    # Check A — CPU-only PyTorch
    if not gpu_available:
        anomalies.append(
            f"PyTorch is a CPU-only build ({pytorch_version}) but the target workload "
            f"is a 14.4B-parameter GPU model (nvidia/Cosmos-Predict2.5-14B). "
            f"Inference will fail or fall back to CPU, which is impractical for a model of this size."
        )

    # Check B — Missing critical packages
    for pkg in ["diffusers", "transformers", "accelerate"]:
        if packages.get(pkg) == "N/A":
            anomalies.append(
                f"Critical package '{pkg}' is not installed. "
                f"The Cosmos inference pipeline requires it."
            )

    # Check C — ROCm/HIP mismatch or absence
    if hip_version == "N/A" and gpu_available:
        anomalies.append(
            "HIP version is not available even though a GPU is detected. "
            "This may indicate a non-ROCm PyTorch build on an AMD system."
        )
    if (
        rocm_version != "N/A"
        and hip_version != "N/A"
        and hip_version is not None
    ):
        rocm_major = rocm_version.split(".")[0] if rocm_version else ""
        hip_major = hip_version.split(".")[0] if hip_version else ""
        if rocm_major and hip_major and rocm_major != hip_major:
            anomalies.append(
                f"ROCm major version ({rocm_version}) does not match HIP major version "
                f"({hip_version}). This may indicate a driver/toolkit mismatch."
            )

    # Check D — Low RAM for a 14B model
    if 0 < ram_gb < 32:
        anomalies.append(
            f"System RAM ({ram_gb} GB) may be insufficient for loading "
            f"a 14.4B-parameter model even in half precision."
        )

    # Check D — Missing amdgpu driver info when ROCm is expected
    if rocm_version != "N/A" and amdgpu_version == "N/A":
        anomalies.append(
            "ROCm installation detected but amdgpu kernel module version could not be read. "
            "The amdgpu driver may not be loaded or modinfo may not be available."
        )

    # Check D — GPU detected but count is 0 (shouldn't happen, but defensive)
    if gpu_count == 0 and gpu_available:
        anomalies.append(
            "torch.cuda.is_available() is True but device_count() is 0. "
            "This is an unexpected state."
        )

    # ── Defensive assertion: every anomaly must end with sentence punctuation ──
    for i, msg in enumerate(anomalies):
        if not msg.rstrip().endswith((".", "!", "?")):
            raise ValueError(
                f"Anomaly #{i} does not end with sentence-ending punctuation: "
                f"{msg!r}"
            )

    # ── Assemble output ─────────────────────────────────────────────────
    info = {
        "command": "python scripts/collect_system_info.py",
        "gpu": {
            "name": gpu_name,
            "total_vram_gb": gpu_vram,
            "count": gpu_count,
        },
        "rocm": {
            "hip_version": hip_version_raw,  # None when not available (matches torch API)
            "rocm_version": rocm_version,
            "driver_version": driver_version,
            "amdgpu_version": amdgpu_version,
        },
        "pytorch": {
            "version": pytorch_version,
            "hip_version": hip_version_raw,  # None when not available
            "cuda_version": cuda_version,  # None when not available
        },
        "packages": packages,
        "hardware": {
            "cpu_model": cpu_model,
            "ram_gb": ram_gb,
            "os": platform.platform(),
            "kernel": run("uname -r"),
        },
        "cosmos": {
            "model_id": "nvidia/Cosmos-Predict2.5-14B",
            "params_billions": 14.4,
            "attention_implementation": "sdpa (torch SDPA → AMD CK kernels)",
            "precision_modes_tested": ["bf16", "fp16"],
        },
        "anomalies": anomalies,
    }

    Path("outputs").mkdir(exist_ok=True)
    out = Path("outputs/system_info.json")
    out.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(f"System info saved to outputs/system_info.json")


if __name__ == "__main__":
    main()
