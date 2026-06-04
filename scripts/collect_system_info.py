#!/usr/bin/env python3
"""Collect system / environment info and write outputs/system_info.json."""

import json, platform, subprocess, sys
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

    # ── GPU ──────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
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
    if Path("/opt/rocm/.info/version").exists():
        rocm_version = run("cat /opt/rocm/.info/version")
    else:
        rocm_version = run(
            "rocminfo | grep -m1 'ROCm Runtime' | awk '{print $NF}'"
        )

    driver_version = run(
        "rocm-smi --showdriverversion "
        "| grep -oP 'Driver version:\\s*\\K\\S+'"
    )
    amdgpu_version = run(
        "modinfo amdgpu | grep -m1 '^version:' | awk '{print $2}'"
    )

    # ── PyTorch versions ─────────────────────────────────────────────────
    pytorch_version = torch.version.__version__
    hip_version = getattr(torch.version, "hip", None)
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
        except Exception:
            packages[p] = "N/A"

    # ── Hardware ─────────────────────────────────────────────────────────
    cpu_model = run(
        "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"
    ).strip()
    mem_kb = int(
        run("grep MemTotal /proc/meminfo | awk '{print $2}'", default="0")
    )
    ram_gb = round(mem_kb / 1024 / 1024, 1)

    # ── Anomaly detection ────────────────────────────────────────────────
    anomalies = []

    # GPU-not-detected anomaly: gpu.count == 0 but cosmos references GPU/ROCm
    if gpu_count == 0:
        anomalies.append(
            f"GPU not detected (count=0, name={gpu_name}). "
            "The cosmos section references 'sdpa (torch SDPA → AMD CK "
            "kernels)' which implies GPU/ROCm execution, but no GPU is "
            "visible to PyTorch in this environment. This is expected when "
            "collecting system info outside the ROCm Docker container."
        )

    # CPU-only PyTorch anomaly
    if not torch.cuda.is_available():
        anomalies.append(
            f"PyTorch is a CPU-only build ({pytorch_version}) but the target "
            "workload is a 14.4B-parameter GPU model "
            "(nvidia/Cosmos-Predict2.5-14B). Inference will fail or fall back "
            "to CPU, which is impractical for a model of this size."
        )

    # Flag missing critical packages
    critical_packages = ["torch", "numpy", "Pillow"]
    for pkg in critical_packages:
        if packages.get(pkg) == "N/A":
            anomalies.append(
                f"Critical package '{pkg}' is not installed. "
                "This is required for the inference pipeline to function."
            )

    # Flag ROCm version mismatches
    if (
        rocm_version != "N/A"
        and hip_version is not None
        and rocm_version not in hip_version
    ):
        anomalies.append(
            f"ROCm version ({rocm_version}) does not appear to match the "
            f"HIP version reported by PyTorch ({hip_version}). "
            "This may indicate a driver/toolkit mismatch."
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
            "hip_version": hip_version,
            "rocm_version": rocm_version,
            "driver_version": driver_version,
            "amdgpu_version": amdgpu_version,
        },
        "pytorch": {
            "version": pytorch_version,
            "hip_version": hip_version,
            "cuda_version": cuda_version,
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
            "attention_implementation": (
                "sdpa (torch SDPA → AMD CK kernels)"
            ),
            "precision_modes_tested": ["bf16", "fp16"],
        },
        "anomalies": anomalies,
    }

    Path("outputs").mkdir(exist_ok=True)
    out = Path("outputs/system_info.json")
    out.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(f"\n✅ Saved to {out}")


if __name__ == "__main__":
    main()
