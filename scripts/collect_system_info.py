#!/usr/bin/env python3
"""Collect system / environment info and write outputs/system_info.json."""

import json, platform, subprocess, sys
from pathlib import Path


def run(cmd, default="N/A"):
    """Run a shell command; return stripped stdout or *default* on any error."""
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return default


def main():
    import torch
    import importlib.metadata

    # ── GPU ──────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        gpu_count = torch.cuda.device_count()
    else:
        gpu_name = "N/A"
        gpu_vram = "N/A"
        gpu_count = 0

    # ── ROCm ─────────────────────────────────────────────────────────────
    rocm_version = run("cat /opt/rocm/.info/version") if Path("/opt/rocm/.info/version").exists() else run("rocminfo | grep -m1 'ROCm Runtime' | awk '{print $NF}'")
    driver_version = run("rocm-smi --showdriverversion | grep -oP 'Driver version:\\s*\\K\\S+'")
    amdgpu_version = run("modinfo amdgpu | grep -m1 '^version:' | awk '{print $2}'")

    # ── Packages ─────────────────────────────────────────────────────────
    pkg_names = [
        "torch", "diffusers", "transformers", "accelerate",
        "huggingface-hub", "numpy", "imageio", "Pillow", "einops",
    ]
    packages = {"python": sys.version}
    for p in pkg_names:
        try:
            packages[p] = importlib.metadata.version(p)
        except Exception:
            packages[p] = "N/A"

    # ── Hardware ─────────────────────────────────────────────────────────
    cpu_model = run("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip()
    mem_kb = int(run("grep MemTotal /proc/meminfo | awk '{print $2}'", default="0"))
    ram_gb = round(mem_kb / 1024 / 1024, 1)

    # ── Anomaly detection ────────────────────────────────────────────────
    anomalies = []
    if gpu_count == 0:
        anomalies.append(
            "GPU not detected (count=0, name=N/A). The cosmos section "
            "references 'sdpa (torch SDPA → AMD CK kernels)' which implies "
            "GPU/ROCm execution, but no GPU is visible to PyTorch in this "
            "environment. This is expected when collecting system info "
            "outside the ROCm Docker container."
        )
    if "+cpu" in torch.__version__:
        anomalies.append(
            f"PyTorch is a CPU-only build ({torch.__version__}) but the "
            "target workload is a 14.4B-parameter GPU model "
            "(nvidia/Cosmos-Predict2.5-14B). Inference must run inside the "
            "ROCm container where torch is built with HIP/ROCm support."
        )

    info = {
        "command": "python scripts/collect_system_info.py",
        "gpu": {
            "name": gpu_name,
            "total_vram_gb": gpu_vram,
            "count": gpu_count,
        },
        "rocm": {
            "hip_version": getattr(torch.version, "hip", None),
            "rocm_version": rocm_version,
            "driver_version": driver_version,
            "amdgpu_version": amdgpu_version,
        },
        "pytorch": {
            "version": torch.__version__,
            "hip_version": getattr(torch.version, "hip", None),
            "cuda_version": getattr(torch.version, "cuda", None),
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
    print(f"\n✅ Saved to {out}")


if __name__ == "__main__":
    main()
