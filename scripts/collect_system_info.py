#!/usr/bin/env python3
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


def run(cmd, default="N/A"):
    """Execute a shell command and return stripped stdout, or default on any error."""
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return default


def main():
    import torch

    # --- GPU ---
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
            "count": torch.cuda.device_count(),
        }
    else:
        gpu = {
            "name": "N/A",
            "total_vram_gb": "N/A",
            "count": 0,
        }

    # --- ROCm ---
    rocm_version_file = Path("/opt/rocm/.info/version")
    if rocm_version_file.exists():
        rocm_version = rocm_version_file.read_text().strip()
    else:
        rocm_version = run("rocminfo | grep -i 'runtime version' | head -1 | awk '{print $NF}'")

    rocm = {
        "hip_version": torch.version.hip,
        "rocm_version": rocm_version,
        "driver_version": run("rocm-smi --showdriverversion | grep -i 'driver version' | awk '{print $NF}'"),
        "amdgpu_version": run("modinfo amdgpu | grep '^version:' | awk '{print $2}'"),
    }

    # --- PyTorch ---
    pytorch = {
        "version": torch.version.__version__,
        "hip_version": torch.version.hip,
        "cuda_version": torch.version.cuda,
    }

    # --- Packages ---
    def pkg_version(name):
        try:
            return importlib.metadata.version(name)
        except Exception:
            return "N/A"

    packages = {
        "python": sys.version,
        "torch": pkg_version("torch"),
        "diffusers": pkg_version("diffusers"),
        "transformers": pkg_version("transformers"),
        "accelerate": pkg_version("accelerate"),
        "huggingface-hub": pkg_version("huggingface-hub"),
        "numpy": pkg_version("numpy"),
        "imageio": pkg_version("imageio"),
        "Pillow": pkg_version("Pillow"),
        "einops": pkg_version("einops"),
    }

    # --- Hardware ---
    cpu_model = run(
        "grep -m1 'model name' /proc/cpuinfo | cut -d':' -f2"
    ).strip()

    ram_gb_raw = run("grep MemTotal /proc/meminfo | awk '{print $2}'")
    try:
        ram_gb = round(int(ram_gb_raw) / (1024 ** 2), 1)
    except Exception:
        ram_gb = "N/A"

    hardware = {
        "cpu_model": cpu_model,
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "kernel": run("uname -r"),
    }

    # --- Cosmos model metadata ---
    cosmos = {
        "model_id": "nvidia/Cosmos-Predict2.5-14B",
        "params_billions": 14.4,
        "attention_implementation": "sdpa (torch SDPA → AMD CK kernels)",
        "precision_modes_tested": ["bf16", "fp16"],
    }

    # --- Assemble ---
    info = {
        "gpu": gpu,
        "rocm": rocm,
        "pytorch": pytorch,
        "packages": packages,
        "hardware": hardware,
        "cosmos": cosmos,
    }

    # --- Write output ---
    Path("outputs").mkdir(exist_ok=True)
    out_path = Path("outputs/system_info.json")
    out_path.write_text(json.dumps(info, indent=2))

    print(json.dumps(info, indent=2))
    print(f"\nSystem info saved to {out_path}")


if __name__ == "__main__":
    main()
