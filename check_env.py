#!/usr/bin/env python3
import sys
import subprocess
import os
import torch

results = []

def run_cmd(cmd):
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None

# Check 1 — GPU info
try:
    gpu_name = torch.cuda.get_device_name(0)
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    pci_id = None
    rocminfo_out = run_cmd("rocminfo")
    if rocminfo_out:
        lines = rocminfo_out.splitlines()
        for line in lines:
            if "Device ID" in line:
                pci_id = line.split(":")[-1].strip()
                break

    pci_str = pci_id if pci_id else "unknown"
    print(f"[PASS] GPU detected: {gpu_name} | VRAM: {total_mem_gb:.1f} GB | PCI ID: {pci_str}")
    results.append(("gpu_info", True))
except Exception as e:
    print(f"[FAIL] GPU detection failed: {e}")
    results.append(("gpu_info", False))

# Check 2 — ROCm version
try:
    rocm_version = None
    version_file = "/opt/rocm/.info/version"
    if os.path.exists(version_file):
        with open(version_file) as f:
            rocm_version = f.read().strip()
    else:
        rocminfo_out = run_cmd("rocminfo")
        if rocminfo_out:
            for line in rocminfo_out.splitlines()[:10]:
                if "ROCm" in line or "rocm" in line.lower():
                    rocm_version = line.strip()
                    break

    if rocm_version:
        print(f"[PASS] ROCm version: {rocm_version}")
        results.append(("rocm_version", True))
    else:
        raise RuntimeError("version string not found")
except Exception as e:
    print(f"[FAIL] ROCm version check failed: {e}")
    results.append(("rocm_version", False))
# Checks 3-7 will be added
