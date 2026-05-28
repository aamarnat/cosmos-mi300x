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

# Check 3 — PyTorch version
try:
    pt_ver = torch.__version__
    cuda_avail = torch.cuda.is_available()
    print(f"[{'PASS' if cuda_avail else 'FAIL'}] PyTorch version: {pt_ver} | cuda.is_available(): {cuda_avail}")
    results.append(("pytorch_version", cuda_avail))
except Exception as e:
    print(f"[FAIL] PyTorch version check failed: {e}")
    results.append(("pytorch_version", False))

# Check 4 — HIP/CUDA runtime version
try:
    hip_ver  = getattr(torch.version, "hip",  None)
    cuda_ver = getattr(torch.version, "cuda", None)
    runtime_ver = hip_ver or cuda_ver
    label = "HIP" if hip_ver else "CUDA"
    if runtime_ver:
        print(f"[PASS] {label} runtime version: {runtime_ver}")
        results.append(("hip_cuda_runtime", True))
    else:
        raise RuntimeError("both torch.version.hip and torch.version.cuda are None")
except Exception as e:
    print(f"[FAIL] HIP/CUDA runtime version check failed: {e}")
    results.append(("hip_cuda_runtime", False))

# Check 5 — Kernel & driver version
try:
    kernel_ver = os.uname().release
    driver_ver = None
    sysfs_path = "/sys/module/amdgpu/version"
    if os.path.exists(sysfs_path):
        with open(sysfs_path) as f:
            driver_ver = f.read().strip()
    else:
        modinfo_out = run_cmd("modinfo amdgpu")
        if modinfo_out:
            for line in modinfo_out.splitlines():
                if line.startswith("version:"):
                    driver_ver = line.split(":", 1)[1].strip()
                    break
    print(f"[{'PASS' if driver_ver else 'FAIL'}] Kernel: {kernel_ver} | AMD driver: {driver_ver or 'NOT FOUND'}")
    results.append(("kernel_driver", bool(driver_ver)))
    if not driver_ver:
        raise RuntimeError("AMD driver version could not be determined")
except RuntimeError as e:
    if not any(k == "kernel_driver" for k, _ in results):
        print(f"[FAIL] Kernel & driver check failed: {e}")
        results.append(("kernel_driver", False))
