#!/usr/bin/env python3
"""Collect system information for benchmark report."""
import subprocess, json, sys, os, platform
import torch

def collect():
    info = {}
    info['python_version'] = sys.version
    info['os'] = platform.platform()
    info['torch_version'] = torch.__version__

    # ROCm version: try /opt/rocm/.info/version first, then rocm-smi --version
    try:
        rocm_ver = open('/opt/rocm/.info/version').read().strip()
        info['rocm_version'] = rocm_ver
    except Exception:
        try:
            out = subprocess.check_output(['rocm-smi', '--version'], text=True)
            info['rocm_version'] = out.strip()
        except Exception:
            info['rocm_version'] = 'unknown'

    # Driver version via rocm-smi
    try:
        out = subprocess.check_output(['rocm-smi', '--showdriverversion'], text=True)
        info['driver_version'] = out.strip().split()[-1]
    except Exception:
        info['driver_version'] = 'unknown'

    if torch.cuda.is_available():
        info['gpu_name'] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info['vram_total_gb'] = round(props.total_memory / 1024**3, 1)
        info['vram_free_gb'] = round(
            (props.total_memory - torch.cuda.memory_allocated(0)) / 1024**3, 1
        )
    else:
        info['gpu_available'] = False

    try:
        import diffusers
        info['diffusers_version'] = diffusers.__version__
    except Exception:
        pass

    return info

if __name__ == '__main__':
    info = collect()
    print(json.dumps(info, indent=2))
