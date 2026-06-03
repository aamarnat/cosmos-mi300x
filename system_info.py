"""
system_info.py — Collect and report system information for AMD ROCm GPU environments.

Commands used to reproduce results (team rule: all commands must be documented):
  - GPU name/count/gfx_version: rocm-smi --showproductname
  - GPU VRAM:                   rocm-smi --showmeminfo vram
  - GPU driver version:         rocm-smi --showdriverversion
  - ROCm version:               cat /opt/rocm/.info/version
  - PyTorch version:            python -c "import torch; print(torch.__version__)"
  - Python version:             python --version  (or sys.version)
  - Diffusers version:          python -c "import diffusers; print(diffusers.__version__)"
  - Transformers version:       python -c "import transformers; print(transformers.__version__)"
  - Torchvision version:        python -c "import torchvision; print(torchvision.__version__)"
  - Flash-attn version:         python -c "import flash_attn; print(flash_attn.__version__)"
  - Cosmos git commit:          git rev-parse HEAD  (run inside the repo root)
  - rocm-smi summary (JSON):    rocm-smi --json
  - OS info:                    /etc/os-release
  - Kernel:                     uname -r  (via platform.release())
  - CPU model:                  lscpu  (grep Model name)
  - RAM:                        /proc/meminfo  (MemTotal)
  - Hostname:                   socket.gethostname()

Usage:
  python system_info.py          # prints JSON to stdout
  from system_info import collect_system_info; info = collect_system_info()
"""

import json
import os
import platform
import re
import socket
import subprocess
import sys


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd, timeout=30):
    """Run a shell command safely; return stdout string or empty string on error."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout.strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# GPU section
# ---------------------------------------------------------------------------

def _collect_gpu():
    # ---- GPU name ----
    try:
        out = subprocess.run(
            ["rocm-smi", "--showproductname"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines = out.stdout
    except Exception:
        lines = ""

    name = "unknown"
    gfx_version = "unknown"
    count = 0
    gpu_indices = set()

    for line in lines.splitlines():
        # e.g. "GPU[0]		: Card Series: 		AMD Instinct MI300X"
        m = re.match(r"GPU\[(\d+)\]\s*:\s*Card Series:\s*(.+)", line)
        if m:
            gpu_indices.add(int(m.group(1)))
            name = m.group(2).strip()
        # e.g. "GPU[0]		: GFX Version: 		gfx942"
        m2 = re.match(r"GPU\[\d+\]\s*:\s*GFX Version:\s*(.+)", line)
        if m2:
            gfx_version = m2.group(1).strip()

    count = len(gpu_indices) if gpu_indices else 0

    # ---- VRAM ----
    vram_gb = 0.0
    try:
        out_vram = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        vram_bytes_list = re.findall(
            r"VRAM Total Memory \(B\):\s*(\d+)", out_vram.stdout
        )
        if vram_bytes_list:
            # Use the first GPU's VRAM (all are same on homogeneous cluster)
            vram_gb = round(int(vram_bytes_list[0]) / (1024 ** 3), 2)
    except Exception:
        vram_gb = 0.0

    # ---- ROCm version ----
    rocm_version = "unknown"
    try:
        out_rocm = subprocess.run(
            ["cat", "/opt/rocm/.info/version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        v = out_rocm.stdout.strip()
        if v:
            rocm_version = v
    except Exception:
        pass

    if rocm_version == "unknown":
        # fallback
        rocm_version = _run(["bash", "-c", "cat /opt/rocm/.info/version 2>/dev/null || echo unknown"], timeout=10)
        if not rocm_version or rocm_version == "unknown":
            rocm_version = "unknown"

    # ---- Driver version ----
    driver_version = "unknown"
    try:
        out_drv = subprocess.run(
            ["rocm-smi", "--showdriverversion"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        m_drv = re.search(r"Driver version:\s*(\S+)", out_drv.stdout)
        if m_drv:
            driver_version = m_drv.group(1).strip()
    except Exception:
        pass

    return {
        "name": name,
        "count": count,
        "vram_gb": vram_gb,
        "rocm_version": rocm_version,
        "driver_version": driver_version,
        "gfx_version": gfx_version,
    }


# ---------------------------------------------------------------------------
# Software section
# ---------------------------------------------------------------------------

def _get_pkg_version(module_name, attr="__version__"):
    """Import a module and return its version, or 'not installed'."""
    try:
        import importlib
        mod = importlib.import_module(module_name)
        return getattr(mod, attr, "unknown")
    except ImportError:
        return "not installed"


def _collect_software():
    # PyTorch
    pytorch_version = _get_pkg_version("torch")

    # Python
    python_version = platform.python_version()

    # Diffusers
    diffusers_version = _get_pkg_version("diffusers")

    # Transformers
    transformers_version = _get_pkg_version("transformers")

    # Torchvision
    torchvision_version = _get_pkg_version("torchvision")

    # Flash-attn
    flash_attn_version = _get_pkg_version("flash_attn")

    # Cosmos git commit — look for a .git dir walking up from this file
    cosmos_git_commit = "unknown"
    search_dir = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):  # walk up at most 6 levels
        git_dir = os.path.join(search_dir, ".git")
        if os.path.exists(git_dir):
            try:
                out_git = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    cwd=search_dir,
                )
                commit = out_git.stdout.strip()
                if commit:
                    cosmos_git_commit = commit
            except Exception:
                pass
            break
        parent = os.path.dirname(search_dir)
        if parent == search_dir:
            break
        search_dir = parent

    # rocm-smi summary (JSON or condensed text)
    rocm_smi_summary = "unavailable"
    try:
        out_smi = subprocess.run(
            ["rocm-smi", "--showproductname", "--showdriverversion"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines = [
            line.strip()
            for line in out_smi.stdout.splitlines()
            if re.match(r"GPU\[", line) or "Driver version" in line
        ]
        rocm_smi_summary = "; ".join(lines) if lines else "unavailable"
    except Exception:
        pass

    return {
        "pytorch_version": str(pytorch_version),
        "python_version": str(python_version),
        "diffusers_version": str(diffusers_version),
        "transformers_version": str(transformers_version),
        "torchvision_version": str(torchvision_version),
        "flash_attn_version": str(flash_attn_version),
        "cosmos_git_commit": str(cosmos_git_commit),
        "rocm_smi_summary": str(rocm_smi_summary),
    }


# ---------------------------------------------------------------------------
# Host section
# ---------------------------------------------------------------------------

def _collect_host():
    # OS
    os_name = "unknown"
    try:
        out_os = subprocess.run(
            ["bash", "-c", "grep PRETTY_NAME /etc/os-release | cut -d= -f2 | tr -d '\"'"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        v = out_os.stdout.strip()
        if v:
            os_name = v
    except Exception:
        os_name = platform.system()

    # Kernel
    kernel = platform.release()

    # CPU model
    cpu_model = "unknown"
    try:
        out_cpu = subprocess.run(
            ["bash", "-c", "lscpu | grep 'Model name' | head -1 | sed 's/Model name[^:]*: *//'"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        v = out_cpu.stdout.strip()
        if v:
            cpu_model = v
    except Exception:
        pass

    # RAM in GB
    ram_gb = 0.0
    try:
        out_mem = subprocess.run(
            ["bash", "-c", "grep MemTotal /proc/meminfo | awk '{print $2}'"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        kb = out_mem.stdout.strip()
        if kb.isdigit():
            ram_gb = round(int(kb) / (1024 ** 2), 2)
    except Exception:
        pass

    # Hostname
    hostname = socket.gethostname()

    return {
        "os": os_name,
        "kernel": kernel,
        "cpu_model": cpu_model,
        "ram_gb": ram_gb,
        "hostname": hostname,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def collect_system_info() -> dict:
    """
    Collect system information and return a dict with keys:
      gpu, software, host.

    All values are str, except gpu.count (int) and gpu.vram_gb / host.ram_gb (float).
    No value will be None; missing data is represented as 'unknown' or 'not installed'.
    """
    return {
        "gpu": _collect_gpu(),
        "software": _collect_software(),
        "host": _collect_host(),
    }


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    info = collect_system_info()
    print(json.dumps(info, indent=2))
