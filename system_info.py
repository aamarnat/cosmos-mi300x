"""system_info.py — Collect host system information for the benchmark report."""

import os
import platform
import re
import subprocess


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from *text*."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _safe_run(cmd: list[str], default: str = "N/A") -> str:
    """Run *cmd*, return stripped stdout, or *default* on any error."""
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return default


def collect_system_info() -> dict:
    """Return a dict with exactly 7 keys describing the current host.

    Keys (in order):
        OS               – platform description string
        Kernel           – kernel release string
        CPU              – processor model string
        CPU Cores        – logical CPU count
        RAM (GB)         – total physical RAM rounded to 2 dp, or N/A
        GPU              – first GPU model from rocm-smi / nvidia-smi, or N/A
        ROCm / CUDA      – runtime version string, or N/A
    """
    # OS
    os_name = platform.platform()

    # Kernel
    kernel = platform.release()

    # CPU model
    cpu = platform.processor() or _safe_run(
        ["sh", "-c",
         "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"],
    ).strip() or "N/A"

    # Logical CPU count
    try:
        cpu_cores = str(os.cpu_count() or "N/A")
    except Exception:
        cpu_cores = "N/A"

    # RAM in GB
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = f"{kb / 1024 / 1024:.2f}"
                    break
            else:
                ram_gb = "N/A"
    except Exception:
        ram_gb = "N/A"

    # GPU — try ROCm first (parse "Card Series:" lines), fall back to NVIDIA
    gpu_raw = _safe_run(["rocm-smi", "--showproductname"])
    gpu = "N/A"
    if gpu_raw and gpu_raw != "N/A":
        gpu_raw = _strip_ansi(gpu_raw)
        # Look for "Card Series:  <model>" lines (tabs used as spacing)
        for ln in gpu_raw.splitlines():
            m = re.search(r"Card Series\s*:\s*(.+)", ln, re.IGNORECASE)
            if m:
                gpu = m.group(1).strip()
                break
    if gpu == "N/A":
        # Fall back to nvidia-smi
        nv = _safe_run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        )
        if nv and nv != "N/A":
            gpu = _strip_ansi(nv).splitlines()[0].strip() or "N/A"

    # ROCm / CUDA version
    rocm_ver = _safe_run(
        ["sh", "-c", "cat /opt/rocm/.info/version 2>/dev/null"],
    )
    if rocm_ver and rocm_ver != "N/A":
        runtime = f"ROCm {rocm_ver}"
    else:
        # Try rocm-smi --version (no ANSI)
        rocm_smi_ver = _safe_run(["rocm-smi", "--version"])
        if rocm_smi_ver and rocm_smi_ver != "N/A":
            runtime = _strip_ansi(rocm_smi_ver).splitlines()[0].strip() or "N/A"
        else:
            # Try nvcc
            nvcc_out = _safe_run(["nvcc", "--version"])
            if nvcc_out and nvcc_out != "N/A":
                for ln in nvcc_out.splitlines():
                    if "release" in ln.lower():
                        runtime = ln.strip()
                        break
                else:
                    runtime = "N/A"
            else:
                runtime = "N/A"

    return {
        "OS": os_name,
        "Kernel": kernel,
        "CPU": cpu,
        "CPU Cores": cpu_cores,
        "RAM (GB)": ram_gb,
        "GPU": gpu,
        "ROCm / CUDA": runtime,
    }
