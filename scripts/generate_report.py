#!/usr/bin/env python3
"""
generate_report.py
==================
Post-run report generator for the Cosmos 2.5 Predict benchmark on AMD
Instinct MI300X (ROCm/HIP).

Reads timings.json produced by scripts/run_inference.py and emits a
fully-formatted Markdown report covering:

  * System information (GPU model, ROCm/HIP/driver versions, VRAM, SW stack)
  * Experiment configuration
  * FP16 timing breakdown
  * BF16 timing breakdown
  * Precision comparison (when both results are present)
  * ROCm compatibility approach
  * Output artifacts

Usage
-----
    python scripts/generate_report.py \\
        --timings /workspace/output/timings.json \\
        --output  /workspace/output/cosmos_benchmark_results.md
"""

# =============================================================================
# Standard library
# =============================================================================
import argparse
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# =============================================================================
# Helpers
# =============================================================================

def run_cmd(cmd: List[str], fallback: str = "N/A") -> str:
    """
    Run *cmd* as a subprocess and return its stdout (stripped).

    If the command is not found, fails, or produces no output the
    *fallback* string is returned instead.  This keeps system-info
    collection robust on machines where optional tools (rocm-smi, hip,
    clinfo …) may not be installed.

    Parameters
    ----------
    cmd      : Command + arguments list, e.g. ``["rocminfo", "--version"]``.
    fallback : Value returned when the command cannot be executed or its
               output is empty/whitespace-only.
    """
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        text = result.stdout.decode("utf-8", errors="replace").strip()
        return text if text else fallback
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return fallback


# =============================================================================
# System information collection
# =============================================================================

def get_system_info() -> Dict[str, str]:
    """
    Collect and return a dict of system/environment metadata.

    All values are gathered at call time via subprocess, the standard
    ``platform`` module, optional ``torch`` import, and environment
    variables.  No values are hard-coded; if a piece of information
    cannot be retrieved the corresponding key is set to ``"N/A"``.

    Keys returned
    -------------
    gpu_model        : GPU device name (from rocminfo or torch).
    rocm_version     : ROCm platform version string.
    hip_version      : HIP compiler version string.
    driver_version   : ROCm/AMDGPU driver (amdgpu-dkms) version.
    vram_gb          : Total VRAM in GiB (from torch or rocminfo).
    torch_version    : PyTorch __version__ string.
    diffusers_version: Diffusers __version__ string.
    python_version   : Full CPython/PyPy version string.
    os               : OS description (distro + kernel).
    hostname         : Short machine hostname.
    timestamp        : UTC timestamp in "%Y-%m-%d %H:%M:%S UTC" format.
    hip_visible_devices : Value of HIP_VISIBLE_DEVICES env var.
    hsa_override_gfx : Value of HSA_OVERRIDE_GFX_VERSION env var.
    """

    # -----------------------------------------------------------------
    # GPU model — prefer torch (already imported into the runtime) then
    # fall back to parsing rocminfo output.
    # -----------------------------------------------------------------
    gpu_model: str = "N/A"
    vram_gb: str = "N/A"
    try:
        import torch  # local import so the script works without torch too

        if torch.cuda.is_available():
            gpu_model = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = f"{props.total_memory / (1024 ** 3):.1f} GiB"
    except Exception:
        pass

    if gpu_model == "N/A":
        rocminfo_out = run_cmd(["rocminfo"])
        for line in rocminfo_out.splitlines():
            if "Marketing Name" in line or "Name:" in line:
                parts = line.split(":", 1)
                if len(parts) == 2:
                    candidate = parts[1].strip()
                    if candidate:
                        gpu_model = candidate
                        break

    # -----------------------------------------------------------------
    # ROCm version
    # -----------------------------------------------------------------
    rocm_version: str = run_cmd(["cat", "/opt/rocm/.info/version"], fallback="N/A")
    if rocm_version == "N/A":
        # Alternative location used by some ROCm installs
        rocm_version = run_cmd(
            ["cat", "/opt/rocm/include/rocm_version.h"],
            fallback="N/A",
        )
    if rocm_version == "N/A":
        rocm_version = run_cmd(["rocminfo", "--version"], fallback="N/A")

    # -----------------------------------------------------------------
    # HIP version
    # -----------------------------------------------------------------
    hip_version: str = "N/A"
    try:
        import torch as _t

        hip_v = getattr(_t.version, "hip", None)
        if hip_v:
            hip_version = hip_v
    except Exception:
        pass

    if hip_version == "N/A":
        hip_version = run_cmd(["hipconfig", "--version"], fallback="N/A")

    # -----------------------------------------------------------------
    # Driver version (amdgpu-dkms)
    # -----------------------------------------------------------------
    driver_version: str = run_cmd(
        ["modinfo", "amdgpu", "-F", "version"], fallback="N/A"
    )
    if driver_version == "N/A":
        # Try dkms listing as a secondary source
        dkms_out = run_cmd(["dkms", "status"], fallback="N/A")
        for line in dkms_out.splitlines():
            if "amdgpu" in line.lower():
                driver_version = line.strip()
                break

    # -----------------------------------------------------------------
    # PyTorch version
    # -----------------------------------------------------------------
    torch_version: str = "N/A"
    try:
        import torch as _t

        torch_version = _t.__version__
    except ImportError:
        pass

    # -----------------------------------------------------------------
    # Diffusers version
    # -----------------------------------------------------------------
    diffusers_version: str = "N/A"
    try:
        import diffusers as _d

        diffusers_version = _d.__version__
    except ImportError:
        pass

    # -----------------------------------------------------------------
    # Python version, OS, hostname
    # -----------------------------------------------------------------
    python_version: str = platform.python_version()
    os_info: str = f"{platform.system()} {platform.release()} ({platform.version()})"

    # Try to get the distro name on Linux
    distro_name = run_cmd(["lsb_release", "-ds"], fallback="")
    if distro_name and distro_name != "N/A":
        os_info = f"{distro_name} / kernel {platform.release()}"

    hostname: str = socket.gethostname()

    # -----------------------------------------------------------------
    # Timestamp  ← KEY FIX: format uses %H (hour 00-23), NOT %Human
    # -----------------------------------------------------------------
    timestamp: str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # -----------------------------------------------------------------
    # ROCm-specific environment variables
    # -----------------------------------------------------------------
    hip_visible_devices: str = os.environ.get("HIP_VISIBLE_DEVICES", "N/A")
    hsa_override_gfx: str = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "N/A")

    return {
        "gpu_model":           gpu_model,
        "rocm_version":        rocm_version,
        "hip_version":         hip_version,
        "driver_version":      driver_version,
        "vram_gb":             vram_gb,
        "torch_version":       torch_version,
        "diffusers_version":   diffusers_version,
        "python_version":      python_version,
        "os":                  os_info,
        "hostname":            hostname,
        "timestamp":           timestamp,
        "hip_visible_devices": hip_visible_devices,
        "hsa_override_gfx":    hsa_override_gfx,
    }


# =============================================================================
# Markdown formatting helpers
# =============================================================================

def format_timing_table(timings: Dict[str, Any], precision: str) -> str:
    """
    Return Markdown table body rows for the given *precision* key
    (``"fp16"`` or ``"bf16"``).

    The function looks up *precision* in *timings* (a dict keyed by
    precision string).  If the key is absent, a graceful N/A row is
    returned so the report is still well-formed even for partial runs.

    Parameters
    ----------
    timings   : Mapping of precision → timing dict, as reconstructed
                from ``timings.json``.
    precision : ``"fp16"`` or ``"bf16"``.

    Returns
    -------
    str : One or more Markdown table rows (no header/separator lines).
    """
    if precision not in timings:
        return (
            f"| {precision.upper()} | N/A | N/A | N/A | N/A | N/A |\n"
        )

    t = timings[precision]

    def fmt(key: str) -> str:
        val = t.get(key, -1)
        if val == -1:
            return "OOM / Error"
        return f"{float(val):.3f} s"

    rows = (
        f"| Model Loading    | {fmt('load_s')} |\n"
        f"| Preprocessing    | {fmt('preprocess_s')} |\n"
        f"| Denoising        | {fmt('denoise_s')} |\n"
        f"| Postprocessing   | {fmt('postprocess_s')} |\n"
        f"| **Total**        | **{fmt('total_s')}** |\n"
    )
    return rows


# =============================================================================
# Report generation
# =============================================================================

def generate_report(timings_path: str, output_path: str) -> None:
    """
    Load ``timings.json``, collect system information, build the full
    Markdown report, and write it to *output_path* **and** to
    ``cosmos_benchmark_results.md`` in the current working directory.

    Parameters
    ----------
    timings_path : Absolute or relative path to ``timings.json``.
    output_path  : Primary output path for the generated Markdown file.
    """

    # ------------------------------------------------------------------
    # 1. Load timings.json
    # ------------------------------------------------------------------
    timings_raw: List[Dict[str, Any]] = []
    timings_path_obj = Path(timings_path)

    if timings_path_obj.exists():
        with open(timings_path_obj, "r", encoding="utf-8") as fh:
            timings_raw = json.load(fh)
    else:
        print(
            f"WARNING: timings file not found at {timings_path!r}. "
            "The report will contain placeholder values.",
            file=sys.stderr,
        )

    # Normalise list → dict keyed by precision string
    timings: Dict[str, Dict[str, Any]] = {}
    for entry in timings_raw:
        prec = entry.get("precision", "unknown")
        timings[prec] = entry

    # ------------------------------------------------------------------
    # 2. Collect system information
    # ------------------------------------------------------------------
    info = get_system_info()

    # ------------------------------------------------------------------
    # 3. Pull experiment configuration from timings (use first entry)
    # ------------------------------------------------------------------
    first = next(iter(timings.values()), {})
    num_frames = first.get("num_frames", "N/A")
    num_steps = first.get("num_inference_steps", "N/A")
    fp16_video = timings.get("fp16", {}).get("output_video", "N/A")
    bf16_video = timings.get("bf16", {}).get("output_video", "N/A")

    # ------------------------------------------------------------------
    # 4. Build the Markdown report
    # ------------------------------------------------------------------
    lines: List[str] = []

    # ── Title ──────────────────────────────────────────────────────────
    lines += [
        "# Cosmos 2.5 Predict — Benchmark Report",
        "",
        "> Generated automatically by `scripts/generate_report.py`",
        "",
        "---",
        "",
    ]

    # ── Section 1 : System Information ────────────────────────────────
    lines += [
        "## 1. System Information",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| GPU Model           | {info['gpu_model']} |",
        f"| ROCm Version        | {info['rocm_version']} |",
        f"| HIP Version         | {info['hip_version']} |",
        f"| Driver Version      | {info['driver_version']} |",
        f"| Total VRAM          | {info['vram_gb']} |",
        f"| PyTorch Version     | {info['torch_version']} |",
        f"| Diffusers Version   | {info['diffusers_version']} |",
        f"| Python Version      | {info['python_version']} |",
        f"| OS                  | {info['os']} |",
        f"| Hostname            | {info['hostname']} |",
        f"| Report Timestamp    | {info['timestamp']} |",
        f"| HIP_VISIBLE_DEVICES | {info['hip_visible_devices']} |",
        f"| HSA_OVERRIDE_GFX_VERSION | {info['hsa_override_gfx']} |",
        "",
        "---",
        "",
    ]

    # ── Section 2 : Experiment Configuration ──────────────────────────
    lines += [
        "## 2. Experiment Configuration",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Model                 | Cosmos 2.5 Predict (image-to-video) |",
        f"| Pipeline Backend      | Diffusers (ROCm/HIP-safe; bypasses transformer_engine) |",
        f"| Number of Frames      | {num_frames} |",
        f"| Inference Steps       | {num_steps} |",
        f"| Precisions Tested     | {', '.join(timings.keys()) if timings else 'N/A'} |",
        f"| Input Conditioning    | Static image (ball on table) |",
        f"| Hardware              | AMD Instinct MI300X |",
        "",
        "---",
        "",
    ]

    # ── Section 3 : FP16 Timing ───────────────────────────────────────
    lines += [
        "## 3. FP16 Timing Breakdown",
        "",
        "| Phase | Duration |",
        "|-------|----------|",
    ]
    lines.append(format_timing_table(timings, "fp16"))
    lines += [
        "",
        "---",
        "",
    ]

    # ── Section 4 : BF16 Timing ───────────────────────────────────────
    lines += [
        "## 4. BF16 Timing Breakdown",
        "",
        "| Phase | Duration |",
        "|-------|----------|",
    ]
    lines.append(format_timing_table(timings, "bf16"))
    lines += [
        "",
        "---",
        "",
    ]

    # ── Section 5 : Precision Comparison (only if both exist) ─────────
    if "fp16" in timings and "bf16" in timings:
        fp16 = timings["fp16"]
        bf16 = timings["bf16"]

        def _total(t: Dict[str, Any]) -> Optional[float]:
            v = t.get("total_s", -1)
            return float(v) if v != -1 else None

        fp16_total = _total(fp16)
        bf16_total = _total(bf16)

        if fp16_total is not None and bf16_total is not None:
            diff = bf16_total - fp16_total
            faster = "FP16" if diff > 0 else "BF16"
            delta = abs(diff)
            pct = (delta / max(fp16_total, bf16_total)) * 100
            comparison_note = (
                f"{faster} was faster by {delta:.3f} s ({pct:.1f} %)."
            )
        else:
            comparison_note = "One or both runs encountered an error; comparison unavailable."

        lines += [
            "## 5. Precision Comparison",
            "",
            "| Metric | FP16 | BF16 |",
            "|--------|------|------|",
            f"| Total Time (s) "
            f"| {fp16.get('total_s', 'N/A')} "
            f"| {bf16.get('total_s', 'N/A')} |",
            f"| Denoise Time (s) "
            f"| {fp16.get('denoise_s', 'N/A')} "
            f"| {bf16.get('denoise_s', 'N/A')} |",
            f"| Load Time (s) "
            f"| {fp16.get('load_s', 'N/A')} "
            f"| {bf16.get('load_s', 'N/A')} |",
            "",
            f"> **Summary:** {comparison_note}",
            "",
            "---",
            "",
        ]
    else:
        lines += [
            "## 5. Precision Comparison",
            "",
            "> Precision comparison is only generated when both FP16 and BF16 results are present.",
            "",
            "---",
            "",
        ]

    # ── Section 6 : ROCm Compatibility Approach ───────────────────────
    lines += [
        "## 6. ROCm Compatibility Approach",
        "",
        "The benchmark targets the **AMD Instinct MI300X** GPU using the ROCm software stack.",
        "Key compatibility decisions:",
        "",
        "- **Diffusers pipeline** is used instead of the upstream Cosmos runner to avoid",
        "  `transformer_engine` CUDA kernel calls that are not yet ported to ROCm.",
        "- **`torch.cuda.*` → HIP translation**: PyTorch's ROCm build maps all `cuda`",
        "  device/namespace calls to the equivalent HIP runtime calls",
        "  (`hipMalloc`, `hipDeviceSynchronize`, `hipMemcpy`, etc.).",
        "- **`HSA_OVERRIDE_GFX_VERSION`** is used when the MI300X GFX ID is not yet",
        "  natively recognised by a ROCm library; this allows kernel compilation to",
        "  target the correct ISA without modifying library source.",
        "- **`HIP_VISIBLE_DEVICES`** restricts which physical GPU(s) are visible to the",
        "  process, mirroring CUDA_VISIBLE_DEVICES behaviour on NVIDIA systems.",
        "- VRAM is explicitly freed between FP16 and BF16 runs via",
        "  `torch.cuda.empty_cache()` (maps to `hipFree` cached blocks) to prevent",
        "  residual allocations from causing OOM on the second run.",
        "",
        "---",
        "",
    ]

    # ── Section 7 : Output Artifacts ──────────────────────────────────
    lines += [
        "## 7. Output Artifacts",
        "",
        "| Artifact | Path |",
        "|----------|------|",
        f"| FP16 output video   | `{fp16_video}` |",
        f"| BF16 output video   | `{bf16_video}` |",
        f"| Timings JSON        | `{timings_path}` |",
        f"| This report (primary) | `{output_path}` |",
        f"| This report (cwd copy) | `{Path.cwd() / 'cosmos_benchmark_results.md'}` |",
        "",
        "---",
        "",
        "*End of report.*",
        "",
    ]

    report_md = "\n".join(lines)

    # ------------------------------------------------------------------
    # 5. Write primary output
    # ------------------------------------------------------------------
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    output_path_obj.write_text(report_md, encoding="utf-8")
    print(f"Report written → {output_path_obj}")

    # ------------------------------------------------------------------
    # 6. Write cwd copy
    # ------------------------------------------------------------------
    cwd_copy = Path.cwd() / "cosmos_benchmark_results.md"
    if cwd_copy.resolve() != output_path_obj.resolve():
        cwd_copy.write_text(report_md, encoding="utf-8")
        print(f"Report written → {cwd_copy}")


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate a Markdown benchmark report from Cosmos 2.5 inference timings."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--timings",
        default="/workspace/output/timings.json",
        help="Path to timings.json produced by scripts/run_inference.py.",
    )
    p.add_argument(
        "--output",
        default="/workspace/output/cosmos_benchmark_results.md",
        help="Destination path for the generated Markdown report.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_report(timings_path=args.timings, output_path=args.output)
