#!/usr/bin/env python3
"""
generate_report.py — Cosmos 2.5 Benchmark Report Generator

Reads timing results from /workspace/output/timing_results.json (produced by
scripts/run_inference.py), collects system information via rocm-smi and
standard Python introspection, scans the output directory for generated files,
and writes a fully-formatted Markdown report to
/workspace/output/cosmos_benchmark_results.md.

Usage:
    python scripts/generate_report.py
"""

import importlib.metadata
import json
import os
import subprocess
import sys


# ---------------------------------------------------------------------------
# 1. System Info Collection Functions
# ---------------------------------------------------------------------------

def get_gpu_info() -> dict:
    """Run rocm-smi via subprocess and extract GPU model, GPU memory, and
    driver version.  Returns placeholder strings if rocm-smi is not found.
    """
    placeholders = {
        "gpu_model": "Unknown GPU",
        "gpu_memory": "Unknown",
        "driver_version": "Unknown",
    }

    try:
        result = subprocess.run(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram",
             "--showdriverversion"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = result.stdout + result.stderr
    except FileNotFoundError:
        # rocm-smi is not installed or not on PATH
        return placeholders
    except subprocess.TimeoutExpired:
        return placeholders
    except Exception:
        return placeholders

    gpu_model = "Unknown GPU"
    gpu_memory = "Unknown"
    driver_version = "Unknown"

    for line in output.splitlines():
        line_stripped = line.strip()

        # GPU product name — rocm-smi prints lines like:
        #   GPU[0] : Card series: AMD Instinct MI300X
        #   GPU[0] : Card model: 0x74a1
        #   GPU[0] : Card vendor: Advanced Micro Devices, Inc. [AMD/ATI]
        #   GPU[0] : Card SKU: D7060100
        if "Card series:" in line_stripped or "GPU series:" in line_stripped:
            gpu_model = line_stripped.split(":", 1)[-1].strip()

        # VRAM total — rocm-smi prints lines like:
        #   GPU[0]          : VRAM Total Memory (B): 206158430208
        #   GPU[0]          : VRAM Total Used Memory (B): ...
        if "VRAM Total Memory (B):" in line_stripped:
            try:
                bytes_str = line_stripped.split(":")[-1].strip()
                total_bytes = int(bytes_str)
                gb = total_bytes / (1024 ** 3)
                gpu_memory = f"{gb:.0f} GB"
            except (ValueError, IndexError):
                pass

        # Driver version — rocm-smi prints lines like:
        #   Driver version: 6.7.0
        if "Driver version:" in line_stripped or "driver version:" in line_stripped.lower():
            driver_version = line_stripped.split(":", 1)[-1].strip()

    # If card series was not found, try a simpler all-info call
    if gpu_model == "Unknown GPU":
        try:
            result2 = subprocess.run(
                ["rocm-smi"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            output2 = result2.stdout + result2.stderr
            for line in output2.splitlines():
                ls = line.strip()
                if "MI300X" in ls or "MI250X" in ls or "MI100" in ls \
                        or "Radeon" in ls or "Instinct" in ls:
                    gpu_model = ls
                    break
        except Exception:
            pass

    return {
        "gpu_model": gpu_model,
        "gpu_memory": gpu_memory,
        "driver_version": driver_version,
    }


def get_rocm_version() -> str:
    """Return the ROCm version string.

    First tries to read /opt/rocm/.info/version; if that file does not exist,
    falls back to parsing ``rocm-smi --version`` output.  Returns 'Unknown' if
    neither source is available.
    """
    version_file = "/opt/rocm/.info/version"
    if os.path.isfile(version_file):
        try:
            with open(version_file, "r") as fh:
                version = fh.read().strip()
            if version:
                return version
        except OSError:
            pass

    # Fallback: parse rocm-smi --version
    try:
        result = subprocess.run(
            ["rocm-smi", "--version"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = (result.stdout + result.stderr).strip()
        for line in output.splitlines():
            ls = line.strip()
            # Typical output: "ROCm-SMI version: 6.2.0" or "Version: 6.2.0"
            if "version" in ls.lower():
                parts = ls.split(":", 1)
                if len(parts) == 2:
                    ver = parts[1].strip()
                    if ver:
                        return ver
        # If we have any output at all, return first non-empty line
        for line in output.splitlines():
            ls = line.strip()
            if ls:
                return ls
    except FileNotFoundError:
        pass
    except Exception:
        pass

    return "Unknown"


def get_python_version() -> str:
    """Return the full Python version string."""
    return sys.version


def get_pytorch_version() -> str:
    """Return the PyTorch version string, or a placeholder on ImportError."""
    try:
        import torch  # noqa: PLC0415
        return torch.__version__
    except ImportError:
        return "Not installed"


def get_diffusers_version() -> str:
    """Return the diffusers package version, or a placeholder if not found."""
    try:
        return importlib.metadata.version("diffusers")
    except importlib.metadata.PackageNotFoundError:
        return "Not installed"


def collect_system_info() -> dict:
    """Collect all system information and return as a dict.

    Keys: gpu_model, gpu_memory, driver_version, rocm_version,
          pytorch_version, python_version, diffusers_version.
    """
    gpu_info = get_gpu_info()
    return {
        "gpu_model": gpu_info["gpu_model"],
        "gpu_memory": gpu_info["gpu_memory"],
        "driver_version": gpu_info["driver_version"],
        "rocm_version": get_rocm_version(),
        "pytorch_version": get_pytorch_version(),
        "python_version": get_python_version(),
        "diffusers_version": get_diffusers_version(),
    }


# ---------------------------------------------------------------------------
# 2. Timing Results Ingestion
# ---------------------------------------------------------------------------

def load_timing_results(path: str = "/workspace/output/timing_results.json"):
    """Read and parse the timing results JSON file produced by run_inference.py.

    Returns the parsed dict on success, or None if the file does not exist or
    cannot be parsed (a warning is printed in that case).

    Expected top-level keys: 'bf16', 'fp16', optionally 'config',
    'notes'/'warnings', 'fp16_nan_detected'.
    """
    if not os.path.isfile(path):
        print(
            f"[WARNING] Timing results file not found: {path}",
            file=sys.stderr,
        )
        return None

    try:
        with open(path, "r") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        print(
            f"[WARNING] Could not parse timing results file {path}: {exc}",
            file=sys.stderr,
        )
        return None
    except OSError as exc:
        print(
            f"[WARNING] Could not read timing results file {path}: {exc}",
            file=sys.stderr,
        )
        return None

    return data


# ---------------------------------------------------------------------------
# 3. Output File Listing
# ---------------------------------------------------------------------------

def _human_readable_size(num_bytes: int) -> str:
    """Convert a byte count to a human-readable string (e.g. '12.3 MB')."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{num_bytes} B"
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"  # unreachable but satisfies linters


def list_output_files(output_dir: str = "/workspace/output") -> list:
    """Scan output_dir for generated files (.mp4, .png, .json, .md).

    Returns a list of dicts, each with keys:
        filename   — base filename only
        size_human — human-readable file size string (e.g. '12.3 MB')
    """
    extensions = {".mp4", ".png", ".json", ".md"}
    files = []

    if not os.path.isdir(output_dir):
        return files

    for entry in sorted(os.listdir(output_dir)):
        _, ext = os.path.splitext(entry)
        if ext.lower() not in extensions:
            continue
        full_path = os.path.join(output_dir, entry)
        if not os.path.isfile(full_path):
            continue
        try:
            size_bytes = os.path.getsize(full_path)
        except OSError:
            size_bytes = 0
        files.append({
            "filename": entry,
            "size_human": _human_readable_size(size_bytes),
        })

    return files


# ---------------------------------------------------------------------------
# 4. Markdown Report Generation
# ---------------------------------------------------------------------------

# Canonical names for each timing category as stored in the JSON
_TIMING_KEYS = [
    "model_load",
    "preprocess",
    "denoise",
    "postprocess",
    "total_e2e",
]

# Display labels for timing categories
_TIMING_LABELS = {
    "model_load": "Model Load",
    "preprocess": "Preprocess",
    "denoise": "Denoise (DiT)",
    "postprocess": "Postprocess",
    "total_e2e": "Total E2E",
}


def _get_timing_value(run_data: dict, key: str):
    """Return the numeric value for a timing category from a run dict.

    run_inference.py stores values as ``{key}_seconds``, so we try both
    ``{key}_seconds`` and plain ``{key}`` variants.  Returns None if not found.
    """
    if run_data is None:
        return None
    # Primary key format used by run_inference.py: e.g. "model_load_seconds"
    primary = f"{key}_seconds"
    if primary in run_data:
        val = run_data[primary]
        if isinstance(val, (int, float)):
            return float(val)
    # Fallback: key might be stored plain (e.g. some future version)
    if key in run_data:
        val = run_data[key]
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _fmt_val(value) -> str:
    """Format a timing value to 2 decimal places or return 'N/A'."""
    if value is None:
        return "N/A"
    return f"{value:.2f}"


def _build_timing_table(run_data: dict, label: str, nan_detected: bool) -> str:
    """Return a markdown timing table for one precision run."""
    rows = ["| Stage | Time (s) |", "| --- | --- |"]
    for key in _TIMING_KEYS:
        val = _get_timing_value(run_data, key)
        rows.append(f"| {_TIMING_LABELS[key]} | {_fmt_val(val)} |")
    table = "\n".join(rows)

    note = ""
    if nan_detected:
        note = "\n\n⚠️ NaN values were detected in FP16 output."

    return f"## Timing Results — {label}\n\n{table}{note}"


def generate_report(
    system_info: dict,
    timing_data,
    output_files: list,
) -> str:
    """Build the full Markdown report string with all 7 required sections.

    Parameters
    ----------
    system_info : dict
        Output of collect_system_info().
    timing_data : dict or None
        Output of load_timing_results().  If None, a stub report is generated.
    output_files : list
        Output of list_output_files().

    Returns
    -------
    str
        Complete Markdown document.
    """
    sections = []

    # -----------------------------------------------------------------------
    # Section 1: System Information
    # -----------------------------------------------------------------------
    si = system_info
    sys_table = (
        "| Component | Value |\n"
        "| --- | --- |\n"
        f"| GPU Model | {si.get('gpu_model', 'Unknown')} |\n"
        f"| GPU Memory | {si.get('gpu_memory', 'Unknown')} |\n"
        f"| Driver Version | {si.get('driver_version', 'Unknown')} |\n"
        f"| ROCm Version | {si.get('rocm_version', 'Unknown')} |\n"
        f"| PyTorch Version | {si.get('pytorch_version', 'Unknown')} |\n"
        f"| Python Version | {si.get('python_version', 'Unknown')} |\n"
        f"| diffusers Version | {si.get('diffusers_version', 'Unknown')} |"
    )
    sections.append(f"## System Information\n\n{sys_table}")

    # -----------------------------------------------------------------------
    # Handle timing_data = None (inference not yet run)
    # -----------------------------------------------------------------------
    if timing_data is None:
        stub_msg = "Inference has not been run yet. No timing data available."

        # Section 2: Benchmark Configuration (stub)
        sections.append(f"## Benchmark Configuration\n\n{stub_msg}")

        # Section 3: Timing Results — BF16 (stub)
        sections.append(f"## Timing Results — BF16\n\n{stub_msg}")

        # Section 4: Timing Results — FP16 (stub)
        sections.append(f"## Timing Results — FP16\n\n{stub_msg}")

        # Section 5: Precision Comparison (stub)
        sections.append(f"## Precision Comparison\n\n{stub_msg}")

        # Section 6: Output Files
        sections.append(_build_output_files_section(output_files))

        # Section 7: Notes
        sections.append(_build_notes_section(timing_data=None))

        return "# Cosmos 2.5 Benchmark Report\n\n" + "\n\n".join(sections)

    # -----------------------------------------------------------------------
    # timing_data is available — extract sub-dicts
    # -----------------------------------------------------------------------
    bf16_data = timing_data.get("bf16") or {}
    fp16_data = timing_data.get("fp16") or {}
    config = timing_data.get("config") or {}

    # Detect FP16 NaN — may be stored at top level or inside fp16 sub-dict
    fp16_nan_detected = bool(
        timing_data.get("fp16_nan_detected")
        or fp16_data.get("nan_detected")
    )

    # -----------------------------------------------------------------------
    # Section 2: Benchmark Configuration
    # -----------------------------------------------------------------------
    model_name = config.get("model_name", "nvidia/Cosmos-Predict2-14B-Video2World")
    frames = config.get("frames", "N/A")
    dt = config.get("dt", "N/A")
    input_image = config.get("input_image", "N/A")
    attention_backend = config.get("attention_backend", "SDPA (memory-efficient)")

    cfg_table = (
        "| Parameter | Value |\n"
        "| --- | --- |\n"
        f"| Model Name | {model_name} |\n"
        f"| Frames | {frames} |\n"
        f"| dt | {dt} |\n"
        f"| Input Image | {input_image} |\n"
        f"| Attention Backend | {attention_backend} |"
    )
    sections.append(f"## Benchmark Configuration\n\n{cfg_table}")

    # -----------------------------------------------------------------------
    # Section 3: Timing Results — BF16
    # -----------------------------------------------------------------------
    sections.append(_build_timing_table(bf16_data, "BF16", nan_detected=False))

    # -----------------------------------------------------------------------
    # Section 4: Timing Results — FP16
    # -----------------------------------------------------------------------
    sections.append(_build_timing_table(fp16_data, "FP16", nan_detected=fp16_nan_detected))

    # -----------------------------------------------------------------------
    # Section 5: Precision Comparison
    # -----------------------------------------------------------------------
    bf16_total = _get_timing_value(bf16_data, "total_e2e")
    fp16_total = _get_timing_value(fp16_data, "total_e2e")

    if bf16_total is not None and fp16_total is not None:
        diff = abs(bf16_total - fp16_total)
        if bf16_total < fp16_total:
            faster = "BF16"
            pct = 100.0 * diff / fp16_total if fp16_total else 0.0
        elif fp16_total < bf16_total:
            faster = "FP16"
            pct = 100.0 * diff / bf16_total if bf16_total else 0.0
        else:
            faster = "Neither (equal)"
            pct = 0.0

        nan_status = (
            "⚠️ FP16 output contained NaN values."
            if fp16_nan_detected
            else "✅ FP16 output contained no NaN values."
        )

        comparison_text = (
            f"**{faster}** was faster by **{diff:.2f} s** "
            f"({pct:.1f}% faster).\n\n"
            f"- BF16 total E2E: {bf16_total:.2f} s\n"
            f"- FP16 total E2E: {fp16_total:.2f} s\n\n"
            f"FP16 NaN status: {nan_status}"
        )
    else:
        comparison_text = (
            "Insufficient timing data for a complete precision comparison.\n\n"
        )
        if fp16_nan_detected:
            comparison_text += "⚠️ FP16 output contained NaN values."
        else:
            comparison_text += "FP16 NaN status: Unknown (timing data incomplete)."

    sections.append(f"## Precision Comparison\n\n{comparison_text}")

    # -----------------------------------------------------------------------
    # Section 6: Output Files
    # -----------------------------------------------------------------------
    sections.append(_build_output_files_section(output_files))

    # -----------------------------------------------------------------------
    # Section 7: Notes
    # -----------------------------------------------------------------------
    sections.append(_build_notes_section(timing_data=timing_data))

    return "# Cosmos 2.5 Benchmark Report\n\n" + "\n\n".join(sections)


def _build_output_files_section(output_files: list) -> str:
    """Build the Output Files markdown section."""
    if not output_files:
        body = "_No output files found._"
    else:
        rows = ["| Filename | Size |", "| --- | --- |"]
        for f in output_files:
            rows.append(f"| {f['filename']} | {f['size_human']} |")
        body = "\n".join(rows)
    return f"## Output Files\n\n{body}"


def _build_notes_section(timing_data) -> str:
    """Build the Notes markdown section."""
    notes_lines = [
        "- **Attention Backend:** Flash Attention is not available on ROCm "
        "for this model. PyTorch SDPA (memory-efficient) is used as the "
        "fallback attention implementation.",
        "- **Flash Attention:** `flash-attn` is not installed; "
        "no flash attention kernels are used.",
    ]

    if timing_data is not None:
        # Collect any warnings passed from inference
        extra_warnings = timing_data.get("warnings") or timing_data.get("notes") or []
        if isinstance(extra_warnings, str):
            extra_warnings = [extra_warnings]
        for w in extra_warnings:
            if w:
                notes_lines.append(f"- ⚠️ {w}")

    if notes_lines:
        body = "\n".join(notes_lines)
    else:
        body = "No additional notes."

    return f"## Notes\n\n{body}"


# ---------------------------------------------------------------------------
# 5. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Collect system info, load timing results, list output files, and write
    the Markdown report to /workspace/output/cosmos_benchmark_results.md.
    """
    output_path = "/workspace/output/cosmos_benchmark_results.md"
    output_dir = os.path.dirname(output_path)

    print("[INFO] Collecting system information …")
    system_info = collect_system_info()

    print("[INFO] Loading timing results …")
    timing_data = load_timing_results()

    print("[INFO] Listing output files …")
    output_files = list_output_files()

    print("[INFO] Generating report …")
    report_md = generate_report(system_info, timing_data, output_files)

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(report_md)

    print(f"Report generated: {output_path}")


if __name__ == "__main__":
    main()
