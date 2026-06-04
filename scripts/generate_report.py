#!/usr/bin/env python3
"""Generate cosmos_benchmark_results.md from timing JSONs and system info.

Reads:
  outputs/timing_bf16.json   — BF16 phase timings (optional)
  outputs/timing_fp16.json   — FP16 phase timings (optional)
  outputs/system_info.json   — hardware/software inventory (optional)

Writes:
  cosmos_benchmark_results.md
"""

import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path("outputs")
REPORT_PATH = Path("cosmos_benchmark_results.md")

TIMING_BF16 = OUTPUT_DIR / "timing_bf16.json"
TIMING_FP16 = OUTPUT_DIR / "timing_fp16.json"
SYSTEM_INFO = OUTPUT_DIR / "system_info.json"

VIDEO_BF16 = OUTPUT_DIR / "cosmos_bf16.mp4"
VIDEO_FP16 = OUTPUT_DIR / "cosmos_fp16.mp4"

# run_inference.py saves the mp4 as output_{precision}.mp4; the spec
# asks us to check cosmos_{precision}.mp4; we check both.
VIDEO_ALT_BF16 = OUTPUT_DIR / "output_bf16.mp4"
VIDEO_ALT_FP16 = OUTPUT_DIR / "output_fp16.mp4"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path, label: str) -> Optional[Dict[str, Any]]:
    """Load a JSON file, printing a clear found/missing message."""
    if path.exists():
        try:
            data = json.loads(path.read_text())
            print(f"  [FOUND]   {path}  ({path.stat().st_size:,} bytes)")
            return data
        except json.JSONDecodeError as exc:
            print(f"  [ERROR]   {path} — JSON parse error: {exc}")
            return None
    else:
        print(f"  [MISSING] {path} — {label} will be marked as 'not run'")
        return None


def _fmt_float(v: Any, decimals: int = 2) -> str:
    """Format a float to *decimals* places, or return 'N/A' for non-numeric."""
    try:
        return f"{float(v):.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def _human_bytes(n: int) -> str:
    """Convert byte count to human-readable string (KiB / MiB / GiB)."""
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KiB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} MiB"
    return f"{n / 1024 ** 3:.2f} GiB"


def _find_video(canonical: Path, alt: Path) -> Optional[Path]:
    """Return the first of *canonical* or *alt* that exists, or None."""
    if canonical.exists():
        return canonical
    if alt.exists():
        return alt
    return None


def _video_info(path: Optional[Path]) -> Dict[str, str]:
    """Return a dict with size_bytes, size_human, duration, frames, fps."""
    if path is None or not path.exists():
        return {
            "path": "not found",
            "size_bytes": "N/A",
            "size_human": "N/A",
            "duration_s": "N/A",
            "frames": "N/A",
            "fps": "N/A",
        }
    size = path.stat().st_size
    info: Dict[str, str] = {
        "path": str(path),
        "size_bytes": str(size),
        "size_human": _human_bytes(size),
        "duration_s": "N/A",
        "frames": "N/A",
        "fps": "N/A",
    }
    # Try to read metadata via imageio if available.
    try:
        import imageio  # type: ignore
        reader = imageio.get_reader(str(path))
        meta = reader.get_meta_data()
        fps = meta.get("fps") or meta.get("source_fps")
        nframes = meta.get("nframes")
        if fps and nframes and nframes != float("inf"):
            info["fps"] = f"{fps:.1f}"
            info["frames"] = str(int(nframes))
            info["duration_s"] = f"{nframes / fps:.2f}"
        elif fps:
            info["fps"] = f"{fps:.1f}"
        reader.close()
    except Exception:
        pass  # imageio not available or unreadable — leave as N/A
    return info


def _pct(part: float, total: float) -> str:
    """Return part/total as a percentage string, or 'N/A'."""
    try:
        return f"{part / total * 100:.1f}%"
    except (TypeError, ZeroDivisionError):
        return "N/A"


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def _section_system_info(sys_info: Optional[Dict]) -> str:
    """Render the ## System Information markdown table."""
    if sys_info is None:
        gpu: Dict = {}
        rocm: Dict = {}
        pytorch: Dict = {}
        hw: Dict = {}
        pkgs: Dict = {}
    else:
        gpu = sys_info.get("gpu", {})
        rocm = sys_info.get("rocm", {})
        pytorch = sys_info.get("pytorch", {})
        hw = sys_info.get("hardware", {})
        pkgs = sys_info.get("packages", {})

    def v(d: Dict, k: str, fallback: str = "N/A") -> str:
        val = d.get(k, fallback)
        return str(val) if val is not None else "N/A"

    vram_raw = v(gpu, "total_vram_gb")
    vram_display = (
        vram_raw + " GiB" if vram_raw not in ("N/A", "") else "N/A"
    )

    python_ver = "N/A"
    py_raw = pkgs.get("python")
    if py_raw:
        python_ver = str(py_raw).split(" ")[0]

    rows = [
        ("GPU Name",        v(gpu, "name")),
        ("VRAM (total)",    vram_display),
        ("GPU Count",       v(gpu, "count")),
        ("ROCm Version",    v(rocm, "rocm_version")),
        ("HIP Version",     v(rocm, "hip_version")),
        ("Driver Version",  v(rocm, "driver_version")),
        ("PyTorch Version", v(pytorch, "version")),
        ("Python Version",  python_ver),
        ("OS",              v(hw, "os")),
        ("Kernel",          v(hw, "kernel")),
        ("CPU Model",       v(hw, "cpu_model")),
        ("System RAM",      (f"{v(hw, 'ram_gb')} GiB"
                             if v(hw, "ram_gb") != "N/A" else "N/A")),
    ]

    lines = [
        "## System Information\n",
        "| Property | Value |",
        "| --- | --- |",
    ]
    for prop, val in rows:
        lines.append(f"| {prop} | {val} |")
    return "\n".join(lines)


def _section_experiment_config(sys_info: Optional[Dict]) -> str:
    """Render the ## Experiment Configuration bullet list."""
    cosmos = (sys_info or {}).get("cosmos", {})
    model_id = cosmos.get("model_id", "nvidia/Cosmos-Predict2.5-14B")
    precisions = cosmos.get("precision_modes_tested", ["bf16", "fp16"])
    attn_impl = cosmos.get(
        "attention_implementation",
        "sdpa (torch SDPA → AMD CK kernels)",
    )
    params = cosmos.get("params_billions", "14.4")

    prec_str = (
        ", ".join(precisions) if isinstance(precisions, list) else str(precisions)
    )

    lines = [
        "## Experiment Configuration\n",
        f"- **Model ID**: `{model_id}`",
        f"- **Parameters**: {params}B",
        f"- **Precision modes tested**: {prec_str}",
        f"- **Attention implementation**: {attn_impl}",
        "- **Input image**: `inputs/ball_on_table.png` (resized to 1280×704)",
        "- **Output resolution**: 1280×704",
        "- **Denoising steps**: 35 (default)",
        "- **Frames generated**: 24 (default)",
        "- **Denoising runs**: 3 (for mean ± stddev reporting)",
    ]
    return "\n".join(lines)


def _section_timing(precision: str, data: Optional[Dict]) -> str:
    """Render one ## Timing Results — {PRECISION} section."""
    title = f"## Timing Results — {precision.upper()}\n"
    cmd = f"`python scripts/run_benchmark.py --precision {precision}`"
    reproduce = f"**Reproduce**: {cmd}"

    if data is None:
        return (
            f"{title}{reproduce}\n\n"
            f"> ⚠️ **Not run** — "
            f"`outputs/timing_{precision}.json` was not found."
        )

    total = data.get("total", 0.0) or 0.0
    model_loading = data.get("model_loading", 0.0) or 0.0
    preprocessing = data.get("preprocessing", 0.0) or 0.0
    denoising_mean = data.get("denoising_mean", 0.0) or 0.0
    denoising_std = data.get("denoising_stddev", 0.0) or 0.0
    denoising_runs: List[float] = data.get("denoising_runs", [])
    postprocessing = data.get("postprocessing", 0.0) or 0.0
    peak_vram = data.get("peak_vram_gb", 0.0)
    num_steps = data.get("num_steps", "N/A")
    num_frames = data.get("num_frames", "N/A")
    num_runs = data.get("num_runs", len(denoising_runs))
    device = data.get("device", "N/A")
    validated = data.get("validated", "N/A")

    lines = [title, reproduce, ""]

    # Phase timing table
    lines += [
        "| Phase | Time (s) | % of Total |",
        "| --- | --- | --- |",
        f"| model_loading | {model_loading:.4f} | {_pct(model_loading, total)} |",
        f"| preprocessing | {preprocessing:.4f} | {_pct(preprocessing, total)} |",
    ]

    # Individual denoising runs
    for i, rt in enumerate(denoising_runs):
        lines.append(
            f"| denoising run {i} | {rt:.4f} | {_pct(rt, total)} |"
        )

    lines += [
        f"| **denoising (mean ± std)** | **{denoising_mean:.4f} "
        f"± {denoising_std:.4f}** | {_pct(denoising_mean, total)} |",
        f"| postprocessing | {postprocessing:.4f} | "
        f"{_pct(postprocessing, total)} |",
        f"| **TOTAL** | **{total:.4f}** | 100.0% |",
        "",
        "**Additional metadata**",
        "",
        "| Key | Value |",
        "| --- | --- |",
        f"| Peak VRAM | {_fmt_float(peak_vram)} GiB |",
        f"| Device | {device} |",
        f"| Num denoising steps | {num_steps} |",
        f"| Num frames | {num_frames} |",
        f"| Num runs | {num_runs} |",
        f"| Output validated | {validated} |",
    ]

    return "\n".join(lines)


def _section_precision_comparison(
    bf16: Optional[Dict], fp16: Optional[Dict]
) -> str:
    """Render the ## Precision Comparison section."""
    title = "## Precision Comparison\n"

    if bf16 is None and fp16 is None:
        return (
            title
            + "> ⚠️ Neither BF16 nor FP16 timing data is available "
            "— comparison skipped."
        )

    def _get(d: Optional[Dict], k: str) -> Any:
        return d.get(k) if d else None

    bf16_total = _get(bf16, "total")
    fp16_total = _get(fp16, "total")
    bf16_denoise = _get(bf16, "denoising_mean")
    fp16_denoise = _get(fp16, "denoising_mean")
    bf16_vram = _get(bf16, "peak_vram_gb")
    fp16_vram = _get(fp16, "peak_vram_gb")

    def _winner_time(
        a: Any, b: Any, lower_is_better: bool = True
    ) -> tuple:
        """Return (winner_label, abs_diff_str, pct_diff_str)."""
        if a is None or b is None:
            return "N/A", "N/A", "N/A"
        a_f, b_f = float(a), float(b)
        diff = abs(a_f - b_f)
        denom = max(a_f, b_f)
        pct = (diff / denom * 100) if denom > 0 else 0.0
        if lower_is_better:
            winner = "BF16" if a_f < b_f else ("FP16" if b_f < a_f else "Tie")
        else:
            winner = "BF16" if a_f > b_f else ("FP16" if b_f > a_f else "Tie")
        return winner, f"{diff:.4f}s", f"{pct:.1f}%"

    w_total, d_total, p_total = _winner_time(bf16_total, fp16_total)
    w_denoise, d_denoise, p_denoise = _winner_time(
        bf16_denoise, fp16_denoise
    )
    # For VRAM, lower is preferable.
    w_vram, d_vram, p_vram = _winner_time(bf16_vram, fp16_vram)

    def cell(v: Any) -> str:
        if v is None:
            return "N/A"
        return f"{float(v):.4f}"

    lines = [
        title,
        "| Metric | BF16 | FP16 | Winner | Abs diff | % diff |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Total time (s) | {cell(bf16_total)} | {cell(fp16_total)} "
        f"| {w_total} | {d_total} | {p_total} |",
        f"| Denoising mean (s) | {cell(bf16_denoise)} | "
        f"{cell(fp16_denoise)} | {w_denoise} | {d_denoise} | {p_denoise} |",
        f"| Peak VRAM (GiB) | {cell(bf16_vram)} | {cell(fp16_vram)} "
        f"| {w_vram} (lower) | {d_vram} | {p_vram} |",
        "",
    ]

    # Narrative summary
    if bf16_total is not None and fp16_total is not None:
        bf16_f = float(bf16_total)
        fp16_f = float(fp16_total)
        faster = (
            "BF16"
            if bf16_f < fp16_f
            else ("FP16" if fp16_f < bf16_f else "neither (tied)")
        )
        diff_s = abs(bf16_f - fp16_f)
        denom = max(bf16_f, fp16_f)
        diff_p = (diff_s / denom * 100) if denom > 0 else 0.0
        lines.append(
            f"> **Summary**: {faster} is faster by **{diff_s:.2f}s** "
            f"({diff_p:.1f}% difference) on total wall-clock time."
        )
    elif bf16_total is None and fp16_total is not None:
        lines.append(
            "> **Summary**: Only FP16 data available "
            "— no comparison possible."
        )
    elif bf16_total is not None and fp16_total is None:
        lines.append(
            "> **Summary**: Only BF16 data available "
            "— no comparison possible."
        )

    return "\n".join(lines)


def _section_video_info(
    bf16_data: Optional[Dict], fp16_data: Optional[Dict]
) -> str:
    """Render the ## Output Video Information section."""
    title = "## Output Video Information\n"

    bf16_path = _find_video(VIDEO_BF16, VIDEO_ALT_BF16)
    fp16_path = _find_video(VIDEO_FP16, VIDEO_ALT_FP16)

    bf16_vi = _video_info(bf16_path)
    fp16_vi = _video_info(fp16_path)

    # Pull num_frames / fps from timing data as a fallback.
    def _fallback(vi: Dict[str, str], timing: Optional[Dict]) -> Dict[str, str]:
        if vi["frames"] == "N/A" and timing:
            nf = timing.get("num_frames")
            if nf:
                vi["frames"] = str(nf)
        return vi

    bf16_vi = _fallback(bf16_vi, bf16_data)
    fp16_vi = _fallback(fp16_vi, fp16_data)

    lines = [
        title,
        "| Property | BF16 | FP16 |",
        "| --- | --- | --- |",
        f"| File path | `{bf16_vi['path']}` | `{fp16_vi['path']}` |",
        f"| Size (bytes) | {bf16_vi['size_bytes']} | "
        f"{fp16_vi['size_bytes']} |",
        f"| Size (human) | {bf16_vi['size_human']} | "
        f"{fp16_vi['size_human']} |",
        f"| Duration (s) | {bf16_vi['duration_s']} | "
        f"{fp16_vi['duration_s']} |",
        f"| Frames | {bf16_vi['frames']} | {fp16_vi['frames']} |",
        f"| FPS | {bf16_vi['fps']} | {fp16_vi['fps']} |",
    ]
    return "\n".join(lines)


def _section_rocm_notes() -> str:
    """Render the ## ROCm Compatibility Notes section (hardcoded)."""
    return "\n".join([
        "## ROCm Compatibility Notes\n",
        "Three patches are applied at import time via `cosmos_rocm_patches/` "
        "to make Cosmos-Predict2.5-14B run on MI300X without modifying "
        "upstream model code:\n",
        "1. **`transformer_engine` replaced with pure-PyTorch shim** "
        "(`te_shim.py`) — the upstream code imports `transformer_engine` "
        "for fused attention and linear layers, which is NVIDIA-only. The "
        "shim intercepts those imports and re-routes them to standard "
        "`torch.nn` equivalents so no CUDA-specific extension is loaded.",
        "",
        "2. **`flash-attn` bypassed, `torch SDPA` used** (routes to AMD CK "
        "kernels) — `flash_attn` is compiled for CUDA and will not load "
        "under ROCm. The patch monkeypatches the attention call-sites to use "
        "`torch.nn.functional.scaled_dot_product_attention` instead, which "
        "dispatches to AMD Composable Kernel (CK) fused attention kernels on "
        "gfx942 hardware.",
        "",
        "3. **`get_device_cc()` patched for ROCm** (returns `(9, 4)` for "
        "`gfx942`) — some code paths gate on CUDA compute-capability "
        "tuples returned by `torch.cuda.get_device_capability()`. Under ROCm "
        "this returns a HIP architecture string instead of an integer pair. "
        "The patch wraps the function to return `(9, 4)` when the current "
        "device is `gfx942` (MI300X), preserving compatibility with "
        "capability checks.",
    ])


def _section_reproduction() -> str:
    """Render the ## Reproduction Instructions section."""
    return "\n".join([
        "## Reproduction Instructions\n",
        "### 1. Build the Docker image\n",
        "```bash",
        "docker build -t cosmos-mi300x .",
        "```\n",
        "### 2. Run the container\n",
        "```bash",
        "docker run --rm \\",
        "  --device=/dev/kfd \\",
        "  --device=/dev/dri \\",
        "  --group-add video \\",
        "  --cap-add=SYS_PTRACE \\",
        "  --security-opt seccomp=unconfined \\",
        "  --shm-size 16G \\",
        "  -v $(pwd)/outputs:/workspace/outputs \\",
        "  -v $(pwd)/inputs:/workspace/inputs \\",
        "  cosmos-mi300x \\",
        "  bash scripts/run_both_precisions.sh",
        "```\n",
        "### 3. Run BF16 only\n",
        "```bash",
        "docker run --rm \\",
        "  --device=/dev/kfd \\",
        "  --device=/dev/dri \\",
        "  --group-add video \\",
        "  --cap-add=SYS_PTRACE \\",
        "  --security-opt seccomp=unconfined \\",
        "  --shm-size 16G \\",
        "  -v $(pwd)/outputs:/workspace/outputs \\",
        "  -v $(pwd)/inputs:/workspace/inputs \\",
        "  cosmos-mi300x \\",
        "  python scripts/run_benchmark.py --precision bf16",
        "```\n",
        "### 4. Generate this report\n",
        "```bash",
        "python scripts/generate_report.py",
        "```\n",
        "> **Required Docker flags** (all six are mandatory):",
        "> - `--device=/dev/kfd` — exposes the KFD (Kernel Fusion Driver) "
        "for GPU compute",
        "> - `--device=/dev/dri` — exposes DRM render nodes for GPU "
        "memory access",
        "> - `--group-add video` — grants the container’s user "
        "access to the `video` group",
        "> - `--cap-add=SYS_PTRACE` — required by ROCm profiling tools",
        "> - `--security-opt seccomp=unconfined` — allows ROCm system "
        "calls blocked by the default seccomp profile",
        "> - `--shm-size 16G` — increases shared memory; PyTorch "
        "DataLoader workers use `/dev/shm`",
    ])


def _section_raw_json(
    bf16: Optional[Dict], fp16: Optional[Dict]
) -> str:
    """Render the ## Raw Timing Data (JSON) section."""
    title = "## Raw Timing Data (JSON)\n"
    parts = [title]

    if bf16 is not None:
        parts += [
            "### BF16\n",
            "```json",
            json.dumps(bf16, indent=2),
            "```\n",
        ]
    else:
        parts.append(
            "### BF16\n\n> Not available — "
            "`outputs/timing_bf16.json` was not found.\n"
        )

    if fp16 is not None:
        parts += [
            "### FP16\n",
            "```json",
            json.dumps(fp16, indent=2),
            "```",
        ]
    else:
        parts.append(
            "### FP16\n\n> Not available — "
            "`outputs/timing_fp16.json` was not found."
        )

    return "\n".join(parts)


def _section_anomalies(
    sys_info: Optional[Dict],
    bf16: Optional[Dict],
    fp16: Optional[Dict],
) -> str:
    """Render the ## Anomalies & Notes section."""
    title = "## Anomalies & Notes\n"
    notes: List[str] = []

    # ── Missing data flags ────────────────────────────────────────────────
    if bf16 is None:
        notes.append(
            "⚠️ **BF16 timing data missing** — "
            "`outputs/timing_bf16.json` was not found. "
            "Run `python scripts/run_benchmark.py --precision bf16` "
            "to generate it."
        )
    if fp16 is None:
        notes.append(
            "⚠️ **FP16 timing data missing** — "
            "`outputs/timing_fp16.json` was not found. "
            "Run `python scripts/run_benchmark.py --precision fp16` "
            "to generate it."
        )
    if sys_info is None:
        notes.append(
            "⚠️ **System info missing** — "
            "`outputs/system_info.json` was not found. "
            "Run `python scripts/collect_system_info.py` to generate it."
        )

    # ── FP16 precision warnings ───────────────────────────────────────────
    notes.append(
        "ℹ️ **FP16 precision warning** — FP16 (float16) may "
        "produce numerical differences, NaN values, or quality degradation "
        "compared to BF16 on MI300X (gfx942). BF16 has a wider exponent "
        "range (8 bits vs 5 bits), making it significantly more numerically "
        "stable for large transformer models. Prefer BF16 for production use."
    )

    # ── System-level anomalies from system_info.json ──────────────────────
    if sys_info:
        for anomaly in sys_info.get("anomalies", []):
            notes.append(f"⚠️ **System anomaly**: {anomaly}")

    # ── Timing anomalies ──────────────────────────────────────────────────
    # Flag any single phase that takes > 80% of total (unexpected).
    PHASE_THRESHOLD = 0.80
    for label, data in [("BF16", bf16), ("FP16", fp16)]:
        if data is None:
            continue
        total = data.get("total", 0) or 0
        if total <= 0:
            continue
        for phase in ("model_loading", "preprocessing", "postprocessing"):
            t = data.get(phase, 0) or 0
            if t / total > PHASE_THRESHOLD:
                notes.append(
                    f"⚠️ **{label} unexpected bottleneck** — "
                    f"`{phase}` took {t:.2f}s "
                    f"({t / total * 100:.1f}% of total {total:.2f}s). "
                    f"This is unusually high and may indicate a hang, "
                    f"cold-start model download, or storage I/O bottleneck."
                )

    # ── Validation failures ───────────────────────────────────────────────
    for label, data in [("BF16", bf16), ("FP16", fp16)]:
        if data and data.get("validated") is False:
            notes.append(
                f"❌ **{label} output validation failed** — the "
                f"pipeline reported `validated: false`. Frames may be wrong "
                f"size or count."
            )

    # ── GPU not visible ───────────────────────────────────────────────────
    if sys_info:
        gpu = sys_info.get("gpu", {})
        if gpu.get("count", 0) == 0:
            notes.append(
                "ℹ️ **GPU count is 0 in system_info.json** — "
                "this is expected when `collect_system_info.py` runs outside "
                "the ROCm Docker container. Inside the container with "
                "`--device=/dev/kfd` `--device=/dev/dri`, the MI300X GPUs "
                "will be visible."
            )

    if not notes:
        notes.append("✅ No anomalies detected.")

    lines = [title]
    for i, note in enumerate(notes, 1):
        lines.append(f"{i}. {note}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("  generate_report.py — Cosmos MI300X Benchmark Report")
    print("=" * 60)
    print()

    # ── Load inputs ───────────────────────────────────────────────────────
    print("Loading input files …")
    bf16_data = _load_json(TIMING_BF16, "BF16 timing")
    fp16_data = _load_json(TIMING_FP16, "FP16 timing")
    sys_info = _load_json(SYSTEM_INFO, "System info")
    print()

    # ── Build sections ────────────────────────────────────────────────────
    today = date.today().isoformat()

    sections = [
        "# Cosmos 2.5 Predict 14B — MI300X Benchmark Results\n",
        (
            f"> **Generated**: {today}  \n"
            f"> **Report script**: `python scripts/generate_report.py`  \n"
            f"> **Source repo**: `e2e-vera` / branch `T035`\n"
        ),
        _section_system_info(sys_info),
        _section_experiment_config(sys_info),
        _section_timing("bf16", bf16_data),
        _section_timing("fp16", fp16_data),
        _section_precision_comparison(bf16_data, fp16_data),
        _section_video_info(bf16_data, fp16_data),
        _section_rocm_notes(),
        _section_reproduction(),
        _section_raw_json(bf16_data, fp16_data),
        _section_anomalies(sys_info, bf16_data, fp16_data),
    ]

    report = "\n\n---\n\n".join(sections)

    # ── Write the file ────────────────────────────────────────────────────
    REPORT_PATH.write_text(report + "\n")
    size = REPORT_PATH.stat().st_size
    abs_path = REPORT_PATH.resolve()
    print(f"Report written to: {abs_path}")
    print(f"File size: {size:,} bytes ({_human_bytes(size)})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
