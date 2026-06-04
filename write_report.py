"""
write_report.py
===============
Standalone, importable Python module that generates a Markdown benchmark
results report for Cosmos 2.5 Predict 14B on AMD MI300X.

Usage
-----
    # As a library
    from write_report import write_report
    md = write_report(system_info, bf16_timings, fp16_timings)

    # Standalone (generates sample report with dummy data)
    python write_report.py
"""

import os
import datetime


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def write_report(
    system_info: dict,
    bf16_timings: dict,
    fp16_timings: dict,
    output_path: str = "/workspace/output/cosmos_benchmark_results.md",
) -> str:
    """Generate a Markdown benchmark results report and write it to disk.

    Parameters
    ----------
    system_info : dict
        As returned by ``collect_sysinfo.collect_system_info()``.
        Expected keys: gpu_model, gpu_memory_gb, rocm_version,
        pytorch_version, python_version, driver_version,
        pytorch_rocm_arch, hsa_override_gfx_version.
    bf16_timings : dict
        Timing results for the BF16 run.  Keys: model_loading,
        preprocessing, denoising, denoising_per_step, postprocessing,
        total (all float, seconds).
    fp16_timings : dict
        Same keys as bf16_timings but for the FP16 run.
    output_path : str
        Filesystem path where the .md file will be written.

    Returns
    -------
    str
        The full Markdown string that was written to *output_path*.
    """

    # ------------------------------------------------------------------
    # Pull values from system_info (with safe defaults)
    # ------------------------------------------------------------------
    gpu_model              = system_info.get("gpu_model", "N/A")
    gpu_memory_gb          = system_info.get("gpu_memory_gb", 0.0)
    rocm_version           = system_info.get("rocm_version", "N/A")
    pytorch_version        = system_info.get("pytorch_version", "N/A")
    python_version         = system_info.get("python_version", "N/A")
    driver_version         = system_info.get("driver_version", "N/A")
    pytorch_rocm_arch      = system_info.get("pytorch_rocm_arch", "N/A")
    hsa_override_gfx_ver   = system_info.get("hsa_override_gfx_version", "N/A")

    gpu_memory_str = f"{float(gpu_memory_gb):.1f} GB"

    # ------------------------------------------------------------------
    # Pull timing values
    # ------------------------------------------------------------------
    def _t(timings: dict, key: str) -> float:
        return float(timings.get(key, 0.0))

    bf_load    = _t(bf16_timings, "model_loading")
    bf_pre     = _t(bf16_timings, "preprocessing")
    bf_den     = _t(bf16_timings, "denoising")
    bf_den_ps  = _t(bf16_timings, "denoising_per_step")
    bf_post    = _t(bf16_timings, "postprocessing")
    bf_total   = _t(bf16_timings, "total")

    fp_load    = _t(fp16_timings, "model_loading")
    fp_pre     = _t(fp16_timings, "preprocessing")
    fp_den     = _t(fp16_timings, "denoising")
    fp_den_ps  = _t(fp16_timings, "denoising_per_step")
    fp_post    = _t(fp16_timings, "postprocessing")
    fp_total   = _t(fp16_timings, "total")

    # ------------------------------------------------------------------
    # Comparison — total time and denoising time
    # ------------------------------------------------------------------
    TIE_THRESHOLD = 0.01  # seconds

    def _winner(a: float, b: float, label_a: str = "BF16", label_b: str = "FP16") -> str:
        """Return the label of the faster value, or 'Tie'."""
        diff = abs(a - b)
        if diff <= TIE_THRESHOLD:
            return "Tie"
        return label_a if a < b else label_b

    total_winner    = _winner(bf_total, fp_total)
    denoising_winner = _winner(bf_den,   fp_den)

    # Conclusion sentence
    total_diff = abs(bf_total - fp_total)
    if total_winner == "Tie":
        conclusion_sentence = "BF16 and FP16 are effectively tied on total end-to-end time."
    else:
        slower      = fp_total if total_winner == "BF16" else bf_total
        pct         = (total_diff / slower * 100.0) if slower > 0.0 else 0.0
        conclusion_sentence = (
            f"{total_winner} is faster by {total_diff:.2f} seconds ({pct:.1f}%)."
        )

    # ------------------------------------------------------------------
    # Build Markdown
    # ------------------------------------------------------------------
    generated_at = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    def timing_table(timings_load, timings_pre, timings_den, timings_den_ps,
                     timings_post, timings_total) -> str:
        rows = [
            ("Model Loading",             timings_load),
            ("Preprocessing",             timings_pre),
            ("Denoising (35 steps)",      timings_den),
            ("— Per-step average",        timings_den_ps),
            ("Postprocessing",            timings_post),
            ("**Total End-to-End**",      timings_total),
        ]
        lines = [
            "| Phase | Time (s) |",
            "| --- | --- |",
        ]
        for phase, val in rows:
            lines.append(f"| {phase} | {val:.2f} |")
        return "\n".join(lines)

    md_parts = [
        "# Cosmos 2.5 Predict 14B — MI300X Benchmark Results",
        "",
        f"*Generated: {generated_at}*",
        "",
        "---",
        "",
        "## System Information",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| GPU | {gpu_model} |",
        f"| GPU Memory | {gpu_memory_str} |",
        f"| ROCm Version | {rocm_version} |",
        f"| PyTorch Version | {pytorch_version} |",
        f"| Python Version | {python_version} |",
        f"| Driver Version | {driver_version} |",
        f"| PYTORCH_ROCM_ARCH | {pytorch_rocm_arch} |",
        f"| HSA_OVERRIDE_GFX_VERSION | {hsa_override_gfx_ver} |",
        "",
        "---",
        "",
        "## Benchmark Configuration",
        "",
        "- **Model**: Cosmos-2.5-Predict-14B",
        "- **Frames**: 24, 4.8s at dt=0.2",
        "- **Denoising Steps**: 35",
        "- **Input**: ball_on_table.jpg 512×512",
        "",
        "---",
        "",
        "## Timing Results — BF16",
        "",
        timing_table(bf_load, bf_pre, bf_den, bf_den_ps, bf_post, bf_total),
        "",
        "---",
        "",
        "## Timing Results — FP16",
        "",
        timing_table(fp_load, fp_pre, fp_den, fp_den_ps, fp_post, fp_total),
        "",
        "---",
        "",
        "## Comparison",
        "",
        "| Metric | BF16 | FP16 | Winner |",
        "| --- | --- | --- | --- |",
        f"| Total time | {bf_total:.2f} s | {fp_total:.2f} s | {total_winner} |",
        f"| Denoising time | {bf_den:.2f} s | {fp_den:.2f} s | {denoising_winner} |",
        "",
        "---",
        "",
        "## Conclusion",
        "",
        conclusion_sentence,
        "",
        "---",
        "",
        "## Output Files",
        "",
        "- `/workspace/output/cosmos_bf16.mp4`",
        "- `/workspace/output/cosmos_fp16.mp4`",
        "",
    ]

    markdown = "\n".join(md_parts)

    # ------------------------------------------------------------------
    # Write to disk
    # ------------------------------------------------------------------
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(markdown)

    return markdown


# ---------------------------------------------------------------------------
# Standalone entry point — quick visual test with dummy data
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _dummy_system_info = {
        "gpu_model":               "AMD Instinct MI300X",
        "gpu_memory_gb":           192.0,
        "rocm_version":            "6.1.0",
        "pytorch_version":         "2.3.0+rocm6.1",
        "python_version":          "3.10.14",
        "driver_version":          "6.7.8",
        "pytorch_rocm_arch":       "gfx942",
        "hsa_override_gfx_version": "9.4.2",
    }

    _dummy_bf16_timings = {
        "model_loading":      42.35,
        "preprocessing":       0.18,
        "denoising":         118.72,
        "denoising_per_step":  3.39,
        "postprocessing":      1.05,
        "total":             162.30,
    }

    _dummy_fp16_timings = {
        "model_loading":      43.10,
        "preprocessing":       0.19,
        "denoising":         121.45,
        "denoising_per_step":  3.47,
        "postprocessing":      1.08,
        "total":             165.82,
    }

    _sample_path = "/tmp/cosmos_benchmark_sample.md"

    _md = write_report(
        system_info=_dummy_system_info,
        bf16_timings=_dummy_bf16_timings,
        fp16_timings=_dummy_fp16_timings,
        output_path=_sample_path,
    )

    print(_md)
    print(f"\n--- Report written to: {_sample_path} ---")
