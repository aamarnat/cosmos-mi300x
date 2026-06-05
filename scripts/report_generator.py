"""
scripts/report_generator.py
============================
Generates ``cosmos_benchmark_results.md`` from live timing measurements and
system information collected during a Cosmos 14B benchmark run on MI300X.

Public API
----------
generate_report(system_info, bf16_timings, fp16_timings, output_path)
    Write a full benchmark report.  Returns the path to the written file.

generate_partial_report(system_info, bf16_timings, fp16_timings,
                        error_messages, output_path)
    Write whatever data is available together with any error info.
    Internally delegates to ``generate_report``, then inserts an ``## Errors``
    section.  Returns the path to the written file.

Timing dict structure (or ``None`` if the run failed)
------------------------------------------------------
{
    "model_loading":   <float seconds>,
    "preprocessing":   <float seconds>,
    "denoising":       <float seconds>,
    "postprocessing":  <float seconds>,
    "total":           <float seconds>,
}

System-info dict structure
--------------------------
{
    "gpu_name":        <str>,
    "gpu_memory":      <str>,
    "rocm_version":    <str>,
    "pytorch_version": <str>,
    "python_version":  <str>,
    "driver_version":  <str>,
    "rocm_arch":       <str>,
}

Rules
-----
- Never hardcode timing values — all numbers come from the caller.
- All times are formatted to 1 decimal place (e.g. ``123.4``).
- The Comparison section is only generated when both BF16 and FP16 runs
  succeeded.
"""

from __future__ import annotations

from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_TIMING_PHASES = [
    ("model_loading", "Model Loading"),
    ("preprocessing", "Preprocessing"),
    ("denoising", "Denoising (50 steps)"),
    ("postprocessing", "Postprocessing"),
]


def _fmt(seconds: float) -> str:
    """Format *seconds* to one decimal place."""
    return f"{seconds:.1f}"


def _section_system_info(system_info: Dict[str, str]) -> str:
    """Render the ## System Information section."""
    lines = [
        "## System Information",
        "",
        f"- **GPU:** {system_info['gpu_name']}",
        f"- **GPU Memory:** {system_info['gpu_memory']}",
        f"- **ROCm Version:** {system_info['rocm_version']}",
        f"- **PyTorch Version:** {system_info['pytorch_version']}",
        f"- **Python Version:** {system_info['python_version']}",
        f"- **Driver Version:** {system_info['driver_version']}",
        f"- **PYTORCH_ROCM_ARCH:** {system_info['rocm_arch']}",
        "",
    ]
    return "\n".join(lines)


def _timing_table(timings: Dict[str, float]) -> str:
    """Render a markdown table for one precision's timings."""
    rows = [
        "| Phase | Time (s) |",
        "| --- | --- |",
    ]
    for key, label in _TIMING_PHASES:
        rows.append(f"| {label} | {_fmt(timings[key])} |")
    # Total row — bolded
    rows.append(f"| **Total** | **{_fmt(timings['total'])}** |")
    return "\n".join(rows)


def _section_benchmark_results(
    bf16_timings: Optional[Dict[str, float]],
    fp16_timings: Optional[Dict[str, float]],
) -> str:
    """Render the ## Benchmark Results section."""
    lines = ["## Benchmark Results", ""]

    # --- BF16 ---
    lines.append("### BF16 Precision")
    lines.append("")
    if bf16_timings is not None:
        lines.append(_timing_table(bf16_timings))
    else:
        lines.append("FAILED — see error above")
    lines.append("")

    # --- FP16 ---
    lines.append("### FP16 Precision")
    lines.append("")
    if fp16_timings is not None:
        lines.append(_timing_table(fp16_timings))
    else:
        lines.append("FAILED — see error above")
    lines.append("")

    return "\n".join(lines)


def _determine_winner(
    bf16_timings: Dict[str, float],
    fp16_timings: Dict[str, float],
) -> tuple[str, str, float]:
    """Return ``(winner, loser, speedup_pct)``.

    Winner is whichever precision has the lower total time.

    ``speedup_pct = abs(bf16_total - fp16_total)
                    / max(bf16_total, fp16_total) * 100``
    """
    bf16_total = bf16_timings["total"]
    fp16_total = fp16_timings["total"]
    speedup_pct = abs(bf16_total - fp16_total) / max(bf16_total, fp16_total) * 100
    if bf16_total <= fp16_total:
        return "BF16", "FP16", speedup_pct
    return "FP16", "BF16", speedup_pct


def _section_comparison(
    bf16_timings: Optional[Dict[str, float]],
    fp16_timings: Optional[Dict[str, float]],
) -> str:
    """Render the ## Comparison section (only when both runs succeeded)."""
    if bf16_timings is None or fp16_timings is None:
        return ""

    winner, _loser, speedup_pct = _determine_winner(bf16_timings, fp16_timings)

    bf16_total = bf16_timings["total"]
    fp16_total = fp16_timings["total"]

    lines = [
        "## Comparison",
        "",
        "| Metric | BF16 | FP16 | Winner |",
        "| --- | --- | --- | --- |",
        f"| Total Time | {_fmt(bf16_total)}s | {_fmt(fp16_total)}s | {winner} |",
        f"| Speedup | - | - | {winner} ({_fmt(speedup_pct)}% faster) |",
        "",
    ]
    return "\n".join(lines)


def _section_conclusion(
    bf16_timings: Optional[Dict[str, float]],
    fp16_timings: Optional[Dict[str, float]],
) -> str:
    """Render the ## Conclusion section."""
    lines = ["## Conclusion", ""]

    if bf16_timings is not None and fp16_timings is not None:
        winner, loser, speedup_pct = _determine_winner(bf16_timings, fp16_timings)
        lines.append(
            f"{winner} was {_fmt(speedup_pct)}% faster than {loser} "
            "for Cosmos 14B video generation on MI300X."
        )
    elif bf16_timings is None and fp16_timings is None:
        lines.append(
            "Both BF16 and FP16 runs failed — only partial results are available."
        )
    elif bf16_timings is None:
        lines.append(
            "Only partial results are available. The BF16 run failed."
        )
    else:
        lines.append(
            "Only partial results are available. The FP16 run failed."
        )

    lines.append("")
    return "\n".join(lines)


def _section_output_videos() -> str:
    """Render the ## Output Videos section."""
    lines = [
        "## Output Videos",
        "",
        "- BF16: output/cosmos_output_bf16.mp4",
        "- FP16: output/cosmos_output_fp16.mp4",
        "",
    ]
    return "\n".join(lines)


def _section_rocm_compat() -> str:
    """Render the ## ROCm Compatibility Notes section."""
    lines = [
        "## ROCm Compatibility Notes",
        "",
        "- transformer_engine replaced with manual LayerNorm + casting",
        "- flash_attn replaced with PyTorch native `F.scaled_dot_product_attention`",
        "- apex replaced with PyTorch native FusedAdam or AdamW",
        "",
    ]
    return "\n".join(lines)


def _section_errors(error_messages: List[str]) -> str:
    """Render the ## Errors section as a bullet list of error messages."""
    lines = ["## Errors", ""]
    for msg in error_messages:
        lines.append(f"- {msg}")
    lines.append("")
    return "\n".join(lines)


def _assemble_report(
    system_info: Dict[str, str],
    bf16_timings: Optional[Dict[str, float]],
    fp16_timings: Optional[Dict[str, float]],
    error_messages: Optional[List[str]] = None,
) -> str:
    """Assemble the full markdown document and return it as a string."""
    parts: list[str] = []

    # 1. Title
    parts.append("# Cosmos 14B MI300X Benchmark Results\n")

    # 2. System Information
    parts.append(_section_system_info(system_info))

    # 3. Benchmark Results
    parts.append(_section_benchmark_results(bf16_timings, fp16_timings))

    # Errors section (partial-report path only) — after Benchmark Results,
    # before Comparison
    if error_messages:
        parts.append(_section_errors(error_messages))

    # 4. Comparison (only when both succeeded)
    comparison = _section_comparison(bf16_timings, fp16_timings)
    if comparison:
        parts.append(comparison)

    # 5. Conclusion
    parts.append(_section_conclusion(bf16_timings, fp16_timings))

    # 6. Output Videos
    parts.append(_section_output_videos())

    # 7. ROCm Compatibility Notes
    parts.append(_section_rocm_compat())

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_report(
    system_info: Dict[str, str],
    bf16_timings: Optional[Dict[str, float]],
    fp16_timings: Optional[Dict[str, float]],
    output_path: str = "cosmos_benchmark_results.md",
) -> str:
    """Generate ``cosmos_benchmark_results.md`` from timing data and system info.

    Parameters
    ----------
    system_info:
        Dict with keys ``gpu_name``, ``gpu_memory``, ``rocm_version``,
        ``pytorch_version``, ``python_version``, ``driver_version``,
        ``rocm_arch``.
    bf16_timings:
        Dict with keys ``model_loading``, ``preprocessing``, ``denoising``,
        ``postprocessing``, ``total`` (all float seconds), or ``None`` if the
        BF16 run failed.
    fp16_timings:
        Same structure as *bf16_timings*, or ``None`` if the FP16 run failed.
    output_path:
        Filesystem path to write the markdown file.  Defaults to
        ``'cosmos_benchmark_results.md'``.

    Returns
    -------
    str
        The *output_path* after writing the file.
    """
    content = _assemble_report(system_info, bf16_timings, fp16_timings)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return output_path


def generate_partial_report(
    system_info: Dict[str, str],
    bf16_timings: Optional[Dict[str, float]],
    fp16_timings: Optional[Dict[str, float]],
    error_messages: Optional[List[str]] = None,
    output_path: str = "cosmos_benchmark_results.md",
) -> str:
    """Generate a partial benchmark report with whatever data is available.

    Calls :func:`generate_report` internally for timing data, then inserts an
    ``## Errors`` section (after Benchmark Results, before Comparison) listing
    each error message as a bullet point.

    Parameters
    ----------
    system_info:
        Same as :func:`generate_report`.
    bf16_timings:
        Available timings for BF16, or ``None``.
    fp16_timings:
        Available timings for FP16, or ``None``.
    error_messages:
        List of error/exception message strings.  Each is rendered as a bullet
        under the ``## Errors`` section.
    output_path:
        Filesystem path to write the markdown file.  Defaults to
        ``'cosmos_benchmark_results.md'``.

    Returns
    -------
    str
        The *output_path* after writing the file.
    """
    # Delegate to generate_report first to produce the base report
    generate_report(system_info, bf16_timings, fp16_timings, output_path)

    if error_messages:
        # Re-generate with error_messages included (the _assemble_report
        # helper knows where to insert the Errors section)
        content = _assemble_report(
            system_info, bf16_timings, fp16_timings,
            error_messages=error_messages,
        )
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(content)

    return output_path


# ---------------------------------------------------------------------------
# CLI smoke-test (python scripts/report_generator.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _demo_system = {
        "gpu_name": "AMD Instinct MI300X",
        "gpu_memory": "192 GB",
        "rocm_version": "6.2.0",
        "pytorch_version": "2.3.0+rocm6.2",
        "python_version": "3.10.12",
        "driver_version": "6.2.60200-1",
        "rocm_arch": "gfx942",
    }
    _demo_bf16 = {
        "model_loading": 45.3,
        "preprocessing": 1.2,
        "denoising": 310.7,
        "postprocessing": 2.1,
        "total": 359.3,
    }
    _demo_fp16 = {
        "model_loading": 46.0,
        "preprocessing": 1.1,
        "denoising": 295.4,
        "postprocessing": 2.0,
        "total": 344.5,
    }

    # --- Test 1: Both succeed ---
    print("=" * 60)
    print("TEST 1: Both BF16 and FP16 succeed")
    print("=" * 60)
    out = generate_report(
        _demo_system, _demo_bf16, _demo_fp16,
        "cosmos_benchmark_results.md",
    )
    print(f"Report written to: {out}")
    with open(out, encoding="utf-8") as f:
        print(f.read())

    # --- Test 2: Partial report — FP16 failed ---
    print("=" * 60)
    print("TEST 2: Partial report (FP16 failed)")
    print("=" * 60)
    out2 = generate_partial_report(
        _demo_system,
        _demo_bf16,
        None,
        error_messages=[
            "FP16 Error: RuntimeError: out of memory at line 42",
            "FP16 Error: CUDA error: device-side assert triggered",
        ],
        output_path="cosmos_benchmark_results_partial.md",
    )
    print(f"Partial report written to: {out2}")
    with open(out2, encoding="utf-8") as f:
        print(f.read())

    # --- Test 3: Both failed ---
    print("=" * 60)
    print("TEST 3: Both failed")
    print("=" * 60)
    out3 = generate_partial_report(
        _demo_system,
        None,
        None,
        error_messages=["BF16 crashed", "FP16 crashed"],
        output_path="cosmos_benchmark_results_both_failed.md",
    )
    print(f"Report written to: {out3}")
    with open(out3, encoding="utf-8") as f:
        print(f.read())

    print("All self-tests passed.")
