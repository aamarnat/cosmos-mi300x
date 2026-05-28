"""markdown_tables.py — GitHub-flavored Markdown table renderers."""

# Timing-dict key → human-readable stage label
_STAGE_KEYS = [
    ("model_load_s",  "Model Load"),
    ("preprocess_s",  "Preprocessing"),
    ("denoise_s",     "Denoising"),
    ("postprocess_s", "Postprocessing"),
    ("total_s",       "Total End-to-End"),
]


def _fmt(value) -> str:
    """Return a 4-decimal fixed-point string, or 'N/A'."""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "N/A"


def _faster(fp16_val, bf16_val) -> str:
    """Return 'FP16', 'BF16', or 'N/A' for the lower of the two values."""
    try:
        fp, bf = float(fp16_val), float(bf16_val)
    except (TypeError, ValueError):
        return "N/A"
    return "BF16" if bf < fp else "FP16"


def _gfm_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GFM pipe table; first column left-aligned, rest right-aligned."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _row(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    seps = ["-" * widths[0]] + ["-" * (widths[i] - 1) + ":" for i in range(1, len(widths))]
    sep_row = "| " + " | ".join(seps) + " |"
    return "\n".join([_row(headers), sep_row, *(_row(r) for r in rows)])


def render_system_info_table(info: dict) -> str:
    """Produce a '## System Information' GFM section from *info*.

    Args:
        info: Arbitrary property→value mapping (e.g. from collect_system_info()).

    Returns:
        Markdown string with a two-column table: | Property | Value |.
    """
    rows = [[str(k), str(v)] for k, v in info.items()]
    return f"## System Information\n\n{_gfm_table(['Property', 'Value'], rows)}"


def render_timing_table(fp16_data: dict, bf16_data: dict) -> str:
    """Produce a '## Timing Breakdown' GFM section.

    Columns: Stage | FP16 (s) | BF16 (s) | Faster Mode.
    Rows: Model Load, Preprocessing, Denoising, Postprocessing, Total End-to-End.

    Args:
        fp16_data: Timing dict for the FP16 run (keys: model_load_s … total_s).
        bf16_data: Timing dict for the BF16 run (same keys).

    Returns:
        Markdown string with the five-row timing comparison table.
    """
    rows: list[list[str]] = []
    for key, label in _STAGE_KEYS:
        fp_val = fp16_data.get(key, "N/A")
        bf_val = bf16_data.get(key, "N/A")
        rows.append([label, _fmt(fp_val), _fmt(bf_val), _faster(fp_val, bf_val)])
    headers = ["Stage", "FP16 (s)", "BF16 (s)", "Faster Mode"]
    return f"## Timing Breakdown\n\n{_gfm_table(headers, rows)}"


def render_precision_comparison(fp16_data: dict, bf16_data: dict) -> str:
    """Produce a '## Precision Comparison' GFM section.

    Emits one sentence stating which mode was faster overall and by what %
    margin.  Falls back gracefully when either total is unavailable.

    Args:
        fp16_data: Timing dict for the FP16 run (must contain 'total_s').
        bf16_data: Timing dict for the BF16 run (must contain 'total_s').

    Returns:
        Markdown string with a single-sentence summary.
    """
    fp_raw = fp16_data.get("total_s", "N/A")
    bf_raw = bf16_data.get("total_s", "N/A")

    try:
        fp_total, bf_total = float(fp_raw), float(bf_raw)
    except (TypeError, ValueError):
        sentence = "Overall precision comparison is unavailable (one or both totals are N/A)."
        return f"## Precision Comparison\n\n{sentence}"

    if fp_total <= 0 or bf_total <= 0:
        sentence = "Overall precision comparison is unavailable (total time must be > 0)."
    elif bf_total < fp_total:
        sentence = f"BF16 was {(fp_total - bf_total) / fp_total * 100:.1f}% faster than FP16 overall."
    elif fp_total < bf_total:
        sentence = f"FP16 was {(bf_total - fp_total) / bf_total * 100:.1f}% faster than BF16 overall."
    else:
        sentence = "FP16 and BF16 completed in identical time overall."

    return f"## Precision Comparison\n\n{sentence}"
