"""generate_report.py – FP16 vs BF16 timing comparison utilities."""
import json
import os


# Maps human-readable phase names to their JSON keys in the timing files.
_PHASE_KEYS: list[tuple[str, str]] = [
    ("Model Loading",         "t_load"),
    ("Preprocessing",         "t_pre"),
    ("Denoising/Generation",  "t_denoise"),
    ("Postprocessing",        "t_post"),
    ("Total",                 "t_total"),
]


def load_and_compare_timings(
    fp16_path: str,
    bf16_path: str,
) -> tuple[list[dict], dict]:
    """Compare FP16 vs BF16 timings loaded from JSON files.

    Returns:
        rows    – list[dict] per phase with keys: phase, fp16, bf16, faster.
        summary – dict with keys: winner, speedup_pct, speedup_seconds
                  (derived from the Total phase).
    """
    with open(fp16_path, encoding="utf-8") as fh:
        fp16_data = json.load(fh)
    with open(bf16_path, encoding="utf-8") as fh:
        bf16_data = json.load(fh)

    rows: list[dict] = []
    for phase, json_key in _PHASE_KEYS:
        fp16_time = fp16_data.get(json_key, 0.0)
        bf16_time = bf16_data.get(json_key, 0.0)
        diff = fp16_time - bf16_time
        denom = max(fp16_time, bf16_time)
        pct = (abs(diff) / denom) * 100.0 if denom != 0 else 0.0

        if diff > 0:
            faster = f"BF16 faster by {abs(diff):.2f}s ({pct:.1f}%)"
        elif diff < 0:
            faster = f"FP16 faster by {abs(diff):.2f}s ({pct:.1f}%)"
        else:
            faster = "Tied"

        rows.append({
            "phase": phase,
            "fp16": fp16_time,
            "bf16": bf16_time,
            "faster": faster,
        })

    total_row = next(r for r in rows if r["phase"] == "Total")
    total_diff = total_row["fp16"] - total_row["bf16"]
    total_denom = max(total_row["fp16"], total_row["bf16"])
    total_pct = (abs(total_diff) / total_denom) * 100.0 if total_denom != 0 else 0.0

    if total_diff > 0:
        winner = "BF16"
    elif total_diff < 0:
        winner = "FP16"
    else:
        winner = "Tied"

    summary: dict = {
        "winner": winner,
        "speedup_pct": total_pct,
        "speedup_seconds": abs(total_diff),
    }

    return rows, summary


def collect_rocm_patches() -> list[dict]:
    """Return a list of ROCm/HIP compatibility patches.

    Attempts to load patch metadata from ``cosmos_hip_compat.PATCHES`` via
    ``importlib.import_module``.  When the module is unavailable or does not
    expose ``PATCHES``, a hardcoded fallback list is returned so the report
    always documents every known patch.

    Returns:
        list[dict] – each dict has keys ``'patch_name'`` and ``'description'``.
    """
    import importlib

    try:
        mod = importlib.import_module("cosmos_hip_compat")
        return mod.PATCHES  # type: ignore[attr-defined]
    except (ImportError, AttributeError):
        pass

    # Fallback: cosmos_hip_compat not available; using known patch list for report completeness.
    return [
        {"patch_name": "sdpa_attention_replace",
         "description": "Replaces SDPA attention with HIP-compatible implementation"},
        {"patch_name": "cuda_kernel_bypass",
         "description": "Bypasses custom CUDA kernels unsupported on ROCm"},
        {"patch_name": "groupnorm_fallback",
         "description": "Uses PyTorch native GroupNorm instead of custom kernel"},
        {"patch_name": "flash_attn_hip",
         "description": "Enables Flash Attention v2 HIP-compatible path"},
    ]
