"""timing_loader.py — Load per-precision timing JSON files for report generation."""

import json

# Keys expected in each timing JSON file.
_TIMING_KEYS = [
    "model_load_s",
    "preprocess_s",
    "denoise_s",
    "postprocess_s",
    "total_s",
]


def _empty_timing() -> dict:
    """Return a timing dict with every key set to 'N/A'."""
    return {key: "N/A" for key in _TIMING_KEYS}


def _load_one(path: str) -> dict:
    """Load timing JSON from *path*.

    Returns a dict with all expected keys.  Missing keys default to 'N/A'.
    On any I/O or parse error the full _empty_timing() dict is returned.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return _empty_timing()
        result = _empty_timing()
        for key in _TIMING_KEYS:
            if key in data:
                result[key] = data[key]
        return result
    except (OSError, json.JSONDecodeError):
        return _empty_timing()


def load_timing_data(fp16_path: str, bf16_path: str) -> tuple[dict, dict]:
    """Load FP16 and BF16 timing dicts from the given JSON file paths.

    Args:
        fp16_path: Path to the FP16 timing JSON file.
        bf16_path: Path to the BF16 timing JSON file.

    Returns:
        A (fp16_dict, bf16_dict) tuple.  Each dict has the five timing keys;
        any unavailable value is the string 'N/A'.
    """
    return _load_one(fp16_path), _load_one(bf16_path)
