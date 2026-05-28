"""timing_utils — GPU-aware timing helpers (library module, no CLI args)."""

import json
import time


class GpuTimer:
    """Context manager: ``torch.cuda.synchronize()`` on enter/exit, stores
    wall-clock seconds in ``self.elapsed``."""

    def __enter__(self):
        try:
            import torch
            torch.cuda.synchronize()
        except (ImportError, RuntimeError, AssertionError):
            pass  # degrade gracefully when CUDA unavailable
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info):
        try:
            import torch
            torch.cuda.synchronize()
        except (ImportError, RuntimeError, AssertionError):
            pass
        self.elapsed: float = time.perf_counter() - self._start


def print_timing_summary(timing_dict: dict) -> None:
    """Print a formatted table of stage names and durations."""
    if not timing_dict:
        print("(no timing data)")
        return
    col_w = max(len(k) for k in timing_dict) + 2
    hdr = f"{'Stage':<{col_w}}  {'Duration (s)':>12}"
    sep = "-" * len(hdr)
    print(sep, hdr, sep, sep="\n")
    for stage, dur in timing_dict.items():
        print(f"{stage:<{col_w}}  {dur:>12.6f}")
    print(sep)
    print(f"{'TOTAL':<{col_w}}  {sum(timing_dict.values()):>12.6f}")
    print(sep)


def save_timing_json(timing_dict: dict, path: str) -> None:
    """Write *timing_dict* to a JSON file at *path*."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(timing_dict, fh, indent=2)
