import json, os, time, torch


def ensure_output_dir(path):
    """Create *path* and all parents; raise on falsy input."""
    if not path:
        raise ValueError("output path must be a non-empty string")
    os.makedirs(path, exist_ok=True)


class TimingContext:
    """Context manager that times a code section using perf_counter.

    GPU work is synchronized before the elapsed time is recorded so
    that asynchronous kernel launches do not skew measurements.
    """

    def __init__(self):
        self._elapsed = 0.0
        self._start = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self._elapsed = time.perf_counter() - self._start
        return False

    @property
    def elapsed(self):
        """Wall-clock seconds spent inside the context block."""
        return self._elapsed


def save_timing(timing_dict, output_path):
    """Serialise *timing_dict* as pretty-printed JSON to *output_path*."""
    if not timing_dict:
        raise ValueError("timing_dict must be a non-empty mapping")
    with open(output_path, "w") as fh:
        json.dump(timing_dict, fh, indent=2)
