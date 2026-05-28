"""report_sections.py — Markdown section renderers for pipeline reports."""

import os

_VID_EXTS = {".mp4", ".avi", ".mkv"}
_HIP_SEARCH_DIRS = [".", "./patches", "/opt/rocm/patches"]


def _human_readable(n: int) -> str:
    """Format *n* bytes as KB / MB / GB to 2 decimal places."""
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.2f} MB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.2f} KB"
    return f"{n} B"


def render_output_files_section(video_dir: str = ".") -> str:
    """Return a ``## Output Files`` Markdown section.

    Includes a GFM table with raw byte counts *and* human-readable sizes.
    """
    heading = "## Output Files\n\n"
    try:
        entries = list(os.scandir(video_dir))
    except OSError:
        return heading + f"Directory not found: {video_dir}\n"

    videos: list[tuple[str, int]] = []
    for entry in sorted(entries, key=lambda e: e.name):
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in _VID_EXTS:
            try:
                videos.append((entry.name, entry.stat().st_size))
            except OSError:
                videos.append((entry.name, -1))

    if not videos:
        return heading + "No output video files found.\n"

    rows = [
        "| Filename | Size (bytes) | Size (human-readable) |",
        "|---|---|---|",
    ]
    for name, size in videos:
        if size < 0:
            rows.append(f"| {name} | error | error |")
        else:
            rows.append(f"| {name} | {size} | {_human_readable(size)} |")
    return heading + "\n".join(rows) + "\n"


def render_notes_section() -> str:
    """Return a ``## Notes`` Markdown section about ROCm patches."""
    heading = "## Notes\n\n"
    fname = "hip_compat.py"

    for search_dir in _HIP_SEARCH_DIRS:
        fpath = os.path.join(search_dir, fname)
        if os.path.isfile(fpath):
            try:
                with open(fpath, encoding="utf-8") as fh:
                    line_count = sum(1 for _ in fh)
            except PermissionError:
                return heading + (
                    f"Found `{fpath}` but it could not be read (permission denied).\n"
                )
            return heading + (
                f"ROCm compatibility patches were applied via `{fpath}` "
                f"({line_count} lines).\n"
            )

    return heading + "No ROCm compatibility patches detected.\n"
