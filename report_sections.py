"""report_sections.py — Markdown section renderers for pipeline reports."""
from pathlib import Path

_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv")
_HIP_COMPAT_SEARCH_PATHS = [
    Path(".") / "hip_compat.py",
    Path(__file__).parent / "hip_compat.py",
    Path("/opt/vera/hip_compat.py"),
    Path("/usr/local/lib/hip_compat.py"),
]


# --- Helpers ---------------------------------------------------------------

def _human_size(n_bytes: int) -> str:
    """Return n_bytes as a human-readable KB/MB/GB string."""
    for unit, threshold in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n_bytes >= threshold:
            return f"{n_bytes / threshold:.2f} {unit}"
    return f"{n_bytes} B"


def _find_hip_compat() -> "Path | None":
    """Return the first existing hip_compat.py path, or None."""
    for c in _HIP_COMPAT_SEARCH_PATHS:
        r = c.resolve()
        if r.is_file():
            return r
    return None


# --- Public section renderers ----------------------------------------------

def render_output_files_section(video_dir: str = ".") -> str:
    """Return a Markdown '## Output Files' section.

    Scans *video_dir* for *.mp4, *.avi, *.mkv files, listing each with its
    filename and human-readable size.  States 'No output video files found.'
    when the directory contains none.
    """
    lines = ["## Output Files", ""]
    scan_dir = Path(video_dir)
    videos = (
        sorted(p for p in scan_dir.iterdir()
               if p.is_file() and p.suffix.lower() in _VIDEO_EXTENSIONS)
        if scan_dir.is_dir() else []
    )
    if not videos:
        lines.append("No output video files found.")
    else:
        lines += ["| File | Size |", "| --- | --- |"]
        for p in videos:
            lines.append(f"| `{p.name}` | {_human_size(p.stat().st_size)} |")
    lines.append("")
    return "\n".join(lines)


def render_notes_section() -> str:
    """Return a Markdown '## Notes' section.

    Checks for hip_compat.py in the current directory and common locations.
    If found, summarises the ROCm compatibility patches declared there.
    States 'No ROCm compatibility patches detected.' when absent.
    """
    lines = ["## Notes", ""]
    hip_path = _find_hip_compat()
    if hip_path is None:
        lines.append("No ROCm compatibility patches detected.")
    else:
        src = hip_path.read_text(encoding="utf-8")
        patch_fns = [ln.split("def ")[1].split("(")[0]
                     for ln in src.splitlines() if ln.startswith("def _patch_")]
        lines.append(f"ROCm compatibility patches were applied via `{hip_path.name}`.")
        if patch_fns:
            lines += ["", "Patches registered:"] + [f"- `{fn}`" for fn in patch_fns]
    lines.append("")
    return "\n".join(lines)
