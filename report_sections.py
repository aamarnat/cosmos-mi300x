"""report_sections.py — Markdown section renderers for pipeline reports."""
from pathlib import Path

_VID_EXT = (".mp4", ".avi", ".mkv")
_HIP_SEARCH = [Path(".") / "hip_compat.py", Path(__file__).parent / "hip_compat.py",
               Path("/opt/vera/hip_compat.py"), Path("/usr/local/lib/hip_compat.py")]


def _human(n: int) -> str:
    for u, t in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= t:
            return f"{n / t:.2f} {u}"
    return f"{n} B"


def _find_hip() -> "Path | None":
    for p in _HIP_SEARCH:
        try:
            r = p.resolve()
            if r.is_file():
                return r
        except OSError:
            pass
    return None


def render_output_files_section(video_dir: str = ".") -> str:
    """Return a ``## Output Files`` Markdown section.

    Each video row contains raw byte count *and* human-readable size.
    """
    lines: list[str] = ["## Output Files", ""]
    scan = Path(video_dir)
    vids: list[tuple[str, int]] = []
    try:
        if scan.is_dir():
            for p in sorted(scan.iterdir()):
                if p.is_file() and p.suffix.lower() in _VID_EXT:
                    try:
                        vids.append((p.name, p.stat().st_size))
                    except OSError:
                        vids.append((p.name, -1))
    except OSError:
        lines += ["Error: unable to read directory.", ""]
        return "\n".join(lines)
    if not vids:
        lines.append("No output video files found.")
    else:
        lines += ["| File | Size (bytes) | Size |", "| :--- | ---: | ---: |"]
        for name, sz in vids:
            if sz < 0:
                lines.append(f"| `{name}` | _error_ | _error_ |")
            else:
                lines.append(f"| `{name}` | {sz:,} | {_human(sz)} |")
    lines.append("")
    return "\n".join(lines)


def render_notes_section() -> str:
    """Return a ``## Notes`` Markdown section about ROCm patches."""
    lines: list[str] = ["## Notes", ""]
    hip = _find_hip()
    if hip is None:
        lines.append("No ROCm compatibility patches detected.")
    else:
        try:
            src = hip.read_text(encoding="utf-8")
        except OSError:
            lines += [f"Found `{hip.name}` but unable to read it.", ""]
            return "\n".join(lines)
        fns = [l.split("def ")[1].split("(")[0]
               for l in src.splitlines() if l.startswith("def _patch_")]
        lines.append(f"ROCm compatibility patches were applied via `{hip.name}`.")
        if fns:
            lines += ["", "Patches registered:"] + [f"- `{f}`" for f in fns]
    lines.append("")
    return "\n".join(lines)
