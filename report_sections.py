import os
import glob


def _human_size(size_bytes: int) -> str:
    """Return human-readable size: KB if < 1 MB, MB if < 1 GB, GB otherwise."""
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.2f} KB"
    if size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def render_output_files_section(video_dir: str = '.') -> str:
    """Return a Markdown section listing output video files with sizes."""
    heading = "## Output Files\n\n"
    try:
        files = []
        for ext in ('*.mp4', '*.avi', '*.mkv'):
            files.extend(glob.glob(os.path.join(video_dir, ext)))
    except OSError:
        return heading + f"Directory not found: {video_dir}\n"
    if not files:
        if not os.path.isdir(video_dir):
            return heading + f"Directory not found: {video_dir}\n"
        return heading + "No output video files found.\n"
    files.sort()
    lines = [
        "| Filename | Size (bytes) | Size (human-readable) |",
        "|---|---|---|",
    ]
    for fpath in files:
        name = os.path.basename(fpath)
        try:
            size = os.path.getsize(fpath)
        except OSError:
            size = 0
        lines.append(f"| {name} | {size} | {_human_size(size)} |")
    return heading + "\n".join(lines) + "\n"


def render_notes_section() -> str:
    """Return a Markdown section with ROCm compatibility patch info."""
    heading = "## Notes\n\n"
    search_paths = [
        './hip_compat.py',
        './patches/hip_compat.py',
        '/opt/rocm/patches/hip_compat.py',
    ]
    for path in search_paths:
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    line_count = len(f.readlines())
                return heading + (
                    f"ROCm compatibility patches applied from"
                    f" {path} ({line_count} lines).\n"
                )
            except PermissionError:
                return heading + (
                    f"ROCm compatibility patches found at"
                    f" {path} but file is unreadable.\n"
                )
    return heading + "No ROCm compatibility patches detected.\n"
