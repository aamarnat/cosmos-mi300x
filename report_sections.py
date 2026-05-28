import os
import glob


def _human_size(size_bytes: int) -> str:
    """Return human-readable size: B, KB, MB, or GB to 2 decimal places."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.2f} KB"
    if size_bytes < 1024 ** 3:
        return f"{size_bytes / 1024 ** 2:.2f} MB"
    return f"{size_bytes / 1024 ** 3:.2f} GB"


def render_output_files_section(video_dir: str = '.') -> str:
    """Return a Markdown section listing video files with sizes."""
    heading = "## Output Files\n\n"
    if not os.path.isdir(video_dir):
        return heading + f"Directory not found: {video_dir}\n"
    files = []
    for ext in ('*.mp4', '*.avi', '*.mkv'):
        files.extend(glob.glob(os.path.join(video_dir, ext)))
    if not files:
        return heading + "No output video files found.\n"
    rows = ["| Filename | Size (bytes) | Size (human-readable) |",
            "|---|---|---|"]
    for f in sorted(files):
        try:
            sz = os.path.getsize(f)
            rows.append(f"| {os.path.basename(f)} | {sz} | {_human_size(sz)} |")
        except OSError:
            rows.append(f"| {os.path.basename(f)} | error | error |")
    return heading + "\n".join(rows) + "\n"


def render_notes_section() -> str:
    """Return a Markdown section about ROCm compatibility patches."""
    heading = "## Notes\n\n"
    search_paths = [
        './hip_compat.py',
        './patches/hip_compat.py',
        '/opt/rocm/patches/hip_compat.py',
    ]
    for path in search_paths:
        if not os.path.isfile(path):
            continue
        try:
            with open(path) as f:
                line_count = len(f.readlines())
            return heading + (f"ROCm compatibility patches applied from"
                              f" {path} ({line_count} lines).\n")
        except PermissionError:
            return heading + (f"ROCm compatibility patches found at"
                              f" {path} but file is unreadable.\n")
    return heading + "No ROCm compatibility patches detected.\n"
