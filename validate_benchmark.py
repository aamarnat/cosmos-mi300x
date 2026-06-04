#!/usr/bin/env python3
"""
validate_benchmark.py
=====================
Validates all benchmark outputs produced by the Cosmos 2.5 Predict 14B
benchmark run on AMD MI300X.

Checks performed
----------------
1. File existence   — report MD, BF16 MP4, FP16 MP4
2. Report content   — system info, per-precision timing tables,
                      comparison table, conclusion, total time rows
3. Video integrity  — openable, ≥20 frames, duration ≈4.8 s (±1 s)
4. Timing sanity    — model_loading >5 s, denoising >10 s, total <600 s

Exit codes
----------
0 — ALL checks passed
1 — at least one check failed
"""

from __future__ import annotations

import os
import re
import sys
import traceback
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

OUTPUT_DIR   = "/workspace/output"
REPORT_PATH  = os.path.join(OUTPUT_DIR, "cosmos_benchmark_results.md")
BF16_VIDEO   = os.path.join(OUTPUT_DIR, "cosmos_bf16.mp4")
FP16_VIDEO   = os.path.join(OUTPUT_DIR, "cosmos_fp16.mp4")

# ---------------------------------------------------------------------------
# Result accumulator
# ---------------------------------------------------------------------------

# Each entry: (check_name: str, passed: bool, detail: str)
Results: List[Tuple[str, bool, str]] = []


def record(name: str, passed: bool, detail: str = "") -> bool:
    Results.append((name, passed, detail))
    return passed


# ---------------------------------------------------------------------------
# 1. File existence checks
# ---------------------------------------------------------------------------

def check_file_existence() -> None:
    for label, path in [
        ("Report MD exists & non-empty",  REPORT_PATH),
        ("BF16 MP4 exists & non-empty",   BF16_VIDEO),
        ("FP16 MP4 exists & non-empty",   FP16_VIDEO),
    ]:
        exists    = os.path.isfile(path)
        non_empty = exists and os.path.getsize(path) > 0
        ok        = exists and non_empty
        detail    = (
            f"size={os.path.getsize(path)} bytes" if ok
            else ("file is empty" if exists else "file not found")
        )
        record(label, ok, detail)


# ---------------------------------------------------------------------------
# 2. Report completeness checks
# ---------------------------------------------------------------------------

# Phases that must appear in each precision's timing table
REQUIRED_PHASES = ["load", "preprocess", "denoise", "postprocess"]

# Case-insensitive patterns that must match a table row's phase cell
PHASE_PATTERNS = {
    "load":        re.compile(r"model\s+load", re.IGNORECASE),
    "preprocess":  re.compile(r"preprocess",   re.IGNORECASE),
    "denoise":     re.compile(r"denois",        re.IGNORECASE),
    "postprocess": re.compile(r"postprocess",  re.IGNORECASE),
}

# Pattern for the "Total End-to-End" row — captures the numeric value
TOTAL_ROW_RE = re.compile(
    r"\|\s*\*{0,2}Total End-to-End\*{0,2}\s*\|\s*([\d.]+)\s*\|",
    re.IGNORECASE,
)

def _section_text(md: str, heading: str) -> str:
    """Return the text between *heading* and the next same-or-higher heading."""
    pattern = re.compile(
        r"^#{1,3}\s+" + re.escape(heading) + r".*?$",
        re.IGNORECASE | re.MULTILINE,
    )
    m = pattern.search(md)
    if not m:
        return ""
    start = m.end()
    # find next heading of same or higher level
    next_heading = re.search(r"^#{1,3}\s+", md[start:], re.MULTILINE)
    end = start + next_heading.start() if next_heading else len(md)
    return md[start:end]


def _has_all_phases(section: str) -> Tuple[bool, str]:
    missing = []
    for phase, pat in PHASE_PATTERNS.items():
        if not pat.search(section):
            missing.append(phase)
    if missing:
        return False, f"missing phases: {', '.join(missing)}"
    return True, "all 4 phases present"


def check_report_completeness(md: str) -> None:
    # 2a. System info section contains GPU, ROCm, PyTorch
    sysinfo = _section_text(md, "System Information")
    gpu_ok   = bool(re.search(r"GPU",            sysinfo, re.IGNORECASE))
    rocm_ok  = bool(re.search(r"ROCm",           sysinfo, re.IGNORECASE))
    torch_ok = bool(re.search(r"PyTorch",        sysinfo, re.IGNORECASE))
    record("System info: GPU model present",       gpu_ok,   "")
    record("System info: ROCm version present",    rocm_ok,  "")
    record("System info: PyTorch version present", torch_ok, "")

    # 2b/2c. BF16 and FP16 timing tables
    for precision in ("BF16", "FP16"):
        heading = f"Timing Results — {precision}"
        section = _section_text(md, heading)
        if not section:
            # try alternative heading without em-dash
            heading_alt = f"Timing Results - {precision}"
            section = _section_text(md, heading_alt)
        found = bool(section.strip())
        record(f"{precision} timing section exists", found, heading)
        if found:
            ok, detail = _has_all_phases(section)
            record(f"{precision} timing table: all 4 phases", ok, detail)
        else:
            record(f"{precision} timing table: all 4 phases", False, "section not found")

    # 2d. Comparison table exists
    cmp_section = _section_text(md, "Comparison")
    cmp_ok = bool(re.search(r"\|.*BF16.*\|.*FP16.*\|", cmp_section, re.IGNORECASE))
    record("Comparison table exists", cmp_ok, "")

    # 2e. Conclusion names a faster precision
    conclusion = _section_text(md, "Conclusion")
    names_precision = bool(
        re.search(r"\b(BF16|FP16|Tie)\b", conclusion, re.IGNORECASE)
    )
    # Strip markdown horizontal rules and excess whitespace from the detail
    conclusion_detail = re.sub(r"\n[-]{3,}", "", conclusion).strip()[:80]
    record("Conclusion names faster precision", names_precision, conclusion_detail)

    # 2f. Total end-to-end time reported for BF16 and FP16
    # We look for exactly 2 "Total End-to-End" rows (one per precision table)
    total_matches = TOTAL_ROW_RE.findall(md)
    # The validation section will add its own rows; filter before that section
    md_before_validation = md.split("## Validation")[0] if "## Validation" in md else md
    total_matches_pre = TOTAL_ROW_RE.findall(md_before_validation)
    bf16_total_ok = len(total_matches_pre) >= 1
    fp16_total_ok = len(total_matches_pre) >= 2
    record(
        "BF16 total end-to-end time reported",
        bf16_total_ok,
        f"found {len(total_matches_pre)} total-time row(s)",
    )
    record(
        "FP16 total end-to-end time reported",
        fp16_total_ok,
        f"found {len(total_matches_pre)} total-time row(s)",
    )


# ---------------------------------------------------------------------------
# 3. Video validation
# ---------------------------------------------------------------------------

TARGET_DURATION   = 4.8   # seconds
DURATION_TOLERANCE = 1.0   # ±1 s
MIN_FRAMES        = 20


def _validate_video(path: str, label: str) -> None:
    """Open *path* with imageio (v3 preferred, legacy fallback) and record checks."""
    fail_open   = f"{label}: opens without error"
    fail_frames = f"{label}: frame count >= {MIN_FRAMES}"
    fail_dur    = f"{label}: duration ≈ {TARGET_DURATION}s"

    # ---- attempt imageio.v3 (preferred) -----------------------------------
    try:
        import imageio.v3 as iio  # type: ignore

        # immeta gives fps and duration cheaply without decoding all frames
        meta     = iio.immeta(path)
        fps_val  = float(meta.get("fps",      5.0) or 5.0)
        duration = float(meta.get("duration", 0.0) or 0.0)

        # Read all frames to get an exact count and confirm readability
        frames      = iio.imread(path, index=None)
        frame_count = int(frames.shape[0]) if hasattr(frames, "shape") else len(frames)

        # Derive duration from frames+fps when metadata is absent
        if duration <= 0.0 and fps_val > 0:
            duration = frame_count / fps_val

        opened = True

    except ImportError:
        # ---- fallback: legacy imageio -------------------------------------
        try:
            import imageio  # type: ignore
            reader      = imageio.get_reader(path)
            meta        = reader.get_meta_data()
            frames_list = list(reader)
            reader.close()
            opened      = True
            frame_count = len(frames_list)
            fps_val     = float(meta.get("fps", 5.0) or 5.0)
            duration    = float(meta.get("duration", 0.0) or 0.0)
            if duration <= 0.0 and fps_val > 0:
                duration = frame_count / fps_val
        except Exception as exc:
            record(fail_open,   False, str(exc)[:80])
            record(fail_frames, False, "could not open video")
            record(fail_dur,    False, "could not open video")
            return

    except Exception as exc:
        record(fail_open,   False, str(exc)[:80])
        record(fail_frames, False, "could not open video")
        record(fail_dur,    False, "could not open video")
        return

    record(fail_open, opened,
           f"{frame_count} frames @ {fps_val} fps, duration={duration:.2f}s")

    # 3b. Frame count >= 20
    frames_ok = frame_count >= MIN_FRAMES
    record(
        fail_frames,
        frames_ok,
        f"got {frame_count} frames",
    )

    # 3c. Duration ≈ 4.8 s ±1 s
    dur_ok = abs(duration - TARGET_DURATION) <= DURATION_TOLERANCE
    record(
        fail_dur,
        dur_ok,
        f"computed duration = {duration:.2f}s (tolerance ±{DURATION_TOLERANCE}s)",
    )


def check_videos() -> None:
    _validate_video(BF16_VIDEO, "BF16 video")
    _validate_video(FP16_VIDEO, "FP16 video")


# ---------------------------------------------------------------------------
# 4. Timing sanity checks
# ---------------------------------------------------------------------------

# Named-group patterns to pull numeric seconds out of timing rows
TIMING_RE = {
    "model_loading": re.compile(
        r"\|\s*(?:Model\s+Load(?:ing)?)\s*\|\s*([\d.]+)\s*\|", re.IGNORECASE
    ),
    "denoising": re.compile(
        r"\|\s*Denois(?:ing)?[^|]*\|\s*([\d.]+)\s*\|", re.IGNORECASE
    ),
    "total": re.compile(
        r"\|\s*\*{0,2}Total End-to-End\*{0,2}\s*\|\s*([\d.]+)\s*\|", re.IGNORECASE
    ),
}


def _extract_timings(md: str) -> dict[str, list[float]]:
    """Extract all numeric values for each timing key from the report."""
    md_pre = md.split("## Validation")[0] if "## Validation" in md else md
    out: dict[str, list[float]] = {k: [] for k in TIMING_RE}
    for key, pat in TIMING_RE.items():
        for m in pat.finditer(md_pre):
            try:
                out[key].append(float(m.group(1)))
            except ValueError:
                pass
    return out


def check_timing_sanity(md: str) -> None:
    timings = _extract_timings(md)

    # Model loading > 5 s  (check both BF16 and FP16; use the minimum found)
    load_vals = timings["model_loading"]
    if load_vals:
        load_min = min(load_vals)
        load_ok  = load_min > 5.0
        record(
            "Timing: model loading > 5s",
            load_ok,
            f"min found = {load_min:.2f}s (from {len(load_vals)} run(s))",
        )
    else:
        record("Timing: model loading > 5s", False, "no model loading timing found in report")

    # Denoising time > 10 s
    den_vals = timings["denoising"]
    # filter out per-step rows (they appear as sub-rows without "Denoising" keyword
    # in our regex, but let's still verify the minimum is reasonable)
    if den_vals:
        den_min = min(den_vals)
        den_ok  = den_min > 10.0
        record(
            "Timing: denoising > 10s",
            den_ok,
            f"min found = {den_min:.2f}s",
        )
    else:
        record("Timing: denoising > 10s", False, "no denoising timing found in report")

    # Total time < 600 s
    total_vals = timings["total"]
    if total_vals:
        total_max = max(total_vals)
        total_ok  = total_max < 600.0
        record(
            "Timing: total time < 600s",
            total_ok,
            f"max found = {total_max:.2f}s",
        )
    else:
        record("Timing: total time < 600s", False, "no total timing found in report")


# ---------------------------------------------------------------------------
# 5. Output helpers
# ---------------------------------------------------------------------------

COL_NAME   = 52
COL_STATUS =  6
COL_DETAIL = 40

_PASS = "PASS"
_FAIL = "FAIL"


def _row_str(name: str, passed: bool, detail: str) -> str:
    status = _PASS if passed else _FAIL
    return f"  {name:<{COL_NAME}}  {status:<{COL_STATUS}}  {detail}"


def print_summary() -> None:
    separator = "-" * (COL_NAME + COL_STATUS + COL_DETAIL + 6)
    header    = f"  {'Check':<{COL_NAME}}  {'Result':<{COL_STATUS}}  {'Detail'}"
    print("\n" + separator)
    print("  VALIDATION SUMMARY")
    print(separator)
    print(header)
    print(separator)
    for name, passed, detail in Results:
        print(_row_str(name, passed, detail[:COL_DETAIL]))
    print(separator)
    total   = len(Results)
    passed  = sum(1 for _, p, _ in Results if p)
    failed  = total - passed
    print(f"  {passed}/{total} checks passed  |  {failed} failed")
    print(separator + "\n")


def append_validation_section(report_path: str) -> None:
    """Append (or replace) a ## Validation section in the markdown report."""
    try:
        with open(report_path, "r", encoding="utf-8") as fh:
            content = fh.read()
    except OSError:
        content = ""

    # Strip any previous validation section
    if "## Validation" in content:
        content = content[: content.index("## Validation")].rstrip() + "\n"

    lines = [
        "",
        "---",
        "",
        "## Validation",
        "",
        "| Check | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for name, passed, detail in Results:
        status = _PASS if passed else _FAIL
        # Escape pipe chars inside cells
        safe_name   = name.replace("|", "\\|")
        safe_detail = detail.replace("|", "\\|")[:80]
        lines.append(f"| {safe_name} | {status} | {safe_detail} |")

    total  = len(Results)
    passed = sum(1 for _, p, _ in Results if p)
    lines += [
        "",
        f"**{passed}/{total} checks passed.**",
        "",
    ]

    new_content = content + "\n".join(lines)

    try:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write(new_content)
        print(f"[validate_benchmark] Validation section appended to {report_path}")
    except OSError as exc:
        print(f"[validate_benchmark] WARNING: could not write validation section: {exc}",
              file=sys.stderr)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> int:
    # ---- 1. File existence ------------------------------------------------
    check_file_existence()

    # ---- Load report for further checks -----------------------------------
    md_content = ""
    if os.path.isfile(REPORT_PATH) and os.path.getsize(REPORT_PATH) > 0:
        try:
            with open(REPORT_PATH, "r", encoding="utf-8") as fh:
                md_content = fh.read()
        except OSError as exc:
            print(f"[validate_benchmark] ERROR reading report: {exc}", file=sys.stderr)

    # ---- 2. Report completeness -------------------------------------------
    if md_content:
        check_report_completeness(md_content)
    else:
        for name in [
            "System info: GPU model present",
            "System info: ROCm version present",
            "System info: PyTorch version present",
            "BF16 timing section exists",
            "BF16 timing table: all 4 phases",
            "FP16 timing section exists",
            "FP16 timing table: all 4 phases",
            "Comparison table exists",
            "Conclusion names faster precision",
            "BF16 total end-to-end time reported",
            "FP16 total end-to-end time reported",
        ]:
            record(name, False, "report unavailable")

    # ---- 3. Video validation ----------------------------------------------
    check_videos()

    # ---- 4. Timing sanity -------------------------------------------------
    if md_content:
        check_timing_sanity(md_content)
    else:
        for name in [
            "Timing: model loading > 5s",
            "Timing: denoising > 10s",
            "Timing: total time < 600s",
        ]:
            record(name, False, "report unavailable")

    # ---- 5. Output --------------------------------------------------------
    print_summary()
    append_validation_section(REPORT_PATH)

    all_passed = all(passed for _, passed, _ in Results)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
