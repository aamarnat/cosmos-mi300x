#!/usr/bin/env python3
"""save_timing_bf16.py — Aggregate per-stage BF16 timing results.

Loads one or more per-stage timing JSON files, merges them, computes the
total, and writes a single aggregated timing report.
"""

import argparse
import json

# ── Argument parsing ─────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Aggregate per-stage BF16 timing JSONs into a single report.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "--timing-inputs", nargs="+", required=True,
    help="One or more paths to per-stage timing JSON files.",
)
parser.add_argument(
    "--output", default="timing_bf16.json",
    help="Path to the final aggregated timing JSON.",
)
args = parser.parse_args()

# ── Merge timing files ───────────────────────────────────────────────────
timings: dict[str, float] = {}

for path in args.timing_inputs:
    with open(path) as fh:
        stage_timings = json.load(fh)
    timings.update(stage_timings)

timings["total_s"] = sum(timings.values())

# ── Write aggregated report ──────────────────────────────────────────────
with open(args.output, "w") as fh:
    json.dump(timings, fh, indent=2)

print(f"[INFO] BF16 inference complete. Aggregated timing saved to {args.output}")
