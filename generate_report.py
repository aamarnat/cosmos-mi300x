"""generate_report.py — CLI entry point for the Cosmos benchmark report."""

import argparse

from system_info import collect_system_info
from timing_loader import load_timing_data
from report_sections import (
    render_output_files_section,
    render_notes_section,
)
from markdown_tables import render_system_info_table, render_timing_table, render_precision_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Cosmos benchmark Markdown report.",
    )
    parser.add_argument(
        "--fp16-timing",
        default="timing_fp16.json",
        metavar="FILE",
        help="Path to FP16 timing JSON (default: timing_fp16.json)",
    )
    parser.add_argument(
        "--bf16-timing",
        default="timing_bf16.json",
        metavar="FILE",
        help="Path to BF16 timing JSON (default: timing_bf16.json)",
    )
    parser.add_argument(
        "--output",
        default="cosmos_benchmark_results.md",
        metavar="FILE",
        help="Output Markdown file (default: cosmos_benchmark_results.md)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Collect system information.
    info = collect_system_info()

    # 2. Load timing data for both precisions.
    fp16, bf16 = load_timing_data(args.fp16_timing, args.bf16_timing)

    # 3. Assemble report sections in order.
    sections = [
        "# Cosmos Benchmark Results",
        render_system_info_table(info),
        render_timing_table(fp16, bf16),
        render_precision_comparison(fp16, bf16),
        render_output_files_section(),
        render_notes_section(),
    ]

    # 4. Join with double newlines and write to output file.
    report = "\n\n".join(sections)
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(report)

    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
