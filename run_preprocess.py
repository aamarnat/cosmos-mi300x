#!/usr/bin/env python3
"""run_preprocess.py — CLI entry-point for the image-preprocessing pipeline stage.

Usage
-----
    python run_preprocess.py \
        --input-path img.png \
        --output-path out.pt \
        --precision fp16 \
        --width 1024 \
        --height 576
"""
from __future__ import annotations

import argparse
import time

import torch
from PIL import Image

from preprocess_pipeline import preprocess_image


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess an image into a GPU tensor (.pt).",
    )
    parser.add_argument(
        "--input-path", type=str, required=True,
        help="Path to the input image file.",
    )
    parser.add_argument(
        "--output-path", type=str, required=True,
        help="Path where the output .pt tensor is saved.",
    )
    parser.add_argument(
        "--precision", type=str, default="fp32",
        choices=["fp16", "bf16", "fp32"],
        help="Tensor precision (default: fp32).",
    )
    parser.add_argument(
        "--width", type=int, default=1024,
        help="Target width (default: 1024).",
    )
    parser.add_argument(
        "--height", type=int, default=576,
        help="Target height (default: 576).",
    )
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()

    # 1. Load the input image.
    pil_image = Image.open(args.input_path).convert("RGB")

    # 2. Synchronize GPU, then start the timer.
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    # 3. Run preprocessing.
    tensor = preprocess_image(
        pil_image,
        target_size=(args.width, args.height),
        precision=args.precision,
    )

    # 4. Synchronize GPU, stop the timer, and report elapsed time.
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    print(f"Preprocessing completed in {elapsed:.4f}s")

    # 5. Save tensor to disk.
    torch.save(tensor, args.output_path)

    # 6. Print confirmation.
    print(f"Saved tensor to {args.output_path}  shape={tuple(tensor.shape)}  dtype={tensor.dtype}")
