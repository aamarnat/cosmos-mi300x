"""preprocess_input.py — CLI entry-point that wires I/O, timing, and pipeline."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from preprocess_pipeline import preprocess_image
from synthetic_image import generate_synthetic_ball_image


def parse_resolution(res_str: str) -> tuple[int, int]:
    """Parse a 'WxH' string into an (width, height) integer tuple."""
    parts = res_str.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"Resolution must be in WxH format, got: {res_str!r}"
        )
    return int(parts[0]), int(parts[1])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Preprocess an image (or synthetic ball) into a GPU tensor."
    )
    p.add_argument("--image", metavar="PATH", default=None,
                   help="Path to input image. Omit to generate a synthetic image.")
    p.add_argument("--output", metavar="PATH", default="input_tensor.pt",
                   help="Destination path for the saved tensor (default: input_tensor.pt).")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32",
                   help="Tensor dtype (default: fp32).")
    p.add_argument("--resolution", metavar="WxH", default="1024x576",
                   help="Target resolution as WxH (default: 1024x576).")
    return p


def main() -> None:
    args = build_parser().parse_args()

    output_path = Path(args.output)
    resolution = parse_resolution(args.resolution)

    # --- 1. Start timer ---
    t_start = time.perf_counter()

    # --- 2. Acquire PIL image ---
    if args.image is not None:
        from PIL import Image
        pil_image = Image.open(args.image).convert("RGB")
    else:
        pil_image = generate_synthetic_ball_image()
        synthetic_path = output_path.parent / "synthetic_ball.png"
        pil_image.save(synthetic_path)

    # --- 3. Preprocess ---
    tensor = preprocess_image(pil_image, target_size=resolution, precision=args.precision)

    # --- 4. Synchronize GPU before stopping timer (only when CUDA is available) ---
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start

    # --- 5. Save tensor ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, output_path)

    # --- 6. Report ---
    print(f"shape   : {tuple(tensor.shape)}")
    print(f"dtype   : {tensor.dtype}")
    print(f"min     : {tensor.min().item():.6f}")
    print(f"max     : {tensor.max().item():.6f}")
    print(f"elapsed : {elapsed:.4f}s")


if __name__ == "__main__":
    main()
