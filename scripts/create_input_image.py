#!/usr/bin/env python3
"""Generate a synthetic input image for video-generation smoke tests.

Creates a 1280x704 PNG of a red ball sitting on a wooden table –
a simple, deterministic scene that downstream models can animate.
"""

import argparse
import math
import os
import time

from PIL import Image, ImageDraw, ImageFilter


def create_ball_on_table(
    width: int = 1280,
    height: int = 704,
    output_path: str = "inputs/ball_on_table.png",
) -> str:
    """Render a red ball on a wooden table and save as PNG.

    Parameters
    ----------
    width : int
        Image width in pixels.
    height : int
        Image height in pixels.
    output_path : str
        Destination file path.

    Returns
    -------
    str
        The absolute path of the saved image.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    mid_y = height // 2

    # -- sky / background gradient (top half) --------------------------------
    t0 = time.time()
    for y in range(mid_y):
        ratio = y / mid_y
        r = int(135 + (200 - 135) * ratio)
        g = int(206 + (220 - 206) * ratio)
        b = int(235 + (240 - 235) * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))
    print(f"Sky gradient: {time.time() - t0:.3f}s")

    # -- table surface (bottom half) -----------------------------------------
    t0 = time.time()
    for y in range(mid_y, height):
        ratio = (y - mid_y) / (height - mid_y)
        r = int(139 + (101 - 139) * ratio)
        g = int(90 + (67 - 90) * ratio)
        b = int(43 + (33 - 43) * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))
    print(f"Table surface: {time.time() - t0:.3f}s")

    # -- table edge highlight ------------------------------------------------
    t0 = time.time()
    draw.rectangle(
        [(0, mid_y - 2), (width, mid_y + 2)],
        fill=(160, 110, 60),
    )
    print(f"Table edge highlight: {time.time() - t0:.3f}s")

    # -- ball shadow ---------------------------------------------------------
    t0 = time.time()
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    shadow_cx = width // 2 + 10
    shadow_cy = mid_y + 10
    shadow_rx, shadow_ry = 60, 18
    shadow_draw.ellipse(
        [
            (shadow_cx - shadow_rx, shadow_cy - shadow_ry),
            (shadow_cx + shadow_rx, shadow_cy + shadow_ry),
        ],
        fill=(0, 0, 0, 120),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(12))
    img.paste(
        Image.composite(shadow, Image.new("RGBA", img.size, (0, 0, 0, 0)), shadow),
        (0, 0),
        shadow,
    )

    # -- red sphere with radial gradient simulation --------------------------
    ball_cx = width // 2
    ball_cy = mid_y - 50
    ball_r = 50

    for r in range(ball_r, 0, -1):
        norm = r / ball_r
        highlight = int(60 * (1 - norm))
        red = min(255, 200 + highlight)
        green = int(30 * (1 - norm))
        blue = int(30 * (1 - norm))
        draw.ellipse(
            [
                (ball_cx - r, ball_cy - r),
                (ball_cx + r, ball_cy + r),
            ],
            fill=(red, green, blue),
        )

    # -- specular highlight --------------------------------------------------
    spec_cx = ball_cx - 15
    spec_cy = ball_cy - 18
    spec_rx, spec_ry = 10, 7
    draw.ellipse(
        [
            (spec_cx - spec_rx, spec_cy - spec_ry),
            (spec_cx + spec_rx, spec_cy + spec_ry),
        ],
        fill=(255, 255, 255),
    )
    print(f"Ball drawing: {time.time() - t0:.3f}s")

    # -- output validation ---------------------------------------------------
    assert img.size == (width, height), f"Unexpected image size: {img.size}"
    assert img.mode == "RGB", f"Unexpected image mode: {img.mode}"
    extrema = img.getextrema()
    for ch_idx, (lo, hi) in enumerate(extrema):
        assert 0 <= lo and hi <= 255, (
            f"Channel {ch_idx} pixel values out of range: min={lo}, max={hi}"
        )

    # -- save ----------------------------------------------------------------
    t0 = time.time()
    img.save(output_path)
    print(f"Image saving: {time.time() - t0:.3f}s")
    abs_path = os.path.abspath(output_path)
    size_kb = os.path.getsize(output_path) / 1024
    print(f"Saved {abs_path}  ({size_kb:.1f} KB)")
    return abs_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic ball-on-table input image.",
    )
    parser.add_argument(
        "--output",
        default="inputs/ball_on_table.png",
        help="Output file path (default: inputs/ball_on_table.png)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Image width in pixels (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=704,
        help="Image height in pixels (default: 704)",
    )
    args = parser.parse_args()
    create_ball_on_table(
        width=args.width,
        height=args.height,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
