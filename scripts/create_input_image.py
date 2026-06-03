#!/usr/bin/env python3
"""Generate a synthetic input image: a red ball resting on a wooden table."""

import argparse
import math
import os

from PIL import Image, ImageDraw, ImageFilter


def create_ball_on_table(
    width=1280,
    height=704,
    output_path="inputs/ball_on_table.png",
):
    """Create and save a synthetic scene of a red ball on a wooden table."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    # --- Sky / background gradient (top half) ---
    mid_y = height // 2
    sky_top = (135, 206, 235)      # sky blue
    sky_bottom = (200, 230, 255)   # lighter near horizon
    for y in range(mid_y):
        t = y / max(mid_y - 1, 1)
        r = int(sky_top[0] + (sky_bottom[0] - sky_top[0]) * t)
        g = int(sky_top[1] + (sky_bottom[1] - sky_top[1]) * t)
        b = int(sky_top[2] + (sky_bottom[2] - sky_top[2]) * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # --- Warm wood-brown table surface (bottom half) with gradient ---
    table_top_color = (160, 100, 50)
    table_bottom_color = (100, 60, 20)
    for y in range(mid_y, height):
        t = (y - mid_y) / max(height - mid_y - 1, 1)
        r = int(table_top_color[0] + (table_bottom_color[0] - table_top_color[0]) * t)
        g = int(table_top_color[1] + (table_bottom_color[1] - table_top_color[1]) * t)
        b = int(table_top_color[2] + (table_bottom_color[2] - table_top_color[2]) * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # --- Table edge highlight ---
    edge_rect = [(0, mid_y - 4), (width, mid_y + 4)]
    draw.rectangle(edge_rect, fill=(210, 160, 90))

    # --- Ball parameters ---
    ball_radius = min(width, height) // 6
    ball_cx = width // 2
    ball_cy = mid_y - ball_radius + ball_radius // 4

    # --- Shadow (separate RGBA image, blurred, then composited) ---
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    shadow_offset_x = ball_radius // 5
    shadow_scale_y = 0.35
    shadow_rx = int(ball_radius * 1.1)
    shadow_ry = int(ball_radius * shadow_scale_y)
    shadow_cx = ball_cx + shadow_offset_x
    shadow_cy = mid_y
    shadow_draw.ellipse(
        [
            (shadow_cx - shadow_rx, shadow_cy - shadow_ry),
            (shadow_cx + shadow_rx, shadow_cy + shadow_ry),
        ],
        fill=(30, 15, 5, 160),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(12))
    img = img.convert("RGBA")
    img.alpha_composite(shadow_layer)
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)

    # --- Red sphere with radial gradient simulation ---
    base_red = (200, 30, 30)
    highlight_red = (255, 120, 100)
    for r in range(ball_radius, 0, -1):
        norm = r / ball_radius          # 1.0 at edge, ~0 at centre
        tr = 1.0 - norm                 # highlight factor
        color = (
            int(base_red[0] + (highlight_red[0] - base_red[0]) * tr),
            int(base_red[1] + (highlight_red[1] - base_red[1]) * tr),
            int(base_red[2] + (highlight_red[2] - base_red[2]) * tr),
        )
        draw.ellipse(
            [
                (ball_cx - r, ball_cy - r),
                (ball_cx + r, ball_cy + r),
            ],
            fill=color,
        )

    # --- Specular highlight ---
    spec_rx = ball_radius // 5
    spec_ry = ball_radius // 8
    spec_cx = ball_cx - ball_radius // 4
    spec_cy = ball_cy - ball_radius // 3
    draw.ellipse(
        [
            (spec_cx - spec_rx, spec_cy - spec_ry),
            (spec_cx + spec_rx, spec_cy + spec_ry),
        ],
        fill=(255, 230, 220),
    )

    # --- Save ---
    img.save(output_path, "PNG")
    size_kb = os.path.getsize(output_path) / 1024
    print(f"Saved: {output_path}  ({size_kb:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate a synthetic ball-on-table PNG image."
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
