"""
generate_test_image.py
Generates a synthetic 1024×1024 RGB test image of a ball resting on a table
and saves it to output/test_input.png.
"""

import os
from PIL import Image, ImageDraw, ImageFilter


def generate_test_image() -> str:
    """Build the scene and save it; return the absolute path of the saved file."""

    WIDTH, HEIGHT = 1024, 1024

    # ------------------------------------------------------------------ #
    # 1. Background – solid sky-blue
    # ------------------------------------------------------------------ #
    img = Image.new("RGB", (WIDTH, HEIGHT), color=(135, 180, 235))
    draw = ImageDraw.Draw(img)

    # ------------------------------------------------------------------ #
    # 2. Table surface – dark-brown rectangle covering the bottom ~third
    # ------------------------------------------------------------------ #
    table_top_y = 650
    draw.rectangle([0, table_top_y, WIDTH, HEIGHT], fill=(101, 67, 33))

    # Slightly lighter edge strip along the table top for depth
    draw.rectangle([0, table_top_y, WIDTH, table_top_y + 8], fill=(130, 90, 48))

    # ------------------------------------------------------------------ #
    # 3. Ball shadow – blurred semi-transparent ellipse on a separate layer
    # ------------------------------------------------------------------ #
    # Ball geometry (needed for shadow placement too)
    ball_cx, ball_cy = 512, 580   # centre of the ball
    ball_r = 120                  # radius

    # Shadow sits on the table surface, just below the ball's bottom edge
    shadow_cx = ball_cx + 10      # slight rightward offset for realism
    shadow_cy = table_top_y + 18  # just above/on the table edge
    shadow_rx, shadow_ry = ball_r + 20, 24   # wide, flat oval

    shadow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    shadow_draw.ellipse(
        [
            shadow_cx - shadow_rx,
            shadow_cy - shadow_ry,
            shadow_cx + shadow_rx,
            shadow_cy + shadow_ry,
        ],
        fill=(30, 15, 5, 140),   # dark brownish, semi-transparent
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=18))

    # Composite shadow onto main image
    img = img.convert("RGBA")
    img = Image.alpha_composite(img, shadow_layer)
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)   # refresh draw handle after conversion

    # ------------------------------------------------------------------ #
    # 4. Ball – filled red circle
    # ------------------------------------------------------------------ #
    draw.ellipse(
        [
            ball_cx - ball_r,
            ball_cy - ball_r,
            ball_cx + ball_r,
            ball_cy + ball_r,
        ],
        fill=(200, 50, 50),
    )

    # ------------------------------------------------------------------ #
    # 5. Specular highlight – smaller, lighter ellipse in upper-left area
    # ------------------------------------------------------------------ #
    hi_cx = ball_cx - ball_r // 3       # offset toward upper-left
    hi_cy = ball_cy - ball_r // 3
    hi_rx, hi_ry = ball_r // 4, ball_r // 6

    draw.ellipse(
        [hi_cx - hi_rx, hi_cy - hi_ry, hi_cx + hi_rx, hi_cy + hi_ry],
        fill=(240, 120, 120),
    )

    # ------------------------------------------------------------------ #
    # Save
    # ------------------------------------------------------------------ #
    os.makedirs("output", exist_ok=True)
    output_path = os.path.join("output", "test_input.png")
    img.save(output_path)

    abs_path = os.path.abspath(output_path)
    print(f"Saved test image: {abs_path} ({img.width}x{img.height})")
    return abs_path


if __name__ == "__main__":
    generate_test_image()
