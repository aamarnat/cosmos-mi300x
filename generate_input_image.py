#!/usr/bin/env python3
"""Generate a synthetic 1280x704 PNG image of a red ball on a wooden table."""

import os
from PIL import Image, ImageDraw, ImageFilter

WIDTH = 1280
HEIGHT = 704
OUTPUT_PATH = "input_image.png"


def draw_gradient_sky(draw: ImageDraw.ImageDraw) -> None:
    """Draw a vertical gradient background for the upper half (sky area)."""
    sky_bottom = HEIGHT // 2
    top_color = (135, 180, 235)      # light blue
    bottom_color = (200, 215, 235)   # pale blue-grey near horizon
    for y in range(sky_bottom):
        t = y / max(sky_bottom - 1, 1)
        r = int(top_color[0] + (bottom_color[0] - top_color[0]) * t)
        g = int(top_color[1] + (bottom_color[1] - top_color[1]) * t)
        b = int(top_color[2] + (bottom_color[2] - top_color[2]) * t)
        draw.line([(0, y), (WIDTH - 1, y)], fill=(r, g, b))


def draw_table(draw: ImageDraw.ImageDraw) -> None:
    """Draw a wooden table surface filling the lower half of the image."""
    table_top_y = HEIGHT // 2
    base_color = (139, 90, 43)  # medium brown

    # Vertical gradient to give depth to the table surface
    for y in range(table_top_y, HEIGHT):
        t = (y - table_top_y) / max(HEIGHT - table_top_y - 1, 1)
        darken = int(30 * t)
        r = max(base_color[0] - darken, 0)
        g = max(base_color[1] - darken, 0)
        b = max(base_color[2] - darken, 0)
        draw.line([(0, y), (WIDTH - 1, y)], fill=(r, g, b))

    # Draw subtle horizontal wood-grain lines
    import random
    rng = random.Random(42)  # deterministic seed for reproducibility
    for y in range(table_top_y + 4, HEIGHT, 6):
        alpha = rng.randint(8, 25)
        offset = rng.randint(-2, 2)
        color_shift = rng.choice([-1, 1]) * alpha
        t = (y - table_top_y) / max(HEIGHT - table_top_y - 1, 1)
        darken = int(30 * t)
        r = max(min(base_color[0] - darken + color_shift, 255), 0)
        g = max(min(base_color[1] - darken + color_shift // 2, 255), 0)
        b = max(min(base_color[2] - darken + color_shift // 3, 255), 0)
        draw.line([(0, y + offset), (WIDTH - 1, y + offset)], fill=(r, g, b))

    # Thin highlight line at the table edge for realism
    draw.line([(0, table_top_y), (WIDTH - 1, table_top_y)], fill=(170, 120, 70), width=2)


def draw_shadow(image: Image.Image, ball_cx: int, ball_cy: int, ball_radius: int) -> Image.Image:
    """Draw an elliptical shadow beneath the ball, blurred for softness."""
    shadow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)

    shadow_cx = ball_cx + 8  # slight offset to the right
    shadow_cy = ball_cy + ball_radius - 2  # just beneath ball bottom
    shadow_rx = int(ball_radius * 1.3)
    shadow_ry = int(ball_radius * 0.35)

    sd.ellipse(
        [
            shadow_cx - shadow_rx,
            shadow_cy - shadow_ry,
            shadow_cx + shadow_rx,
            shadow_cy + shadow_ry,
        ],
        fill=(0, 0, 0, 100),
    )

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=10))

    # Composite the shadow onto the main image
    image = image.convert("RGBA")
    image = Image.alpha_composite(image, shadow_layer)
    return image


def draw_ball(draw: ImageDraw.ImageDraw, cx: int, cy: int, radius: int) -> None:
    """Draw a red ball with a specular highlight for a 3-D look."""
    # Base red circle
    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        fill=(200, 30, 30),
        outline=(150, 20, 20),
        width=2,
    )

    # Darker crescent on the lower-right for shading
    shade_offset_x = radius // 5
    shade_offset_y = radius // 5
    shade_radius = radius - 3
    for ring in range(shade_radius, shade_radius - 15, -1):
        t = (shade_radius - ring) / 15.0
        r = int(200 - 80 * t)
        g = int(30 - 20 * t)
        b = int(30 - 20 * t)
        a_offset_x = int(shade_offset_x * t)
        a_offset_y = int(shade_offset_y * t)
        draw.ellipse(
            [
                cx + a_offset_x - ring,
                cy + a_offset_y - ring,
                cx + a_offset_x + ring,
                cy + a_offset_y + ring,
            ],
            outline=(r, g, b),
        )

    # Specular highlight (small white ellipse upper-left)
    hl_cx = cx - radius // 3
    hl_cy = cy - radius // 3
    hl_rx = radius // 4
    hl_ry = radius // 5
    draw.ellipse(
        [hl_cx - hl_rx, hl_cy - hl_ry, hl_cx + hl_rx, hl_cy + hl_ry],
        fill=(255, 255, 255),
    )

    # Secondary, smaller highlight for extra gloss
    hl2_cx = cx - radius // 5
    hl2_cy = cy - radius // 2
    hl2_r = radius // 8
    draw.ellipse(
        [hl2_cx - hl2_r, hl2_cy - hl2_r, hl2_cx + hl2_r, hl2_cy + hl2_r],
        fill=(255, 230, 230),
    )


def main() -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), (200, 215, 235))
    draw = ImageDraw.Draw(image)

    # 1. Sky gradient background
    draw_gradient_sky(draw)

    # 2. Wooden table
    draw_table(draw)

    # 3. Ball parameters — sitting on the table
    ball_radius = 60
    ball_cx = WIDTH // 2
    table_top_y = HEIGHT // 2
    ball_cy = table_top_y - ball_radius + 4  # resting just on the surface

    # 4. Shadow (composited as a semi-transparent blurred layer)
    image = draw_shadow(image, ball_cx, ball_cy, ball_radius)

    # 5. Ball (drawn on the composited image)
    draw = ImageDraw.Draw(image)
    draw_ball(draw, ball_cx, ball_cy, ball_radius)

    # 6. Save as RGB PNG
    image = image.convert("RGB")
    image.save(OUTPUT_PATH, format="PNG")

    file_size = os.path.getsize(OUTPUT_PATH)
    print(f"Saved {OUTPUT_PATH} ({WIDTH}x{HEIGHT}) — {file_size} bytes")


if __name__ == "__main__":
    main()
