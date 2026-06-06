#!/usr/bin/env python3
"""Generate a synthetic test image of a ball on a table for Cosmos pipeline input."""

import os
from PIL import Image, ImageDraw, ImageFilter

def main():
    # --- Output setup ---
    output_dir = "/workspace/output"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "input_image.png")

    # --- Image canvas ---
    width, height = 1280, 704
    bg_color = (0xD0, 0xD0, 0xD0)  # light gray
    img = Image.new("RGBA", (width, height), bg_color + (255,))

    draw = ImageDraw.Draw(img)

    # --- Table surface ---
    table_top_y = 458
    table_color = (0x8B, 0x69, 0x14)  # brown
    draw.rectangle([0, table_top_y, width, height], fill=table_color + (255,))

    # Specular highlight on table surface (lighter ellipse for wood grain / reflection)
    spec_table_color = (0xA0, 0x80, 0x28)
    spec_cx, spec_cy = width // 2, (table_top_y + height) // 2
    spec_rx, spec_ry = 320, 60
    draw.ellipse(
        [spec_cx - spec_rx, spec_cy - spec_ry, spec_cx + spec_rx, spec_cy + spec_ry],
        fill=spec_table_color + (255,),
    )

    # --- Ball parameters ---
    ball_radius = 70
    ball_cx = width // 2
    ball_cy = table_top_y - ball_radius  # bottom of ball touches table top edge

    # --- Shadow (soft, semi-transparent, beneath the ball on the table) ---
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)

    shadow_cx = ball_cx
    shadow_cy = table_top_y + 8  # just below the table top edge
    shadow_rx = int(ball_radius * 1.3)
    shadow_ry = int(ball_radius * 0.35)
    shadow_color = (30, 20, 10, 140)  # dark with reduced opacity

    shadow_draw.ellipse(
        [shadow_cx - shadow_rx, shadow_cy - shadow_ry,
         shadow_cx + shadow_rx, shadow_cy + shadow_ry],
        fill=shadow_color,
    )

    # Apply gaussian blur for softness
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=12))

    # Composite shadow onto main image
    img = Image.alpha_composite(img, shadow_layer)

    # Need a fresh draw handle after composite
    draw = ImageDraw.Draw(img)

    # --- Ball ---
    ball_color = (0xCC, 0x22, 0x22, 255)  # red
    draw.ellipse(
        [ball_cx - ball_radius, ball_cy - ball_radius,
         ball_cx + ball_radius, ball_cy + ball_radius],
        fill=ball_color,
    )

    # --- Ball highlight (specular reflection) ---
    highlight_radius = int(ball_radius * 0.35)
    highlight_offset_x = -int(ball_radius * 0.28)
    highlight_offset_y = -int(ball_radius * 0.32)
    highlight_cx = ball_cx + highlight_offset_x
    highlight_cy = ball_cy + highlight_offset_y
    highlight_color = (0xFF, 0x66, 0x66, 180)

    draw.ellipse(
        [highlight_cx - highlight_radius, highlight_cy - highlight_radius,
         highlight_cx + highlight_radius, highlight_cy + highlight_radius],
        fill=highlight_color,
    )

    # Even smaller bright core highlight
    core_radius = int(ball_radius * 0.15)
    core_cx = highlight_cx - 3
    core_cy = highlight_cy - 3
    core_color = (255, 255, 255, 160)

    draw.ellipse(
        [core_cx - core_radius, core_cy - core_radius,
         core_cx + core_radius, core_cy + core_radius],
        fill=core_color,
    )

    # --- Save ---
    final_img = img.convert("RGB")
    final_img.save(output_path)

    w, h = final_img.size
    print(f"Input image saved to /workspace/output/input_image.png (size: {w}x{h})")


if __name__ == "__main__":
    main()
