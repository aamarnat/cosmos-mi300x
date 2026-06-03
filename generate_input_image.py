#!/usr/bin/env python3
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_ball_on_table(output_path: str, width: int = 1280, height: int = 720):
    # --- Background: light grey-blue vertical gradient ---
    top_color = np.array([0xC8, 0xD8, 0xE8], dtype=np.float32)   # #C8D8E8
    bot_color = np.array([0xE8, 0xEA, 0xF0], dtype=np.float32)   # #E8EAF0

    t = np.linspace(0.0, 1.0, height, dtype=np.float32).reshape(height, 1, 1)
    gradient = (top_color * (1 - t) + bot_color * t).astype(np.uint8)
    gradient = np.broadcast_to(gradient, (height, width, 3)).copy()

    # --- Table surface: bottom 40% (y >= 432) ---
    table_y = height - int(height * 0.40)   # 720 - 288 = 432

    wood_base  = np.array([0x8B, 0x69, 0x14], dtype=np.float32)  # #8B6914
    wood_grain = np.array([0x7A, 0x5C, 0x10], dtype=np.float32)  # #7A5C10
    alpha_grain = 0.30

    table_rows = height - table_y   # 288
    table_block = np.ones((table_rows, width, 3), dtype=np.float32) * wood_base

    # Horizontal grain lines at y+4, y+8, y+12 pixel intervals (every 4 rows)
    for dy in range(4, table_rows, 4):
        table_block[dy, :, :] = (
            (1 - alpha_grain) * table_block[dy, :, :] + alpha_grain * wood_grain
        )

    gradient[table_y:, :, :] = table_block.astype(np.uint8)

    # --- Table edge: 8px darker strip spanning y=428 to y=436 ---
    edge_color = np.array([0x5C, 0x3D, 0x0A], dtype=np.uint8)  # #5C3D0A
    gradient[428:436, :, :] = edge_color

    # Build PIL image from numpy array
    img = Image.fromarray(gradient, mode="RGB")

    # --- Ball shadow: RGBA overlay ---
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    shadow_draw.ellipse((560, 510, 720, 530), fill=(0, 0, 0, 60))

    img_rgba = img.convert("RGBA")
    img_rgba = Image.alpha_composite(img_rgba, shadow_layer)

    # --- Ball: red sphere ---
    ball_draw = ImageDraw.Draw(img_rgba)
    ball_draw.ellipse((550, 342, 730, 522), fill="#CC2200")

    # --- Specular highlight: RGBA overlay with Gaussian blur ---
    spec_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    spec_draw = ImageDraw.Draw(spec_layer)
    spec_draw.ellipse((610, 398, 660, 430), fill=(255, 255, 255, 180))
    spec_layer = spec_layer.filter(ImageFilter.GaussianBlur(radius=1))

    img_rgba = Image.alpha_composite(img_rgba, spec_layer)

    # --- Ambient shading: darken left 15% and right 15% by 20% ---
    left_cutoff  = int(width * 0.15)   # 192
    right_cutoff = int(width * 0.85)   # 1088

    img_arr = np.array(img_rgba, dtype=np.float32)

    img_arr[:, :left_cutoff,  :3] = np.clip(img_arr[:, :left_cutoff,  :3] * 0.8, 0, 255)
    img_arr[:, right_cutoff:, :3] = np.clip(img_arr[:, right_cutoff:, :3] * 0.8, 0, 255)

    img_rgba = Image.fromarray(img_arr.astype(np.uint8), mode="RGBA")

    # --- Save as RGB PNG ---
    final = img_rgba.convert("RGB")
    final.save(output_path)


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    generate_ball_on_table("assets/ball_on_table.png")
    # Verify
    img = Image.open("assets/ball_on_table.png")
    assert img.size == (1280, 720), f"Wrong size: {img.size}"
    assert img.mode == "RGB", f"Wrong mode: {img.mode}"
    print(f"Generated assets/ball_on_table.png — {img.size}, {img.mode}")
