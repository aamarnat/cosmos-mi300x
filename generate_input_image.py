#!/usr/bin/env python3

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_ball_on_table(output_path: str, width: int = 1280, height: int = 720):
    # --- Background: light grey-blue vertical gradient ---
    top_color = np.array([0xC8, 0xD8, 0xE8], dtype=np.float32)
    bot_color = np.array([0xE8, 0xEA, 0xF0], dtype=np.float32)
    # Vectorized gradient: interpolation factors for every row
    t = np.linspace(0.0, 1.0, height, dtype=np.float32).reshape(height, 1)
    gradient = ((1.0 - t) * top_color + t * bot_color).astype(np.uint8)
    # Broadcast across width
    bg_array = np.broadcast_to(gradient[:, np.newaxis, :], (height, width, 3)).copy()

    img = Image.fromarray(bg_array, "RGB")

    # --- Table surface: bottom 40% ---
    table_y = height - int(height * 0.40)
    base_wood = np.array([0x8B, 0x69, 0x14], dtype=np.float32)
    grain_color = np.array([0x7A, 0x5C, 0x10], dtype=np.float32)
    alpha = 0.30

    arr = np.array(img)
    # Fill table region with base wood color
    arr[table_y:, :] = base_wood.astype(np.uint8)

    # Add horizontal grain lines at y+4, y+8, y+12 intervals
    for offset in (4, 8, 12):
        for y in range(table_y + offset, height, offset):
            row = arr[y].astype(np.float32)
            arr[y] = np.clip(row * (1.0 - alpha) + grain_color * alpha, 0, 255).astype(np.uint8)

    # --- Table edge: 8px darker strip at boundary ---
    edge_color = np.array([0x5C, 0x3D, 0x0A], dtype=np.uint8)
    y_start = max(table_y - 4, 0)  # 428 when table_y=432
    y_end = min(table_y + 4, height)  # 436 when table_y=432
    arr[y_start:y_end, :] = edge_color

    img = Image.fromarray(arr, "RGB")

    # --- Ball shadow (RGBA overlay) ---
    img_rgba = img.convert("RGBA")
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    shadow_draw.ellipse((560, 510, 720, 530), fill=(0, 0, 0, 60))
    img_rgba = Image.alpha_composite(img_rgba, shadow_layer)

    # --- Ball ---
    ball_draw = ImageDraw.Draw(img_rgba)
    ball_draw.ellipse((550, 342, 730, 522), fill="#CC2200")

    # --- Specular highlight (RGBA overlay, blurred) ---
    highlight_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    highlight_draw = ImageDraw.Draw(highlight_layer)
    highlight_draw.ellipse((610, 398, 660, 430), fill=(255, 255, 255, 180))
    highlight_layer = highlight_layer.filter(ImageFilter.GaussianBlur(radius=1))
    img_rgba = Image.alpha_composite(img_rgba, highlight_layer)

    # --- Ambient shading: darken left/right 15% by 20% ---
    arr = np.array(img_rgba).astype(np.float32)
    left_bound = int(width * 0.15)   # 192 for 1280
    right_bound = int(width * 0.85)  # 1088 for 1280
    arr[:, :left_bound, :3] *= 0.8
    arr[:, right_bound:, :3] *= 0.8
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # --- Save as RGB PNG ---
    final = Image.fromarray(arr, "RGBA").convert("RGB")
    final.save(output_path, "PNG")


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    generate_ball_on_table("assets/ball_on_table.png")
    # Verify
    img = Image.open("assets/ball_on_table.png")
    assert img.size == (1280, 720), f"Wrong size: {img.size}"
    assert img.mode == "RGB", f"Wrong mode: {img.mode}"
    print(f"Generated assets/ball_on_table.png — {img.size}, {img.mode}")
