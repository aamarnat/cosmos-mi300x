#!/usr/bin/env python3

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_ball_on_table(output_path: str, width: int = 1280, height: int = 720):
    # --- 2. Background: light grey-blue vertical gradient ---
    top_color = np.array([0xC8, 0xD8, 0xE8], dtype=np.float64)
    bot_color = np.array([0xE8, 0xEA, 0xF0], dtype=np.float64)
    gradient = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        t = y / (height - 1)
        color = (1 - t) * top_color + t * bot_color
        gradient[y, :] = color.astype(np.uint8)

    img = Image.fromarray(gradient, "RGB")
    draw = ImageDraw.Draw(img)

    # --- 3. Table surface: bottom 40% with wood brown + grain lines ---
    table_y = 432  # y >= 432 is bottom 40%
    base_wood = np.array([0x8B, 0x69, 0x14], dtype=np.float64)
    grain_color = np.array([0x7A, 0x5C, 0x10], dtype=np.float64)
    alpha = 0.3

    arr = np.array(img)
    # Fill table area with base wood color
    arr[table_y:, :] = base_wood.astype(np.uint8)

    # Add horizontal grain lines at y+4, y+8, y+12 intervals
    for offset in (4, 8, 12):
        y = table_y + offset
        while y < height:
            row = arr[y, :].astype(np.float64)
            blended = (1 - alpha) * row + alpha * grain_color
            arr[y, :] = np.clip(blended, 0, 255).astype(np.uint8)
            y += 12  # repeat at +12 pixel intervals

    img = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(img)

    # --- 4. Table edge: 8px darker strip at y=432 boundary (y=428..436) ---
    draw.rectangle([0, 428, width - 1, 435], fill=(0x5C, 0x3D, 0x0A))

    # --- 5. Ball shadow: ellipse on RGBA overlay ---
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    shadow_draw.ellipse([560, 510, 720, 530], fill=(0, 0, 0, 60))

    img = img.convert("RGBA")
    img = Image.alpha_composite(img, shadow_layer)

    # --- 6. Ball ---
    draw = ImageDraw.Draw(img)
    draw.ellipse([550, 342, 730, 522], fill=(0xCC, 0x22, 0x00, 255))

    # --- 7. Specular highlight with Gaussian blur (step 9) ---
    highlight_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    highlight_draw = ImageDraw.Draw(highlight_layer)
    highlight_draw.ellipse([610, 398, 660, 430], fill=(255, 255, 255, 180))

    # --- 9. Gaussian blur on specular highlight layer ---
    highlight_layer = highlight_layer.filter(ImageFilter.GaussianBlur(radius=1))

    img = Image.alpha_composite(img, highlight_layer)

    # --- 8. Ambient shading: darken left/right 15% by 20% ---
    arr = np.array(img).astype(np.float64)
    left_bound = 192   # 15% of 1280
    right_bound = 1088  # 85% of 1280

    arr[:, :left_bound, :3] *= 0.8
    arr[:, right_bound:, :3] *= 0.8
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, "RGBA")

    # --- 10. Save as RGB PNG ---
    img = img.convert("RGB")
    img.save(output_path, "PNG")


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    generate_ball_on_table("assets/ball_on_table.png")
    # Verify
    img = Image.open("assets/ball_on_table.png")
    assert img.size == (1280, 720), f"Wrong size: {img.size}"
    assert img.mode == "RGB", f"Wrong mode: {img.mode}"
    print(f"Generated assets/ball_on_table.png — {img.size}, {img.mode}")
