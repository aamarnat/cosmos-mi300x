#!/usr/bin/env python3
"""Generate a synthetic 1280×704 RGB test image: a Phong-shaded sphere
resting on a wooden table, with a soft elliptical shadow, against a
warm grey-blue gradient sky.  Outputs inputs/ball_on_table.png and
inputs/ball_on_table.jpg (quality 95).

Usage::

    python scripts/generate_input_image.py

No arguments.  Creates the ``inputs/`` directory if it does not exist.
"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ── Constants ─────────────────────────────────────────────────────────────────
W       = 1280
H       = 704
TABLE_Y = int(H * 0.62)          # y-row where table surface begins  (≈436)
BALL_CX = W // 2                  # ball centre x                      (640)
BALL_CY = int(H * 0.42)          # ball centre y                      (≈295)
BALL_R  = 110                     # ball radius in pixels


# ── Background ────────────────────────────────────────────────────────────────
def make_background(img_array: np.ndarray) -> None:
    """Gradient sky: warm grey-blue at the top, lighter near the horizon.

    Iterates rows 0 .. TABLE_Y-1 and writes RGB values directly into
    *img_array* (shape H×W×3, dtype uint8).
    """
    for y in range(TABLE_Y):
        t = y / TABLE_Y                          # 0 = top, 1 = horizon
        r = int(180 + t * 30)
        g = int(195 + t * 25)
        b = int(210 + t * 20)
        img_array[y, :] = [r, g, b]


# ── Table surface ─────────────────────────────────────────────────────────────
def make_table(img_array: np.ndarray) -> None:
    """Wooden table surface from TABLE_Y to H with sinusoidal grain variation.

    Each row gets a base warm-brown colour modulated by a sine wave that
    shifts slightly with depth to give a natural wood-grain feel.
    """
    for y in range(TABLE_Y, H):
        depth = (y - TABLE_Y) / (H - TABLE_Y)   # 0 = near edge, 1 = bottom
        base_r = int(139 + depth * 20)
        base_g = int(90  + depth * 10)
        base_b = int(43  + depth * 5)
        for x in range(W):
            grain = int(10 * np.sin((x + y * 0.3) * 0.05))
            img_array[y, x] = [
                min(255, max(0, base_r + grain)),
                min(255, max(0, base_g + grain)),
                min(255, max(0, base_b + grain)),
            ]


# ── Ball shadow ───────────────────────────────────────────────────────────────
def draw_ball_shadow(draw: ImageDraw.ImageDraw) -> None:
    """Draw a semi-transparent elliptical shadow on an RGBA ImageDraw.

    The ellipse is centred at (BALL_CX, TABLE_Y+8) and sized to suggest
    a soft contact shadow directly beneath the ball.
    """
    cx, cy = BALL_CX, TABLE_Y + 8
    rx, ry = BALL_R, int(BALL_R * 0.28)
    draw.ellipse(
        [cx - rx, cy - ry, cx + rx, cy + ry],
        fill=(0, 0, 0, 110),
    )


# ── Ball (Phong shading) ──────────────────────────────────────────────────────
def draw_ball(img_array: np.ndarray) -> None:
    """Render a Phong-shaded sphere directly into *img_array*.

    Parameters
    ----------
    Diffuse + specular shading with:

    * base colour  : (220, 80, 40)  — terracotta / burnt-orange
    * light dir    : (-0.5, -0.7, 0.5) normalised
    * ambient      : 0.15
    * specular exp : 32
    """
    base_color = np.array([220, 80, 40], dtype=np.float32)
    light_dir  = np.array([-0.5, -0.7, 0.5], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    ambient    = 0.15
    spec_exp   = 32

    # Bounding box for the sphere
    x_min = max(0, BALL_CX - BALL_R - 1)
    x_max = min(W, BALL_CX + BALL_R + 1)
    y_min = max(0, BALL_CY - BALL_R - 1)
    y_max = min(H, BALL_CY + BALL_R + 1)

    xs = np.arange(x_min, x_max)
    ys = np.arange(y_min, y_max)
    xx, yy = np.meshgrid(xs, ys)

    dx = (xx - BALL_CX) / BALL_R
    dy = (yy - BALL_CY) / BALL_R
    dist2 = dx * dx + dy * dy
    mask = dist2 <= 1.0

    dz = np.sqrt(np.clip(1.0 - dist2, 0.0, 1.0))

    # Surface normal at each pixel
    nx, ny, nz = dx, dy, dz

    # Diffuse
    diffuse = np.clip(
        -(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]),
        0.0, 1.0,
    )

    # Specular (view direction = (0, 0, 1), i.e. camera straight ahead)
    view_dir = np.array([0.0, 0.0, 1.0])
    reflect_z = 2.0 * (nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]) * nz - light_dir[2]
    specular = np.clip(-reflect_z, 0.0, 1.0) ** spec_exp

    intensity = ambient + (1.0 - ambient) * diffuse
    for c in range(3):
        channel = np.clip(
            intensity * base_color[c] + specular * 255.0,
            0.0, 255.0,
        ).astype(np.uint8)
        patch = img_array[y_min:y_max, x_min:x_max, c]
        patch[mask] = channel[mask]
        img_array[y_min:y_max, x_min:x_max, c] = patch


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    # 1. Output directory
    os.makedirs("inputs", exist_ok=True)

    # 2. Build image array
    img_array = np.zeros((H, W, 3), dtype=np.uint8)
    make_background(img_array)
    make_table(img_array)
    draw_ball(img_array)

    # 3. Composite shadow (RGBA, blurred, then alpha_composite)
    base_img    = Image.fromarray(img_array, mode="RGB").convert("RGBA")
    shadow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow_draw  = ImageDraw.Draw(shadow_layer)
    draw_ball_shadow(shadow_draw)
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=12))
    base_img     = Image.alpha_composite(base_img, shadow_layer)

    # Re-draw ball on top of shadow
    composited = np.array(base_img.convert("RGB"), dtype=np.uint8)
    draw_ball(composited)

    # 4. Final gentle blur
    result = Image.fromarray(composited, mode="RGB")
    result = result.filter(ImageFilter.GaussianBlur(radius=0.5))

    # 5. Save
    png_path = "inputs/ball_on_table.png"
    jpg_path = "inputs/ball_on_table.jpg"
    result.save(png_path)
    result.save(jpg_path, quality=95)

    w, h = result.size
    print(f"Saved {png_path}  ({w}×{h})")
    print(f"Saved {jpg_path}  ({w}×{h}, quality=95)")

    # 6. Validate
    check = Image.open(png_path)
    assert check.size == (1280, 704), f"Unexpected size: {check.size}"
    assert check.mode == "RGB",       f"Unexpected mode: {check.mode}"
    print("Validation passed: size=(1280, 704), mode='RGB'")


if __name__ == "__main__":
    main()
