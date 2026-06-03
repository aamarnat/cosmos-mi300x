#!/usr/bin/env python3
# =============================================================================
# generate_input_image.py
# -----------------------------------------------------------------------------
# Generates a synthetic "ball on table" scene image using only PIL (Pillow)
# and numpy.  No GPU, no ML, no CUDA/HIP dependencies whatsoever.
#
# NOTE — CUDA-to-HIP:  N/A.  This script is CPU-only and has no GPU
# dependencies, so no CUDA→HIP translation is required.
# =============================================================================

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------------------
# Scene constants (fixed; always render at this internal resolution)
# ---------------------------------------------------------------------------
WIDTH: int = 1280
HEIGHT: int = 704

TABLE_TOP_Y: int = int(HEIGHT * 0.65)          # table surface starts at 65 %
BALL_CX: int = 640
BALL_CY: int = TABLE_TOP_Y - 85               # ball sits just above table top
BALL_R: int = 90


# ---------------------------------------------------------------------------
# Helper — alpha-composite an RGBA overlay onto an RGBA base
# ---------------------------------------------------------------------------
def _composite(base: Image.Image, overlay: Image.Image) -> Image.Image:
    """Paste *overlay* (RGBA) on top of *base* (RGBA) using alpha compositing."""
    result = base.copy().convert("RGBA")
    result.alpha_composite(overlay.convert("RGBA"))
    return result


# ---------------------------------------------------------------------------
# draw_scene
# ---------------------------------------------------------------------------
def draw_scene(seed: int = 42) -> Image.Image:
    """
    Render the ball-on-table scene and return a PIL Image (RGB, 1280×704).

    Parameters
    ----------
    seed : int
        RNG seed for deterministic grain texture variation.
    """
    rng = np.random.default_rng(seed)

    # We work in RGBA throughout so every layer can carry transparency.
    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 255))

    # ------------------------------------------------------------------
    # Layer 1 — Background gradient
    # ------------------------------------------------------------------
    # Vertical gradient: #CCCCCC (top) → #888888 (bottom)
    top_colour    = np.array([0xCC, 0xCC, 0xCC], dtype=np.float32)
    bottom_colour = np.array([0x88, 0x88, 0x88], dtype=np.float32)

    rows = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)          # (H,)
    gradient_rgb = (
        top_colour[None, :] * (1.0 - rows[:, None])
        + bottom_colour[None, :] * rows[:, None]
    ).astype(np.uint8)                                               # (H, 3)

    bg_array = np.ones((HEIGHT, WIDTH, 4), dtype=np.uint8) * 255
    bg_array[:, :, :3] = gradient_rgb[:, None, :]                   # broadcast
    bg_layer = Image.fromarray(bg_array, mode="RGBA")
    canvas = _composite(canvas, bg_layer)

    # ------------------------------------------------------------------
    # Layer 2 — Table surface + wood grain
    # ------------------------------------------------------------------
    table_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(table_layer)

    # Solid warm brown fill for the table region
    draw.rectangle(
        [(0, TABLE_TOP_Y), (WIDTH - 1, HEIGHT - 1)],
        fill=(0x8B, 0x5E, 0x3C, 255),
    )

    # Horizontal grain lines — darker, semi-transparent, every 8 px
    grain_base_colour = (0x7A, 0x52, 0x32)
    for y in range(TABLE_TOP_Y, HEIGHT, 8):
        # Slight per-line alpha variation for realism (deterministic via rng)
        alpha = int(rng.integers(40, 80))
        draw.line([(0, y), (WIDTH - 1, y)], fill=(*grain_base_colour, alpha), width=1)

    canvas = _composite(canvas, table_layer)

    # ------------------------------------------------------------------
    # Layer 3 — Table edge highlight
    # ------------------------------------------------------------------
    edge_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(edge_layer)

    # 6 px dark brown line at TABLE_TOP_Y
    draw.line(
        [(0, TABLE_TOP_Y), (WIDTH - 1, TABLE_TOP_Y)],
        fill=(0x5C, 0x3A, 0x1E, 255),
        width=6,
    )
    # 3 px warm highlight immediately below the dark line
    highlight_y = TABLE_TOP_Y + 6
    draw.line(
        [(0, highlight_y), (WIDTH - 1, highlight_y)],
        fill=(0xC4, 0x89, 0x4A, 255),
        width=3,
    )

    canvas = _composite(canvas, edge_layer)

    # ------------------------------------------------------------------
    # Layer 4 — Cast shadow (two-part)
    # ------------------------------------------------------------------
    shadow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow_layer)

    # Part A — broad cast shadow ellipse (~200×20 px, alpha 120)
    contact_y = BALL_CY + BALL_R          # where ball touches table
    shadow_cx = BALL_CX
    shadow_cy = contact_y + 10            # offset 10 px below contact

    shadow_w, shadow_h = 100, 20          # half-axes
    draw.ellipse(
        [
            (shadow_cx - shadow_w, shadow_cy - shadow_h),
            (shadow_cx + shadow_w, shadow_cy + shadow_h),
        ],
        fill=(0, 0, 0, 120),
    )

    # Part B — soft contact shadow directly under the ball; blur to soften
    contact_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    contact_draw  = ImageDraw.Draw(contact_layer)
    soft_w, soft_h = 75, 14
    contact_draw.ellipse(
        [
            (BALL_CX - soft_w, contact_y - soft_h),
            (BALL_CX + soft_w, contact_y + soft_h),
        ],
        fill=(0, 0, 0, 90),
    )
    contact_layer = contact_layer.filter(ImageFilter.GaussianBlur(radius=6))

    canvas = _composite(canvas, shadow_layer)
    canvas = _composite(canvas, contact_layer)

    # ------------------------------------------------------------------
    # Layer 5 — Ball base circle (solid red)
    # ------------------------------------------------------------------
    ball_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ball_layer)
    draw.ellipse(
        [
            (BALL_CX - BALL_R, BALL_CY - BALL_R),
            (BALL_CX + BALL_R, BALL_CY + BALL_R),
        ],
        fill=(0xCC, 0x22, 0x00, 255),
    )
    canvas = _composite(canvas, ball_layer)

    # ------------------------------------------------------------------
    # Layer 6 — Ball shading (3-D effect via numpy RGBA overlay)
    # ------------------------------------------------------------------
    # Build a full-canvas RGBA array; only pixels inside the ball circle
    # receive a non-zero alpha, shading toward bottom-right.
    shade_array = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)

    # Pixel coordinate grids
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    dx = (xs - BALL_CX).astype(np.float32)
    dy = (ys - BALL_CY).astype(np.float32)
    dist2 = dx * dx + dy * dy
    inside = dist2 <= float(BALL_R * BALL_R)

    # Normalised distance from centre [0, 1]
    norm_dist = np.sqrt(dist2) / BALL_R              # 0 at centre, 1 at edge

    # Directional shading weight: favour bottom-right darkness
    # direction vector pointing toward lighting source (top-left) → (−1, −1)/√2
    # shade_weight ∈ [0, 1]: 1 = fully in shadow (bottom-right rim)
    dir_weight = np.clip((dx - dy) / (BALL_R * np.sqrt(2.0)) * 0.5 + 0.5, 0.0, 1.0)
    shade_weight = dir_weight * norm_dist            # stronger at the edge

    # Alpha of the dark overlay: up to ~160 at the darkest point
    shade_alpha = (shade_weight * 160.0).astype(np.uint8)
    shade_alpha[~inside] = 0

    # Colour is pure black; alpha carries the shading intensity
    shade_array[..., 3] = shade_alpha                # R,G,B stay 0

    shade_layer = Image.fromarray(shade_array, mode="RGBA")
    canvas = _composite(canvas, shade_layer)

    # ------------------------------------------------------------------
    # Layer 7 — Specular highlight (white radial gradient ellipse)
    # ------------------------------------------------------------------
    # Highlight centre offset from ball centre
    hl_cx = BALL_CX - 25
    hl_cy = BALL_CY - 30
    hl_radius = 45.0                                 # roughly 45 px wide

    spec_array = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)

    dx_hl = (xs - hl_cx).astype(np.float32)
    dy_hl = (ys - hl_cy).astype(np.float32)

    # Elliptical distance (compress y-axis slightly for a more natural look)
    dist_hl = np.sqrt(dx_hl * dx_hl + (dy_hl * 1.3) ** 2)

    spec_alpha_f = np.clip(255.0 - dist_hl * 6.0, 0.0, 255.0)

    # Only pixels inside the ball should receive the highlight
    spec_alpha_f[~inside] = 0.0

    spec_alpha = spec_alpha_f.astype(np.uint8)
    spec_array[..., 0] = 255                         # R
    spec_array[..., 1] = 255                         # G
    spec_array[..., 2] = 255                         # B
    spec_array[..., 3] = spec_alpha

    spec_layer = Image.fromarray(spec_array, mode="RGBA")
    canvas = _composite(canvas, spec_layer)

    # Return as RGB (drop global alpha channel)
    return canvas.convert("RGB")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic ball-on-table scene image (PIL + numpy only)."
    )
    parser.add_argument(
        "--output",
        default="/workspace/input/input_ball_on_table.png",
        help="Destination path for the output PNG (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for deterministic output (default: %(default)s)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=WIDTH,
        help="Output image width in pixels (default: %(default)s)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=HEIGHT,
        help="Output image height in pixels (default: %(default)s)",
    )
    args = parser.parse_args()

    # Ensure output directory exists
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    # Render at canonical 1280×704 internally
    img = draw_scene(seed=args.seed)

    # Resize only if the caller requested different dimensions
    if args.width != WIDTH or args.height != HEIGHT:
        img = img.resize((args.width, args.height), Image.LANCZOS)

    # Guarantee RGB mode before saving (no alpha channel in final PNG)
    img = img.convert("RGB")

    img.save(args.output, format="PNG")

    w, h = img.size
    print(f"Saved: {args.output}  ({w}x{h})")


if __name__ == "__main__":
    main()
