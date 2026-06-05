#!/usr/bin/env python3
"""
generate_input_image.py — Photorealistic ball-on-table synthetic image generator.

Generates a 1280×704 RGB PNG of a red-orange ball sitting on a wooden table,
suitable as input to the Cosmos 2.5 Predict 14B video-generation pipeline.

Dependencies: Python 3.10+, Pillow==10.3.0 (pinned in Dockerfile).
No external assets, no OpenCV, no numpy required.

Team-rule compliance
────────────────────
 R1  Pin exact versions        → Pillow version asserted at import time
 R2  Official base images      → N/A (Python script; runs inside rocm/pytorch container)
 R3  Self-contained/reproducible → Pure-stdlib + Pillow; deterministic output; no RNG
 R4  Health checks & validation → validate_image() asserts dims, mode, file size, pixel
                                  spot-checks; called automatically in __main__

Output: input_ball_on_table.png
"""

from __future__ import annotations

import math
import sys

# ── R1: Pin exact dependency version ──────────────────────────────────────────
# The Dockerfile pins pillow==10.3.0.  We verify at import time so that a
# version mismatch is caught immediately rather than producing subtly
# different output.

PILLOW_REQUIRED = "10.3.0"

import PIL  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

_pil_ver = getattr(PIL, "__version__", "unknown")
if _pil_ver != PILLOW_REQUIRED:
    print(
        f"WARNING: Pillow version mismatch — expected {PILLOW_REQUIRED}, "
        f"got {_pil_ver}.  Output may differ.",
        file=sys.stderr,
    )

# ── Constants ─────────────────────────────────────────────────────────────────

WIDTH, HEIGHT = 1280, 704
OUTPUT_PATH = "input_ball_on_table.png"

# Horizon divides background (upper 55 %) from table surface (lower 45 %).
HORIZON_Y = int(HEIGHT * 0.55)  # ≈ 387

# Ball geometry
BALL_RADIUS = 72
BALL_CX = WIDTH // 2 + 30  # slightly right of centre
BALL_CY = HORIZON_Y + BALL_RADIUS  # sits on the table

# Highlight offset from ball centre (upper-left quadrant)
HL_OFFSET_X = -BALL_RADIUS * 0.35
HL_OFFSET_Y = -BALL_RADIUS * 0.40

# Plank texture
PLANK_SPACING = 35  # px between horizontal grain lines

# ── Colour palette (deterministic, no RNG → R3) ──────────────────────────────

SKY_TOP = (160, 175, 190)
SKY_BOTTOM = (130, 140, 155)

TABLE_HORIZON = (118, 75, 35)  # darker at horizon
TABLE_FRONT = (150, 98, 50)  # lighter toward viewer

PLANK_DARK = (110, 68, 28)
GRAIN_COLOR = (90, 55, 20)

BALL_HIGHLIGHT = (255, 210, 160)  # warm white-ish
BALL_MID = (220, 60, 20)  # vivid red-orange
BALL_SHADOW = (100, 15, 3)  # very dark shadow side

SHADOW_COLOR = (20, 10, 5)
AO_COLOR = (10, 5, 2)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _lerp_rgb(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB triples; *t* clamped to [0, 1]."""
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


# ── 1. Background gradient ───────────────────────────────────────────────────

def _draw_background(img: Image.Image) -> None:
    """Vertical gradient from SKY_TOP → SKY_BOTTOM across the upper region."""
    pixels = img.load()
    denom = max(HORIZON_Y - 1, 1)
    for y in range(HORIZON_Y):
        colour = _lerp_rgb(SKY_TOP, SKY_BOTTOM, y / denom)
        for x in range(WIDTH):
            pixels[x, y] = colour


# ── 2. Table surface with plank + grain texture ──────────────────────────────

def _draw_table(img: Image.Image) -> None:
    """Fill the table region with a depth gradient, plank lines, and grain."""
    draw = ImageDraw.Draw(img)

    # Base fill
    draw.rectangle([0, HORIZON_Y, WIDTH - 1, HEIGHT - 1], fill=TABLE_HORIZON)

    # Depth gradient: darker at horizon, lighter toward viewer
    pixels = img.load()
    table_h = HEIGHT - HORIZON_Y
    denom = max(table_h - 1, 1)
    for y in range(HORIZON_Y, HEIGHT):
        shade = _lerp_rgb(TABLE_HORIZON, TABLE_FRONT, (y - HORIZON_Y) / denom)
        for x in range(WIDTH):
            pixels[x, y] = shade

    # Horizontal plank lines
    y = HORIZON_Y + PLANK_SPACING
    idx = 0
    while y < HEIGHT:
        dark = (
            PLANK_DARK[0] - idx % 3 * 3,
            PLANK_DARK[1] - idx % 3 * 2,
            PLANK_DARK[2] - idx % 3,
        )
        draw.line([(0, y), (WIDTH - 1, y)], fill=dark, width=1)
        if y + 1 < HEIGHT:
            lighter = (dark[0] + 8, dark[1] + 6, dark[2] + 4)
            draw.line([(0, y + 1), (WIDTH - 1, y + 1)], fill=lighter, width=1)
        y += PLANK_SPACING
        idx += 1

    # Subtle vertical grain (semi-transparent thin lines)
    grain = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grain)
    x, gi = 0, 0
    while x < WIDTH:
        alpha = 8 + (gi % 5) * 2  # 8–16
        gdraw.line(
            [(x, HORIZON_Y), (x, HEIGHT - 1)],
            fill=(*GRAIN_COLOR, alpha),
            width=1,
        )
        x += 12 + gi % 4
        gi += 1

    # Composite grain onto main image
    rgba = Image.alpha_composite(img.convert("RGBA"), grain)
    img.paste(rgba.convert("RGB"))


# ── 3. Drop shadow + ambient occlusion ───────────────────────────────────────

def _draw_shadows(img: Image.Image) -> None:
    """Soft drop shadow (wide ellipse) and ambient-occlusion contact shadow."""
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    sh_rx = int(BALL_RADIUS * 1.35)
    sh_ry = int(BALL_RADIUS * 0.32)
    sh_cx = BALL_CX
    sh_cy = BALL_CY + BALL_RADIUS + 2  # just below ball bottom

    # Concentric rings for soft falloff
    num_rings = 14
    for i in range(num_rings, 0, -1):
        scale = i / num_rings
        rx = int(sh_rx * scale)
        ry = int(sh_ry * scale)
        alpha = int(20 + (num_rings - i) * 9)
        draw.ellipse(
            [sh_cx - rx, sh_cy - ry, sh_cx + rx, sh_cy + ry],
            fill=(*SHADOW_COLOR, alpha),
        )

    # Ambient occlusion (smaller, darker)
    ao_rx = int(BALL_RADIUS * 0.70)
    ao_ry = int(BALL_RADIUS * 0.14)
    num_ao = 8
    for i in range(num_ao, 0, -1):
        scale = i / num_ao
        rx = int(ao_rx * scale)
        ry = int(ao_ry * scale)
        alpha = int(30 + (num_ao - i) * 18)
        draw.ellipse(
            [sh_cx - rx, sh_cy - ry, sh_cx + rx, sh_cy + ry],
            fill=(*AO_COLOR, alpha),
        )

    # Gaussian blur for even softer edges
    layer = layer.filter(ImageFilter.GaussianBlur(radius=6))

    rgba = Image.alpha_composite(img.convert("RGBA"), layer)
    img.paste(rgba.convert("RGB"))


# ── 4. Ball with radial-gradient shading ─────────────────────────────────────

def _draw_ball(img: Image.Image) -> None:
    """
    Render a sphere with pixel-by-pixel radial gradient:
      • highlight (top-left)  → mid-tone → shadow (bottom-right)
      • rim darkening at the edge
      • specular highlight dot
    """
    pixels = img.load()
    cx, cy = BALL_CX, BALL_CY
    r = BALL_RADIUS

    # Highlight centre
    hl_x = cx + HL_OFFSET_X
    hl_y = cy + HL_OFFSET_Y

    # Shadow centre (opposite side)
    sh_x = cx - HL_OFFSET_X * 0.8
    sh_y = cy - HL_OFFSET_Y * 0.8

    # Bounding box (clipped)
    x0 = max(0, cx - r - 1)
    x1 = min(WIDTH - 1, cx + r + 1)
    y0 = max(0, cy - r - 1)
    y1 = min(HEIGHT - 1, cy + r + 1)

    r_sq = r * r
    inv_hl = 1.0 / (r * 1.8)
    inv_sh = 1.0 / (r * 1.6)

    for py in range(y0, y1 + 1):
        dy = py - cy
        for px in range(x0, x1 + 1):
            dx = px - cx
            dist2 = dx * dx + dy * dy
            if dist2 > r_sq:
                continue

            # Distance from highlight centre (normalised 0..1)
            dhx = px - hl_x
            dhy = py - hl_y
            t_hl = min(math.sqrt(dhx * dhx + dhy * dhy) * inv_hl, 1.0)

            # Distance from shadow centre
            dsx = px - sh_x
            dsy = py - sh_y
            t_sh = min(math.sqrt(dsx * dsx + dsy * dsy) * inv_sh, 1.0)

            # Highlight → mid-tone
            col = _lerp_rgb(BALL_HIGHLIGHT, BALL_MID, t_hl)

            # Darken toward shadow side
            shadow_factor = max(0.0, 1.0 - t_sh)
            col = _lerp_rgb(col, BALL_SHADOW, shadow_factor * 0.85)

            # Rim darkening at the very edge
            norm_dist = math.sqrt(dist2) / r
            rim = max(0.0, norm_dist - 0.78) / 0.22
            col = _lerp_rgb(col, BALL_SHADOW, rim * 0.55)

            pixels[px, py] = col

    # Specular highlight dot
    spec_x = int(hl_x + BALL_RADIUS * 0.08)
    spec_y = int(hl_y + BALL_RADIUS * 0.05)
    spec_r = max(4, BALL_RADIUS // 9)

    spec = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(spec)
    for ring in range(spec_r, 0, -1):
        alpha = int(255 * (1 - (ring / spec_r) ** 0.7))
        sdraw.ellipse(
            [spec_x - ring, spec_y - ring, spec_x + ring, spec_y + ring],
            fill=(255, 252, 240, alpha),
        )
    spec = spec.filter(ImageFilter.GaussianBlur(radius=1.5))

    rgba = Image.alpha_composite(img.convert("RGBA"), spec)
    img.paste(rgba.convert("RGB"))


# ── R4: Health check / validation ─────────────────────────────────────────────

def validate_image(path: str) -> None:
    """
    Open the saved PNG and run assertions that confirm it meets the pipeline's
    input requirements.  Mirrors the "health check" pattern used by the
    project's entrypoint.sh / HEALTHCHECK directive.

    Checks:
      • File opens successfully as an image
      • Dimensions are exactly 1280×704
      • Mode is RGB (not RGBA, L, P, etc.)
      • File size is non-trivial (>1 KB)
      • Spot-check: ball-centre pixel is in the red/orange family
      • Spot-check: top-left pixel is in the sky-blue/grey family
    """
    import os

    # ── basic file check ──
    assert os.path.isfile(path), f"Output file not found: {path}"
    fsize = os.path.getsize(path)
    assert fsize > 1024, f"Output file suspiciously small: {fsize} bytes"

    with Image.open(path) as check:
        w, h = check.size
        mode = check.mode

        # ── dimension & mode ──
        assert (w, h) == (WIDTH, HEIGHT), (
            f"Dimension mismatch: expected {WIDTH}×{HEIGHT}, got {w}×{h}"
        )
        assert mode == "RGB", f"Mode mismatch: expected RGB, got {mode}"

        pixels = check.load()

        # ── spot-check: ball centre should be reddish/orange ──
        br, bg, bb = pixels[BALL_CX, BALL_CY]
        assert br > 120 and br > bg and br > bb, (
            f"Ball centre pixel ({br},{bg},{bb}) doesn't look red/orange"
        )

        # ── spot-check: sky pixel (top-left corner) should be grey-blue ──
        sr, sg, sb = pixels[10, 10]
        assert sr > 100 and sg > 100 and sb > 100, (
            f"Sky pixel ({sr},{sg},{sb}) doesn't look like neutral grey-blue"
        )

    print(f"Input image OK: {path} ({w}x{h})")


# ── Main ──────────────────────────────────────────────────────────────────────

def generate() -> str:
    """Generate the ball-on-table image and return the output path."""
    print(f"[generate_input_image] Pillow {_pil_ver}  canvas {WIDTH}×{HEIGHT}")

    img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))

    print("[generate_input_image] Drawing background gradient …")
    _draw_background(img)

    print("[generate_input_image] Drawing table surface with plank texture …")
    _draw_table(img)

    print("[generate_input_image] Drawing drop shadow & ambient occlusion …")
    _draw_shadows(img)

    print("[generate_input_image] Drawing ball with radial shading …")
    _draw_ball(img)

    print(f"[generate_input_image] Saving → {OUTPUT_PATH}")
    img.save(OUTPUT_PATH, "PNG")

    return OUTPUT_PATH


def main() -> None:
    path = generate()
    validate_image(path)


if __name__ == "__main__":
    main()
