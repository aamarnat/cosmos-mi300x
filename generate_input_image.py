"""
generate_input_image.py
Generates a synthetic 1280×704 PNG image of a red ball resting on a wooden
table, complete with a drop shadow and a gradient sky background.
Requires only Pillow (pip install pillow).
"""

import os
from PIL import Image, ImageDraw, ImageFilter

# ── Canvas ────────────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 1280, 704
img = Image.new("RGB", (WIDTH, HEIGHT))
draw = ImageDraw.Draw(img)

# ── 1. Sky gradient background (top half) ────────────────────────────────────
SKY_TOP    = (135, 195, 235)   # light cerulean at the very top
SKY_BOTTOM = (210, 232, 248)   # pale blue just above the table

TABLE_Y = HEIGHT // 2          # table surface starts at the vertical midpoint

for y in range(TABLE_Y):
    t = y / (TABLE_Y - 1)
    r = int(SKY_TOP[0] + (SKY_BOTTOM[0] - SKY_TOP[0]) * t)
    g = int(SKY_TOP[1] + (SKY_BOTTOM[1] - SKY_TOP[1]) * t)
    b = int(SKY_TOP[2] + (SKY_BOTTOM[2] - SKY_TOP[2]) * t)
    draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

# ── 2. Wooden table surface (lower half) ─────────────────────────────────────
# Base wood colour
WOOD_TOP    = (139, 90,  43)   # mid-brown at the top edge of the table
WOOD_BOTTOM = ( 90, 55,  20)   # darker brown at the very bottom

for y in range(TABLE_Y, HEIGHT):
    t = (y - TABLE_Y) / (HEIGHT - TABLE_Y - 1)
    r = int(WOOD_TOP[0] + (WOOD_BOTTOM[0] - WOOD_TOP[0]) * t)
    g = int(WOOD_TOP[1] + (WOOD_BOTTOM[1] - WOOD_TOP[1]) * t)
    b = int(WOOD_TOP[2] + (WOOD_BOTTOM[2] - WOOD_TOP[2]) * t)
    draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

# Wood grain: subtle horizontal streaks
import random
rng = random.Random(42)         # fixed seed → deterministic output
for _ in range(120):
    grain_y  = rng.randint(TABLE_Y + 2, HEIGHT - 2)
    grain_x0 = rng.randint(0, WIDTH // 2)
    grain_x1 = grain_x0 + rng.randint(80, 400)
    grain_x1 = min(grain_x1, WIDTH)
    alpha    = rng.randint(18, 45)
    # Blend a darker or lighter streak on top of the existing pixel
    darken = rng.choice([True, False])
    for gx in range(grain_x0, grain_x1):
        base = img.getpixel((gx, grain_y))
        if darken:
            streak = tuple(max(0, c - alpha) for c in base)
        else:
            streak = tuple(min(255, c + alpha // 2) for c in base)
        img.putpixel((gx, grain_y), streak)

# Table front edge highlight
EDGE_H = 6
for ey in range(TABLE_Y, TABLE_Y + EDGE_H):
    t = (ey - TABLE_Y) / EDGE_H
    highlight = tuple(int(200 - 60 * t) for _ in range(3))
    draw.line([(0, ey), (WIDTH, ey)], fill=(
        int(180 - 40 * t),
        int(120 - 30 * t),
        int( 60 - 15 * t),
    ))

# ── 3. Ball geometry ─────────────────────────────────────────────────────────
BALL_R  = 110                       # radius in pixels
BALL_CX = WIDTH  // 2               # horizontally centred
BALL_CY = TABLE_Y - BALL_R          # ball sits exactly on the table surface

# ── 4. Drop shadow (dark ellipse, blurred) ───────────────────────────────────
SHADOW_LAYER = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
sdraw = ImageDraw.Draw(SHADOW_LAYER)

SW = int(BALL_R * 1.8)             # shadow half-width
SH = int(BALL_R * 0.35)           # shadow half-height (flat ellipse)
SX, SY = BALL_CX, TABLE_Y + 4     # shadow sits just on the table surface

sdraw.ellipse(
    [SX - SW, SY - SH, SX + SW, SY + SH],
    fill=(30, 18, 5, 160),
)
SHADOW_LAYER = SHADOW_LAYER.filter(ImageFilter.GaussianBlur(radius=18))
img = img.convert("RGBA")
img = Image.alpha_composite(img, SHADOW_LAYER)
draw = ImageDraw.Draw(img)         # refresh draw handle after composite

# ── 5. Ball body (red) ───────────────────────────────────────────────────────
BX0, BY0 = BALL_CX - BALL_R, BALL_CY - BALL_R
BX1, BY1 = BALL_CX + BALL_R, BALL_CY + BALL_R
draw.ellipse([BX0, BY0, BX1, BY1], fill=(200, 30, 30, 255))

# ── 6. Specular highlight (white oval, top-left of ball) ─────────────────────
HL_LAYER = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
hdraw = ImageDraw.Draw(HL_LAYER)

HL_CX = BALL_CX - int(BALL_R * 0.32)
HL_CY = BALL_CY - int(BALL_R * 0.38)
HL_W  = int(BALL_R * 0.42)
HL_H  = int(BALL_R * 0.28)

hdraw.ellipse(
    [HL_CX - HL_W, HL_CY - HL_H, HL_CX + HL_W, HL_CY + HL_H],
    fill=(255, 255, 255, 170),
)
HL_LAYER = HL_LAYER.filter(ImageFilter.GaussianBlur(radius=14))
img = Image.alpha_composite(img, HL_LAYER)

# ── 7. Ambient rim light (subtle bright edge on the bottom-right of the ball) ─
RIM_LAYER = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
rdraw = ImageDraw.Draw(RIM_LAYER)

RIM_CX = BALL_CX + int(BALL_R * 0.38)
RIM_CY = BALL_CY + int(BALL_R * 0.42)
RIM_R  = int(BALL_R * 0.55)

rdraw.ellipse(
    [RIM_CX - RIM_R, RIM_CY - RIM_R, RIM_CX + RIM_R, RIM_CY + RIM_R],
    fill=(255, 120, 100, 55),
)
RIM_LAYER = RIM_LAYER.filter(ImageFilter.GaussianBlur(radius=22))
img = Image.alpha_composite(img, RIM_LAYER)

# ── 8. Save ───────────────────────────────────────────────────────────────────
OUTPUT = "input_image.png"
img_rgb = img.convert("RGB")        # PNG supports RGB; drop alpha channel

# Verify exact resolution before saving
assert img_rgb.size == (WIDTH, HEIGHT), (
    f"Resolution mismatch: got {img_rgb.size}, expected ({WIDTH}, {HEIGHT})"
)

img_rgb.save(OUTPUT, format="PNG", optimize=False)

file_bytes = os.path.getsize(OUTPUT)
print(f"Saved '{OUTPUT}'  —  {WIDTH}×{HEIGHT} px  —  {file_bytes:,} bytes")
