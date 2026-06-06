"""
generate_input.py

Generates a synthetic test image of a ball on a table for use as the
conditioning input to the Cosmos pipeline.

Output: /workspace/output/input_image.png
Dependencies: Pillow (PIL), os, pathlib (stdlib only)
"""

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------------------
# Output setup
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("/workspace/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "input_image.png"

# ---------------------------------------------------------------------------
# Canvas dimensions  (1280 × 704 — standard Cosmos input, 16:9 compatible)
# ---------------------------------------------------------------------------
W, H = 1280, 704

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
BG_COLOR          = "#D0D0D0"   # light-gray background
TABLE_COLOR       = "#8B6914"   # brown table surface
TABLE_SPEC_COLOR  = "#A08028"   # lighter specular / wood-grain highlight
SHADOW_COLOR      = (20, 10, 0, 140)   # RGBA – dark, semi-transparent
BALL_COLOR        = "#CC2222"   # red ball
BALL_SPEC_COLOR   = "#FF8888"   # lighter specular highlight on ball

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
TABLE_TOP_Y   = int(H * 0.65)   # ≈ 458 px  — top edge of table
BALL_RADIUS   = 70              # px
BALL_CENTER_X = W // 2          # horizontally centred
BALL_CENTER_Y = TABLE_TOP_Y - BALL_RADIUS  # ball sits on the table surface

# ---------------------------------------------------------------------------
# 1. Create main canvas
# ---------------------------------------------------------------------------
img = Image.new("RGB", (W, H), BG_COLOR)
draw = ImageDraw.Draw(img)

# ---------------------------------------------------------------------------
# 2. Table surface  (brown rectangle – bottom ~35 % of canvas)
# ---------------------------------------------------------------------------
draw.rectangle([(0, TABLE_TOP_Y), (W - 1, H - 1)], fill=TABLE_COLOR)

# Specular / wood-grain highlight — a wide, short ellipse near the table top
spec_cx, spec_cy = W // 2, TABLE_TOP_Y + 40
spec_rx, spec_ry = 420, 22
draw.ellipse(
    [
        (spec_cx - spec_rx, spec_cy - spec_ry),
        (spec_cx + spec_rx, spec_cy + spec_ry),
    ],
    fill=TABLE_SPEC_COLOR,
)

# ---------------------------------------------------------------------------
# 3. Soft shadow beneath the ball
#    Strategy: paint a dark ellipse on a transparent RGBA layer, blur it,
#    then alpha-composite it onto the main image.
# ---------------------------------------------------------------------------
shadow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
shadow_draw  = ImageDraw.Draw(shadow_layer)

# Shadow ellipse — wider than the ball, centered where ball meets table
sh_cx, sh_cy = BALL_CENTER_X, TABLE_TOP_Y + 10
sh_rx, sh_ry = BALL_RADIUS + 28, 18
shadow_draw.ellipse(
    [
        (sh_cx - sh_rx, sh_cy - sh_ry),
        (sh_cx + sh_rx, sh_cy + sh_ry),
    ],
    fill=SHADOW_COLOR,
)

# Gaussian blur for soft, diffuse shadow
shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=14))

# Composite shadow onto main image
img = Image.alpha_composite(img.convert("RGBA"), shadow_layer).convert("RGB")

# Re-acquire draw handle after mode conversion
draw = ImageDraw.Draw(img)

# ---------------------------------------------------------------------------
# 4. Ball  (red circle sitting on the table)
# ---------------------------------------------------------------------------
bx, by = BALL_CENTER_X, BALL_CENTER_Y
draw.ellipse(
    [
        (bx - BALL_RADIUS, by - BALL_RADIUS),
        (bx + BALL_RADIUS, by + BALL_RADIUS),
    ],
    fill=BALL_COLOR,
)

# ---------------------------------------------------------------------------
# 5. Ball specular highlight  (smaller, lighter circle offset up-left)
# ---------------------------------------------------------------------------
spec_offset_x = -BALL_RADIUS // 3   # shift left
spec_offset_y = -BALL_RADIUS // 3   # shift up
spec_radius   = BALL_RADIUS // 3    # ~23 px

spec_x = bx + spec_offset_x
spec_y = by + spec_offset_y

draw.ellipse(
    [
        (spec_x - spec_radius, spec_y - spec_radius),
        (spec_x + spec_radius, spec_y + spec_radius),
    ],
    fill=BALL_SPEC_COLOR,
)

# ---------------------------------------------------------------------------
# 6. Save and report
# ---------------------------------------------------------------------------
img.save(str(OUTPUT_PATH))

w, h = img.size
print(f"Input image saved to /workspace/output/input_image.png (size: {w}x{h})")
