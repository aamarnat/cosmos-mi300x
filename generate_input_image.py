from PIL import Image, ImageDraw, ImageFilter

# ── Canvas ──────────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 1280, 704

# ── Layout constants ─────────────────────────────────────────────────────────
TABLE_TOP_Y     = int(HEIGHT * 0.60)   # table surface starts at 60 % down
TABLE_EDGE_H    = 12                   # thickness of the front edge highlight
BALL_RADIUS     = 90
BALL_CENTER_X   = WIDTH  // 2
BALL_CENTER_Y   = TABLE_TOP_Y - BALL_RADIUS  # ball sits exactly on the table

# ── Helpers ──────────────────────────────────────────────────────────────────
def lerp_color(c0, c1, t):
    """Linearly interpolate between two RGB tuples."""
    return tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))


def draw_vertical_gradient(draw, x0, y0, x1, y1, color_top, color_bot):
    """Fill a rectangle with a vertical gradient, line by line."""
    h = y1 - y0
    if h <= 0:
        return
    for dy in range(h):
        t = dy / (h - 1) if h > 1 else 0
        color = lerp_color(color_top, color_bot, t)
        draw.line([(x0, y0 + dy), (x1, y0 + dy)], fill=color)


# ── Base image ───────────────────────────────────────────────────────────────
img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 255))
draw = ImageDraw.Draw(img)

# 1. Background gradient  (sky / wall: light blue → steel blue)
SKY_TOP = (185, 215, 240)
SKY_BOT = ( 90, 130, 180)
draw_vertical_gradient(draw, 0, 0, WIDTH, TABLE_TOP_Y, SKY_TOP, SKY_BOT)

# 2. Subtle vertical bands for a slightly textured wall feel
for x in range(0, WIDTH, 80):
    alpha = 8
    band_color = (255, 255, 255, alpha)
    for dy in range(TABLE_TOP_Y):
        t = dy / max(TABLE_TOP_Y - 1, 1)
        a = int(alpha * (1 - t))          # fade out toward the table
        draw.point((x, dy), fill=(220, 235, 255, a))

# 3. Tabletop surface  (warm brown gradient)
TABLE_TOP_COLOR = (160, 100,  55)   # lighter oak at the top of the surface
TABLE_BOT_COLOR = ( 80,  45,  18)   # darker toward the bottom edge
draw_vertical_gradient(draw, 0, TABLE_TOP_Y, WIDTH, HEIGHT,
                        TABLE_TOP_COLOR, TABLE_BOT_COLOR)

# 4. Wood-grain hint: a few horizontal lighter streaks on the table
for i, gy in enumerate(range(TABLE_TOP_Y + 20, HEIGHT, 45)):
    grain_alpha = 18 - i * 2
    if grain_alpha <= 0:
        break
    draw.line([(0, gy), (WIDTH, gy)], fill=(210, 160, 100, grain_alpha), width=3)

# 5. Table front-edge highlight (a bright strip along the table top line)
EDGE_HIGHLIGHT  = (200, 145,  80)
EDGE_SHADOW     = ( 55,  30,  10)
draw_vertical_gradient(draw, 0, TABLE_TOP_Y, WIDTH,
                        TABLE_TOP_Y + TABLE_EDGE_H,
                        EDGE_HIGHLIGHT, EDGE_SHADOW)

# 6. Thin dark rule that separates wall from table
draw.line([(0, TABLE_TOP_Y), (WIDTH, TABLE_TOP_Y)],
          fill=(40, 22, 8, 200), width=2)

# ── Shadow (blurred dark ellipse on a separate layer) ────────────────────────
SHADOW_RX = BALL_RADIUS + 22    # slightly wider than the ball
SHADOW_RY = 22
SHADOW_CX = BALL_CENTER_X
SHADOW_CY = TABLE_TOP_Y + 8    # just below the table surface line

shadow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
sdraw = ImageDraw.Draw(shadow_layer)
sdraw.ellipse(
    [SHADOW_CX - SHADOW_RX, SHADOW_CY - SHADOW_RY,
     SHADOW_CX + SHADOW_RX, SHADOW_CY + SHADOW_RY],
    fill=(20, 10, 5, 160)
)
# Blur the shadow for a soft penumbra effect
shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=14))
img = Image.alpha_composite(img, shadow_layer)

# Redraw the draw handle after compositing
draw = ImageDraw.Draw(img)

# ── Ball ─────────────────────────────────────────────────────────────────────
BX0 = BALL_CENTER_X - BALL_RADIUS
BY0 = BALL_CENTER_Y - BALL_RADIUS
BX1 = BALL_CENTER_X + BALL_RADIUS
BY1 = BALL_CENTER_Y + BALL_RADIUS

# Base ball colour: rich red
BALL_COLOR = (210, 40, 30)

# Draw the ball as a filled circle
draw.ellipse([BX0, BY0, BX1, BY1], fill=BALL_COLOR)

# ── Specular highlight (shiny spot, top-left quadrant) ───────────────────────
# Build on a transparent overlay so we can blend cleanly
highlight_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
hdraw = ImageDraw.Draw(highlight_layer)

HILITE_RX = int(BALL_RADIUS * 0.38)
HILITE_RY = int(BALL_RADIUS * 0.28)
HILITE_CX  = BALL_CENTER_X - int(BALL_RADIUS * 0.30)
HILITE_CY  = BALL_CENTER_Y - int(BALL_RADIUS * 0.35)

hdraw.ellipse(
    [HILITE_CX - HILITE_RX, HILITE_CY - HILITE_RY,
     HILITE_CX + HILITE_RX, HILITE_CY + HILITE_RY],
    fill=(255, 255, 255, 170)
)
highlight_layer = highlight_layer.filter(ImageFilter.GaussianBlur(radius=10))
img = Image.alpha_composite(img, highlight_layer)
draw = ImageDraw.Draw(img)

# ── Rim / dark edge on the ball (bottom-right shading) ───────────────────────
rim_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
rdraw = ImageDraw.Draw(rim_layer)

RIM_OFFSET = int(BALL_RADIUS * 0.18)
rdraw.ellipse(
    [BX0 + RIM_OFFSET, BY0 + RIM_OFFSET,
     BX1 + RIM_OFFSET, BY1 + RIM_OFFSET],
    fill=(0, 0, 0, 90)
)
rim_layer = rim_layer.filter(ImageFilter.GaussianBlur(radius=18))

# Mask the rim to the ball's bounding area so it doesn't spill outside
mask = Image.new("L", (WIDTH, HEIGHT), 0)
mdraw = ImageDraw.Draw(mask)
mdraw.ellipse([BX0, BY0, BX1, BY1], fill=255)

# Composite only within the ball
img_r, img_g, img_b, img_a = img.split()
r2, g2, b2, a2 = rim_layer.split()

# Manual masked blend: for each pixel inside the ball, darken proportionally
rim_layer_masked = Image.composite(rim_layer,
                                   Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0)),
                                   mask)
img = Image.alpha_composite(img, rim_layer_masked)
draw = ImageDraw.Draw(img)

# ── Thin outline around the ball for crispness ───────────────────────────────
draw.ellipse([BX0, BY0, BX1, BY1], outline=(80, 15, 10, 200), width=2)

# ── Convert to RGB and save ──────────────────────────────────────────────────
final = img.convert("RGB")
output_path = "input_frame.png"
final.save(output_path, format="PNG")
print(f"Generated {output_path} ({WIDTH}x{HEIGHT})")
