from PIL import Image, ImageDraw

WIDTH = 1280
HEIGHT = 704

img = Image.new("RGB", (WIDTH, HEIGHT))
draw = ImageDraw.Draw(img)

# ---------------------------------------------------------------------------
# 1. Background: light-blue sky gradient (top lighter, bottom slightly darker)
# ---------------------------------------------------------------------------
sky_top    = (180, 215, 245)   # pale sky blue at the very top
sky_bottom = (100, 160, 215)   # slightly deeper blue at the horizon

table_top_y = int(HEIGHT * 0.60)   # table starts at 60% down (covers lower 40%)

for y in range(table_top_y):
    t = y / (table_top_y - 1)
    r = int(sky_top[0] + t * (sky_bottom[0] - sky_top[0]))
    g = int(sky_top[1] + t * (sky_bottom[1] - sky_top[1]))
    b = int(sky_top[2] + t * (sky_bottom[2] - sky_top[2]))
    draw.line([(0, y), (WIDTH - 1, y)], fill=(r, g, b))

# ---------------------------------------------------------------------------
# 2. Table surface: brown/wooden rectangle covering lower ~40% of the image
# ---------------------------------------------------------------------------
table_color      = (139, 90, 43)    # mid warm brown
table_edge_color = (100, 60, 20)    # darker brown for the top edge (3-D effect)
table_edge_h     = 10               # thickness of the top edge strip

# Main table surface
draw.rectangle(
    [(0, table_top_y), (WIDTH - 1, HEIGHT - 1)],
    fill=table_color,
)

# Slightly darker top edge for a subtle 3-D ledge
draw.rectangle(
    [(0, table_top_y), (WIDTH - 1, table_top_y + table_edge_h)],
    fill=table_edge_color,
)

# Simple wood-grain lines (horizontal, very subtle)
grain_color = (150, 100, 52)
for offset in range(25, HEIGHT - table_top_y, 30):
    y_g = table_top_y + table_edge_h + offset
    if y_g < HEIGHT:
        draw.line([(0, y_g), (WIDTH - 1, y_g)], fill=grain_color, width=1)

# ---------------------------------------------------------------------------
# 3. Ball: filled circle resting on the table, positioned left-of-centre
# ---------------------------------------------------------------------------
BALL_RADIUS = 55
# "Resting on table" means the bottom of the ball touches the table surface
# (just below the edge strip)
ball_cx = int(WIDTH * 0.35)                       # left-of-centre x
ball_cy = table_top_y + table_edge_h + BALL_RADIUS  # sits on table top

ball_color      = (210, 50, 50)     # vibrant red ball
ball_color_dark = (140, 20, 20)     # darker red for shading

# Draw the base ball
ball_bbox = [
    ball_cx - BALL_RADIUS,
    ball_cy - BALL_RADIUS,
    ball_cx + BALL_RADIUS,
    ball_cy + BALL_RADIUS,
]
draw.ellipse(ball_bbox, fill=ball_color)

# Shading: darker crescent on the lower-right to simulate ambient shading
shade_radius = BALL_RADIUS
shade_offset_x = 12
shade_offset_y = 14
shade_bbox = [
    ball_cx - shade_radius + shade_offset_x,
    ball_cy - shade_radius + shade_offset_y,
    ball_cx + shade_radius + shade_offset_x,
    ball_cy + shade_radius + shade_offset_y,
]
# We re-draw a slightly smaller ellipse offset toward lower-right with a
# darker colour, then overdraw the upper-left with the main colour so the
# dark area is only visible on the lower-right.
draw.ellipse(shade_bbox, fill=ball_color_dark)

# Restore the main ball colour over the upper-left portion
restore_r = int(BALL_RADIUS * 0.90)
restore_bbox = [
    ball_cx - restore_r - 4,
    ball_cy - restore_r - 4,
    ball_cx + restore_r - shade_offset_x + 2,
    ball_cy + restore_r - shade_offset_y + 2,
]
draw.ellipse(restore_bbox, fill=ball_color)

# Highlight: small bright ellipse offset to upper-left (simulate light source)
highlight_color  = (250, 180, 180)   # warm near-white highlight
highlight_rx     = int(BALL_RADIUS * 0.30)
highlight_ry     = int(BALL_RADIUS * 0.22)
highlight_cx     = ball_cx - int(BALL_RADIUS * 0.30)
highlight_cy     = ball_cy - int(BALL_RADIUS * 0.35)
highlight_bbox   = [
    highlight_cx - highlight_rx,
    highlight_cy - highlight_ry,
    highlight_cx + highlight_rx,
    highlight_cy + highlight_ry,
]
draw.ellipse(highlight_bbox, fill=highlight_color)

# Secondary, smaller specular dot
spec_rx = int(BALL_RADIUS * 0.10)
spec_ry = int(BALL_RADIUS * 0.07)
spec_cx = highlight_cx - int(BALL_RADIUS * 0.08)
spec_cy = highlight_cy - int(BALL_RADIUS * 0.08)
draw.ellipse(
    [spec_cx - spec_rx, spec_cy - spec_ry, spec_cx + spec_rx, spec_cy + spec_ry],
    fill=(255, 230, 230),
)

# ---------------------------------------------------------------------------
# 4. Shadow: dark ellipse beneath the ball on the table surface
# ---------------------------------------------------------------------------
shadow_color  = (90, 55, 20, 180)   # semi-transparent dark brown
shadow_rx     = BALL_RADIUS + 8
shadow_ry     = int(BALL_RADIUS * 0.25)
shadow_cy     = table_top_y + table_edge_h + 6   # just below the table edge

# Use a separate RGBA image for the shadow so we can blend it
shadow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
shadow_draw  = ImageDraw.Draw(shadow_layer)
shadow_draw.ellipse(
    [
        ball_cx - shadow_rx,
        shadow_cy - shadow_ry,
        ball_cx + shadow_rx,
        shadow_cy + shadow_ry,
    ],
    fill=shadow_color,
)
img = img.convert("RGBA")
img = Image.alpha_composite(img, shadow_layer)
img = img.convert("RGB")

# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------
out_path = "input_frame.png"
img.save(out_path)
print("Saved input_frame.png (1280x704)")
