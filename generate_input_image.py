from PIL import Image, ImageDraw, ImageFilter

WIDTH, HEIGHT = 1280, 704

img = Image.new("RGB", (WIDTH, HEIGHT))
draw = ImageDraw.Draw(img)

# --- Background: gradient sky from light blue (top) to darker blue (bottom) ---
sky_top    = (135, 206, 235)   # light sky blue
sky_bottom = (25,  80,  160)   # deeper blue

for y in range(HEIGHT):
    t = y / (HEIGHT - 1)
    r = int(sky_top[0] + (sky_bottom[0] - sky_top[0]) * t)
    g = int(sky_top[1] + (sky_bottom[1] - sky_top[1]) * t)
    b = int(sky_top[2] + (sky_bottom[2] - sky_top[2]) * t)
    draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

# --- Table: brown rectangle in the lower third ---
table_top    = int(HEIGHT * 2 / 3)   # ~469 px from top
table_left   = 0
table_right  = WIDTH
table_bottom = HEIGHT

table_fill  = (101, 67, 33)   # medium brown
table_edge  = (60,  35, 10)   # darker brown edge

# Main table surface
draw.rectangle(
    [table_left, table_top, table_right, table_bottom],
    fill=table_fill,
)

# Darker top edge of the table
edge_height = 8
draw.rectangle(
    [table_left, table_top, table_right, table_top + edge_height],
    fill=table_edge,
)

# --- Ball: bright red circle sitting on the table surface ---
ball_radius = 80
ball_cx     = WIDTH  // 2          # horizontally centred
ball_cy     = table_top - ball_radius   # sits exactly on the table top

ball_color  = (220, 30, 30)        # bright red
highlight_color = (255, 255, 255)  # white

# Draw ball
ball_bbox = [
    ball_cx - ball_radius,
    ball_cy - ball_radius,
    ball_cx + ball_radius,
    ball_cy + ball_radius,
]
draw.ellipse(ball_bbox, fill=ball_color)

# White highlight spot (upper-left of centre) for 3D effect
hl_radius = ball_radius // 4
hl_offset = ball_radius // 3
hl_cx = ball_cx - hl_offset
hl_cy = ball_cy - hl_offset

# Create a soft highlight using a separate layer + blur
highlight_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
hl_draw = ImageDraw.Draw(highlight_layer)
hl_bbox = [
    hl_cx - hl_radius,
    hl_cy - hl_radius,
    hl_cx + hl_radius,
    hl_cy + hl_radius,
]
hl_draw.ellipse(hl_bbox, fill=(255, 255, 255, 200))
highlight_layer = highlight_layer.filter(ImageFilter.GaussianBlur(radius=hl_radius // 2))

# Composite highlight onto the image
img = img.convert("RGBA")
img = Image.alpha_composite(img, highlight_layer)
img = img.convert("RGB")

# --- Save ---
output_path = "input_image.png"
img.save(output_path)
print(f"Saved '{output_path}' — dimensions: {img.width}x{img.height}")
