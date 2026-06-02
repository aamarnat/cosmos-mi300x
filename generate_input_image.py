from PIL import Image, ImageDraw

# Image dimensions
WIDTH, HEIGHT = 1280, 704
TABLE_Y = 469  # Dividing line between sky and table

# Create base image
img = Image.new("RGB", (WIDTH, HEIGHT), (135, 206, 235))
draw = ImageDraw.Draw(img, "RGBA")

# 1. Background: Light blue/grey sky gradient (upper two-thirds)
for y in range(TABLE_Y):
    ratio = y / TABLE_Y
    r = int(180 + (135 - 180) * ratio)
    g = int(210 + (206 - 210) * ratio)
    b = int(240 + (235 - 240) * ratio)
    draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

# 2. Table surface: Brown/tan rectangle (bottom third)
draw.rectangle([(0, TABLE_Y), (WIDTH, HEIGHT)], fill=(139, 101, 57))

# Add a subtle lighter strip along the top of the table edge
draw.rectangle([(0, TABLE_Y), (WIDTH, TABLE_Y + 8)], fill=(160, 120, 70))

# Ball parameters
BALL_RADIUS = 45
BALL_CX = WIDTH // 2
BALL_CY = TABLE_Y - BALL_RADIUS  # Ball sits on the table line

# 4. Shadow: Dark semi-transparent ellipse under the ball
SHADOW_RX, SHADOW_RY = 55, 14
shadow_bbox = [
    BALL_CX - SHADOW_RX, TABLE_Y - SHADOW_RY // 2,
    BALL_CX + SHADOW_RX, TABLE_Y + SHADOW_RY
]
draw.ellipse(shadow_bbox, fill=(30, 20, 10, 140))

# 3. Ball: Bright red filled circle
ball_bbox = [
    BALL_CX - BALL_RADIUS, BALL_CY - BALL_RADIUS,
    BALL_CX + BALL_RADIUS, BALL_CY + BALL_RADIUS
]
draw.ellipse(ball_bbox, fill=(220, 20, 20))

# Subtle highlight on the ball (upper-left area)
HL_RADIUS = 14
HL_CX = BALL_CX - BALL_RADIUS // 3
HL_CY = BALL_CY - BALL_RADIUS // 3
hl_bbox = [
    HL_CX - HL_RADIUS, HL_CY - HL_RADIUS,
    HL_CX + HL_RADIUS, HL_CY + HL_RADIUS
]
draw.ellipse(hl_bbox, fill=(255, 120, 120, 160))

# 5. Save the image
img.save('input_image.png')

# 6. Print confirmation
print(f"Image saved as 'input_image.png' with size {img.size[0]}x{img.size[1]} px")
