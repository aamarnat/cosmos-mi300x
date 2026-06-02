from PIL import Image, ImageDraw


def generate_image() -> Image.Image:
    width, height = 1280, 704
    sky_height = 504
    table_height = height - sky_height  # 200 pixels

    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)

    # --- Sky-blue gradient (top ~504 pixels) ---
    # Top colour: light sky blue; bottom colour: slightly deeper blue toward horizon
    sky_top    = (135, 206, 235)  # light sky blue
    sky_bottom = ( 70, 130, 180)  # steel blue (horizon)

    for y in range(sky_height):
        t = y / (sky_height - 1)          # 0.0 at top, 1.0 at horizon
        r = int(sky_top[0] + t * (sky_bottom[0] - sky_top[0]))
        g = int(sky_top[1] + t * (sky_bottom[1] - sky_top[1]))
        b = int(sky_top[2] + t * (sky_bottom[2] - sky_top[2]))
        draw.line([(0, y), (width - 1, y)], fill=(r, g, b))

    # --- Brown table surface (bottom ~200 pixels) ---
    table_color = (101, 67, 33)   # realistic wood brown
    draw.rectangle(
        [(0, sky_height), (width - 1, height - 1)],
        fill=table_color,
    )

    # --- Bright red circle (ball resting on table edge) ---
    radius = 80
    cx, cy = 640, sky_height      # centre sits exactly at sky/table boundary
    draw.ellipse(
        [(cx - radius, cy - radius), (cx + radius, cy + radius)],
        fill=(220, 20, 60),        # crimson red
        outline=(180, 0, 30),      # slightly darker outline for depth
        width=2,
    )

    return image


if __name__ == "__main__":
    img = generate_image()
    output_path = "input_image.png"
    img.save(output_path)
    w, h = img.size
    print(f"Created {output_path} ({w}x{h})")
