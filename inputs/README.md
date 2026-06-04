# Input Images for Cosmos 2.5 Predict

## Resolution

1280×704 pixels — this is the Cosmos 2.5 Predict 14B native resolution (confirmed from model card).

## Format

RGB PNG or JPG, uint8 values in [0, 255]. Both `ball_on_table.png` and `ball_on_table.jpg` (quality 95) are provided.

## Preprocessing

> **Note:** The inference script normalizes pixel values from [0, 255] uint8 to [-1, 1] float before feeding to the model. No manual preprocessing of these files is needed.

## Regeneration

To recreate both PNG and JPG in this directory, run:

```bash
python scripts/generate_input_image.py
```

This recreates both PNG and JPG in this directory using only PIL/Pillow + numpy (no external renderers).

## Scene Description

A Phong-shaded orange-red ball on a wooden table surface with a gradient sky background and soft shadow. Designed as a simple but visually clear conditioning frame for video prediction.
