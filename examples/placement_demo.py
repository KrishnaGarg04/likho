"""Stage 3 + 5 demo on a synthetic shop front: mask -> corners -> shaped, warped, lit text.

Run: python examples/placement_demo.py  ->  examples/placement_demo.png
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from likho.place import place_text
from likho.region import find_text_area, mask_from_corners
from likho.shaping import load_font

OUT = Path(__file__).with_name("placement_demo.png")
W, H = 800, 520
BOARD = np.array([[170, 110], [650, 70], [670, 250], [150, 280]], np.float32)


def scene() -> Image.Image:
    rng = np.random.default_rng(7)
    wall = np.full((H, W, 3), (170, 150, 125), np.float32)
    wall += rng.normal(0, 6, (H, W, 1))  # plaster texture
    # wooden board: warm base + horizontal grain
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=1.5)
    wood = np.stack([200 + 18 * grain, 160 + 14 * grain, 105 + 10 * grain], -1)
    inside = np.asarray(mask_from_corners(BOARD, (W, H))) > 0
    wall[inside] = wood[inside]
    # door below the board
    cv2.rectangle(wall, (300, 300), (500, H), (70, 55, 45), -1)
    # light from the upper left
    yy, xx = np.mgrid[0:H, 0:W]
    light = 1.18 - 0.55 * (xx / W) - 0.15 * (yy / H)
    return Image.fromarray(np.clip(wall * light[..., None], 0, 255).astype(np.uint8))


def main() -> None:
    img = scene()
    mask = mask_from_corners(BOARD, img.size)  # in real use: your mask, or auto mode
    area = find_text_area(img, mask=mask)
    placed = place_text(img, "शर्मा जनरल स्टोर", area.corners)

    sheet = Image.new("RGB", (W * 2 + 30, H + 70), "white")
    sheet.paste(img, (0, 70))
    sheet.paste(placed.image, (W + 30, 70))
    d = ImageDraw.Draw(sheet)
    f = load_font("mukta-bold", 26)
    d.text((0, 20), "Input: blank board (corners found from the mask)", font=f, fill=(40, 40, 40))
    d.text((W + 30, 20), "likho: shaped, perspective-warped, lit like the board", font=f, fill=(20, 110, 60))
    for x, y in area.corners:  # show detected corners on the input
        d.ellipse([x - 6, y + 64, x + 6, y + 76], outline=(220, 40, 40), width=3)
    sheet.save(OUT)
    print(f"saved {OUT}  ink colour {placed.ink_color}")


if __name__ == "__main__":
    main()
