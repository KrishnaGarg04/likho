import numpy as np
from PIL import Image

from likho.cli import main
from likho.region import mask_from_corners

QUAD = np.array([[150, 120], [500, 90], [520, 260], [140, 280]], np.float32)


def test_shape_command(tmp_path):
    out = tmp_path / "t.png"
    assert main(["shape", "नमस्ते", "-o", str(out)]) == 0
    assert Image.open(out).mode == "RGBA"


def test_place_command(tmp_path):
    img, mask, out = tmp_path / "in.png", tmp_path / "m.png", tmp_path / "out.png"
    Image.new("RGB", (640, 480), (220, 210, 190)).save(img)
    mask_from_corners(QUAD, (640, 480)).save(mask)
    assert main(["place", "शर्मा जनरल स्टोर", "--image", str(img), "--mask", str(mask), "-o", str(out)]) == 0
    assert np.asarray(Image.open(out)).min() < 80  # dark ink was drawn
