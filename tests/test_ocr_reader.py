"""IndicOCR.read with a stand-in IndicPhotoOCR module (no models, no GPU)."""

import sys
import types

import numpy as np
import pytest
from PIL import Image

from likho.verify import UNTRUSTED_MSG, IndicOCR

WORDS = [  # (text, bbox polygon) - deliberately out of order
    ("स्टोर", [[300, 10], [380, 10], [380, 50], [300, 50]]),
    ("दूसरी", [[20, 100], [110, 100], [110, 140], [20, 140]]),
    ("शर्मा", [[20, 10], [120, 10], [120, 50], [20, 50]]),
    ("जनरल", [[150, 12], [260, 12], [260, 48], [150, 48]]),
]


def detect_para(recognized):  # same contract as IndicPhotoOCR.utils.helper.detect_para
    lines, items = [], list(recognized.values())
    while items:
        cur = items.pop(0)
        line = [cur] + [w for w in items if min(w["bbox"][3], cur["bbox"][3]) - max(w["bbox"][1], cur["bbox"][1]) > 0]
        items = [w for w in items if w not in line]
        lines.append([w["txt"] for w in sorted(line, key=lambda w: w["bbox"][0])])
    return lines


@pytest.fixture
def fake_indicphotoocr(monkeypatch, tmp_path):
    calls = {"langs": [], "init": None}

    class OCR:
        def __init__(self, verbose=False, identifier_lang="hindi", device="cuda:0"):
            calls["init"] = identifier_lang

        def detect(self, path):
            return [bbox for _, bbox in WORDS]

        def crop_bbox(self, image, bbox):
            p = tmp_path / f"crop_{bbox[0][0]}_{bbox[0][1]}.png"
            p.write_bytes(b"x")
            return str(p)

        def recognise(self, crop, lang, return_confidence=False):
            calls["langs"].append(lang)
            x, y = (int(v) for v in crop.rsplit("crop_", 1)[1][:-4].split("_"))
            text = next(t for t, b in WORDS if b[0] == [x, y])
            return (text, 0.9) if return_confidence else text

    pkg = types.ModuleType("IndicPhotoOCR")
    ocr_mod = types.ModuleType("IndicPhotoOCR.ocr")
    ocr_mod.OCR = OCR
    utils = types.ModuleType("IndicPhotoOCR.utils")
    helper = types.ModuleType("IndicPhotoOCR.utils.helper")
    helper.detect_para = detect_para
    for name, mod in {"IndicPhotoOCR": pkg, "IndicPhotoOCR.ocr": ocr_mod, "IndicPhotoOCR.utils": utils,
                      "IndicPhotoOCR.utils.helper": helper}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_reads_in_order_with_fixed_language(fake_indicphotoocr):
    pytest.importorskip("cv2")
    text = IndicOCR(device="cpu").read(Image.new("RGB", (400, 160), "white"))
    assert text == "शर्मा जनरल स्टोर दूसरी"  # top line left-to-right, then the next line
    assert set(fake_indicphotoocr["langs"]) == {"hindi"}  # never auto-guessed
    assert fake_indicphotoocr["init"] == "hindi"


def test_pickle_guard_is_scoped():
    torch = pytest.importorskip("torch")
    from likho.verify import _allow_pickled_checkpoints

    original = torch.load
    with _allow_pickled_checkpoints():
        assert torch.load is not original
    assert torch.load is original  # restored afterwards


def test_untrusted_error_explains(monkeypatch, fake_indicphotoocr):
    pytest.importorskip("cv2")
    import IndicPhotoOCR.ocr as ocr_mod

    def boom(self, *a, **k):
        raise RuntimeError("Weights only load failed. ...")

    monkeypatch.setattr(ocr_mod.OCR, "recognise", boom)
    with pytest.raises(RuntimeError, match="trust_checkpoints=True"):
        IndicOCR(device="cpu").read(Image.new("RGB", (400, 160), "white"))
    assert "pickle" in UNTRUSTED_MSG


def test_unknown_script_rejected():
    with pytest.raises(ValueError):
        IndicOCR(script="klingon")


def test_crop_uses_corners(fake_indicphotoocr):
    from likho.verify import crop_to_area

    img = Image.new("RGB", (640, 480))
    crop = crop_to_area(img, np.array([[100, 100], [300, 100], [300, 200], [100, 200]]))
    assert crop.size == (200, 100)  # the surface itself, straightened; nothing around it
    tilted = np.array([[100, 120], [300, 90], [310, 190], [95, 210]], np.float32)
    small = crop_to_area(img, tilted * 0.3)
    assert small.height >= 64  # small surfaces are upscaled for the recogniser
