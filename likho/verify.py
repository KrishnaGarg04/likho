"""Stage 7: read the text back with OCR and score it against what was asked for."""

from __future__ import annotations

import os
import tempfile
import unicodedata
from dataclasses import dataclass

import numpy as np
from PIL import Image


def normalize(text: str) -> str:
    """NFC-normalise and collapse whitespace so equal text compares equal."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def char_error_rate(expected: str, got: str) -> float:
    """Levenshtein distance between the two strings, divided by len(expected). 0.0 = perfect."""
    a, b = normalize(expected), normalize(got)
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def exact_match(expected: str, got: str) -> bool:
    return normalize(expected) == normalize(got)


@dataclass
class Score:
    expected: str
    got: str
    exact: bool
    cer: float


def score(expected: str, got: str) -> Score:
    return Score(expected, got, exact_match(expected, got), char_error_rate(expected, got))


def crop_to_area(image: Image.Image, corners: np.ndarray | None, pad: float = 0.15) -> Image.Image:
    """Crop to the text surface (plus padding) so OCR isn't distracted by the rest of the scene."""
    if corners is None:
        return image
    c = np.asarray(corners)
    x0, y0 = c.min(axis=0)
    x1, y1 = c.max(axis=0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    box = (max(0, int(x0 - px)), max(0, int(y0 - py)),
           min(image.width, int(x1 + px)), min(image.height, int(y1 + py)))
    return image.crop(box)


class IndicOCR:
    """IndicPhotoOCR (Bhashini, IIT Jodhpur): detection -> script ID -> recognition."""

    def __init__(self, device: str = "cuda:0", identifier_lang: str = "auto"):
        self.device, self.identifier_lang = device, identifier_lang
        self.ocr = None

    def load(self):
        if self.ocr is None:
            try:
                from IndicPhotoOCR.ocr import OCR
            except ImportError as e:
                raise ImportError(
                    "IndicPhotoOCR is not installed: git clone https://github.com/Bhashini-IITJ/IndicPhotoOCR "
                    "&& pip install --no-deps -e IndicPhotoOCR "
                    "&& pip install pytorch-lightning easydict lmdb timm nltk shapely scipy matplotlib"
                ) from e
            self.ocr = OCR(verbose=False, identifier_lang=self.identifier_lang, device=self.device)
        return self.ocr

    def read(self, image: Image.Image, corners: np.ndarray | None = None) -> str:
        """All text found in the (cropped) image, lines joined by spaces."""
        ocr = self.load()
        with tempfile.TemporaryDirectory() as d:  # the OCR API takes a file path
            path = os.path.join(d, "crop.png")
            crop_to_area(image.convert("RGB"), corners).save(path)
            lines = ocr.ocr(path)
        return " ".join(" ".join(words) for words in lines)
