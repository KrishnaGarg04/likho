"""Stage 7: read the text back with OCR and score it against what was asked for."""

from __future__ import annotations

import os
import tempfile
import unicodedata
from contextlib import contextmanager, nullcontext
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


SCRIPT_TO_OCR_LANG = {"devanagari": "hindi"}  # IndicPhotoOCR's recognition model per script

UNTRUSTED_MSG = (
    "IndicPhotoOCR's recognition models are PyTorch Lightning checkpoints in the older pickle format, which "
    "PyTorch >= 2.6 refuses to load by default because a pickle file can run code when loaded. They are "
    "downloaded from the IndicPhotoOCR authors' GitHub releases. If you trust that source, create the reader "
    "with IndicOCR(trust_checkpoints=True)."
)


@contextmanager
def _allow_pickled_checkpoints():
    """Temporarily let torch.load read full pickles, only while IndicPhotoOCR runs."""
    import torch

    original = torch.load

    def load(*args, **kwargs):
        if kwargs.get("weights_only") is None:
            kwargs["weights_only"] = False
        return original(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


class IndicOCR:
    """IndicPhotoOCR (Bhashini, IIT Jodhpur), with the script fixed instead of guessed.

    IndicPhotoOCR's own `ocr()` always auto-identifies the script, and on garbled generated text it
    guesses wrong (e.g. Malayalam for broken Hindi). We know the script, so we run its detector and
    the recogniser for that script directly.

    Args:
        script: script of the expected text ("devanagari").
        trust_checkpoints: allow loading the OCR's pickle-format model files (see UNTRUSTED_MSG).
    """

    def __init__(self, device: str = "cuda:0", script: str = "devanagari", trust_checkpoints: bool = False):
        if script not in SCRIPT_TO_OCR_LANG:
            raise ValueError(f"no OCR model mapped for script {script!r}")
        self.device, self.lang, self.trust = device, SCRIPT_TO_OCR_LANG[script], trust_checkpoints
        self.ocr = None

    def _guard(self):
        return _allow_pickled_checkpoints() if self.trust else nullcontext()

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
            with self._guard():
                self.ocr = OCR(verbose=False, identifier_lang=self.lang, device=self.device)
        return self.ocr

    def read(self, image: Image.Image, corners: np.ndarray | None = None) -> str:
        """All text found in the (cropped) image, in reading order, lines joined by spaces."""
        import cv2
        from IndicPhotoOCR.utils.helper import detect_para

        ocr = self.load()
        with tempfile.TemporaryDirectory() as d:  # the OCR API takes file paths
            path = os.path.join(d, "crop.png")
            crop_to_area(image.convert("RGB"), corners).save(path)
            bgr = cv2.imread(path)
            words = {}
            try:
                with self._guard():
                    for i, bbox in enumerate(ocr.detect(path)):
                        crop = ocr.crop_bbox(bgr, bbox)
                        if crop is None:
                            continue
                        text, _conf = ocr.recognise(crop, self.lang, return_confidence=True)
                        xs, ys = [p[0] for p in bbox], [p[1] for p in bbox]
                        words[f"img_{i}"] = {"txt": text, "bbox": [min(xs), min(ys), max(xs), max(ys)]}
                        os.remove(crop)
            except Exception as e:
                msg = str(e).lower()
                if not self.trust and ("weights only" in msg or "weights_only" in msg):
                    raise RuntimeError(UNTRUSTED_MSG) from e
                raise
        if not words:
            return ""
        top_down = dict(sorted(words.items(), key=lambda kv: kv[1]["bbox"][1]))  # lines come out top first
        return " ".join(" ".join(line) for line in detect_para(top_down))
