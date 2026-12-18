"""Stage 7: read the text back with OCR and score it against what was asked for."""

from __future__ import annotations

import os
import tempfile
import unicodedata
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import numpy as np
from PIL import Image

INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))  # zero-width marks OCR can emit


def normalize(text: str) -> str:
    """NFC-normalise, drop invisible zero-width marks, collapse whitespace, so equal-looking text compares equal.

    OCR sometimes inserts a zero-width joiner (U+200D) that changes nothing visible; it should not
    turn a correct read into a miss.
    """
    return " ".join(unicodedata.normalize("NFC", text).translate(INVISIBLE).split())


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


def crop_to_area(image: Image.Image, corners: np.ndarray | None, pad: float = 0.04) -> Image.Image:
    """The text surface only, straightened to a flat rectangle, for OCR.

    A padded bounding box would also take in the rest of the scene (other signs, posters), which the OCR
    then reads too. Rectifying the quad also undoes the perspective, which the recogniser prefers.
    `pad` keeps a thin border (fraction of the surface size) so edge letters are not clipped.
    """
    if corners is None:
        return image
    import cv2

    from .place import quad_size

    c = np.asarray(corners, np.float32)
    w, h = quad_size(c)
    scale = max(1.0, 64 / h)  # small surfaces are upscaled so letters are at least ~64 px tall
    W, H = round(w * scale), round(h * scale)
    px, py = W * pad, H * pad
    dst = np.array([[px, py], [W - px, py], [W - px, H - py], [px, H - py]], np.float32)
    M = cv2.getPerspectiveTransform(c, dst)
    flat = cv2.warpPerspective(np.asarray(image.convert("RGB")), M, (W, H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(flat)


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
