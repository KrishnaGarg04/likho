"""Stage 3: find where the text goes, as 4 corner points.

Two ways in:
- Mask mode: you pass a mask (white = text area). Works on CPU, always available.
- Auto mode: Grounding DINO finds a "signboard" / "label" / "banner" box from words,
  SAM turns the box into a precise mask, and the mask is fitted with a quadrilateral.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class TextArea:
    """Where the text goes. `corners` is float32 (4, 2): top-left, top-right, bottom-right, bottom-left."""

    corners: np.ndarray
    mask: Image.Image  # 'L', 255 inside the surface
    score: float = 1.0  # detector confidence (1.0 for user masks)
    query: str = "mask"  # which word found it (auto mode)


class SurfaceError(LookupError):
    """No usable surface for the text (none found, or too thin or small to write on)."""


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    Sorts by angle around the centre (never returns the same point twice, even for a quad
    rotated ~45 degrees), then starts from the point nearest the top-left.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]  # clockwise on screen
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def quad_is_usable(corners: np.ndarray, mask_area: float | None = None, min_side: float = 12) -> bool:
    """A real 4-sided surface: no side shorter than `min_side` px and, if given, covering roughly the mask."""
    c = np.asarray(corners, np.float32)
    sides = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
    if sides.min() < min_side:
        return False
    area = abs(cv2.contourArea(c))
    return mask_area is None or 0.5 * mask_area <= area <= 1.6 * mask_area


def max_corner_skew(corners: np.ndarray) -> float:
    """Largest difference (degrees) between a corner angle and 90.

    Real boards seen in perspective stay fairly close to square; a much more skewed four-point fit
    usually means an arched or ragged mask, so a rotated rectangle is the safer surface.
    """
    c = np.asarray(corners, np.float32)
    worst = 0.0
    for i in range(4):
        a, b = c[i - 1] - c[i], c[(i + 1) % 4] - c[i]
        cos = float(np.dot(a, b) / max(1e-6, np.linalg.norm(a) * np.linalg.norm(b)))
        worst = max(worst, abs(np.degrees(np.arccos(np.clip(cos, -1, 1))) - 90))
    return worst


MERGE_MIN_FRACTION = 0.05  # blobs smaller than this share of the largest are treated as specks


def quad_from_mask(mask: Image.Image | np.ndarray) -> np.ndarray:
    """Fit a quadrilateral to the white region of a mask (separate strokes are merged).

    Tries polygon simplification first (keeps perspective), then the minimum-area rotated
    rectangle, then the upright bounding box; takes the first that matches the region's area.
    """
    m = np.asarray(mask.convert("L") if isinstance(mask, Image.Image) else mask)
    m = (m > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("mask is empty: no white region to place text on")
    largest = max(cv2.contourArea(c) for c in contours)
    # A surface painted in several strokes (one per line of old lettering) is one area:
    # merge every blob of real size, ignore specks.
    parts = [c for c in contours if cv2.contourArea(c) >= MERGE_MIN_FRACTION * largest]
    contour = np.concatenate(parts)
    hull = cv2.convexHull(contour)
    area = largest if len(parts) == 1 else cv2.contourArea(hull)
    perimeter = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * perimeter, True)
        if len(approx) == 4:
            quad = order_corners(approx.reshape(4, 2))
            if quad_is_usable(quad, area, min_side=1) and max_corner_skew(quad) <= 25:
                return quad
    rect = order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))
    if quad_is_usable(rect, area, min_side=1):
        return rect
    x, y, w, h = cv2.boundingRect(contour)
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


def mask_from_corners(corners: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Filled 'L' mask of the quad; size = (width, height)."""
    m = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillConvexPoly(m, np.round(corners).astype(np.int32), 255)
    return Image.fromarray(m)


def rank_surface(box: list[float], score: float, size: tuple[int, int]) -> float:
    """Detector score nudged toward where shop text usually is: wide boxes, higher in the frame.

    Breaks near-ties such as a door window vs the board above it. Adds at most +0.15.
    """
    x0, y0, x1, y1 = box
    aspect = (x1 - x0) / max(1.0, y1 - y0)
    wide = float(np.clip(np.log2(max(aspect, 1e-6)), 0.0, 2.0)) / 2.0  # 0 at square, 1 at 4:1 or wider
    high = 1.0 - ((y0 + y1) / 2) / size[1]  # 1 at the top edge, 0 at the bottom
    return score + 0.1 * wide + 0.05 * high


class AutoRegionFinder:
    """Finds a text surface from a word query with Grounding DINO + SAM (needs `likho[diffusion]`)."""

    def __init__(self, detector: str = "IDEA-Research/grounding-dino-tiny",
                 segmenter: str = "facebook/sam-vit-base", device: str = "cuda",
                 box_threshold: float = 0.2, text_threshold: float = 0.2, keep_on_gpu: bool = False,
                 fallbacks: tuple[str, ...] = ("signboard", "sign board", "sign", "board", "banner", "label",
                                               "poster"),
                 min_area: float = 0.01, good_score: float = 0.45):
        """Auto mode tries the requested word, then `fallbacks`, keeping the best box that covers at least
        `min_area` of the image; it stops early once a box scores `good_score`."""
        """keep_on_gpu=False parks both models on the CPU between calls: they run once per image,
        and the ~1 GB they free is what lets SDXL + ControlNet + OCR fit on a 16 GB GPU."""
        self.detector_id, self.segmenter_id, self.device = detector, segmenter, device
        self.box_threshold, self.text_threshold, self.keep_on_gpu = box_threshold, text_threshold, keep_on_gpu
        self.fallbacks, self.min_area, self.good_score = fallbacks, min_area, good_score
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor

        self.det_proc = AutoProcessor.from_pretrained(self.detector_id)
        home = self.device if self.keep_on_gpu else "cpu"
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(self.detector_id).to(home)
        self.sam_proc = SamProcessor.from_pretrained(self.segmenter_id)
        self.sam = SamModel.from_pretrained(self.segmenter_id).to(home)
        self._loaded = True

    @contextmanager
    def _on_device(self, model):
        """Run `model` on the GPU, then park it back on the CPU and release the memory."""
        model.to(self.device)
        try:
            yield model
        finally:
            if not self.keep_on_gpu:
                model.to("cpu")
                if str(self.device).startswith("cuda"):
                    try:
                        import torch

                        torch.cuda.empty_cache()
                    except ImportError:  # no torch, so nothing was on the GPU
                        pass

    def detect(self, image: Image.Image, query: str) -> tuple[list[float], float] | None:
        """Best box [x0, y0, x1, y1] and its score for `query`, or None."""
        import torch

        self._load()
        text = query.lower().strip().rstrip(".") + "."  # Grounding DINO expects lowercase, dot-terminated
        inputs = self.det_proc(images=image, text=text, return_tensors="pt").to(self.device)
        with torch.no_grad(), self._on_device(self.det) as det:
            outputs = det(**inputs)
        post = self.det_proc.post_process_grounded_object_detection
        kwargs = {"text_threshold": self.text_threshold, "target_sizes": [image.size[::-1]]}
        try:  # newer transformers
            res = post(outputs, inputs.input_ids, threshold=self.box_threshold, **kwargs)[0]
        except TypeError:  # older transformers
            res = post(outputs, inputs.input_ids, box_threshold=self.box_threshold, **kwargs)[0]
        img_area = image.width * image.height
        best = None
        for box, sc in zip(res["boxes"].tolist(), res["scores"].tolist(), strict=True):
            if (box[2] - box[0]) * (box[3] - box[1]) < self.min_area * img_area:
                continue  # ignore tiny boxes (a sticker, a distant sign)
            ranked = rank_surface(box, float(sc), image.size)
            if best is None or ranked > best[1]:
                best = (box, ranked)
        return best

    def segment(self, image: Image.Image, box: list[float]) -> Image.Image:
        import torch

        self._load()
        inputs = self.sam_proc(image, input_boxes=[[box]], return_tensors="pt").to(self.device)
        with torch.no_grad(), self._on_device(self.sam) as sam:
            out = sam(**inputs)
        masks = self.sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0]
        h, w = masks.shape[-2:]
        masks = masks.reshape(-1, h, w)  # SAM gives 3 candidate masks for the one box
        scores = out.iou_scores.detach().cpu().reshape(-1)
        best = int(scores.argmax())
        return Image.fromarray((masks[best].numpy() * 255).astype(np.uint8))

    def find_box(self, image: Image.Image, query: str) -> tuple[list[float], float, str] | None:
        """Best (box, score, word) over the query and its fallbacks."""
        best = None
        for word in dict.fromkeys([query, *self.fallbacks]):  # keeps order, drops repeats
            found = self.detect(image, word)
            if found and (best is None or found[1] > best[1]):
                best = (found[0], found[1], word)
            if best and best[1] >= self.good_score:
                break
        return best

    def __call__(self, image: Image.Image, query: str = "signboard") -> TextArea:
        found = self.find_box(image, query)
        if found is None:
            tried = ", ".join(dict.fromkeys([query, *self.fallbacks]))
            raise SurfaceError(f"no text surface found (tried: {tried}); pass a mask instead")
        box, score, word = found
        mask = self.segment(image, box)
        min_side = max(12.0, 0.02 * min(image.size))
        try:
            corners = quad_from_mask(mask)
        except ValueError:  # SAM returned an empty mask
            corners = np.zeros((4, 2), np.float32)
        if not quad_is_usable(corners, min_side=min_side):
            # SAM sometimes returns a sliver; the detector's own box is a safer surface.
            x0, y0, x1, y1 = box
            corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
            mask = mask_from_corners(corners, image.size)
            if not quad_is_usable(corners, min_side=min_side):
                raise SurfaceError(f"the {word!r} found is too thin to write on; pass a mask instead")
        return TextArea(corners=corners, mask=mask, score=score, query=word)


def find_text_area(image: Image.Image, mask: Image.Image | None = None, query: str = "signboard",
                   finder: AutoRegionFinder | None = None) -> TextArea:
    """Mask mode when `mask` is given, else auto mode with `finder` (created if needed)."""
    if mask is not None:
        if mask.size != image.size:
            raise ValueError(f"mask size {mask.size} differs from image size {image.size}")
        return TextArea(corners=quad_from_mask(mask), mask=mask.convert("L"))
    return (finder or AutoRegionFinder())(image, query)
