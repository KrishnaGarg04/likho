"""Stage 5: put the shaped text onto the surface.

1. Measure the surface quad and fit the text inside it (with a margin).
2. Render at 2x and perspective-warp it onto the 4 corners (sharper than warping 1x).
3. Pick an ink colour that contrasts with the surface (unless you choose one).
4. Match lighting: the ink is shaded by the surface's own brightness falloff, so a
   board that is darker on one side darkens the letters on that side too.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .region import mask_from_corners
from .shaping import fit_lines

SUPERSAMPLE = 2


@dataclass
class Placement:
    image: Image.Image  # RGB composite with the text on the surface
    text_mask: Image.Image  # 'L', 255 where the ink is (after warping)
    corners: np.ndarray
    ink_color: tuple[int, int, int]


def quad_size(corners: np.ndarray) -> tuple[int, int]:
    """Rectified (width, height) of a quad: the longer of each pair of opposite edges."""
    tl, tr, br, bl = np.asarray(corners, np.float32)
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return max(1, round(float(w))), max(1, round(float(h)))


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def pick_ink_color(image: Image.Image, corners: np.ndarray) -> tuple[int, int, int]:
    """Dark ink on light surfaces, light ink on dark ones, tinted by the surface colour."""
    rgb = np.asarray(image.convert("RGB"), np.float32)
    inside = np.asarray(mask_from_corners(corners, image.size)) > 0
    surface = rgb[inside].mean(axis=0)
    if _luminance(surface) > 128:
        ink = surface * 0.18  # deep shade of the surface colour
    else:
        ink = 235 + (surface - surface.mean()) * 0.15  # near-white with a hint of the surface hue
    return tuple(int(c) for c in np.clip(ink, 0, 255))


def _shading(image_rgb: np.ndarray, inside: np.ndarray, scale: float = 0.03,
             limits: tuple[float, float] = (0.55, 1.45)) -> np.ndarray:
    """Per-pixel brightness of the surface relative to its average (about 1.0), smoothed.

    `scale` sets the blur (fraction of image size): larger keeps only broad light falloff.
    """
    lum = _luminance(image_rgb.astype(np.float32))
    sigma = max(3.0, scale * max(lum.shape))  # remove texture, keep the light falloff
    filled = np.where(inside, lum, lum[inside].mean())
    smooth = cv2.GaussianBlur(filled, (0, 0), sigma)
    return np.clip(smooth / max(1.0, float(lum[inside].mean())), *limits)


def shrink_quad(corners: np.ndarray, inset: float) -> np.ndarray:
    """Move each corner toward the centre by `inset` (fraction of the distance)."""
    c = np.asarray(corners, np.float32)
    return c + (c.mean(axis=0) - c) * inset


def clear_surface(image: Image.Image, corners: np.ndarray | None = None, inset: float = 0.015,
                  feather: float = 1.5, seed: int = 0, soft_mask: np.ndarray | None = None) -> Image.Image:
    """Repaint the surface as a plain panel: its main colour, its own lighting, a matching grain.

    Generated "blank" signs usually carry fake letters anyway; writing over them leaves a mess and
    confuses the OCR check. `inset` keeps the board's frame or border. Pass `soft_mask` (float 0..1,
    image-sized) instead of `corners` to repaint an arbitrary soft-edged area, such as a text panel.
    """
    rgb = np.asarray(image.convert("RGB"))
    if soft_mask is not None:
        inside = soft_mask > 0.5
    else:
        area = shrink_quad(corners, inset)
        inside = np.asarray(mask_from_corners(area, image.size)) > 0
    if inside.sum() < 16:
        return image.convert("RGB")
    pixels = rgb[inside].astype(np.float32)
    rng = np.random.default_rng(seed)
    sample = pixels[rng.choice(len(pixels), min(20000, len(pixels)), replace=False)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    k = min(3, len(sample))
    cv2.setRNGSeed(seed)  # k-means init uses OpenCV's own RNG: seed it so results repeat
    _, labels, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    main = int(np.bincount(labels.ravel(), minlength=k).argmax())
    base = centers[main]
    grain = float(np.clip(0.5 * sample[labels.ravel() == main].std(axis=0).mean(), 0.5, 4.0))

    fill = np.empty(rgb.shape, np.float32)
    fill[:] = base
    # Broad, gentle shading only: the old design's colour blocks are not lighting.
    fill *= _shading(rgb, inside, scale=0.12, limits=(0.85, 1.15))[..., None]
    noise = cv2.GaussianBlur(rng.normal(0, grain, rgb.shape[:2]).astype(np.float32), (0, 0), 0.8)
    fill += noise[..., None]

    if soft_mask is not None:
        a = np.clip(soft_mask, 0, 1)[..., None].astype(np.float32)
    else:
        a = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), feather) if feather else inside.astype(np.float32)
        a = (a * inside)[..., None]  # soft edge that never leaks outside the area
    out = rgb.astype(np.float32) * (1 - a) + fill * a
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


LARGE_SURFACE = 0.3  # surface covering more of the image than this is a poster/banner design, not a sign


def place_text(image: Image.Image, text: str, corners: np.ndarray, font: str | None = None,
               color: tuple[int, int, int] | None = None, margin: float = 0.12,
               lighting: bool = True, script: str = "devanagari", clear: bool = False,
               max_lines: int = 3, grain: float = 1.0, soften: float = 0.6, opacity: float = 0.94,
               large_surface: float = LARGE_SURFACE) -> Placement:
    """Return the image with `text` drawn onto the quad `corners`, plus the warped ink mask.

    Args:
        margin: empty border inside the quad, as a fraction of its width/height.
        lighting: shade the ink with the surface's brightness falloff.
        clear: repaint the surface plain first (removes fake or old lettering).
        max_lines: break the text over up to this many lines when the surface is tall (1 = never).
        grain: how strongly the ink picks up the surface's own texture (0 = flat ink).
        soften: edge blur in pixels at 1024 px image size, so letters are no sharper than the photo.
        opacity: ink coverage; slightly under 1 lets the surface show through like paint.
        large_surface: if the surface covers more than this fraction of the image (a whole poster or
            banner), the text takes at most ~65% of its width and only a soft panel behind the text is
            repainted, so the design around it survives.
    """
    img = image.convert("RGB")
    corners = np.asarray(corners, np.float32)
    w, h = quad_size(corners)
    large = abs(cv2.contourArea(corners)) > large_surface * img.width * img.height

    # Fit text into the rectified surface at 2x, centred.
    W, H = w * SUPERSAMPLE, h * SUPERSAMPLE
    if large:
        box = (max(1, int(W * 0.55)), max(1, int(H * 0.4)))
    else:
        box = (max(1, int(W * (1 - 2 * margin))), max(1, int(H * (1 - 2 * margin))))
    shaped = fit_lines(text, box, font=font, color=(255, 255, 255, 255), padding=0.0, script=script,
                       max_size=max(16, H), max_lines=max_lines)
    flat = np.zeros((H, W), np.uint8)
    glyph_alpha = np.asarray(shaped.mask)
    gh, gw = glyph_alpha.shape
    y0, x0 = (H - gh) // 2, (W - gw) // 2
    flat[y0:y0 + gh, x0:x0 + gw] = glyph_alpha

    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(src, corners)

    # The area to repaint: the whole surface, or for a large design just a rounded panel behind the text.
    target = corners
    if large:
        pad = int(0.18 * min(gh, gw / max(1, shaped.text.count("\n") + 1)) + 0.02 * W)
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(W, x0 + gw + pad), min(H, y0 + gh + pad)
        target = cv2.perspectiveTransform(
            np.array([[[px0, py0], [px1, py0], [px1, py1], [px0, py1]]], np.float32), M)[0]
        if clear:
            panel = np.zeros((H, W), np.uint8)
            r = max(1, int(0.12 * min(px1 - px0, py1 - py0)))
            cv2.rectangle(panel, (px0 + r, py0), (px1 - r, py1), 255, -1)
            cv2.rectangle(panel, (px0, py0 + r), (px1, py1 - r), 255, -1)
            for cx, cy in ((px0 + r, py0 + r), (px1 - r, py0 + r), (px0 + r, py1 - r), (px1 - r, py1 - r)):
                cv2.circle(panel, (cx, cy), r, 255, -1)
            soft = cv2.warpPerspective(panel, M, img.size, flags=cv2.INTER_LINEAR).astype(np.float32) / 255
            soft = cv2.GaussianBlur(soft, (0, 0), 0.006 * max(img.size))
            img = clear_surface(img, soft_mask=soft)
    elif clear:
        img = clear_surface(img, corners)
    color = color or pick_ink_color(img, target)

    # Warp the flat alpha onto the surface.
    flat = cv2.GaussianBlur(flat, (0, 0), 0.5 * SUPERSAMPLE)  # anti-alias before shrinking by the warp
    alpha = cv2.warpPerspective(flat, M, img.size, flags=cv2.INTER_LINEAR, borderValue=0)

    rgb = np.asarray(img).copy()
    inside = np.asarray(mask_from_corners(corners, img.size)) > 0
    ink = np.empty_like(rgb, dtype=np.float32)
    ink[:] = color
    if lighting:
        ink *= _shading(rgb, inside)[..., None]
    if grain:  # carry the surface's fine texture into the ink, as paint on wood or print on paper would
        lum = _luminance(rgb.astype(np.float32))
        detail = lum - cv2.GaussianBlur(lum, (0, 0), 1.5)
        ink *= (1 + grain * detail / max(1.0, float(lum[inside].mean())))[..., None]
    a = alpha.astype(np.float32)
    sigma = soften * max(img.size) / 1024
    if sigma > 0.05:
        a = cv2.GaussianBlur(a, (0, 0), sigma)
    a = (a * opacity / 255.0)[..., None]
    out = rgb.astype(np.float32) * (1 - a) + ink * a
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return Placement(image=Image.fromarray(out), text_mask=Image.fromarray(alpha), corners=corners,
                     ink_color=tuple(color))
