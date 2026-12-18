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
from .shaping import fit_text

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


def _shading(image_rgb: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Per-pixel brightness of the surface relative to its average (about 1.0), smoothed."""
    lum = _luminance(image_rgb.astype(np.float32))
    sigma = max(3.0, 0.03 * max(lum.shape))  # remove texture, keep the light falloff
    filled = np.where(inside, lum, lum[inside].mean())
    smooth = cv2.GaussianBlur(filled, (0, 0), sigma)
    return np.clip(smooth / max(1.0, float(lum[inside].mean())), 0.55, 1.45)


def place_text(image: Image.Image, text: str, corners: np.ndarray, font: str | None = None,
               color: tuple[int, int, int] | None = None, margin: float = 0.12,
               lighting: bool = True, script: str = "devanagari") -> Placement:
    """Return the image with `text` drawn onto the quad `corners`, plus the warped ink mask.

    Args:
        margin: empty border inside the quad, as a fraction of its width/height.
        lighting: shade the ink with the surface's brightness falloff.
    """
    img = image.convert("RGB")
    corners = np.asarray(corners, np.float32)
    w, h = quad_size(corners)
    color = color or pick_ink_color(img, corners)

    # Fit text into the rectified surface at 2x, centred.
    W, H = w * SUPERSAMPLE, h * SUPERSAMPLE
    box = (max(1, int(W * (1 - 2 * margin))), max(1, int(H * (1 - 2 * margin))))
    shaped = fit_text(text, box, font=font, color=(255, 255, 255, 255), padding=0.0, script=script,
                      max_size=max(16, H))
    flat = np.zeros((H, W), np.uint8)
    glyph_alpha = np.asarray(shaped.mask)
    y0, x0 = (H - glyph_alpha.shape[0]) // 2, (W - glyph_alpha.shape[1]) // 2
    flat[y0:y0 + glyph_alpha.shape[0], x0:x0 + glyph_alpha.shape[1]] = glyph_alpha

    # Warp the flat alpha onto the surface.
    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(src, corners)
    flat = cv2.GaussianBlur(flat, (0, 0), 0.5 * SUPERSAMPLE)  # anti-alias before shrinking by the warp
    alpha = cv2.warpPerspective(flat, M, img.size, flags=cv2.INTER_LINEAR, borderValue=0)

    rgb = np.asarray(img).copy()
    inside = np.asarray(mask_from_corners(corners, img.size)) > 0
    ink = np.empty_like(rgb, dtype=np.float32)
    ink[:] = color
    if lighting:
        ink *= _shading(rgb, inside)[..., None]
    a = alpha.astype(np.float32)[..., None] / 255.0
    out = rgb.astype(np.float32) * (1 - a) + ink * a
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return Placement(image=Image.fromarray(out), text_mask=Image.fromarray(alpha), corners=corners,
                     ink_color=tuple(color))
