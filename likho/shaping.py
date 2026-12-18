"""Stage 4: turn Indic text into a correctly shaped glyph image.

Devanagari needs a shaping engine: conjuncts (क्ष, श्र, त्र), reph (र्), and vowel
signs that sit before or above the consonant (ि, ं) are only correct when the font's
OpenType rules are applied. Pillow's default "basic" layout skips those rules and
prints broken text, so likho always uses the Raqm layout engine (HarfBuzz + FriBiDi).
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont, features

from .fonts import DEFAULT_FONT, font_path

SCRIPT_LANG = {"devanagari": "hi"}  # BCP-47 hint passed to the shaper


class ShapingUnavailableError(RuntimeError):
    """Raised when Pillow was built without Raqm, so complex scripts would render wrong."""


def check_shaping() -> None:
    """Fail loudly instead of silently rendering broken Devanagari."""
    if not features.check("raqm"):
        raise ShapingUnavailableError(
            "Pillow has no Raqm support, so Devanagari would render incorrectly.\n"
            "Fix: install libraqm (Ubuntu/Colab: `apt-get install -y libraqm0`), "
            "then reinstall Pillow and restart Python."
        )


@dataclass
class ShapedText:
    """A rendered line of text: RGBA image cropped to the ink, plus its alpha mask."""

    text: str
    image: Image.Image  # RGBA, transparent background
    font: str
    size: int

    @property
    def mask(self) -> Image.Image:
        """Alpha channel as an 'L' image (255 = ink). Used later for placement and inpainting."""
        return self.image.getchannel("A")


def load_font(font: str | None = None, size: int = 96, script: str = "devanagari",
              engine: str = "raqm") -> ImageFont.FreeTypeFont:
    """Load a bundled font by name (or a font file path) with the chosen layout engine."""
    layout = ImageFont.Layout.RAQM if engine == "raqm" else ImageFont.Layout.BASIC
    if engine == "raqm":
        check_shaping()
    return ImageFont.truetype(str(font_path(font or DEFAULT_FONT[script])), size, layout_engine=layout)


def render_text(text: str, font: str | None = None, size: int = 96,
                color: tuple[int, int, int, int] = (0, 0, 0, 255), padding: float = 0.15,
                script: str = "devanagari", engine: str = "raqm") -> ShapedText:
    """Render one line of text with correct shaping.

    Args:
        text: the text to render, e.g. "शर्मा जनरल स्टोर".
        font: bundled font name ("noto-sans", "mukta", ...) or a path to a .ttf/.otf.
        size: font size in pixels.
        color: RGBA ink colour.
        padding: empty margin around the ink, as a fraction of `size`.
        script: script of the text; picks the default font and language hint.
        engine: "raqm" (correct shaping, default) or "basic" (only for showing what goes wrong).
    """
    if not text.strip():
        raise ValueError("text is empty")
    pil_font = load_font(font, size, script, engine)
    kwargs = {"language": SCRIPT_LANG.get(script)} if engine == "raqm" else {}
    left, top, right, bottom = pil_font.getbbox(text, **kwargs)
    pad = max(1, round(size * padding))
    img = Image.new("RGBA", (right - left + 2 * pad, bottom - top + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((pad - left, pad - top), text, font=pil_font, fill=color, **kwargs)
    return ShapedText(text=text, image=img, font=font or DEFAULT_FONT[script], size=size)


def fit_text(text: str, box: tuple[int, int], font: str | None = None, max_size: int = 400,
             min_size: int = 8, **render_kwargs) -> ShapedText:
    """Render `text` at the largest size that fits inside `box` = (width, height) in pixels.

    Used when placing text on a signboard of known size (stage 5).
    """
    box_w, box_h = box
    lo, hi, best = min_size, max_size, None
    while lo <= hi:  # binary search on font size
        mid = (lo + hi) // 2
        shaped = render_text(text, font=font, size=mid, **render_kwargs)
        if shaped.image.width <= box_w and shaped.image.height <= box_h:
            best, lo = shaped, mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise ValueError(f"{text!r} does not fit in {box} even at size {min_size}")
    return best
