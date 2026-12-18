import pytest
from PIL import ImageChops

from likho import check_shaping, fit_text, render_text
from likho.fonts import FONTS

# Words that only render correctly with OpenType shaping:
# conjuncts (श्र, क्ष, त्र, ज्ञ), reph (र्), and the pre-base vowel sign ि.
CONJUNCT_WORDS = ["श्री", "क्षत्रिय", "विज्ञान", "धर्म", "कि"]


def test_raqm_available():
    check_shaping()  # raises if Pillow cannot shape Devanagari


def test_render_returns_rgba_with_ink():
    shaped = render_text("शर्मा जनरल स्टोर")
    assert shaped.image.mode == "RGBA"
    assert shaped.mask.getbbox() is not None  # some pixels are inked


@pytest.mark.parametrize("word", CONJUNCT_WORDS)
def test_shaping_joins_letters(word):
    # Shaped text forms joined glyphs, so it is narrower than the broken letter-by-letter output.
    shaped = render_text(word, size=64)
    broken = render_text(word, size=64, engine="basic")
    assert shaped.image.width < broken.image.width


def test_latin_same_with_both_engines():
    a, b = render_text("ABC", size=64), render_text("ABC", size=64, engine="basic")
    assert a.image.size == b.image.size
    assert ImageChops.difference(a.image, b.image).getbbox() is None


@pytest.mark.parametrize("font", list(FONTS))
def test_every_bundled_font_renders(font):
    assert render_text("नमस्ते", font=font).mask.getbbox() is not None


def test_fit_text_fits_box():
    box = (400, 120)
    shaped = fit_text("गुप्ता मिष्ठान्न भंडार", box)
    assert shaped.image.width <= box[0] and shaped.image.height <= box[1]
    bigger = render_text("गुप्ता मिष्ठान्न भंडार", size=shaped.size + 1)
    assert bigger.image.width > box[0] or bigger.image.height > box[1]  # it is the largest size that fits


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        render_text("   ")


def test_fit_lines_one_line_on_wide_boards():
    from likho.shaping import fit_lines

    s = fit_lines("श्री गणेश मेडिकल", (800, 120))
    assert "\n" not in s.text


def test_fit_lines_breaks_lines_on_square_panels_and_grows():
    from likho.shaping import fit_lines

    one = fit_lines("श्री गणेश मेडिकल", (300, 300), max_lines=1)
    multi = fit_lines("श्री गणेश मेडिकल", (300, 300))
    assert multi.text.count("\n") >= 1 and multi.size >= one.size * 1.12
    assert multi.image.width <= 300 and multi.image.height <= 300
    assert multi.text.replace("\n", " ") == "श्री गणेश मेडिकल"  # breaks only between words, keeps order


def test_fit_lines_single_word_never_breaks():
    from likho.shaping import fit_lines

    assert "\n" not in fit_lines("नमस्ते", (200, 400)).text
