"""Make the before/after image: Pillow's default layout vs likho's shaped text.

Run: python examples/shaping_comparison.py  ->  examples/shaping_comparison.png
"""

from pathlib import Path

from PIL import Image, ImageDraw

from likho.shaping import load_font

WORDS = [
    ("श्री गणेश", "conjunct श्र + vowel sign"),
    ("क्षत्रिय", "conjuncts क्ष and त्र"),
    ("विज्ञान", "conjunct ज्ञ, vowel in वि"),
    ("धर्म", "reph र् sits above म"),
    ("स्वच्छ भारत", "half letters स्, च्"),
    ("हार्दिक शुभकामनाएँ", "reph + vowel in र्दि"),
]

W, ROW, COL1, COL2 = 1240, 120, 300, 780
INK, QUIET, BAD, GOOD = (25, 25, 25), (110, 110, 110), (190, 40, 40), (20, 120, 60)


OUT = Path(__file__).with_name("shaping_comparison.png")


def main(out: Path = OUT) -> None:
    img = Image.new("RGB", (W, 150 + ROW * len(WORDS)), "white")
    draw = ImageDraw.Draw(img)
    head, small = load_font("mukta-bold", 30), load_font("mukta", 22)
    draw.text((40, 30), "Same font, same text: only the shaping differs", font=head, fill=INK)
    draw.text((COL1, 90), "Pillow default (broken)", font=small, fill=BAD)
    draw.text((COL2, 90), "likho (correct)", font=small, fill=GOOD)
    for i, (word, note) in enumerate(WORDS):
        y = 140 + i * ROW
        draw.line([(40, y - 8), (W - 40, y - 8)], fill=(225, 225, 225), width=1)
        draw.text((40, y + 34), note, font=small, fill=QUIET)
        for x, engine in ((COL1, "basic"), (COL2, "raqm")):
            font = load_font("noto-sans", 56, engine=engine)
            extra = {"language": "hi"} if engine == "raqm" else {}
            draw.text((x, y + 78), word, font=font, fill=INK, anchor="ls", **extra)  # shared baseline
    img.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
