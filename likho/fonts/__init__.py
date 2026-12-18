"""Bundled open-licensed fonts (SIL Open Font License 1.1, see OFL-*.txt)."""

from __future__ import annotations

from pathlib import Path

FONT_DIR = Path(__file__).parent

# name -> (file, scripts it covers)
FONTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "noto-sans": ("NotoSansDevanagari-Variable.ttf", ("devanagari",)),
    "mukta": ("Mukta-Regular.ttf", ("devanagari",)),
    "mukta-bold": ("Mukta-Bold.ttf", ("devanagari",)),
    "hind": ("Hind-Regular.ttf", ("devanagari",)),
}

DEFAULT_FONT = {"devanagari": "noto-sans"}


def font_path(name: str) -> Path:
    """Return the path of a bundled font, or treat `name` as a path to your own .ttf/.otf."""
    if name in FONTS:
        return FONT_DIR / FONTS[name][0]
    path = Path(name)
    if path.is_file():
        return path
    raise ValueError(f"Unknown font {name!r}. Bundled fonts: {', '.join(FONTS)}; or pass a font file path.")


def fonts_for(script: str) -> list[str]:
    """Names of bundled fonts that cover `script`."""
    return [name for name, (_, scripts) in FONTS.items() if script in scripts]
