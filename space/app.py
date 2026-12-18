"""likho demo: write correct Hindi on a surface in your photo. Runs on CPU (shaping + placement only)."""

from __future__ import annotations

import re
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from likho.fonts import FONTS
from likho.place import place_text
from likho.region import SurfaceError, find_text_area

try:  # preinstalled on Hugging Face ZeroGPU Spaces; absent when run locally
    import spaces
except ImportError:
    spaces = None

MAX_SIDE = 1600  # larger photos are scaled down first, to keep the free CPU fast
HERE = Path(__file__).parent

if spaces is not None:
    # ZeroGPU refuses to start without one @spaces.GPU function. The demo itself runs on
    # CPU, so this is never called and uses none of the GPU quota.
    @spaces.GPU
    def _gpu_placeholder() -> None:
        return None


def to_pil(img) -> Image.Image | None:
    if img is None:
        return None
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, str):
        return Image.open(img)
    return Image.fromarray(np.asarray(img))


def mask_from_layers(layers, size: tuple[int, int]) -> Image.Image | None:
    """Union of everything painted on the editor's layers, as a white-on-black mask."""
    painted = np.zeros((size[1], size[0]), bool)
    for layer in layers or []:
        layer = to_pil(layer)
        if layer is None:
            continue
        if layer.size != size:
            layer = layer.resize(size, Image.NEAREST)
        painted |= np.asarray(layer.convert("RGBA"))[..., 3] > 0
    return Image.fromarray(painted.astype(np.uint8) * 255) if painted.any() else None


def parse_color(value: str | None) -> tuple[int, int, int] | None:
    """Gradio colour pickers give '#rrggbb' or 'rgba(r, g, b, a)'."""
    if not value:
        return None
    value = value.strip()
    if value.startswith("#") and len(value) >= 7:
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    nums = re.findall(r"[\d.]+", value)
    if len(nums) >= 3:
        return tuple(int(float(n)) for n in nums[:3])
    return None


def write_on(editor: dict | None, text: str, font: str, repaint: bool, auto_color: bool,
             color: str | None) -> Image.Image:
    if not editor or to_pil(editor.get("background")) is None:
        raise gr.Error("Upload a photo first.")
    if not text or not text.strip():
        raise gr.Error("Type the Hindi text to write.")
    photo = to_pil(editor["background"]).convert("RGB")
    mask = mask_from_layers(editor.get("layers"), photo.size)
    if mask is None:
        raise gr.Error("Paint over the surface where the text should go (the board, label or banner).")
    scale = min(1.0, MAX_SIDE / max(photo.size))
    if scale < 1.0:
        size = (round(photo.width * scale), round(photo.height * scale))
        photo, mask = photo.resize(size, Image.LANCZOS), mask.resize(size, Image.NEAREST)
    try:
        area = find_text_area(photo, mask=mask)
        placed = place_text(photo, text.strip(), area.corners, font=font,
                            color=None if auto_color else parse_color(color), clear=repaint)
    except (SurfaceError, ValueError) as e:
        raise gr.Error(f"Couldn't place the text there: {e}. Try painting a larger area.") from e
    return placed.image


DESCRIPTION = """
Open image models almost never write Hindi correctly. **likho** renders the text with a real shaping engine
(conjuncts, reph and vowel signs come out right), then fits it onto the surface with its perspective, colour,
lighting and grain.

**How:** upload a photo → paint roughly over the board, label or banner → type the text → **Write**.
This free demo runs the CPU stages only; the full pipeline (scene generation, auto-detection, blending,
OCR check) needs a GPU: see [GitHub](https://github.com/KrishnaGarg04/likho).
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="likho: correct Hindi text in images") as demo:
        gr.Markdown("# likho (लिखो): correct Hindi text in images")
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column():
                editor = gr.ImageEditor(
                    label="1. Upload a photo, then paint over the surface",
                    type="pil", sources=["upload", "clipboard"], layers=False,
                    brush=gr.Brush(colors=["rgba(255, 0, 120, 0.55)"], color_mode="fixed"),
                )
                text = gr.Textbox(label="2. Hindi text", value="शर्मा जनरल स्टोर")
                with gr.Row():
                    font = gr.Dropdown(list(FONTS), value="mukta-bold", label="Font")
                    repaint = gr.Checkbox(value=True, label="Repaint the surface first (removes old lettering)")
                with gr.Row():
                    auto_color = gr.Checkbox(value=True, label="Pick ink colour automatically")
                    color = gr.ColorPicker(value="#1e1e1e", label="Ink colour (if not automatic)")
                go = gr.Button("Write", variant="primary")
            with gr.Column():
                out = gr.Image(label="Result", type="pil", format="png")
        go.click(write_on, [editor, text, font, repaint, auto_color, color], out)
        gr.Examples(
            examples=[
                [str(HERE / "examples" / "blank_board.jpg"), "शर्मा जनरल स्टोर"],
                [str(HERE / "examples" / "sdxl_shop.jpg"), "गुप्ता मिष्ठान्न भंडार"],
                [str(HERE / "examples" / "sdxl_eid_banner.jpg"), "ईद मुबारक"],
            ],
            inputs=[editor, text],
            label="Example photos (then paint over the board and press Write)",
        )
    return demo


demo = build_ui()  # module-level, so Spaces (and gradio's reloader) find it

if __name__ == "__main__":
    demo.launch(ssr_mode=False)  # SSR left the page blank on Spaces; plain client rendering works
