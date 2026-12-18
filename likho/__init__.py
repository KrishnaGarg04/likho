"""likho: correct Indic text in AI-generated images."""

from .shaping import ShapedText, ShapingUnavailableError, check_shaping, fit_text, render_text

__version__ = "0.0.3"
__all__ = ["ShapedText", "ShapingUnavailableError", "check_shaping", "fit_text", "render", "render_text"]


def render(text: str, prompt: str | None = None, image=None, mask=None, script: str = "devanagari"):
    """Full pipeline: scene -> text area -> shape -> place -> blend -> OCR check. Returns a `Result`.

    Needs a GPU and `pip install likho[diffusion]` plus IndicPhotoOCR. For repeated calls, create one
    `likho.pipeline.Pipeline` and reuse it so the models load once.
    """
    from .pipeline import Pipeline

    return Pipeline(script=script)(text=text, prompt=prompt, image=image, mask=mask)
