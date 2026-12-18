"""The full pipeline: scene -> text area -> shape + place -> blend -> OCR check, with retries.

Retry plan when OCR doesn't read the text back exactly:
  attempt 1: blend at `strength`            (most natural look)
  attempt 2: blend at 0.6 x strength, new seed
  attempt 3: blend at 0.3 x strength, new seed
  last resort: no diffusion (the placed text, guaranteed correct spelling)
The best-scoring attempt is returned if none matches exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .place import place_text
from .region import SurfaceError, find_text_area
from .verify import Score, score

STRENGTH_STEPS = (1.0, 0.6, 0.3, 0.0)


@dataclass
class Attempt:
    strength: float
    seed: int
    image: Image.Image
    score: Score | None


@dataclass
class Result:
    image: Image.Image
    text: str
    passed: bool  # OCR read the text back exactly (always False when verification is off)
    corners: np.ndarray
    attempts: list[Attempt] = field(default_factory=list)
    chosen: int = 0  # index into `attempts` of the returned image
    placed: Image.Image | None = None  # text placed, before blending (for debugging)
    found_by: str = ""  # "mask", or the word auto mode found the surface with

    @property
    def score(self) -> Score | None:
        return self.attempts[self.chosen].score if self.attempts else None


class Pipeline:
    """Each stage is swappable: pass your own generator, finder, blender or reader (useful for tests)."""

    def __init__(self, script: str = "devanagari", font: str | None = None, device: str = "cuda",
                 generator=None, finder=None, blender=None, reader=None, verify: bool = True,
                 strength: float = 0.35, cpu_offload: bool = False, trust_ocr_checkpoints: bool = False,
                 clear_surface: bool = True):
        """trust_ocr_checkpoints: let the OCR load its pickle-format model files (see verify.UNTRUSTED_MSG).
        clear_surface: repaint the surface plain before writing (generated "blank" signs carry fake letters).
        """
        self.script, self.font, self.device, self.verify = script, font, device, verify
        self.strength, self.cpu_offload, self.trust_ocr = strength, cpu_offload, trust_ocr_checkpoints
        self.clear_surface = clear_surface
        self._generator, self._finder, self._blender, self._reader = generator, finder, blender, reader

    # Lazy defaults: heavy models load only when a stage actually needs them.
    @property
    def generator(self):
        if self._generator is None:
            from .scene import SceneGenerator

            self._generator = SceneGenerator(device=self.device, cpu_offload=self.cpu_offload)
        return self._generator

    @property
    def finder(self):
        if self._finder is None:
            from .region import AutoRegionFinder

            self._finder = AutoRegionFinder(device=self.device)
        return self._finder

    @property
    def blender(self):
        if self._blender is None:
            from .blend import Blender
            from .scene import SceneGenerator

            shared = self._generator if isinstance(self._generator, SceneGenerator) else None
            self._blender = Blender(device=self.device, share_with=shared, cpu_offload=self.cpu_offload)
        return self._blender

    @property
    def reader(self):
        if self._reader is None:
            from .verify import IndicOCR

            self._reader = IndicOCR(device=f"{self.device}:0" if self.device == "cuda" else self.device,
                                    script=self.script, trust_checkpoints=self.trust_ocr)
        return self._reader

    def __call__(self, text: str, prompt: str | None = None, image: Image.Image | None = None,
                 mask: Image.Image | None = None, query: str = "signboard", seed: int = 0,
                 color: tuple[int, int, int] | None = None) -> Result:
        if image is None:
            if not prompt:
                raise ValueError("give a prompt (to generate a scene) or an image")
            image = self.generator(prompt, seed=seed)
        image = image.convert("RGB")

        area = find_text_area(image, mask=mask, query=query,
                              finder=None if mask is not None else self.finder)
        try:
            placed = place_text(image, text, area.corners, font=self.font, color=color, script=self.script,
                                clear=self.clear_surface)
        except ValueError as e:  # the surface is too small for any readable size
            raise SurfaceError(f"surface found by {area.query!r} is too small for the text: {e}") from e
        extra = {"placed": placed.image, "found_by": area.query}

        attempts: list[Attempt] = []
        for i, factor in enumerate(STRENGTH_STEPS):
            strength = round(self.strength * factor, 3)
            out = (placed.image if strength == 0
                   else self.blender(placed.image, placed.text_mask, prompt or "", strength=strength,
                                     seed=seed + i))
            if not self.verify:
                return Result(out, text, False, area.corners, [Attempt(strength, seed + i, out, None)], **extra)
            sc = score(text, self.reader.read(out, area.corners))
            attempts.append(Attempt(strength, seed + i, out, sc))
            if sc.exact:
                return Result(out, text, True, area.corners, attempts, chosen=i, **extra)

        best = min(range(len(attempts)), key=lambda k: attempts[k].score.cer)
        return Result(attempts[best].image, text, False, area.corners, attempts, chosen=best, **extra)
