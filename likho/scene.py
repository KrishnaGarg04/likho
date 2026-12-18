"""Stage 2: generate the scene with a blank surface for the text (needs `likho[diffusion]`)."""

from __future__ import annotations

from PIL import Image

BLANK_SUFFIX = ", the surface is blank and empty with no text, no letters, no writing"
NEGATIVE = "text, letters, words, writing, typography, watermark, logo, signature, characters"


def blank_scene_prompt(prompt: str) -> str:
    """Ask for the surface without text: base models write garbage, so we write the text ourselves."""
    return prompt.rstrip(". ") + BLANK_SUFFIX


class SceneGenerator:
    """SDXL text-to-image. Shares its weights with the Blender to save GPU memory."""

    def __init__(self, model: str = "stabilityai/stable-diffusion-xl-base-1.0", device: str = "cuda",
                 steps: int = 30, cpu_offload: bool = False):
        self.model, self.device, self.steps, self.cpu_offload = model, device, steps, cpu_offload
        self.pipe = None

    def load(self):
        if self.pipe is None:
            import torch
            from diffusers import StableDiffusionXLPipeline

            self.pipe = StableDiffusionXLPipeline.from_pretrained(
                self.model, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
            if self.cpu_offload:
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe.to(self.device)
        return self.pipe

    def __call__(self, prompt: str, seed: int = 0, width: int = 1024, height: int = 1024) -> Image.Image:
        import torch

        pipe = self.load()
        g = torch.Generator("cpu").manual_seed(seed)
        return pipe(blank_scene_prompt(prompt), negative_prompt=NEGATIVE, num_inference_steps=self.steps,
                    width=width, height=height, generator=g).images[0]
