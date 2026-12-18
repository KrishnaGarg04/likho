"""Stage 6: make the placed text look printed or painted, without breaking the letters.

SDXL ControlNet-inpainting runs only over a slightly dilated text area, at low strength.
A canny-edge ControlNet built from the placed letters holds their shapes while texture and
lighting blend in. Everything outside the area is copied back from the input untouched.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def blend_region(text_mask: Image.Image, dilate: int = 10, feather: int = 6) -> tuple[Image.Image, np.ndarray]:
    """Inpaint mask (hard, 'L') and soft paste-back weights (float 0..1) around the text."""
    m = (np.asarray(text_mask) > 10).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
    hard = cv2.dilate(m, k)
    soft = cv2.GaussianBlur(hard.astype(np.float32) / 255.0, (0, 0), feather) if feather else hard / 255.0
    return Image.fromarray(hard), np.clip(soft, 0, 1)


def control_edges(image: Image.Image, low: int = 80, high: int = 200) -> Image.Image:
    """Canny edges as a 3-channel image: the ControlNet condition that pins the letter outlines."""
    edges = cv2.Canny(np.asarray(image.convert("L")), low, high)
    return Image.fromarray(np.stack([edges] * 3, -1))


def work_size(size: tuple[int, int], long_side: int = 1024) -> tuple[int, int]:
    """SDXL-friendly size: long side ~1024, both sides multiples of 8."""
    w, h = size
    s = long_side / max(w, h)
    return max(8, round(w * s / 8) * 8), max(8, round(h * s / 8) * 8)


def paste_back(original: Image.Image, generated: Image.Image, weights: np.ndarray) -> Image.Image:
    """Keep `original` outside the blend area, `generated` inside, with a soft seam."""
    gen = np.asarray(generated.convert("RGB").resize(original.size, Image.LANCZOS), np.float32)
    org = np.asarray(original.convert("RGB"), np.float32)
    w = weights[..., None]
    return Image.fromarray(np.clip(org * (1 - w) + gen * w + 0.5, 0, 255).astype(np.uint8))


class Blender:
    """ControlNet inpainting on SDXL (needs `likho[diffusion]` and a GPU)."""

    def __init__(self, model: str = "stabilityai/stable-diffusion-xl-base-1.0",
                 controlnet: str = "diffusers/controlnet-canny-sdxl-1.0-small", device: str = "cuda",
                 steps: int = 30, share_with=None, cpu_offload: bool = False):
        """`share_with`: a SceneGenerator whose loaded weights are reused (saves ~7 GB of GPU memory).

        The default "-small" canny ControlNet is 7x smaller than the full one and fits next to SDXL on a
        16 GB GPU; use "diffusers/controlnet-canny-sdxl-1.0" on larger GPUs.
        """
        self.model, self.controlnet_id, self.device, self.steps = model, controlnet, device, steps
        self.share_with, self.cpu_offload = share_with, cpu_offload
        self.pipe = None

    def load(self):
        if self.pipe is None:
            import torch
            from diffusers import ControlNetModel, StableDiffusionXLControlNetInpaintPipeline

            cn = ControlNetModel.from_pretrained(self.controlnet_id, torch_dtype=torch.float16)
            if self.share_with is not None:
                # torch_dtype is required: without it from_pipe casts the *shared* SDXL weights to
                # float32 in place, doubling the UNet to ~10 GB.
                self.pipe = StableDiffusionXLControlNetInpaintPipeline.from_pipe(
                    self.share_with.load(), controlnet=cn, torch_dtype=torch.float16)
            else:
                from diffusers import AutoencoderKL

                from .scene import FP16_VAE

                self.pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
                    self.model, controlnet=cn, torch_dtype=torch.float16, variant="fp16",
                    use_safetensors=True, vae=AutoencoderKL.from_pretrained(FP16_VAE, torch_dtype=torch.float16))
            if self.cpu_offload:
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe.to(self.device)
        return self.pipe

    def __call__(self, image: Image.Image, text_mask: Image.Image, prompt: str = "",
                 strength: float = 0.3, control_scale: float = 0.7, seed: int = 0) -> Image.Image:
        """Return `image` with the text area harmonised. strength=0 returns it unchanged."""
        if strength <= 0:
            return image.convert("RGB")
        import torch

        pipe = self.load()
        hard, soft = blend_region(text_mask)
        size = work_size(image.size)
        img_w, mask_w = image.convert("RGB").resize(size, Image.LANCZOS), hard.resize(size, Image.NEAREST)
        g = torch.Generator("cpu").manual_seed(seed)
        out = pipe(
            prompt=(prompt + ", realistic printed lettering, natural lighting").strip(", "),
            negative_prompt="blurry text, distorted letters, extra letters, misspelled",
            image=img_w, mask_image=mask_w, control_image=control_edges(img_w),
            strength=strength, controlnet_conditioning_scale=control_scale,
            num_inference_steps=self.steps, generator=g,
        ).images[0]
        return paste_back(image, out, soft)
