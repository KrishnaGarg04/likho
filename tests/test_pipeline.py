"""Pipeline logic with fake GPU stages, so it runs anywhere."""

import numpy as np
from PIL import Image

from likho.blend import blend_region, paste_back, work_size
from likho.pipeline import Pipeline
from likho.region import TextArea, mask_from_corners

SIZE = (640, 480)
QUAD = np.array([[150, 120], [500, 90], [520, 260], [140, 280]], np.float32)


def board():
    img = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
    img[np.asarray(mask_from_corners(QUAD, SIZE)) > 0] = (225, 215, 190)
    return Image.fromarray(img)


class FakeBlender:
    def __init__(self):
        self.calls = []

    def __call__(self, image, text_mask, prompt="", strength=0.3, seed=0):
        self.calls.append(strength)
        return image


class FakeReader:
    """Returns the scripted OCR results in order."""

    def __init__(self, reads):
        self.reads, self.calls = list(reads), 0

    def read(self, image, corners=None):
        self.calls += 1
        return self.reads.pop(0)


class FakeFinder:
    def __call__(self, image, query="signboard"):
        return TextArea(QUAD, mask_from_corners(QUAD, image.size))


class FakeGenerator:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, seed=0):
        self.prompts.append(prompt)
        return board()


TEXT = "शर्मा जनरल स्टोर"


def make(reads, **kw):
    blender, reader = FakeBlender(), FakeReader(reads)
    pipe = Pipeline(blender=blender, reader=reader, finder=FakeFinder(), generator=FakeGenerator(),
                    strength=0.4, **kw)
    return pipe, blender, reader


def test_passes_first_try():
    pipe, blender, _reader = make([TEXT])
    res = pipe(TEXT, image=board(), mask=mask_from_corners(QUAD, SIZE))
    assert res.passed and len(res.attempts) == 1 and blender.calls == [0.4]


def test_retries_with_lower_strength_until_ocr_matches():
    pipe, blender, _reader = make(["शमा जनरल सटोर", "शर्मा जनरल सटोर", TEXT])
    res = pipe(TEXT, image=board(), mask=mask_from_corners(QUAD, SIZE))
    assert res.passed and len(res.attempts) == 3
    assert blender.calls == [0.4, 0.24, 0.12]  # strength drops each retry


def test_falls_back_to_no_diffusion_then_returns_best():
    reads = ["xx", "शर्मा जनरल सटोर", "yy", "zz"]  # never exact; attempt 2 is closest
    pipe, _blender, _reader = make(reads)
    res = pipe(TEXT, image=board(), mask=mask_from_corners(QUAD, SIZE))
    assert not res.passed and len(res.attempts) == 4
    assert res.attempts[-1].strength == 0  # last resort skipped diffusion
    assert res.chosen == 1 and res.score.cer < 0.1


def test_generates_scene_and_uses_auto_finder_without_mask():
    pipe, _, _ = make([TEXT])
    res = pipe(TEXT, prompt="a kirana shop with a signboard")
    assert res.passed and pipe.generator.prompts == ["a kirana shop with a signboard"]
    assert np.allclose(res.corners, QUAD)


def test_verify_off_returns_single_blend():
    pipe, blender, reader = make([], verify=False)
    res = pipe(TEXT, image=board(), mask=mask_from_corners(QUAD, SIZE))
    assert not res.passed and reader.calls == 0 and len(blender.calls) == 1


def test_blender_call_plumbing():
    """Blender.__call__ with a stand-in diffusers pipe: right args, right sizes, outside untouched."""
    from types import SimpleNamespace

    import pytest

    pytest.importorskip("torch")
    from likho.blend import Blender

    seen = {}

    def fake_pipe(**kw):
        seen.update(kw)
        return SimpleNamespace(images=[Image.new("RGB", kw["image"].size, (0, 0, 255))])

    b = Blender()
    b.pipe = fake_pipe  # skip loading weights
    text_mask = Image.new("L", SIZE, 0)
    text_mask.paste(255, (300, 150, 340, 190))
    out = b(board(), text_mask, prompt="a shop", strength=0.3, seed=5)
    assert out.size == SIZE
    assert seen["strength"] == 0.3 and seen["image"].size == seen["mask_image"].size == seen["control_image"].size
    assert max(seen["image"].size) == 1024
    arr = np.asarray(out)
    assert (arr[10, 10] == np.asarray(board())[10, 10]).all() and arr[170, 320, 2] > 240
    assert b(board(), text_mask, strength=0).size == SIZE  # strength 0 = no diffusion


def test_blend_helpers():
    text_mask = Image.new("L", SIZE, 0)
    text_mask.paste(255, (300, 150, 340, 190))
    hard, soft = blend_region(text_mask, dilate=10, feather=4)
    assert np.asarray(hard)[150, 295] == 255 and np.asarray(hard)[150, 250] == 0  # dilated, not too far
    assert soft[170, 320] > 0.99 and soft[10, 10] == 0
    w, h = work_size((640, 480))
    assert w % 8 == 0 and h % 8 == 0 and max(w, h) == 1024
    orig, gen = board(), Image.new("RGB", (w, h), (0, 0, 255))
    out = np.asarray(paste_back(orig, gen, soft))
    assert (out[10, 10] == np.asarray(orig)[10, 10]).all()  # far outside: untouched
    assert out[170, 320, 2] > 240  # inside: generated


def test_blender_shares_weights_in_fp16(monkeypatch):
    """from_pipe must get torch_dtype=float16, or diffusers casts the shared SDXL to float32 in place."""
    torch = __import__("pytest").importorskip("torch")
    diffusers = __import__("pytest").importorskip("diffusers")
    from likho.blend import Blender

    seen = {}

    class FakePipe:
        def to(self, device):
            return self

    monkeypatch.setattr(diffusers.ControlNetModel, "from_pretrained", classmethod(lambda cls, *a, **k: "cn"))
    monkeypatch.setattr(diffusers.StableDiffusionXLControlNetInpaintPipeline, "from_pipe",
                        classmethod(lambda cls, pipe, **kw: seen.update(kw) or FakePipe()))

    class Shared:
        def load(self):
            return "sdxl"

    Blender(share_with=Shared(), device="cpu").load()
    assert seen["torch_dtype"] == torch.float16 and seen["controlnet"] == "cn"
