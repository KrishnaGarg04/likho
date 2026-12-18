# likho (लिखो)

**Correct Indic text in AI-generated images.**

Open text-to-image models almost never write Hindi, Marathi, Bengali, Telugu or Kannada correctly.
In a September 2026 study of nine open-weight models, eight scored **0% exact match** on Indic signage
([Writing India](https://sthanika.ai/research/india-in-the-frame)). likho fixes this without waiting for
a better model: it renders the text with a real shaping engine, places it on the surface, blends it in with
diffusion, and checks the result with OCR.

> **Status:** v0.1, alpha. The full pipeline runs end to end on a free Colab T4 (about 10 GB GPU memory);
> shaping and placement run on any CPU. First benchmark results below.

**[Try it in your browser](https://huggingface.co/spaces/KrishnaGarg04/likho)**: upload a photo, paint over a
board or banner, type Hindi, and press Write. No install needed.

[![PyPI](https://img.shields.io/pypi/v/likho)](https://pypi.org/project/likho/)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-try%20it-yellow)](https://huggingface.co/spaces/KrishnaGarg04/likho)
[![CI](https://github.com/KrishnaGarg04/likho/actions/workflows/ci.yml/badge.svg)](https://github.com/KrishnaGarg04/likho/actions/workflows/ci.yml)

![SDXL alone vs likho on the same prompts](https://raw.githubusercontent.com/KrishnaGarg04/likho/main/examples/results/highlights.jpg)

## Results (first benchmark, Dec 2026)

20 Hindi prompts across shop signs, product labels, posters, festival banners, road and station signs
(11 of them deliberately hard: conjuncts like क्ष, ज्ञ, ष्ठ, न्न and vowel signs). SDXL is asked to write the text
itself; likho uses SDXL for the scene and writes the text. Text is read back with
[IndicPhotoOCR](https://github.com/Bhashini-IITJ/IndicPhotoOCR).

| | SDXL alone | likho |
| --- | --- | --- |
| OCR exact match | 0 / 20 (0%) | **19 / 20 (95%)** |
| Mean character error rate | 8.60 | **0.01** |
| Exact on the 19 prompts the OCR reads correctly when the text is clean | 0 / 19 | **19 / 19** |
| Exact on the 11 hard prompts | 0 / 11 | **10 / 11** |

likho's one miss (गुप्ता मिष्ठान्न भंडार) is the OCR's limit, not the rendering: the OCR misreads that word
even on a perfectly clean render (19/20 clean-text ceiling). A text surface was found automatically in all 20
scenes; 17 passed the OCR check on the first attempt.

**Read these numbers with care:**
- The OCR that scores likho is also the one likho uses to check itself, and likho's fallback is rendered
  text, so high OCR scores are partly by design. They show the spelling is right, not that the result looks
  natural. A blind rating by Hindi readers is next.
- SDXL is a weak baseline for Hindi. Stronger open models (e.g. Z-Image-Turbo, 68% on Hindi in Writing India)
  are next to compare.
- 20 prompts written for this project, one seed each; the two columns are separate generations of the same
  scene description, not the same image.

Full grid (SDXL alone · likho before blending · likho final): [examples/results/before_after.jpg](https://github.com/KrishnaGarg04/likho/blob/main/examples/results/before_after.jpg) ·
per-prompt scores: [examples/results/scores.csv](https://github.com/KrishnaGarg04/likho/blob/main/examples/results/scores.csv) ·
setup: SDXL base 1.0, 30 steps, seed 0, small canny ControlNet, Colab T4. Reproduce with
[examples/colab_pipeline.ipynb](https://github.com/KrishnaGarg04/likho/blob/main/examples/colab_pipeline.ipynb).

### Why shaping matters

![Pillow default vs likho](https://raw.githubusercontent.com/KrishnaGarg04/likho/main/examples/shaping_comparison.png)

## How it works

```
1. Input: prompt + Hindi text, or your own image
2. Generate the scene with a blank signboard          scene.py   SDXL
3. Find the text area                                 region.py  your mask, or Grounding DINO + SAM
4. Shape the text                                     shaping.py HarfBuzz via Pillow/Raqm
5. Place it: repaint surface, 1-3 lines, perspective,  place.py
   ink colour, lighting, grain
6. Blend: ControlNet inpainting keeps letter shapes   blend.py   SDXL + canny ControlNet
7. OCR check → pass, or retry 6 at lower strength     verify.py  IndicPhotoOCR
```

If no blend passes the OCR check, likho returns the un-blended placement, so the spelling is never wrong.

Generated "blank" signs usually still carry fake letters, so likho repaints the surface plain first
(its main colour, its own lighting, a matching grain), then writes:

![clearing a generated signboard](https://raw.githubusercontent.com/KrishnaGarg04/likho/main/examples/clear_surface_demo.png)

On a whole poster or banner, likho keeps the design and repaints only a soft panel behind the text:

![text panel on festival banners](https://raw.githubusercontent.com/KrishnaGarg04/likho/main/examples/banner_demo.png)

![placement demo](https://raw.githubusercontent.com/KrishnaGarg04/likho/main/examples/placement_demo.png)

## Install

```bash
pip install likho                # shaping + placement (CPU)
pip install "likho[diffusion]"   # + scene generation, auto detection, blending (GPU)
# OCR check. --no-deps: IndicPhotoOCR pins old versions that clash with diffusers
git clone https://github.com/Bhashini-IITJ/IndicPhotoOCR && pip install --no-deps -e IndicPhotoOCR
pip install pytorch-lightning easydict lmdb timm nltk shapely scipy matplotlib
```

Shaping needs Pillow with Raqm (`python -c "from PIL import features; print(features.check('raqm'))"`).
If that prints `False` on Ubuntu or Colab: `apt-get install -y libraqm0`, then restart Python.

## Use

```bash
likho shape  "शर्मा जनरल स्टोर" -o text.png --font mukta-bold
likho place  "शर्मा जनरल स्टोर" --image shop.png --mask board.png -o out.png
likho render "शर्मा जनरल स्टोर" --prompt "a small kirana shop in Jaipur at dusk with a signboard" -o out.png
```

```python
from likho.pipeline import Pipeline

pipe = Pipeline()                                   # models load on first use, then stay loaded
res = pipe("शुभ दीपावली", prompt="a festive banner with marigolds and diyas")
res.image.save("diwali.png")
print(res.passed, res.score)                        # OCR read-back and character error rate
```

Try it on a free GPU: [examples/colab_pipeline.ipynb](https://github.com/KrishnaGarg04/likho/blob/main/examples/colab_pipeline.ipynb).

## Roadmap

- [x] Text shaping, bundled fonts, fit-to-box
- [x] Text-area detection (mask and auto) and placement with perspective and lighting
- [x] Blending, OCR check and retry pipeline
- [x] First 20-prompt benchmark vs SDXL (95% exact vs 0%)
- [ ] Blind human rating of legibility and naturalness; Z-Image-Turbo and FLUX baselines → **v0.1 on PyPI**
- [ ] Hugging Face Space demo
- [ ] v0.2: glyph ControlNet trained on synthetic Indic scene text; Marathi, Bengali, Gujarati

## Contributing

Good first issues: add a font, add a benchmark prompt, add a script. See [CONTRIBUTING.md](https://github.com/KrishnaGarg04/likho/blob/main/CONTRIBUTING.md).

## Licence and credits

Code: Apache-2.0. Bundled fonts: SIL Open Font License 1.1 (Noto Sans Devanagari, Mukta by Ek Type,
Hind by Indian Type Foundry); see `likho/fonts/OFL-*.txt`.
OCR: [IndicPhotoOCR](https://github.com/Bhashini-IITJ/IndicPhotoOCR) (Bhashini, IIT Jodhpur).
Models: [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (OpenRAIL++),
[ControlNet canny SDXL small](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0-small), [SDXL VAE fp16 fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix),
[Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny),
[SAM](https://huggingface.co/facebook/sam-vit-base).
