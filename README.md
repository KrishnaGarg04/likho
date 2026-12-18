# likho (लिखो)

**Correct Indic text in AI-generated images.**

Open text-to-image models almost never write Hindi, Marathi, Bengali, Telugu or Kannada correctly.
In a September 2026 study of nine open-weight models, eight scored **0% exact match** on Indic signage
([Writing India](https://sthanika.ai/research/india-in-the-frame)). likho fixes this without waiting for
a better model: it renders the text with a real shaping engine, places it on the surface, blends it in with
diffusion, and checks the result with OCR.

> **Status:** pre-release. All stages are implemented. Shaping and placement are tested on CPU; the GPU stages
> (scene generation, auto detection, blending, OCR) are being validated on the benchmark before v0.1.

![Pillow default vs likho](examples/shaping_comparison.png)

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

![clearing a generated signboard](examples/clear_surface_demo.png)

On a whole poster or banner, likho keeps the design and repaints only a soft panel behind the text:

![text panel on festival banners](examples/banner_demo.png)

![placement demo](examples/placement_demo.png)

## Install

```bash
pip install git+https://github.com/KrishnaGarg04/likho                  # shaping + placement (CPU)
pip install "likho[diffusion] @ git+https://github.com/KrishnaGarg04/likho"   # + GPU stages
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

Try it on a free GPU: [examples/colab_pipeline.ipynb](examples/colab_pipeline.ipynb).

## Roadmap

- [x] Text shaping, bundled fonts, fit-to-box
- [x] Text-area detection (mask and auto) and placement with perspective and lighting
- [x] Blending, OCR check and retry pipeline
- [ ] 200-prompt benchmark vs SDXL, FLUX and Z-Image-Turbo → **v0.1 on PyPI**
- [ ] Hugging Face Space demo
- [ ] v0.2: glyph ControlNet trained on synthetic Indic scene text; Marathi, Bengali, Gujarati

## Contributing

Good first issues: add a font, add a benchmark prompt, add a script. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence and credits

Code: Apache-2.0. Bundled fonts: SIL Open Font License 1.1 (Noto Sans Devanagari, Mukta by Ek Type,
Hind by Indian Type Foundry); see `likho/fonts/OFL-*.txt`.
OCR: [IndicPhotoOCR](https://github.com/Bhashini-IITJ/IndicPhotoOCR) (Bhashini, IIT Jodhpur).
Models: [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (OpenRAIL++),
[ControlNet canny SDXL small](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0-small), [SDXL VAE fp16 fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix),
[Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny),
[SAM](https://huggingface.co/facebook/sam-vit-base).
