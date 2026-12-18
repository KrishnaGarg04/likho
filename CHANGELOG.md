# Changelog

## 0.1.1 (Dec 2026)

- **Fix:** a mask painted in several separate strokes (for example one per line of old lettering) is now
  treated as one surface. Before, only the largest stroke was used, so the other lines of fake text stayed.
  Tiny stray specks (under 5% of the largest stroke) are still ignored.
- **Demo:** [Hugging Face Space](https://huggingface.co/spaces/KrishnaGarg04/likho) (runs on free ZeroGPU
  hardware; SSR turned off so the page renders).

## 0.1.0 (Dec 2026): first release

Correct Hindi (Devanagari) text in AI-generated images.

- **Shaping:** HarfBuzz shaping through Pillow/Raqm, so conjuncts (क्ष, ज्ञ, श्र), reph and vowel signs come out right;
  4 bundled OFL fonts; fit-to-box; 1–3 line layout for tall surfaces.
- **Text area:** from your mask, or found automatically with Grounding DINO + SAM (tries several words, prefers
  wide surfaces high in the frame, falls back to the detector box when SAM's mask is unusable).
- **Placement:** repaints fake lettering off the surface first; perspective warp, contrasting ink, the surface's
  own lighting and grain. On a whole poster or banner it keeps the design and paints a soft panel behind the text.
- **Blending:** SDXL ControlNet inpainting (small canny ControlNet, fp16 VAE) over the text only.
- **OCR check:** IndicPhotoOCR with the script fixed to Hindi; retries at lower blend strength, and falls back to
  the unblended placement, so spelling is never wrong.
- **Runs on a free Colab T4** (about 10 GB GPU memory). CLI: `likho shape`, `likho place`, `likho render`.
- **Benchmark:** 20 Hindi prompts. OCR exact match: SDXL alone 0%, likho 95% (19/20); the one miss is beyond the
  OCR's own ceiling on clean text.
