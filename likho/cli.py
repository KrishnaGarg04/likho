"""Command line.

  likho shape  "शर्मा जनरल स्टोर" -o text.png                       # text only (CPU)
  likho place  "शर्मा जनरल स्टोर" --image shop.png --mask board.png -o out.png   # onto your image (CPU)
  likho render "शर्मा जनरल स्टोर" --prompt "a kirana shop at dusk with a signboard" -o out.png  # full (GPU)
"""

from __future__ import annotations

import argparse
import sys

from PIL import Image

from .fonts import FONTS


def _color(s: str | None, n: int):
    return tuple(int(c) for c in s.split(","))[:n] if s else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="likho", description="Correct Indic text in AI images.")
    sub = parser.add_subparsers(dest="command", required=True)
    font_help = f"one of {', '.join(FONTS)} or a font file path"

    shape = sub.add_parser("shape", help="render correctly shaped text to a transparent PNG")
    shape.add_argument("text")
    shape.add_argument("-o", "--output", default="text.png")
    shape.add_argument("--font", default=None, help=font_help)
    shape.add_argument("--size", type=int, default=96)
    shape.add_argument("--color", default="0,0,0,255", help="R,G,B,A")

    place = sub.add_parser("place", help="put text onto the white area of a mask in your image (no GPU)")
    place.add_argument("text")
    place.add_argument("--image", required=True)
    place.add_argument("--mask", required=True, help="white = surface for the text")
    place.add_argument("-o", "--output", default="placed.png")
    place.add_argument("--font", default=None, help=font_help)
    place.add_argument("--color", default=None, help="R,G,B (default: auto contrast)")

    render = sub.add_parser("render", help="full pipeline: generate/find, place, blend, OCR-check (GPU)")
    render.add_argument("text")
    group = render.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt", help="scene to generate")
    group.add_argument("--image", help="your own image")
    render.add_argument("--mask", default=None, help="text area mask (else auto-detected)")
    render.add_argument("--query", default="signboard", help="what to look for in auto mode")
    render.add_argument("-o", "--output", default="likho.png")
    render.add_argument("--font", default=None, help=font_help)
    render.add_argument("--seed", type=int, default=0)
    render.add_argument("--strength", type=float, default=0.35)
    render.add_argument("--no-verify", action="store_true", help="skip the OCR check")
    render.add_argument("--cpu-offload", action="store_true", help="lower GPU memory, slower")
    render.add_argument("--trust-ocr-checkpoints", action="store_true",
                        help="let IndicPhotoOCR load its pickle-format model files (from its authors' GitHub)")

    args = parser.parse_args(argv)
    if args.command == "shape":
        from .shaping import render_text

        shaped = render_text(args.text, font=args.font, size=args.size, color=_color(args.color, 4))
        shaped.image.save(args.output)
        print(f"saved {args.output} ({shaped.image.width}x{shaped.image.height})")

    elif args.command == "place":
        from .place import place_text
        from .region import find_text_area

        image = Image.open(args.image).convert("RGB")
        area = find_text_area(image, mask=Image.open(args.mask))
        placed = place_text(image, args.text, area.corners, font=args.font, color=_color(args.color, 3))
        placed.image.save(args.output)
        print(f"saved {args.output}")

    elif args.command == "render":
        from .pipeline import Pipeline

        pipe = Pipeline(font=args.font, verify=not args.no_verify, strength=args.strength,
                        cpu_offload=args.cpu_offload, trust_ocr_checkpoints=args.trust_ocr_checkpoints)
        res = pipe(args.text, prompt=args.prompt,
                   image=Image.open(args.image) if args.image else None,
                   mask=Image.open(args.mask) if args.mask else None, query=args.query, seed=args.seed)
        res.image.save(args.output)
        status = "OCR check passed" if res.passed else (
            f"best CER {res.score.cer:.2f}, OCR read {res.score.got!r}" if res.score else "not verified")
        print(f"saved {args.output} after {len(res.attempts)} attempt(s): {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
