"""Compile report/report.typ to results/report.pdf (Typst, via the `typst` Python package).

    python -m emparticles.report report/report.typ results/report.pdf

The .typ file reads results/results.json and figures/*.png itself, so every number and figure in
the PDF comes from the latest run.
"""
import sys
from pathlib import Path

import typst
from PIL import Image, ImageDraw, ImageFont

LOGO = Path("slides/ucf_logo.png")


def placeholder_logo():
    """The slides expect the real UCF logo at slides/ucf_logo.png; without it, draw a labelled stand-in."""
    img = Image.new("RGB", (600, 200), "#000000")
    font = ImageFont.load_default(size=34)
    ImageDraw.Draw(img).text((30, 70), "UCF LOGO PLACEHOLDER", fill="#FFC904", font=font)
    img.save(LOGO)
    print(f"report: {LOGO} missing, wrote a placeholder")


def main(src: str, out: str):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    if src.startswith("slides/") and not LOGO.exists():
        placeholder_logo()
    typst.compile(src, output=out, root=".")
    print(f"report: wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
