"""Composite the masked region of an edited image onto a base image (feathered).

This is the practical replacement for model-side inpaint on MiniMax H3 (which has
no mask channel: its sampler expects a (video, audio) latent pair). Outside the
mask the output stays pixel-identical to the base; inside it comes from the edit.

Rule of thumb: base supplies position, edit supplies texture. Pick the edit whose
composition sits closest to the base, or the patch will misalign.

Usage:
  python composite.py --base BASE.png --edit EDIT.png --mask MASK.png --out OUT.png --feather 12
"""
import argparse
from pathlib import Path
from PIL import Image, ImageFilter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--edit", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--feather", type=float, default=12.0)
    ap.add_argument("--grow", type=int, default=0)
    a = ap.parse_args()

    base = Image.open(a.base).convert("RGB")
    edit = Image.open(a.edit).convert("RGB")
    mask = Image.open(a.mask).convert("L")
    if edit.size != base.size:
        edit = edit.resize(base.size, Image.LANCZOS)
    if mask.size != base.size:
        mask = mask.resize(base.size, Image.LANCZOS)
    if a.grow:
        mask = mask.filter(ImageFilter.MaxFilter(a.grow * 2 + 1))
    if a.feather:
        mask = mask.filter(ImageFilter.GaussianBlur(a.feather))

    out = Image.composite(edit, base, mask)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(a.out)
    hist = mask.histogram()
    print(f"{a.out} {out.size} soft_area={sum(hist[128:]) / (base.size[0] * base.size[1]):.2%}")


if __name__ == "__main__":
    main()
