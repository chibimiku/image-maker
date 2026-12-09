"""Crop the region of interest (default: lap/hip area) and upscale it for close review.

The whole point of this script: full-size thumbnails hide extra limbs, sliding
panties and misplaced props. Always review crops before accepting a render.

Usage:
  python crop_lap.py a.png b.png            # default centre-left lap window
  python crop_lap.py a.png --box 0.30 0.35 0.70 0.80   # custom normalised box
  python crop_lap.py a.png --scale 3 --outdir crops
"""
import argparse
from pathlib import Path
from PIL import Image

DEFAULT_BOX = (0.31, 0.33, 0.66, 0.78)   # normalised: x0, y0, x1, y1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--box", nargs=4, type=float, default=list(DEFAULT_BOX))
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--outdir")
    a = ap.parse_args()

    for name in a.images:
        p = Path(name)
        out_dir = Path(a.outdir) if a.outdir else (p.parent / "crops")
        out_dir.mkdir(parents=True, exist_ok=True)
        im = Image.open(p).convert("RGB")
        w, h = im.size
        box = (int(a.box[0] * w), int(a.box[1] * h), int(a.box[2] * w), int(a.box[3] * h))
        crop = im.crop(box)
        crop = crop.resize((crop.width * a.scale, crop.height * a.scale), Image.LANCZOS)
        dst = out_dir / (p.stem + "-crop.png")
        crop.save(dst)
        print(dst, crop.size)


if __name__ == "__main__":
    main()
