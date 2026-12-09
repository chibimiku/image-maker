"""Build a black/white inpaint-style mask (white = repaint) as an ellipse.

Mask size matches the base image, so it can be fed straight to composite.py.
Keep coverage between 2% and 6%: too big and the seam shows, too small and
nothing changes.

Usage:
  python make_mask.py BASE.png MASK.png --cx 0.475 --cy 0.555 --rx 0.075 --ry 0.090
"""
import argparse
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--cx", type=float, default=0.5)
    ap.add_argument("--cy", type=float, default=0.55)
    ap.add_argument("--rx", type=float, default=0.08)
    ap.add_argument("--ry", type=float, default=0.10)
    ap.add_argument("--preview", help="write a red overlay preview to this path")
    a = ap.parse_args()

    with Image.open(a.image) as im:
        w, h = im.size
        base = im.convert("RGB")
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    box = [int((a.cx - a.rx) * w), int((a.cy - a.ry) * h),
           int((a.cx + a.rx) * w), int((a.cy + a.ry) * h)]
    d.ellipse(box, fill=255)
    mask.convert("RGB").save(a.out)

    hist = mask.histogram()
    covered = sum(hist[128:]) / (w * h)
    print(f"{a.out} {w}x{h} box={box} covered={covered:.3%}")

    if a.preview:
        red = Image.new("RGB", (w, h), (255, 0, 0))
        Image.composite(red, base, mask.point(lambda v: 110 if v else 0)).save(a.preview)
        print(f"preview {a.preview}")


if __name__ == "__main__":
    main()
