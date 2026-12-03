"""Route comparison sheet with per-row heights (no blank bands)."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16)

ROUND1 = [
    ("① a-native 原生双参考", ROOT / "style-routing-a-native.png"),
    ("② b-base-only 画风图只进 Qwen", ROOT / "style-routing-b-base-only.png"),
    ("③ d-refmod", ROOT / "style-routing-d-refmod.png"),
    ("④ c-vision-only 两图都不进 VAE", ROOT / "style-routing-c-vision-only.png"),
]
CURRENT = [
    ("① h94（当前最好）", ROOT / "style-routing-h94-vertical-eye_00001_.png"),
    ("② h106 路线②", ROOT / "style-routing-h106-route2-hi_00001_.png"),
    ("③ h107 路线③", ROOT / "style-routing-h107-route3-hi_00001_.png"),
]
EYE_BOX = (560, 600, 1460, 1090)
HEAD_BOX = (340, 0, 1620, 1520)


def box_for(im, box):
    if im.width == 1664 or not box:
        return box
    sx, sy = im.width / 1664, im.height / 2496
    return (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy))


def tiles(items, box, w):
    out = []
    for label, path in items:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im = im.crop(box_for(im, box)) if box else im
            h = round(im.height * w / im.width)
            out.append((label, im.resize((w, h), Image.LANCZOS)))
    return out


def diff_tile(w, h):
    with Image.open(CURRENT[0][1]) as a, Image.open(CURRENT[1][1]) as b:
        A = np.asarray(a.convert("RGB").crop(box_for(a, EYE_BOX)), dtype=np.int16)
        B = np.asarray(b.convert("RGB").crop(box_for(b, EYE_BOX)), dtype=np.int16)
        d = np.clip(np.abs(A - B).astype(np.float32) * 8, 0, 255).astype(np.uint8)
        im = Image.fromarray(d).resize((w, h), Image.LANCZOS)
        return ("② − ① 差异 ×8", im)


def build(out, rows, cols, w):
    height = sum(max(t.height for _, t in row) + 30 for row in rows) + 10
    canvas = Image.new("RGB", (cols * (w + 8) + 8, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    y = 8
    for row in rows:
        rowh = max(t.height for _, t in row)
        for c, (label, t) in enumerate(row):
            x = 8 + c * (w + 8)
            canvas.paste(t, (x, y + 24))
            draw.text((x + 2, y + 2), label, fill=(10, 10, 10), font=FONT)
        y += rowh + 30
    canvas.save(ROOT / out, quality=95)
    print("wrote", out, canvas.size)


def main():
    r1_full = tiles(ROUND1, None, 300)
    r1_eye = tiles(ROUND1, EYE_BOX, 300)
    cur_full = tiles(CURRENT, None, 300)
    eh = cur_full[0][1].height
    cur_full.append(diff_tile(300, eh))
    cur_head = tiles(CURRENT, HEAD_BOX, 300)
    cur_head.append(("", Image.new("RGB", (300, cur_head[0][1].height), (250, 250, 250))))
    build("sheet-routes.jpg", [r1_full, r1_eye, cur_full, cur_head], 4, 300)


if __name__ == "__main__":
    main()
