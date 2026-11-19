# -*- coding: utf-8 -*-
"""把 Gemini 局部重绘的脚贴回 31_magic_throw.png。

- 局部框 FOOT_BOX 与 tools/gemini_edit_31_footfix.py 用的裁剪一致（320,1530)-(840,1990)，放大 2x 送入重绘。
- 重绘结果缩放回 2x 尺寸，再缩放 0.5 → 与原局部 1:1。
- v1 = 椭圆羽化蒙版（只贴脚踝以下）贴回
- v2 = 整块局部贴回（羽化外边界）
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SRC = Path(r"D:\workspace\素材\少女和狗狗\vol2\成品\31_magic_throw.png")
CROP_FOOT = Path(r"D:\code\image-maker\data\tmp_31_study\crop_foot.png")
GEN = Path(sys.argv[1])
OUT_DIR = Path(r"D:\workspace\素材\少女和狗狗\vol2\过程\49_gemini修脚31")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FOOT_BOX = (320, 1530, 840, 1990)          # 原图坐标 520x460
SCALE = 2                                     # 局部放大倍数


def main():
    dx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    dy = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tag = sys.argv[4] if len(sys.argv) > 4 else "v1"
    base = Image.open(SRC).convert("RGB")
    crop = Image.open(CROP_FOOT).convert("RGB")            # 1040x920
    gen = Image.open(GEN).convert("RGB").resize(crop.size, Image.LANCZOS)
    w, h = crop.size
    x0, y0, x1, y1 = FOOT_BOX

    # v1：椭圆羽化蒙版，只覆盖脚与脚踝下段
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    cx, cy, rx, ry = int(w * 0.56), int(h * 0.70), int(w * 0.40), int(h * 0.30)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(46))

    v1 = base.copy()
    patch = gen.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    small_mask = mask.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    v1.paste(patch, (x0 + dx, y0 + dy), small_mask)
    p1 = OUT_DIR / ("31_foot_local_%s_椭圆贴回.png" % tag)
    v1.save(p1)

    # v2：整块局部贴回，外侧 40px 羽化
    mask2 = Image.new("L", (w, h), 255)
    d2 = ImageDraw.Draw(mask2)
    d2.rectangle([40, 40, w - 41, h - 41], fill=255)
    border = Image.new("L", (w, h), 0)
    db = ImageDraw.Draw(border)
    db.rectangle([0, 0, w - 1, h - 1], fill=255)
    edge = Image.eval(border, lambda v: 255 - v)
    mask2 = edge.filter(ImageFilter.GaussianBlur(20)).point(lambda v: 255 - v)
    v2 = base.copy()
    v2.paste(patch, (x0 + dx, y0 + dy), mask2.resize((x1 - x0, y1 - y0), Image.LANCZOS))
    p2 = OUT_DIR / ("31_foot_local_%s_整块贴回.png" % tag)
    v2.save(p2)

    print("v1", p1, v1.size)
    print("v2", p2, v2.size)


if __name__ == "__main__":
    main()
