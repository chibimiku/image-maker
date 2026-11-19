#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""31_magic_throw 的脚部姿态修复：把"直筒靴插地"改成单膝跪地的前腿（膝折角 + 脚踩前方）。

走 image-maker 的 Gemini 图片编辑通道（modules.others.api_backend.generate_image_aigc2d，
= app.py「图片编辑」同一后端），单附件、2K、比例跟随输入、face_quality_boost=False。

用法：
    python tools\gemini_edit_31_footfix.py --prompt-file <txt> --prefix 31_footfix_a --subdir vol2_31_footfix
"""
import argparse
import sys
from pathlib import Path

IMAGE_MAKER = Path(r"D:\code\image-maker")
sys.path.insert(0, str(IMAGE_MAKER))

from modules.others.api_backend import generate_image_aigc2d, get_api_config  # noqa: E402

SRC = r"D:\workspace\素材\少女和狗狗\vol2\成品\31_magic_throw.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=SRC)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--subdir", default="vol2_31_footfix")
    ap.add_argument("--prefix", default="31_footfix_a")
    ap.add_argument("--model", default=None)
    ap.add_argument("--resolution", default="2K", choices=["1K", "2K", "4K"])
    ap.add_argument("--aspect", default="auto")
    a = ap.parse_args()

    prompt = Path(a.prompt_file).read_text(encoding="utf-8").strip()
    cfg = get_api_config(api_type="aigc2d")
    model = a.model or cfg.get("model")
    print("model=%s res=%s aspect=%s prompt_chars=%d" % (model, a.resolution, a.aspect, len(prompt)))

    files = generate_image_aigc2d(
        prompt=prompt,
        image_paths=[a.image],
        model=model,
        aspect_ratio=a.aspect,
        resolution=a.resolution,
        api_type="aigc2d",
        save_sub_dir=a.subdir,
        file_prefix=a.prefix,
        face_quality_boost=False,
    )
    for f in files or []:
        print("SAVED", f)
    return 0 if files else 1


if __name__ == "__main__":
    raise SystemExit(main())
