#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build per-character contact sheets from manifest.json.

Usage (from the image-maker repo root):
    .\\.venv\\Scripts\\python.exe skills\\adventure-scene-cards\\scripts\\make_previews.py --root <OUT>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[3]


def _image_path(item: dict) -> Path | None:
    if item.get("absolute"):
        p = Path(item["absolute"])
        if p.exists():
            return p
    f = item.get("file")
    if not f:
        return None
    p = Path(f)
    if not p.is_absolute():
        p = REPO / p
    return p if p.exists() else None


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Make per-character contact sheets")
    parser.add_argument("--root", required=True, type=Path, help="output root with manifest.json")
    parser.add_argument("--thumb-width", type=int, default=240)
    parser.add_argument("--thumb-height", type=int, default=360)
    args = parser.parse_args(argv)

    root_abs = args.root if args.root.is_absolute() else (REPO / args.root)
    root_abs = root_abs.resolve()
    manifest_path = root_abs / "manifest.json"
    if not manifest_path.exists():
        print("manifest.json not found; run build_manifest.py first", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    items = manifest.get("items", [])
    out_dir = root_abs / "_preview"
    out_dir.mkdir(exist_ok=True)

    # preserve order of characters and scenes as they appear in manifest
    char_order = list(dict.fromkeys(it["character"] for it in items))
    tw, th = args.thumb_width, args.thumb_height
    for cid in char_order:
        citems = [it for it in items if it["character"] == cid]
        scene_order = list(dict.fromkeys(it["scene"] for it in citems))
        rows = [[it for it in citems if it["scene"] == sid] for sid in scene_order]
        cols = max((len(r) for r in rows), default=0)
        if cols == 0:
            continue
        sheet = Image.new("RGB", (cols * tw, len(rows) * th), (18, 14, 24))
        draw = ImageDraw.Draw(sheet)
        for r, row in enumerate(rows):
            for c, it in enumerate(row):
                x, y = c * tw, r * th
                p = _image_path(it)
                if p is not None:
                    try:
                        im = Image.open(p).convert("RGB")
                        im.thumbnail((tw, th - 16))
                        sheet.paste(im, (x + (tw - im.width) // 2, y + 16 + (th - 16 - im.height) // 2))
                    except Exception:
                        p = None
                sid_short = it["scene"].split("-")[0]
                label = f"{sid_short} {it['monster']} {it['state']}"
                if p is None:
                    label = "MISSING " + label
                    draw.rectangle([x + 4, y + 20, x + tw - 4, y + th - 4], fill=(50, 20, 20))
                draw.rectangle([x, y, x + tw, y + 14], fill=(0, 0, 0))
                draw.text((x + 3, y + 1), label[:40], fill=(255, 255, 255))
        out = out_dir / f"{cid}.jpg"
        sheet.save(out, quality=86)
        print(out, len(citems))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
