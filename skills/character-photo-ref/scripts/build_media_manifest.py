#!/usr/bin/env python3
"""为已下载的 X（推特）媒体生成逐图清单与图像级联系表。

用法：
  python skills/character-photo-ref/scripts/build_media_manifest.py --workdir data/20261226/i2yqni-x --slug i2yqni

读取 <workdir>/<slug>_x_posts.json 与 <workdir>/media/{tweet_id}_{i}.jpg（原图），
输出：
  <workdir>/<slug>_media_manifest.json  逐图来源、尺寸、SHA-256、推文日期与文本
  <workdir>/contact-sheets-media/sheet_01.jpg ...  6×6 图像级联系表（编号与列表顺序一致）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

from contact_sheets import build_sheets


def image_info(path: Path) -> dict:
    try:
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        w = h = None
    return {
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "width": w,
        "height": h,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--sheets-dir", default="")
    args = ap.parse_args()

    work = Path(args.workdir)
    posts = json.loads((work / f"{args.slug}_x_posts.json").read_text(encoding="utf-8"))
    media_dir = work / "media"
    sheets_dir = Path(args.sheets_dir) if args.sheets_dir else work / "contact-sheets-media"

    items = []
    sheet_files = []
    missing = []
    idx = 0
    for t in posts:
        if t.get("is_retweet") or not t.get("media"):
            continue
        for i, m in enumerate(t.get("media") or []):
            ext = "mp4" if m.get("type") == "video" else "jpg"
            p = media_dir / f"{t['id']}_{i}.{ext}"
            if not p.exists():
                missing.append(str(p))
                continue
            entry = {
                "index": idx,
                "tweet_id": t.get("id"),
                "media_index": i,
                "type": m.get("type"),
                "file": str(p.relative_to(work)).replace("\\", "/"),
                "media_url": m.get("url"),
                "tweet_url": t.get("tweet_url"),
                "screen_name": t.get("screen_name"),
                "created_at": t.get("created_at"),
                "text": t.get("text"),
                "is_reply": t.get("is_reply"),
            }
            if ext == "jpg":
                entry.update(image_info(p))
                sheet_files.append((idx, p, f"{idx:03d} {str(t.get('id'))[-6:]}-{i}"))
            items.append(entry)
            idx += 1

    manifest = {
        "source": "x.com",
        "slug": args.slug,
        "post_count": len({it["tweet_id"] for it in items}),
        "media_count": len(items),
        "missing": missing,
        "items": items,
    }
    out = work / f"{args.slug}_media_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"manifest: {len(items)} media in {len({it['tweet_id'] for it in items})} posts -> {out}")
    if missing:
        print(f"missing {len(missing)} files, e.g. {missing[:3]}", file=sys.stderr)
    build_sheets(sheet_files, sheets_dir, cols=6, rows=6, cw=195, ch=320)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
