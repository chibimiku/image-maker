#!/usr/bin/env python3
"""从抓取结果生成缩略图联系表，便于人工挑图（每帖一张代表图）。

用法（微博）：
  python skills/character-photo-ref/scripts/contact_sheets.py --source weibo --slug shika --workdir cache/temp
用法（推特）：
  python skills/character-photo-ref/scripts/contact_sheets.py --source twitter --slug shika --workdir cache/temp

输出：
  <workdir>/<slug>_thumbs/        缩略图缓存
  <workdir>/<slug>_cands.json     候选列表（index -> 帖子信息，供 download_selected.py 使用）
  data/<date>/<slug>-contact/     联系表 sheet_01.jpg ...（6x6 缩略图+badge 编号）
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageDraw

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
HDRS = {"User-Agent": UA, "Referer": "https://weibo.com/"}


def fetch_weibo_thumb(fn: Path, pid: str) -> bool:
    if fn.exists() and fn.stat().st_size > 800:
        return True
    for host in ("wx1", "wx2", "wx3", "wx4"):
        try:
            r = requests.get(f"https://{host}.sinaimg.cn/mw690/{pid}.jpg", headers=HDRS, timeout=25)
            if r.status_code == 200 and len(r.content) > 800:
                fn.write_bytes(r.content)
                return True
        except Exception:
            pass
    return False


def fetch_twitter_thumb(fn: Path, url: str, proxy: str | None) -> bool:
    if fn.exists() and fn.stat().st_size > 800:
        return True
    proxies = {"http": proxy, "https": proxy} if proxy else None
    try:
        u = url + (("&" if "?" in url else "?") + "name=small")
        r = requests.get(u, headers={"User-Agent": UA}, proxies=proxies, timeout=30)
        if r.status_code == 200 and len(r.content) > 800:
            fn.write_bytes(r.content)
            return True
    except Exception:
        pass
    return False


def build_sheets(files, out_dir: Path, cols=6, rows=6, cw=195, ch=320):
    per = cols * rows
    out_dir.mkdir(parents=True, exist_ok=True)
    for si in range(0, len(files), per):
        chunk = files[si:si + per]
        sheet = Image.new("RGB", (cols * cw, rows * ch), (245, 245, 245))
        d = ImageDraw.Draw(sheet)
        for k, (idx, f, label) in enumerate(chunk):
            try:
                im = Image.open(f).convert("RGB")
                im.thumbnail((cw - 4, ch - 24))
                sheet.paste(im, ((k % cols) * cw + (cw - im.width) // 2, (k // cols) * ch + 18))
            except Exception:
                pass
            d.text(((k % cols) * cw + 2, (k // cols) * ch + 2), label, fill=(0, 0, 0))
        p = out_dir / f"sheet_{si // per + 1:02d}.jpg"
        sheet.save(p, quality=80)
        print("sheet", p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["weibo", "twitter"], required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--workdir", default="cache/temp")
    ap.add_argument("--sheets-dir", default="")
    ap.add_argument("--proxy", default="http://127.0.0.1:7897")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--rows", type=int, default=6)
    args = ap.parse_args()

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    thumb_dir = work / f"{args.slug}_thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.date.today().strftime("%Y%m%d")
    sheets_dir = Path(args.sheets_dir) if args.sheets_dir else Path(f"data/{date}/{args.slug}-contact")

    if args.source == "weibo":
        posts = json.load(open(work / f"{args.slug}_posts.json", encoding="utf-8"))
        cands = []
        tasks = []
        for p in posts:
            if p.get("retweet") or not p.get("pic_ids") or p.get("video"):
                continue
            idx = len(cands)
            fn = thumb_dir / f"{idx:03d}.jpg"
            cands.append({
                "index": idx, "mblogid": p.get("mblogid"), "mid": p.get("mid"),
                "created_at": p.get("created_at"), "text": p.get("text"),
                "pics": p.get("pics"), "pic_ids": p.get("pic_ids") or [],
                "post_url": p.get("post_url"),
            })
            tasks.append((fn, p["pic_ids"][0]))
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda t: fetch_weibo_thumb(*t), tasks))
        files = [(c["index"], thumb_dir / f"{c['index']:03d}.jpg",
                  f"{c['index']} {c['mblogid']} {(c['created_at'] or '')[4:10]}")
                 for c in cands if (thumb_dir / f"{c['index']:03d}.jpg").exists()]
        (work / f"{args.slug}_cands.json").write_text(json.dumps(cands, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        posts = json.load(open(work / f"{args.slug}_x_posts.json", encoding="utf-8"))
        cands = []
        tasks = []
        for p in posts:
            media = p.get("media") or []
            if p.get("is_retweet") or not media:
                continue
            idx = len(cands)
            fn = thumb_dir / f"x_{idx:03d}.jpg"
            cands.append({
                "index": idx, "id": p.get("id"), "created_at": p.get("created_at"),
                "text": p.get("text"), "media": media, "tweet_url": p.get("tweet_url"),
            })
            tasks.append((fn, media[0]["url"]))
        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(lambda t: fetch_twitter_thumb(t[0], t[1], args.proxy), tasks))
        files = [(c["index"], thumb_dir / f"x_{c['index']:03d}.jpg",
                  f"{c['index']} {c['id']} {(c['created_at'] or '')[4:16]}")
                 for c in cands if (thumb_dir / f"x_{c['index']:03d}.jpg").exists()]
        (work / f"{args.slug}_cands.json").write_text(json.dumps(cands, ensure_ascii=False, indent=1), encoding="utf-8")

    print("candidates:", len(cands))
    build_sheets(files, sheets_dir, args.cols, args.rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
