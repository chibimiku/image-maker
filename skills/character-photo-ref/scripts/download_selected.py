#!/usr/bin/env python3
"""按联系表选中的 index 批量下载原图（微博 / 推特）。

用法：
  python skills/character-photo-ref/scripts/download_selected.py --source weibo --slug shika --indices 0,1,4 --out data/20261223/shika-50 --workdir cache/temp
  python skills/character-photo-ref/scripts/download_selected.py --source twitter --slug shika --indices 0,2,5 --out data/20261223/shika-x-50 --workdir cache/temp --proxy http://127.0.0.1:7897

输出：<out>/NNN_<id>.jpg 与 <out>/manifest.json（按 index 升序）。
"""
from __future__ import annotations

import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


def weibo_large_url(info: dict, pid: str) -> str:
    url = (info.get("largest") or {}).get("url") or (info.get("large") or {}).get("url")
    if not url:
        url = f"https://wx1.sinaimg.cn/large/{pid}.jpg"
    return url.replace("/orj960/", "/large/").replace("/orj1080/", "/large/").replace("/mw2000/", "/large/")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["weibo", "twitter"], required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--indices", required=True, help="逗号分隔的联系表编号")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="cache/temp")
    ap.add_argument("--proxy", default="http://127.0.0.1:7897")
    args = ap.parse_args()

    work = Path(args.workdir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cands = json.load(open(work / f"{args.slug}_cands.json", encoding="utf-8"))
    indices = [int(x) for x in args.indices.split(",") if x.strip() != ""]
    HDRS = {"User-Agent": UA, "Referer": "https://weibo.com/"}

    picks = []
    if args.source == "weibo":
        details = json.load(open(work / f"{args.slug}_details.json", encoding="utf-8"))
        for idx in indices:
            p = cands[idx]
            j = details.get(p["mid"]) or {}
            pid = p["pic_ids"][0]
            url = weibo_large_url((j.get("pic_infos") or {}).get(pid, {}), pid)
            picks.append((idx, p, pid, url, j.get("text_raw") or p.get("text") or ""))
        def fetch(item):
            idx, p, pid, url, text = item
            fn = out / f"{idx:03d}_{p['mblogid']}.jpg"
            if fn.exists() and fn.stat().st_size > 5000:
                return idx, fn, True
            for _ in range(2):
                try:
                    r = requests.get(url, headers=HDRS, timeout=40)
                    if r.status_code == 200 and len(r.content) > 2000:
                        fn.write_bytes(r.content)
                        return idx, fn, True
                except Exception:
                    time.sleep(0.3)
            return idx, fn, False
    else:
        proxies = {"http": args.proxy, "https": args.proxy}
        for idx in indices:
            p = cands[idx]
            media = p.get("media") or []
            if not media:
                continue
            m = media[0]
            url = m["url"]
            if m.get("type") == "photo":
                url = url + (("&" if "?" in url else "?") + "name=orig")
            picks.append((idx, p, m.get("type"), url, p.get("text") or ""))
        def fetch(item):
            idx, p, mtype, url, text = item
            fn = out / f"{idx:03d}_{p['id']}.{'mp4' if mtype == 'video' else 'jpg'}"
            if fn.exists() and fn.stat().st_size > 5000:
                return idx, fn, True
            for _ in range(2):
                try:
                    r = requests.get(url, headers={"User-Agent": UA}, proxies=proxies, timeout=60)
                    if r.status_code == 200 and len(r.content) > 2000:
                        fn.write_bytes(r.content)
                        return idx, fn, True
                except Exception:
                    time.sleep(0.4)
            return idx, fn, False

    manifest = []
    ok = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch, picks):
            idx, fn, good = res
            if not good:
                print("FAIL", idx, fn.name)
                continue
            ok += 1
            dims = None
            try:
                dims = list(Image.open(fn).size)
            except Exception:
                pass
            p = cands[idx]
            common = {"index": idx, "file": fn.name, "created_at": p.get("created_at"),
                      "text": (p.get("text") or "")[:200], "size": dims}
            if args.source == "weibo":
                item = dict(common, mblogid=p.get("mblogid"), mid=p.get("mid"),
                            pid=p["pic_ids"][0], post_url=p.get("post_url"),
                            url=next((u for i, pp, pid, u, t in picks if i == idx), ""))
            else:
                media = p.get("media") or [{}]
                item = dict(common, id=p.get("id"), tweet_url=p.get("tweet_url"),
                            media=media[0] if media else {}, url=(media[0] or {}).get("url", ""))
            manifest.append(item)
    manifest.sort(key=lambda m: m["index"])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"downloaded {ok}/{len(picks)} -> {out} (manifest: {out / 'manifest.json'})")
    return 0 if ok == len(picks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
