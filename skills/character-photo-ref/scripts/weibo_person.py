#!/usr/bin/env python3
"""Weibo 人物相册抓取：解析用户名、抓图片墙、抓帖子详情。

用法：
  python skills/character-photo-ref/scripts/weibo_person.py resolve --name "Shika小鹿鹿"
  python skills/character-photo-ref/scripts/weibo_person.py fetch --uid 5259369874 --slug shika --out cache/temp
  python skills/character-photo-ref/scripts/weibo_person.py fetch --uid 5259369874 --slug shika --out cache/temp --max-pages 80

输出（out 目录下）：
  <slug>_profile.json   用户资料
  <slug>_wall.json      图片墙原始条目 {pid: item}
  <slug>_details.json   每帖详情 {mid: status_json}
  <slug>_posts.json     精简帖子列表（供 contact_sheets.py 使用）

说明：使用微博访客 Cookie 流程（passport.weibo.com/visitor），无需登录；相册图片墙通常只覆盖最近
约 1–2 年，如需更早作品请用关键词搜索或相册分类容器。post_url 以实际用户 UID 生成。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
BASE_HDRS = {
    "User-Agent": UA,
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://weibo.com/",
}


def visitor_session(timeout: int = 20) -> requests.Session:
    s = requests.Session()
    s.headers.update(BASE_HDRS)
    try:
        r = s.post(
            "https://passport.weibo.com/visitor/genvisitor",
            data={"cb": "gen_callback", "fp": "{}", "su": "", "ver": "2"},
            headers={"Referer": "https://weibo.com/"},
            timeout=timeout,
        )
        tid = re.search(r'"tid":"([^"]+)"', r.text).group(1)
        params = {
            "a": "incarnate", "t": tid, "w": "2", "c": "095", "gc": "",
            "cb": "cross_domain", "from": "weibo", "_rand": str(time.time()),
        }
        s.get("https://passport.weibo.com/visitor/visitor", params=params,
              headers={"Referer": "https://weibo.com/"}, timeout=timeout)
    except Exception as e:  # 访客接口偶发失败时仍尝试已获取的 Cookie
        print(f"warn: visitor flow failed: {e}", file=sys.stderr)
    return s


def resolve(s: requests.Session, name: str, timeout: int = 20) -> list[dict]:
    j = s.get("https://weibo.com/ajax/side/search", params={"q": name}, timeout=timeout).json()
    users = (j.get("data") or {}).get("users") or []
    out = []
    for u in users:
        out.append({
            "uid": str(u.get("idstr") or u.get("id") or ""),
            "screen_name": u.get("screen_name") or "",
            "followers": u.get("followers_count"),
            "description": u.get("description") or "",
            "verified_reason": u.get("verified_reason") or "",
        })
    return out


def fetch_all(uid: str, slug: str, out_dir: str, max_pages: int = 60,
              max_details: int = 1500, sleep: float = 0.15) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = visitor_session()

    profile = s.get("https://weibo.com/ajax/profile/info", params={"uid": uid}, timeout=20).json()
    (out / f"{slug}_profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding="utf-8")

    wall_path = out / f"{slug}_wall.json"
    all_items: dict = json.loads(wall_path.read_text(encoding="utf-8")) if wall_path.exists() else {}
    since_id = "0"
    quiet = 0
    for page in range(max_pages):
        u = f"https://weibo.com/ajax/profile/getImageWall?uid={uid}&sinceid={since_id}&count=100&has_album=true"
        try:
            j = s.get(u, timeout=25).json()
        except Exception as e:
            print(f"wall page {page} ERR: {e}", file=sys.stderr)
            break
        d = j.get("data") or {}
        lst = d.get("list") or []
        if not lst:
            break
        new = 0
        for it in lst:
            pid = it.get("pid")
            if pid and pid not in all_items:
                all_items[pid] = it
                new += 1
        nxt = d.get("since_id") or ""
        print(f"wall page {page}: {len(lst)} items, new={new}, total={len(all_items)}", flush=True)
        if new == 0:
            quiet += 1
            if quiet >= 3:
                break
        else:
            quiet = 0
        if not nxt or nxt == since_id:
            break
        since_id = nxt
        time.sleep(sleep)
    wall_path.write_text(json.dumps(all_items, ensure_ascii=False), encoding="utf-8")

    mids: dict = {}
    for pid, it in all_items.items():
        mids.setdefault(it.get("mid"), []).append(pid)
    mid_order = [m for m in mids if m]
    det_path = out / f"{slug}_details.json"
    details: dict = json.loads(det_path.read_text(encoding="utf-8")) if det_path.exists() else {}
    todo = [m for m in mid_order if m not in details or not isinstance(details.get(m), dict)
            or details[m].get("error")][:max_details]
    print(f"{slug}: mids={len(mid_order)} todo={len(todo)}", flush=True)

    if todo:
        cookies = s.cookies.get_dict()
        headers = dict(s.headers)

        def fetch_one(mid: str):
            ss = requests.Session()
            ss.headers.update(headers)
            ss.cookies.update(cookies)
            for _ in range(2):
                try:
                    jj = ss.get("https://weibo.com/ajax/statuses/show",
                                params={"id": mid, "locale": "zh-CN"}, timeout=20).json()
                    if isinstance(jj, dict) and jj.get("id"):
                        return mid, jj
                except Exception:
                    time.sleep(0.4)
            return mid, {"error": "failed"}

        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, (mid, jj) in enumerate(ex.map(fetch_one, todo)):
                details[mid] = jj
                if (i + 1) % 100 == 0:
                    print(f"{slug} details {i + 1}/{len(todo)}", flush=True)
        det_path.write_text(json.dumps(details, ensure_ascii=False), encoding="utf-8")

    # 精简帖子列表，供联系表和筛选使用
    posts = []
    for mid, j in details.items():
        if not isinstance(j, dict) or not j.get("id"):
            continue
        posts.append({
            "mid": mid,
            "mblogid": j.get("mblogid"),
            "created_at": j.get("created_at"),
            "text": (j.get("text_raw") or "").replace("\n", " "),
            "pics": len(j.get("pic_ids") or []),
            "pic_ids": j.get("pic_ids") or [],
            "retweet": bool(j.get("retweeted_status")),
            "video": bool((j.get("page_info") or {}).get("type") == "11"),
            "post_url": f"https://weibo.com/{uid}/{j.get('mblogid')}",
        })
    posts.sort(key=lambda p: p.get("created_at") or "", reverse=True)
    (out / f"{slug}_posts.json").write_text(json.dumps(posts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done: wall={len(all_items)} posts={len(posts)} -> {out}")
    return {"wall": len(all_items), "posts": len(posts)}


def main() -> int:
    ap = argparse.ArgumentParser(description="微博人物相册抓取")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_res = sub.add_parser("resolve", help="按昵称搜索用户 UID")
    p_res.add_argument("--name", required=True)

    p_fetch = sub.add_parser("fetch", help="抓取相册与帖子详情")
    p_fetch.add_argument("--uid", required=True)
    p_fetch.add_argument("--slug", required=True)
    p_fetch.add_argument("--out", default="cache/temp")
    p_fetch.add_argument("--max-pages", type=int, default=60)
    p_fetch.add_argument("--max-details", type=int, default=1500)

    args = ap.parse_args()
    if args.cmd == "resolve":
        s = visitor_session()
        for u in resolve(s, args.name):
            print(json.dumps(u, ensure_ascii=False))
        return 0

    fetch_all(args.uid, args.slug, args.out, args.max_pages, args.max_details)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
