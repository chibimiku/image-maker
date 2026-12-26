#!/usr/bin/env python3
"""X / Twitter 人物推文与图片抓取（访客 GraphQL，支持代理与登录 Cookie 可选）。

用法：
  python skills/character-photo-ref/scripts/twitter_person.py --screen-name Shika42516408 --slug shika --out cache/temp
  python skills/character-photo-ref/scripts/twitter_person.py --screen-name Shika42516408 --slug shika --out cache/temp --proxy http://127.0.0.1:7897
  python skills/character-photo-ref/scripts/twitter_person.py --screen-name xxx --slug xxx --out cache/temp --auth-token ... --ct0 ...

说明：
- 本机直连 x.com 会超时；请用 --proxy 或环境变量 IMAGE_MAKER_X_PROXY（默认 http://127.0.0.1:7897）。
- 访客模式下 X 通常只返回少量推文（TimelineTerminateTimeline），用于完整时间线需要配置登录 Cookie：
  --auth-token（auth_token cookie）与 --ct0（ct0 cookie）。Cookie 只在内存使用，不落盘、不打印。
- 也可用第三方代理 API：--api socialdata（需 SOCIALDATA_API_KEY 或 IMAGE_MAKER_SOCIALDATA_API_KEY 环境变量），
  走 SocialData 的 REST（Bearer 认证，按条计费 $0.0002/tweet，无月度订阅）。该模式不需要代理。
- twitterapi.io 已公告于 2026-12-19 永久停服，不要再接入。
- 查询 ID 可能随 X 前端更新失效；若返回 404/422，请用 --user-by-screen-name-qid / --user-tweets-qid 覆盖
  或从当前 x.com 页面 JS 重新提取（脚本输出错误信息会提示）。
- 图片保存原图 URL：pbs.twimg.com/media/...（photo），视频取最高码率 mp4。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
BEARER = ("AAAAAAAAAAAAAAAAAAAAANRILgAAAAAAnNwIzUejRCOuH5E6I8xnZz4puTs%3D1Zv7ttfk8LF81IUq16cHjhLTvJu4FA33AGWWjCpTnA")
USER_BY_SCREEN_NAME_QID = "sLVLhk0bGj3MVFEKTdax1w"  # 如失效可用 --user-by-screen-name-qid 覆盖
USER_TWEETS_QID = "E3opETHurmVJflFsUBVuUQ"  # 如失效可用 --user-tweets-qid 覆盖
SOCIALDATA_BASE = "https://api.socialdata.tools"


def make_session(proxy: str | None, auth_token: str | None = None, ct0: str | None = None):
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    proxies = {"http": proxy, "https": proxy} if proxy else None
    s.get("https://x.com/", proxies=proxies, timeout=25)
    if auth_token and ct0:
        s.cookies.set("auth_token", auth_token, domain=".x.com")
        s.cookies.set("ct0", ct0, domain=".x.com")
        csrf = ct0
        guest = None
    else:
        r = s.post("https://api.x.com/1.1/guest/activate.json",
                   headers={"Authorization": f"Bearer {BEARER}"}, proxies=proxies, timeout=25)
        r.raise_for_status()
        guest = r.json()["guest_token"]
        csrf = ct0 or "a" * 32
        s.cookies.set("ct0", csrf, domain=".x.com")
    s.headers.update({
        "Authorization": f"Bearer {BEARER}",
        "x-csrf-token": csrf,
        "Accept": "*/*",
        "Referer": "https://x.com/",
    })
    if guest:
        s.headers["x-guest-token"] = guest
    return s, proxies


def _gql(s, proxies, qid: str, op: str, variables: dict):
    url = f"https://x.com/i/api/graphql/{qid}/{op}"
    r = s.get(url, params={"variables": json.dumps(variables), "features": "{}"}, proxies=proxies, timeout=25)
    if r.status_code != 200:
        raise RuntimeError(f"{op} HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def _walk_entries(data: dict):
    """返回 (tweets, bottom_cursor)。兼容普通 UserTweets 结构。"""
    root = data.get("data", data) if isinstance(data, dict) else {}
    outlines = (((root or {}).get("user") or {}).get("result") or {}).get("timeline", {}).get("timeline", {})
    for inst in outlines.get("instructions", []) or []:
        for e in inst.get("entries") or []:
            ec = e.get("content") or {}
            if ec.get("cursorType") == "Bottom":
                yield ("cursor", ec.get("value"))
                continue
            if ec.get("entryType") == "TimelineTimelineItem":
                ic = ec.get("itemContent") or {}
                tr = (ic.get("tweet_results") or {}).get("result") or {}
                if tr.get("__typename") == "TweetWithVisibilityResults":
                    tr = tr.get("tweet") or {}
                if tr.get("__typename") != "Tweet":
                    continue
                yield ("tweet", tr)
            elif ec.get("entryType") == "TimelineTimelineModule":
                for it in ec.get("items") or []:
                    ic = (it.get("item") or {}).get("itemContent") or {}
                    tr = (ic.get("tweet_results") or {}).get("result") or {}
                    if tr.get("__typename") == "TweetWithVisibilityResults":
                        tr = tr.get("tweet") or {}
                    if tr.get("__typename") == "Tweet":
                        yield ("tweet", tr)


def parse_tweet(tr: dict) -> dict:
    leg = tr.get("legacy") or {}
    core = tr.get("core") or {}
    user = core.get("user_results", {}).get("result", {}) or {}
    uname = ((user.get("legacy") or {}).get("screen_name")) or ((user.get("core") or {}).get("screen_name")) or ""
    media = []
    for m in (leg.get("extended_entities") or {}).get("media") or []:
        mtype = m.get("type")
        if mtype == "photo":
            url = m.get("media_url_https") or m.get("media_url")
            if url:
                media.append({"type": "photo", "url": url})
        elif mtype in ("video", "animated_gif"):
            variants = ((m.get("video_info") or {}).get("variants") or [])
            mp4s = [v for v in variants if v.get("content_type") == "video/mp4"]
            mp4s.sort(key=lambda v: v.get("bitrate", 0), reverse=True)
            if mp4s:
                media.append({"type": "video", "url": mp4s[0].get("url")})
            elif m.get("media_url_https"):
                media.append({"type": mtype, "url": m.get("media_url_https")})
    tid = tr.get("rest_id") or leg.get("id_str") or ""
    links = []
    for u in ((leg.get("entities") or {}).get("urls") or []):
        link = u.get("expanded_url") or u.get("url")
        if link and link not in links:
            links.append(link)
    return {
        "id": tid,
        "created_at": leg.get("created_at"),
        "text": (leg.get("full_text") or "").replace("\n", " "),
        "links": links,
        "media": media,
        "screen_name": uname,
        "tweet_url": f"https://x.com/{uname or 'i'}/status/{tid}",
        "is_retweet": bool(leg.get("retweeted_status_result")),
        "is_reply": bool(leg.get("in_reply_to_status_id_str")),
    }


def fetch_person(screen_name: str, slug: str, out_dir: str, proxy: str | None,
                 max_pages: int = 8, auth_token: str | None = None, ct0: str | None = None,
                 qid_user: str = USER_BY_SCREEN_NAME_QID, qid_tweets: str = USER_TWEETS_QID,
                 download_dir: str | None = None, skip_retweets: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s, proxies = make_session(proxy, auth_token, ct0)
    user = _gql(s, proxies, qid_user, "UserByScreenName", {"screen_name": screen_name})
    res = (user.get("data") or {}).get("user", {}).get("result") or {}
    uid = res.get("rest_id")
    if not uid:
        raise SystemExit(f"用户不存在或无访问权限: {screen_name}: {str(user)[:300]}")
    prof = {
        "screen_name": screen_name,
        "rest_id": uid,
        "name": ((res.get("core") or {}).get("name")) or ((res.get("legacy") or {}).get("name")),
        "description": ((res.get("legacy") or {}).get("description") or (res.get("core") or {}).get("description"))[:500],
        "followers": ((res.get("relationship_counts") or {}).get("followers")) or ((res.get("legacy") or {}).get("followers_count")),
    }
    (out / f"{slug}_x_profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")

    tweets = []
    seen = set()
    cursor = None
    limited = False
    for page in range(max_pages):
        vars_ = {
            "userId": uid, "count": 40, "cursor": cursor,
            "includePromotedContent": False, "latestControlAvailable": True,
            "requestContext": "launch", "withCommunity": False,
            "withDownvotePerspective": False, "withQuickPromoteEligibilityTweetFields": False,
            "withReplies": False, "withBirdwatchNotes": False, "withVoice": True,
        }
        data = _gql(s, proxies, qid_tweets, "UserTweets", vars_)
        got = 0
        next_cursor = None
        for kind, val in _walk_entries(data):
            if kind == "cursor":
                next_cursor = val
            else:
                t = parse_tweet(val)
                if t["id"] and t["id"] not in seen:
                    seen.add(t["id"])
                    tweets.append(t)
                    got += 1
        print(f"{slug} x page {page}: +{got} tweets, total={len(tweets)}", flush=True)
        if not next_cursor or next_cursor == cursor or got == 0:
            if page == 0:
                limited = True
            break
        cursor = next_cursor
        time.sleep(0.4)

    (out / f"{slug}_x_posts.json").write_text(json.dumps(tweets, ensure_ascii=False, indent=1), encoding="utf-8")
    if download_dir:
        dl = Path(download_dir)
        dl.mkdir(parents=True, exist_ok=True)
        for t in tweets:
            if skip_retweets and t["is_retweet"]:
                continue
            for i, m in enumerate(t["media"]):
                fn = dl / f"{t['id']}_{i}.{'mp4' if m['type'] == 'video' else 'jpg'}"
                if fn.exists():
                    continue
                try:
                    ext = "jpg" if m["type"] == "photo" else "mp4"
                    url = m["url"]
                    if m["type"] == "photo":
                        url = url + (("&" if "?" in url else "?") + "name=orig")
                    r = requests.get(url, headers={"User-Agent": UA}, proxies=proxies, timeout=40)
                    if r.status_code == 200:
                        fn.write_bytes(r.content)
                except Exception as e:
                    print(f"download ERR {t['id']}: {e}", file=sys.stderr)
    print(f"done: {screen_name} tweets={len(tweets)} limited={limited} -> {out}")
    return {"tweets": len(tweets), "limited": limited}


def _media_from_tweet(t: dict) -> list[dict]:
    media = []
    for m in ((t.get("extended_entities") or {}).get("media") or (t.get("entities") or {}).get("media") or []):
        mtype = m.get("type")
        if mtype == "photo":
            url = m.get("media_url_https") or m.get("media_url")
            if url:
                media.append({"type": "photo", "url": url})
        elif mtype in ("video", "animated_gif"):
            variants = ((m.get("video_info") or {}).get("variants") or [])
            mp4s = [v for v in variants if v.get("content_type") == "video/mp4"]
            mp4s.sort(key=lambda v: v.get("bitrate", 0), reverse=True)
            if mp4s:
                media.append({"type": "video", "url": mp4s[0].get("url")})
            elif m.get("media_url_https"):
                media.append({"type": mtype, "url": m.get("media_url_https")})
    return media


def fetch_socialdata(screen_name: str, slug: str, out_dir: str, api_key: str,
                     api_base: str = SOCIALDATA_BASE, max_pages: int = 20,
                     download_dir: str | None = None) -> dict:
    """通过 SocialData（第三方 X/Twitter 数据 API，Bearer 认证）拉全时间线。"""
    import urllib.parse
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    H = {"Authorization": f"Bearer {api_key}", "Accept": "application/json", "User-Agent": UA}
    r = requests.get(f"{api_base}/twitter/user/{urllib.parse.quote(screen_name)}", headers=H, timeout=30)
    if r.status_code == 402:
        raise SystemExit("SocialData 余额不足（402）：请在 socialdata.tools 充值")
    if r.status_code != 200:
        raise SystemExit(f"SocialData 用户查询失败 {r.status_code}: {r.text[:300]}")
    prof = r.json()
    uid = str(prof.get("id_str") or prof.get("id"))
    (out / f"{slug}_x_profile.json").write_text(json.dumps({
        "screen_name": prof.get("screen_name") or screen_name, "rest_id": uid,
        "name": prof.get("name"), "description": (prof.get("description") or "")[:500],
        "followers": prof.get("followers_count"), "via": "socialdata",
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    tweets = []
    seen = set()
    cursor = None
    for page in range(max_pages):
        url = f"{api_base}/twitter/user/{uid}/tweets"
        params = {"cursor": cursor} if cursor else None
        r = requests.get(url, params=params, headers=H, timeout=40)
        if r.status_code == 402:
            print("SocialData 余额不足，提前结束", file=sys.stderr); break
        if r.status_code != 200:
            print(f"SocialData page {page} HTTP {r.status_code}: {r.text[:200]}", file=sys.stderr); break
        j = r.json()
        new = 0
        for t in j.get("tweets") or []:
            tid = t.get("id_str") or str(t.get("id") or "")
            if not tid or tid in seen:
                continue
            seen.add(tid)
            uname = ((t.get("user") or {}).get("screen_name")) or screen_name
            tweets.append({
                "id": tid,
                "created_at": t.get("tweet_created_at"),
                "text": (t.get("full_text") or t.get("text") or "").replace("\n", " "),
                "media": _media_from_tweet(t),
                "screen_name": uname,
                "tweet_url": f"https://x.com/{uname}/status/{tid}",
                "is_retweet": bool(t.get("retweeted_status")),
                "is_reply": bool(t.get("in_reply_to_status_id_str")),
            })
            new += 1
        print(f"{slug} socialdata page {page}: +{new} tweets, total={len(tweets)}", flush=True)
        nxt = j.get("next_cursor")
        if not nxt or nxt == cursor or new == 0:
            break
        cursor = nxt
        time.sleep(0.3)

    (out / f"{slug}_x_posts.json").write_text(json.dumps(tweets, ensure_ascii=False, indent=1), encoding="utf-8")
    if download_dir:
        dl = Path(download_dir); dl.mkdir(parents=True, exist_ok=True)
        for t in tweets:
            for i, m in enumerate(t["media"]):
                fn = dl / f"{t['id']}_{i}.{'mp4' if m['type'] == 'video' else 'jpg'}"
                if fn.exists():
                    continue
                url = m["url"] + (("&" if "?" in m["url"] else "?") + "name=orig") if m["type"] == "photo" else m["url"]
                try:
                    rr = requests.get(url, headers={"User-Agent": UA}, timeout=40)
                    if rr.status_code == 200:
                        fn.write_bytes(rr.content)
                except Exception as e:
                    print(f"download ERR {t['id']}: {e}", file=sys.stderr)
    print(f"done(socialdata): {screen_name} tweets={len(tweets)} -> {out}")
    return {"tweets": len(tweets), "limited": False}


def main() -> int:
    ap = argparse.ArgumentParser(description="X/Twitter 人物推文抓取（访客 GraphQL / SocialData 代理 API）")
    ap.add_argument("--screen-name", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", default="cache/temp")
    ap.add_argument("--api", choices=["guest", "socialdata"], default="guest")
    ap.add_argument("--api-key", default=os.environ.get("SOCIALDATA_API_KEY") or os.environ.get("IMAGE_MAKER_SOCIALDATA_API_KEY"))
    ap.add_argument("--api-base", default=SOCIALDATA_BASE)
    ap.add_argument("--proxy", default=os.environ.get("IMAGE_MAKER_X_PROXY", "http://127.0.0.1:7897"))
    ap.add_argument("--max-pages", type=int, default=8)
    ap.add_argument("--auth-token", default=os.environ.get("X_AUTH_TOKEN"))
    ap.add_argument("--ct0", default=os.environ.get("X_CT0"))
    ap.add_argument("--user-by-screen-name-qid", default=USER_BY_SCREEN_NAME_QID)
    ap.add_argument("--user-tweets-qid", default=USER_TWEETS_QID)
    ap.add_argument("--download", default="")
    ap.add_argument("--skip-retweets", action="store_true", help="下载媒体时跳过转推，只收本人原创推文的媒体")
    args = ap.parse_args()
    if args.api == "socialdata":
        if not args.api_key:
            raise SystemExit("缺少 SocialData API key：设置 SOCIALDATA_API_KEY 或 IMAGE_MAKER_SOCIALDATA_API_KEY，或传 --api-key")
        fetch_socialdata(args.screen_name, args.slug, args.out, args.api_key, args.api_base,
                         args.max_pages, args.download or None)
        return 0
    fetch_person(args.screen_name, args.slug, args.out, args.proxy, args.max_pages,
                 args.auth_token, args.ct0, args.user_by_screen_name_qid, args.user_tweets_qid,
                 args.download or None, args.skip_retweets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
