# -*- coding: utf-8 -*-
"""探测 aigc2d 的 generateContent 文本通道可用模型（用于出图后的 VLM 自检）。"""
import base64
import json
import os
import sys

import requests

ROOT = r"D:\code\image-maker"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from utils.env_loader import load_env_file  # noqa: E402

load_env_file(os.path.join(ROOT, ".env"))
from modules.others.api_backend import get_api_config  # noqa: E402

cfg = get_api_config(api_type="aigc2d")
base = str(cfg.get("base_url", "")).rstrip("/")
key = str(cfg.get("api_key", "") or "")
print("base:", base)
print("key?", bool(key), (key[:8] + "...") if key else "")

root = base.split("/v1beta")[0].split("/v1/")[0]
hdr = {"Authorization": "Bearer " + key, "x-goog-api-key": key, "Content-Type": "application/json"}

try:
    r = requests.get(root + "/v1/models", headers=hdr, timeout=30)
    print("models", r.status_code)
    ids = [m.get("id") for m in (r.json().get("data") or [])]
    print("count", len(ids))
    for i in ids:
        print("  ", i)
except Exception as e:
    print("models ERR", e)

# 测文本 generateContent
img = base64.b64encode(open(os.path.join(
    ROOT, "data", "20261107", "crossgate-desert-ruins",
    "02-crossgate-desert-tinkle-style_204934-62123b.jpg"), "rb").read()).decode()

for model in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest",
              "gemini-3-pro-preview", "gemini-3-pro-image-preview"]:
    url = f"{root}/v1beta/models/{model}:generateContent"
    body = {"contents": [{"role": "user", "parts": [
        {"text": "Reply with exactly one JSON object: {\"ok\":true,\"hair\":\"<hair colour of the LEFT character>\"}"},
        {"inline_data": {"mime_type": "image/jpeg", "data": img}},
    ]}]}
    try:
        rr = requests.post(url, headers=hdr, json=body, timeout=90)
        print(f"\n[{model}] {rr.status_code}")
        if rr.status_code == 200:
            d = rr.json()
            parts = d["candidates"][0]["content"]["parts"]
            txt = " ".join(p.get("text", "") for p in parts if p.get("text"))
            print("   text:", txt[:300].replace("\n", " "))
        else:
            print("   body:", rr.text[:200].replace("\n", " "))
    except Exception as e:
        print(f"\n[{model}] ERR {type(e).__name__}: {e}")
