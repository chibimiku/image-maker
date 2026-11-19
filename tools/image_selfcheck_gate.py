#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""出图后自检闸门（image self-check gate）。

把本项目历次出图踩过的坑编成机检规则，跑完图先过闸门：
  · pass   → 直接收
  · soft   → 用 gemini edit 修（问题局部）
  · hard   → 重跑（角色结构错、全身被裁、画面有字）

判定用 VLM（aigc2d / gemini-2.5-flash）看图，输出固定 JSON，再由本地规则表给动作。

用法：
  python tools/image_selfcheck_gate.py --image <png> --spec <json> [--out <dir>]
  python tools/image_selfcheck_gate.py --batch <manifest.json>

spec 结构见 docs/IMAGE-SELFCHECK-GATE-20261107.md
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import time

import requests

ROOT = r"D:\code\image-maker"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from utils.env_loader import load_env_file  # noqa: E402

load_env_file(os.path.join(ROOT, ".env"))
from modules.others.api_backend import get_api_config  # noqa: E402

VLM_MODEL = "gemini-2.5-flash"
VLM_TIMEOUT = 180

# ─────────────────────────────────────────────────────────────
# 规则表：problem code -> (severity, action, 说明)
# severity: hard = 必须重跑；soft = 可以 edit 修；warn = 接受并记录
# ─────────────────────────────────────────────────────────────
RULES = {
    # A 角色一致性
    "A1": ("hard", "regen", "画面人数与设定不符（多画/少画人）"),
    "A2": ("hard", "regen", "发型结构错（如双马尾画成单马尾）"),
    "A3": ("soft", "edit", "发色漂移（如柠檬金画成银灰）"),
    "A4": ("soft", "edit", "瞳色错（如应红瞳画成蓝瞳）"),
    "A5": ("hard", "regen", "服装结构错（上下装类型/长度/开衩/配件不对）"),
    "A6": ("hard", "regen", "道具归属错（拿了别人的招牌道具）"),
    "A7": ("soft", "edit", "多人比例不一致（身高/头身比差太多）"),
    # B 构图
    "B1": ("soft", "edit", "未全身入镜（脚/鞋被裁或被裙摆遮；VLM 判得不准，只作提示）"),
    "B2": ("soft", "edit", "该全身却画成半身/特写"),
    "B3": ("soft", "edit", "该露脸却全是侧脸或背影"),
    "B4": ("warn", "accept", "主体过小/过大，构图偏离但可用"),
    # C 畸形（历史高频）
    "C1": ("hard", "regen", "手指数不对（多指/缺指）"),
    "C2": ("hard", "regen", "手被画成蹼/粘成一片"),
    "C3": ("hard", "regen", "腿脚数或关节错（两条腿并成一只脚、踝无折角）"),
    "C4": ("soft", "edit", "六趾/趾数不对"),
    "C5": ("soft", "edit", "武器或道具握持穿手/悬空"),
    "C6": ("warn", "accept", "手指偏细长、鞋跟被遮一角（细节级）"),
    # D 文本与排版
    "D1": ("hard", "regen", "画面出现文字/数字/水印/签名"),
    "D2": ("hard", "regen", "参考图排版被抄进来（多宫格、方向标注、纯白三视图底）"),
    "D3": ("soft", "edit", "出现边框/多框/画中画"),
    # E 场景与怪物
    "E1": ("soft", "edit", "指定场景元素缺失（怪物/道具没出现）"),
    "E2": ("soft", "edit", "怪物形态错（如木乃伊画成骷髅獠牙）"),
    "E3": ("warn", "accept", "怪物数量过多/过少，但不影响主体"),
    # F 画风
    "F1": ("soft", "edit", "画风迁移弱（脸型/眼睛偏离参考）"),
    "F2": ("warn", "accept", "脸偏幼（tinkle 参考图固有）"),
}

PASS_VERDICT = "pass"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _vlm_url_and_headers():
    cfg = get_api_config(api_type="aigc2d")
    base = str(cfg.get("base_url", "")).rstrip("/")
    key = str(cfg.get("api_key", "") or "")
    root = base.split("/v1beta")[0].split("/v1/")[0]
    return f"{root}/v1beta/models/{VLM_MODEL}:generateContent", {
        "Authorization": "Bearer " + key, "x-goog-api-key": key, "Content-Type": "application/json"}


def build_prompt(spec: dict) -> str:
    """把 spec 编成给 VLM 的检查清单。"""
    chars = spec.get("characters") or []
    n = len(chars)
    lines = [
        "You are a strict QA reviewer for an illustration batch. Judge ONLY what is visible in the image.",
        "",
        f"EXPECTED: exactly {n} human character(s) in a {spec.get('orientation','')} illustration.",
    ]
    for i, c in enumerate(chars):
        props = c.get("props_ok") or c.get("props") or "none"
        lines.append(
            f"- Character {i+1} [key={c.get('key', c.get('name',''))}]: name={c.get('name','')}; "
            f"hair={c.get('hair','')}; hair_style={c.get('hair_style','')}; eyes={c.get('eyes','')}; "
            f"outfit={c.get('outfit','')}; acceptable props={props}"
        )
    lines += [
        "",
        "IMPORTANT: identify each character by APPEARANCE (hair colour + hair style + outfit), NOT by screen "
        "position. Left/right can be swapped by the artist; a swapped position is NOT a defect. Only report a "
        "prop defect when a character holds something that is neither their signature prop nor in the "
        "'acceptable props' list for that character.",
    ]
    if spec.get("must_show_full_body"):
        lines.append("REQUIREMENT: both/all characters must be shown full body, from head to feet, "
                     "feet or shoes must not be cropped out of the frame.")
    if spec.get("must_show_faces"):
        lines.append("REQUIREMENT: at least one character's face must be clearly visible, "
                     "not just back-of-head or a pure side profile.")
    if spec.get("scene"):
        lines.append(f"SCENE: {spec['scene']}")
    if spec.get("monsters"):
        lines.append(f"MONSTERS: {spec['monsters']}")
    lines += [
        "",
        "CHECK these and report any defect you can actually see:",
        "  A1 wrong number of people; A2 wrong hairstyle structure (e.g. twin tails drawn as a single ponytail);",
        "  A3 wrong hair colour; A4 wrong eye colour; A5 wrong outfit structure (garment type/length/slits/accessories);",
        "  A6 a character holding another character's signature prop; A7 inconsistent scale between characters;",
        "  B1 feet or shoes cropped out; B2 full body requested but drawn as half body/close-up;",
        "      NOTE for B1: report cropped ONLY if a foot or shoe is actually cut by the frame edge (the edge slices through it) or the feet are hidden behind clothing or objects. If the whole shoe is visible with floor under it, that is NOT cropped even if it sits near the bottom edge.",
        "  B3 face hidden when it should be visible;",
        "  C1 wrong finger count; C2 hand drawn as a mitten/webbed; C3 merged legs or wrong joints;",
        "  C4 six toes; C5 weapon floating or passing through the hand;",
        "  D1 any text/letters/numbers/watermark/signature in the image; "
        "D2 leftover reference-sheet layout (grid panels, direction labels, plain white turnaround background); "
        "D3 borders/frames/picture-in-picture;",
        "  E1 required scene element or monster missing; E2 monster drawn in the wrong form; E3 monster count off;",
        "  F1 art-style transfer weak.",
        "",
        "Output ONE JSON object only, no prose, with this exact shape:",
        '{"people_count": <int>,',
        ' "characters": [{"position":"left|centre|right","hair":"<colour>","hair_style":"<short>",'
        '"eye_color":"<colour>","outfit":"<short>","props":"<short>"}],',
        ' "full_body": <true|false>, "faces_visible": <true|false>, "shoes_fully_visible": <true|false>, "ground_below_feet": <true|false>,',
        ' "text_in_image": <true|false>, "reference_layout_traced": <true|false>,',
        ' "scene_elements_found": ["..."], "scene_elements_missing": ["..."],',
        ' "monsters_seen": "<short>",',
        ' "problems": [{"code":"A2","severity":"hard|soft|warn","detail":"<what you see>"}],',
        ' "verdict": "pass|soft|hard"}',
    ]
    return "\n".join(lines)


def parse_json_loose(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        t = t[i:j + 1]
    return json.loads(t)


def call_vlm(image_path: str, spec: dict, retries: int = 2) -> tuple[dict, str]:
    url, hdr = _vlm_url_and_headers()
    b64 = base64.b64encode(open(image_path, "rb").read()).decode()
    ext = os.path.splitext(image_path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    body = {"contents": [{"role": "user", "parts": [
        {"text": build_prompt(spec)},
        {"inline_data": {"mime_type": mime, "data": b64}},
    ]}], "generationConfig": {"temperature": 0.1, "maxOutputTokens": 2048}}
    last = ""
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, headers=hdr, json=body, timeout=VLM_TIMEOUT)
            if r.status_code != 200:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                time.sleep(2)
                continue
            d = r.json()
            parts = d["candidates"][0]["content"]["parts"]
            txt = " ".join(p.get("text", "") for p in parts if p.get("text"))
            return parse_json_loose(txt), txt
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(2)
    raise RuntimeError("VLM 复核失败: " + last)


def decide(problems: list[dict]) -> tuple[str, str]:
    """按规则表给动作：regen > edit > accept。"""
    actions = []
    verdict = PASS_VERDICT
    for p in problems or []:
        code = str(p.get("code", "")).upper()
        sev, act, _desc = RULES.get(code, ("hard", "regen", "未知问题，按硬失败处理"))
        # 采用 VLM 报告的 severity 与规则表取更严的一档
        vsev = str(p.get("severity", "")).lower()
        order = {"warn": 0, "soft": 1, "hard": 2}
        if order.get(vsev, 0) > order.get(sev, 0):
            sev = vsev
        p["_rule_severity"] = sev
        p["_action"] = act
        actions.append(act)
        if sev == "hard":
            verdict = "hard"
        elif sev == "soft" and verdict != "hard":
            verdict = "soft"
    if not problems:
        return PASS_VERDICT, "accept"
    if "regen" in actions:
        return "hard", "regen"
    if "edit" in actions:
        return "soft", "edit"
    return PASS_VERDICT, "accept"


def check_one(image_path: str, spec: dict, out_dir: str, votes: int = 2) -> dict:
    """votes>=2 时对同一图重复询问，按多数决合并问题码，压掉 VLM 抖动造成的误报。"""
    t0 = time.time()
    res = {"image": image_path, "sha256": _sha256_file(image_path), "model": VLM_MODEL,
           "spec_name": spec.get("name", ""), "started": time.strftime("%H%M%S"), "votes": votes}
    try:
        rounds = []
        for _ in range(max(1, votes)):
            raw, txt = call_vlm(image_path, spec)
            rounds.append((raw, txt))
        raw0 = rounds[0][0]
        # 逐轮收集问题码
        code_hits, detail_of = {}, {}
        for raw, _txt in rounds:
            for p in raw.get("problems") or []:
                code = str(p.get("code", "")).upper()
                if not code:
                    continue
                code_hits[code] = code_hits.get(code, 0) + 1
                detail_of.setdefault(code, []).append(str(p.get("detail", ""))[:300])
        need = len(rounds) // 2 + 1  # 严格多数：2轮→2票，3轮→2票
        merged = []
        for code, hits in code_hits.items():
            if hits >= need:
                merged.append({"code": code, "severity": "", "detail": " | ".join(dict.fromkeys(detail_of[code]))})
        # 结构化字段也做多数决
        pb = [bool(r.get("full_body")) for r, _ in rounds]
        tx = [bool(r.get("text_in_image")) for r, _ in rounds]
        rl = [bool(r.get("reference_layout_traced")) for r, _ in rounds]
        pcs = [r.get("people_count") for r, _ in rounds if isinstance(r.get("people_count"), int)]
        full_body = (sum(pb) * 2 >= len(pb)) if pb else None  # 平票按通过，宁放过不误杀
        text_in = (sum(tx) * 2 > len(tx)) if tx else False
        ref_lay = (sum(rl) * 2 > len(rl)) if rl else False
        people = max(set(pcs), key=pcs.count) if pcs else None
        raw0 = dict(raw0)
        raw0.update({"full_body": full_body, "text_in_image": text_in,
                     "reference_layout_traced": ref_lay, "people_count": people,
                     "problems": merged,
                     "vote_detail": {"rounds": len(rounds), "need": need,
                                     "code_hits": code_hits,
                                     "full_body_votes": pb, "people_votes": pcs}})
        verdict, action = decide(merged)
        cross = []
        n_exp = len(spec.get("characters") or [])
        if isinstance(people, int) and people != n_exp:
            cross.append({"code": "A1", "detail": f"people_count={people} vs expected {n_exp}"})
        sh = [r.get("shoes_fully_visible") for r, _ in rounds if isinstance(r.get("shoes_fully_visible"), bool)]
        gr = [r.get("ground_below_feet") for r, _ in rounds if isinstance(r.get("ground_below_feet"), bool)]
        shoes_ok = (sum(sh) * 2 >= len(sh)) if sh else None
        ground_ok = (sum(gr) * 2 >= len(gr)) if gr else None
        feet_cut = (shoes_ok is False and ground_ok is False)
        if spec.get("must_show_full_body") and feet_cut:
            cross.append({"code": "B1", "detail": f"shoes_fully_visible={shoes_ok}, ground_below_feet={ground_ok}"})
        if text_in is True:
            cross.append({"code": "D1", "detail": "text_in_image=true (majority vote)"})
        if ref_lay is True:
            cross.append({"code": "D2", "detail": "reference_layout_traced=true (majority vote)"})
        if cross:
            raw0["problems"] = merged + cross
            verdict, action = decide(raw0["problems"])
        res.update({"status": "ok", "raw": raw0, "verdict": verdict, "action": action,
                    "problems": raw0.get("problems") or [],
                    "vlm_text": rounds[0][1][:2000]})
    except Exception as e:  # noqa: BLE001
        res.update({"status": "error", "error": f"{type(e).__name__}: {e}",
                    "verdict": "unknown", "action": "manual"})
    res["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(image_path))[0]
    with io.open(os.path.join(out_dir, f"selfcheck-{name}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="")
    ap.add_argument("--spec", default="")
    ap.add_argument("--batch", default="", help="manifest: [{image, spec}] 或 {image: spec}")
    ap.add_argument("--out", default="")
    ap.add_argument("--votes", type=int, default=2, help="同一图重复询问次数，≥2 时多数决")
    args = ap.parse_args()

    if args.batch:
        with io.open(args.batch, encoding="utf-8") as f:
            batch = json.load(f)
        out_dir = args.out or os.path.join(os.path.dirname(args.batch), "selfcheck")
        rows = []
        items = batch if isinstance(batch, list) else [{"image": k, "spec": v} for k, v in batch.items()]
        for it in items:
            r = check_one(it["image"], it.get("spec") or {}, out_dir, votes=args.votes)
            rows.append({k: r.get(k) for k in ("image", "verdict", "action", "problems", "status", "elapsed_s")})
            print(f"[{r['verdict']:>7}] {os.path.basename(it['image'])}  action={r['action']}  "
                  f"{r['elapsed_s']}s  problems={len(r.get('problems') or [])}", flush=True)
        with io.open(os.path.join(out_dir, "selfcheck-summary.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        ok = sum(1 for x in rows if x["verdict"] == "pass")
        print(f"=== 闸门：{ok}/{len(rows)} pass ===")
        return

    if not args.image or not args.spec:
        raise SystemExit("需要 --image 与 --spec，或 --batch")
    with io.open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)
    out_dir = args.out or os.path.join(os.path.dirname(args.image), "selfcheck")
    r = check_one(args.image, spec, out_dir, votes=args.votes)
    print(json.dumps({k: r.get(k) for k in ("image", "verdict", "action", "problems", "elapsed_s")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
