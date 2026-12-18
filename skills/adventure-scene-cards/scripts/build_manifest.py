#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scan an adventure-card output root and build manifest.json / README.md / index.html.

Usage (from the image-maker repo root):
    .\\.venv\\Scripts\\python.exe skills\\adventure-scene-cards\\scripts\\build_manifest.py --root <OUT>

Exit code 0 when every job has a file; 1 when missing files exist (also writes <OUT>/jobs/retry.json).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_job_id(job_id: str):
    parts = job_id.split("__")
    if len(parts) == 3 and parts[2] == "explore":
        return parts[0], parts[1], "00_explore", "explore"
    if len(parts) == 4:
        return parts[0], parts[1], parts[2], parts[3]
    raise ValueError(f"unexpected job id: {job_id}")


def _rel_to_repo(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _find_job(jobs, root_abs):
    items, missing = [], []
    for job in jobs:
        cid, sid, monster, state = _parse_job_id(job["id"])
        od = Path(job["output_dir"])
        out_abs = (od if od.is_absolute() else (REPO / od)).resolve()
        prefix = job["prefix"]
        candidates = []
        if out_abs.is_dir():
            for p in out_abs.iterdir():
                if p.suffix.lower() in IMAGE_EXTS and (
                    p.stem == prefix or re.fullmatch(re.escape(prefix) + r"_\d{6}-[0-9a-f]+", p.stem)
                ):
                    candidates.append(p)
        candidates.sort(key=lambda p: p.stat().st_mtime)
        if not candidates:
            missing.append(job["id"])
            chosen = None
        else:
            chosen = candidates[-1]
        items.append({
            "id": job["id"],
            "character": cid,
            "scene": sid,
            "monster": monster,
            "state": state,
            "file": _rel_to_repo(chosen) if chosen else None,
            "file_root": chosen.resolve().relative_to(root_abs).as_posix() if chosen else None,
            "absolute": chosen.resolve().as_posix() if chosen else None,
            "sha256": sha256(chosen) if chosen else None,
            "bytes": chosen.stat().st_size if chosen else None,
            "candidate_count": len(candidates),
            "candidates": [_rel_to_repo(p) for p in candidates],
            "model": job.get("model"),
            "style": job.get("style"),
            "aspect_ratio": job.get("aspect_ratio"),
            "resolution": job.get("resolution"),
            "ai_source": "Gemini",
            "prompt": job.get("prompt", ""),
        })
    return items, missing


def _names_for(item, chars_meta, scenes_meta):
    cid, sid, monster = item["character"], item["scene"], item["monster"]
    cname = (chars_meta.get(cid) or {}).get("name", cid)
    sname = (scenes_meta.get(sid) or {}).get("name", sid)
    mname = "探索" if monster == "00_explore" else (
        ((scenes_meta.get(sid) or {}).get("monsters") or {}).get(monster, {}).get("name", monster)
    )
    return cname, sname, mname


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Build manifest.json / README.md / index.html")
    parser.add_argument("--root", required=True, type=Path, help="output root (contains jobs/all_jobs.json)")
    parser.add_argument("--allow-missing", action="store_true", help="exit 0 even when images are missing")
    args = parser.parse_args(argv)

    root_abs = args.root if args.root.is_absolute() else (REPO / args.root)
    root_abs = root_abs.resolve()
    jobs_path = root_abs / "jobs" / "all_jobs.json"
    if not jobs_path.exists():
        print(f"jobs/all_jobs.json not found under {root_abs}; run plan_adventure.py first", file=sys.stderr)
        return 2
    jobs = json.loads(jobs_path.read_text(encoding="utf-8-sig"))
    catalog_path = root_abs / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig")) if catalog_path.exists() else {}
    chars_meta = catalog.get("characters") or {}
    scenes_meta = catalog.get("scenes") or {}

    items, missing = _find_job(jobs, root_abs)
    for it in items:
        cname, sname, mname = _names_for(it, chars_meta, scenes_meta)
        it.update(character_name=cname, scene_name=sname, monster_name=mname)

    manifest = {
        "schema": "adventure-cards-manifest/v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "title": catalog.get("title") or root_abs.name,
        "output_root": _rel_to_repo(root_abs),
        "model": catalog.get("model"),
        "style": catalog.get("style"),
        "aspect_ratio": catalog.get("aspect_ratio"),
        "resolution": catalog.get("resolution"),
        "states": catalog.get("states"),
        "total": len(items),
        "with_file": sum(1 for it in items if it["file"]),
        "missing": missing,
        "items": items,
    }
    (root_abs / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    if missing:
        missing_set = set(missing)
        (root_abs / "jobs" / "retry.json").write_text(
            json.dumps([j for j in jobs if j["id"] in missing_set], ensure_ascii=False, indent=1), encoding="utf-8"
        )
    else:
        retry = root_abs / "jobs" / "retry.json"
        if retry.exists():
            retry.unlink()

    # ---------- README.md ----------
    state_counts = Counter(it["state"] for it in items)
    char_order = list(chars_meta.keys()) or list(dict.fromkeys(it["character"] for it in items))
    scene_order = list(scenes_meta.keys()) or list(dict.fromkeys(it["scene"] for it in items))
    lines = [
        f"# {manifest['title']}", "",
        f"- 输出目录：`{manifest['output_root']}`",
        f"- 角色：{len(char_order)} 位（" + "、".join(f"`{c}`" for c in char_order) + "）",
        f"- 场景：{len(scene_order)} 个；状态计数：" + ", ".join(f"{k}={v}" for k, v in state_counts.items()),
        f"- 卡片总数：{len(items)}；缺图：{len(missing)}",
        f"- 模型：`{manifest.get('model')}`；画风：`{manifest.get('style') or '无预设'}`；{manifest.get('aspect_ratio')} / {manifest.get('resolution')}",
        "- 浏览与复用：`manifest.json`（每条含 prompt 与 sha256）、`index.html`、`_preview/<character>.jpg`、`spec.json`、`catalog.json`", "",
        "## 目录结构（人 → 场景 → 怪物）", "",
        "```text",
        "<character>/<scene>/",
        "  00_explore/explore_*.png",
        "  <monster>/encounter_*.png",
        "  <monster>/defeated_*.png",
        "```", "",
        "## 场景与怪物", "",
    ]
    for sid in scene_order:
        sname = (scenes_meta.get(sid) or {}).get("name", sid)
        src = (scenes_meta.get(sid) or {}).get("source") or (catalog.get("scene_sources") or {}).get(sid)
        lines.append(f"- **{sid}｜{sname}**" + (f"（{src}）" if src else ""))
        mmeta = (scenes_meta.get(sid) or {}).get("monsters") or {}
        if mmeta:
            for mid, m in mmeta.items():
                lines.append(f"  - `{mid}`｜{m.get('name', mid)}")
        else:
            for mid in dict.fromkeys(it["monster"] for it in items if it["scene"] == sid and it["monster"] != "00_explore"):
                lines.append(f"  - `{mid}`")
    lines += ["", "## 角色与卡片数", ""]
    for cid in char_order:
        cname = (chars_meta.get(cid) or {}).get("name", cid)
        n = sum(1 for it in items if it["character"] == cid and it["file"])
        lines.append(f"- `{cid}`｜{cname}：{n} / {sum(1 for it in items if it['character'] == cid)} 张")
    lines += [
        "", "## 后续使用", "",
        "- 重跑/补图：改 `spec.json` 后重跑 `plan_adventure.py`；缺图时运行 `tools/nano_banana_gen.py --plan <OUT>/jobs/retry.json`。",
        "- 重建索引：`build_manifest.py --root <OUT>`；重建预览：`make_previews.py --root <OUT>`。",
        "- `spec.json` 记录角色/场景/怪物设定与提示词；`manifest.json` 记录实际产物与可复现 prompt。", "",
    ]
    if missing:
        lines += ["## 缺图任务", ""] + [f"- `{m}`" for m in missing] + [""]
    (root_abs / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- index.html ----------
    def esc(s):
        return html.escape(str(s), quote=True)

    h = [
        "<!doctype html><html lang='zh'><head><meta charset='utf-8'>",
        f"<title>{esc(manifest['title'])}</title>",
        "<style>body{background:#131019;color:#eee;font-family:sans-serif;margin:24px}",
        "h1{font-size:22px}h2{margin:26px 0 8px;border-bottom:1px solid #443}",
        "h3{margin:16px 0 6px;font-size:15px;color:#cbb}",
        ".grid{display:flex;flex-wrap:wrap;gap:10px}",
        ".card{width:220px}.card img{width:220px;border-radius:6px;display:block;background:#222}",
        ".card p{font-size:12px;color:#bbb;margin:4px 0 0}</style></head><body>",
        f"<h1>{esc(manifest['title'])} · {manifest['with_file']} / {manifest['total']} 张</h1>",
        f"<p>{esc(manifest.get('model'))} · {esc(manifest.get('style') or '无预设')} · {esc(manifest.get('aspect_ratio'))} · {esc(manifest.get('resolution'))}</p>",
    ]
    for cid in char_order:
        cname = (chars_meta.get(cid) or {}).get("name", cid)
        h.append(f"<h2>{esc(cname)}（{esc(cid)}）</h2>")
        for sid in scene_order:
            rows = [it for it in items if it["character"] == cid and it["scene"] == sid and it["file"]]
            if not rows:
                continue
            sname = (scenes_meta.get(sid) or {}).get("name", sid)
            h.append(f"<h3>{esc(sname)}（{esc(sid)}）</h3><div class='grid'>")
            for it in rows:
                rel = esc(it["file_root"])
                h.append(
                    f"<div class='card'><a href='{rel}'><img loading='lazy' src='{rel}'></a>"
                    f"<p>{esc(it['monster_name'])} · {esc(it['state'])}</p></div>"
                )
            h.append("</div>")
    h.append("</body></html>")
    (root_abs / "index.html").write_text("\n".join(h), encoding="utf-8")

    print(f"items={len(items)} with_file={manifest['with_file']} missing={len(missing)}")
    for m in missing:
        print("MISSING", m)
    if missing and not args.allow_missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
