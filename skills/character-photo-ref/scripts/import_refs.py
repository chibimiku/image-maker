#!/usr/bin/env python3
"""把选好的参考图导入角色库 data/char/girls-photo-ref/<id>/ 并同步索引与 README。

用法：
  python skills/character-photo-ref/scripts/import_refs.py \
    --id shika-xiaolulu --name-zh "Shika小鹿鹿" --name-romaji "Shika Xiaolulu" \
    --aliases "Shika,小鹿鹿,鹿鹿" --role "Coser、动漫博主" \
    --source-url "https://weibo.com/u/5259369874?tabtype=album" --source-author "Shika小鹿鹿" \
    --tags "Shika小鹿鹿,cosplay,写真参考" \
    --appearance-summary "黑色长直发齐刘海；写真/Cos 多变造型" \
    --src data/20261223/shika-50 [--dry-run]

默认从仓库根（当前目录）解析 data/char。脚本会：
  1) 复制图片为 photos/01..NN.jpg（按 manifest 的 index 升序）
  2) 写 photos-manifest.json（含 SHA-256、来源 URL、帖子文本）
  3) 写 profile.md（按日期列出 01..NN）
  4) 更新 girls-photo-ref/characters.json 与 character_index.json（新建或替换）
  5) 更新 character_index.md（主表 + 分区表 + 人数）、girls-photo-ref/README.md、data/char/README.md（人数）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

DATE = datetime.now().strftime("%Y-%m-%d")


def default_man(src: Path) -> list[dict]:
    return json.loads((src / "manifest.json").read_text(encoding="utf-8"))


def ensure_link(repo: Path) -> Path:
    """data/char → submodules/image-maker-characters（缺失时自动 link）。"""
    data_char = repo / "data" / "char"
    sub = repo / "submodules" / "image-maker-characters"
    if not data_char.exists() and sub.exists():
        try:
            data_char.symlink_to(sub, target_is_directory=True)
        except Exception:
            pass
    root = data_char if data_char.exists() else sub
    if not root.exists():
        raise SystemExit(f"character library not found: {root}")
    return root


def replace_or_append(lines: list[str], start: int, end: int, pred, new_line: str) -> tuple[list[str], bool]:
    """在 [start,end) 中如果已有满足 pred 的行则替换，否则插入到最后一个满足 pred 的行之后（或 start 之后）。"""
    idx = [i for i in range(start, end) if pred(lines[i])]
    if idx:
        lines[idx[0]] = new_line
        return lines, False
    if idx:
        lines.insert(idx[-1] + 1, new_line)
        return lines, True
    lines.insert(start, new_line)
    return lines, True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--name-zh", required=True)
    ap.add_argument("--name-romaji", default="")
    ap.add_argument("--aliases", default="")
    ap.add_argument("--role", default="")
    ap.add_argument("--source-url", default="")
    ap.add_argument("--source-author", default="")
    ap.add_argument("--tags", default="")
    ap.add_argument("--appearance-summary", default="")
    ap.add_argument("--src", required=True)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    char_root = ensure_link(repo)
    src = (repo / args.src).resolve() if not Path(args.src).is_absolute() else Path(args.src)
    manifest = default_man(src)
    manifest.sort(key=lambda m: m.get("index", 0))
    n = len(manifest)
    if n == 0:
        raise SystemExit("empty manifest")

    cid = args.id
    asset_dir = char_root / "girls-photo-ref" / cid
    photos = asset_dir / "photos"
    print(f"import {n} photos -> {asset_dir} (dry-run={args.dry_run})")
    if args.dry_run:
        for m in manifest[:5]:
            print("  ", m.get("file"), m.get("post_url") or m.get("tweet_url"))
        return 0

    photos.mkdir(parents=True, exist_ok=True)
    records = []
    for i, m in enumerate(manifest, 1):
        nn = f"{i:02d}"
        sp = src / m["file"]
        dp = photos / f"{nn}.jpg"
        if not sp.exists():
            print("missing source image:", sp)
            continue
        shutil.copy2(sp, dp)
        h = hashlib.sha256(dp.read_bytes()).hexdigest()
        rec = {
            "n": nn, "label": f"{cid}_ref_{nn}", "file": f"photos/{nn}.jpg", "sha256": h,
            "created_at": m.get("created_at"), "text": m.get("text") or "",
            "post_url": m.get("post_url") or m.get("tweet_url") or "",
            "image_url": m.get("url") or (m.get("media") or {}).get("url", ""),
            "size": m.get("size"),
        }
        for k in ("mblogid", "mid", "pid", "id", "tweet_url"):
            if m.get(k):
                rec[k] = m[k]
        records.append(rec)

    manifest_out = {
        "collection": f"{cid}-refs",
        "subject": args.name_zh,
        "source": args.source_url,
        "note": f"共 {n} 张参考图；由 import_refs.py 于 {DATE} 导入，包含 cosplay 与日常混选，跨年份/场景/景别；保留原平台水印。",
        "photos": records,
    }
    (asset_dir / "photos-manifest.json").write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [f"# {args.name_zh} · 写真人物参考", "", "![代表图](photos/01.jpg)", "",
             "## 基本资料", "", "| 项目 | 内容 |", "|---|---|",
             f"| ID | `{cid}` |",
             f"| 姓名 / 别名 | {args.name_zh}" + (f"（{args.aliases}）" if args.aliases else "") + " |",
             "| 分类 | `girls-photo-ref`（真人写真参考，非花与宵原创） |",
             f"| 定位 | {args.role} |",
             f"| 来源 | {args.source_url} |",
             f"| 范围 | {n} 张单人参考图（cosplay + 日常/写真混选） |", "",
             "## 外形锚点", "", args.appearance_summary or "（待补充）", "",
             f"## 精选照片（01–{n:02d}）", "", "| # | 日期 | 来源/内容 |", "|---|---|---|"]
    for r in records:
        txt = (r["text"] or "").replace("\n", " ").replace("|", "/")[:60]
        lines.append(f"| {r['n']} | {(r['created_at'] or '')[:16]} | {txt} |")
    lines += ["", "## 备注", "",
              "- 原图来源链接和逐张 SHA-256 见 [photos-manifest.json](photos-manifest.json)。",
              "- 全部为单人照；对镜自拍脸部有贴纸的仅作身体/服装参考。",
              "- 不建议用于真人身份冒充或未经授权的商业使用。", ""]
    (asset_dir / "profile.md").write_text("\n".join(lines), encoding="utf-8")

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    aliases = [a.strip() for a in args.aliases.split(",") if a.strip()]
    assets = {f"photo_{i:02d}": f"{cid}/photos/{i:02d}.jpg" for i in range(1, n + 1)}
    entry = {
        "id": cid, "name_zh": args.name_zh, "name_romaji": args.name_romaji,
        "trigger": cid, "aliases": aliases, "category": "girls-photo-ref",
        "adult": True, "asset_dir": cid, "role": args.role,
        "appearance": {"hair": "见 profile.md", "eyes": "见 profile.md", "skin": "见 profile.md", "face": "见 profile.md"},
        "tags": tags, "profile_file": f"{cid}/profile.md",
        "representative_image": f"{cid}/photos/01.jpg",
        "reference_assets": assets,
        "source_url": args.source_url, "source_author": args.source_author,
        "notes": f"{n} 张精选参考图；cosplay 与日常混选，跨年份/场景/景别。",
    }
    chars_json_path = char_root / "girls-photo-ref" / "characters.json"
    chars_data = json.loads(chars_json_path.read_text(encoding="utf-8"))
    chars = [c for c in chars_data.get("characters", []) if c.get("id") != cid] + [entry]
    chars_data["characters"] = chars
    chars_data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    chars_json_path.write_text(json.dumps(chars_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    idx_path = char_root / "character_index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    pos = len(chars) - 1
    idx_entry = {
        "id": cid, "category": "girls-photo-ref", "name_zh": args.name_zh, "name_romaji": args.name_romaji,
        "adult": True, "role_short": args.role, "tags": tags,
        "appearance_summary": args.appearance_summary,
        "asset_dir": cid,
        "representative_image": f"data/char/girls-photo-ref/{cid}/photos/01.jpg",
        "asset_status": {"photos": True, "photo_count": n, "turnaround": False},
        "profile": f"data/char/girls-photo-ref/characters.json#/characters/{pos}",
        "profile_file": "data/char/girls-photo-ref/characters.json",
        "lookbook": "",
        "relationship_note": "独立真人写真参考，不参与花与宵主线与角色关系。",
    }
    ic = [c for c in idx.get("characters", []) if c.get("id") != cid] + [idx_entry]
    idx["characters"] = ic
    idx["updated_at"] = datetime.now().isoformat(timespec="seconds")
    idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # --- markdown updates ---
    count = len(ic)
    md_path = char_root / "character_index.md"
    md = md_path.read_text(encoding="utf-8").splitlines()
    main_row = (f"| `{cid}` | girls-photo-ref | {args.name_zh} | — | — | "
                f"{'、'.join(tags)} | {args.appearance_summary} | [photo_01](girls-photo-ref/{cid}/photos/01.jpg) | {n} 张写真+Cos 参考（三视图待补） |")
    # 主表：在 "## 按需求挑选" 前、最后一条 girls-photo-ref 行后插入/替换
    try:
        cut = next(i for i, l in enumerate(md) if l.startswith("## 按需求挑选"))
    except StopIteration:
        cut = len(md)
    rows = [i for i in range(cut) if "| girls-photo-ref |" in md[i]]
    exist = [i for i in rows if md[i].startswith(f"| `{cid}` ")]
    if exist:
        md[exist[0]] = main_row
    elif rows:
        md.insert(rows[-1] + 1, main_row)
    else:
        md.insert(0, main_row)
    # 分区表
    sec = [i for i, l in enumerate(md) if l.startswith("## girls-photo-ref")]
    if sec:
        s0 = sec[0]
        end = len(md)
        for j in range(s0 + 1, len(md)):
            if md[j].startswith("## "):
                end = j
                break
        trows = [i for i in range(s0 + 1, end) if md[i].startswith("| `")]
        sec_row = f"| `{cid}` | {args.name_zh} | `{cid}` | [profile.md](girls-photo-ref/{cid}/profile.md) |"
        ex = [i for i in trows if md[i].startswith(f"| `{cid}` ")]
        if ex:
            md[ex[0]] = sec_row
        elif trows:
            md.insert(trows[-1] + 1, sec_row)
        else:
            md.insert(s0 + 1, sec_row)
    md_text = "\n".join(md) + "\n"
    md_text = re.sub(r"\d+ 位人物属于 `girls-photo-ref`", f"{count} 位人物属于 `girls-photo-ref`", md_text)
    md_path.write_text(md_text, encoding="utf-8")

    readme_path = char_root / "girls-photo-ref" / "README.md"
    rd = readme_path.read_text(encoding="utf-8")
    rd = re.sub(r"（真人写真造型参考，\d+ 位）", f"（真人写真造型参考，{count} 位）", rd)
    rlines = rd.splitlines()
    trows = [i for i, l in enumerate(rlines) if l.startswith("| `")]
    row = f"| `{cid}` | {args.name_zh} | `{cid}` | [photo_01]({cid}/photos/01.jpg) | [profile.md]({cid}/profile.md) |"
    ex = [i for i in trows if rlines[i].startswith(f"| `{cid}` ")]
    if ex:
        rlines[ex[0]] = row
    elif trows:
        rlines.insert(trows[-1] + 1, row)
    readme_path.write_text("\n".join(rlines) + "\n", encoding="utf-8")

    top_readme = char_root / "README.md"
    tr = top_readme.read_text(encoding="utf-8")
    tr = re.sub(r"(girls-photo-ref\*\*（真人写真人物参考，)\d+( 位)", rf"\g<1>{count}\g<2>", tr)
    top_readme.write_text(tr, encoding="utf-8")

    print(f"done: {n} photos, index entries={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
