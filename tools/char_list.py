#!/usr/bin/env python3
"""Quick character roster from data/char/character_index.json.

data/char is normally a link to the submodule submodules/image-maker-characters;
the submodule location is used directly when the link is missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAR_DIRS = (
    ROOT / "data" / "char",
    ROOT / "submodules" / "image-maker-characters",
)


def char_dir() -> Path:
    for candidate in CHAR_DIRS:
        if (candidate / "character_index.json").is_file() or (
            candidate / "characters.json"
        ).is_file():
            return candidate
    return CHAR_DIRS[0]


def load_characters() -> list[dict]:
    base = char_dir()
    index_path = base / "character_index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return list(data.get("characters") or [])
    data = json.loads((base / "characters.json").read_text(encoding="utf-8"))
    return list(data.get("characters") or [])


def row(c: dict) -> dict:
    school = " · ".join(x for x in (c.get("school"), c.get("grade")) if x)
    major = c.get("major") or ""
    if major:
        school = f"{school} / {major}" if school else major
    tags = [str(t) for t in (c.get("tags") or [])]
    look = c.get("appearance_summary") or ""
    if not look:
        app = c.get("appearance") or {}
        look = "、".join(x for x in (app.get("hair"), app.get("eyes")) if x)
    return {
        "id": c.get("id", ""),
        "category": c.get("category", ""),
        "name": c.get("name_zh", ""),
        "age": c.get("age", ""),
        "school": school,
        "tags": "、".join(tags),
        "look": look,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="直接列出 data/char 的角色清单")
    parser.add_argument("--category", default="", help="按分类筛选（如：girls-daily）")
    parser.add_argument("--tag", default="", help="按关键词筛选（标签、人设或视觉描述）")
    parser.add_argument("--school", default="", help="按学校筛选")
    parser.add_argument("--json", action="store_true", help="输出筛选后的 JSON")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    chars = load_characters()
    category = args.category.strip().lower()
    tag = args.tag.strip().lower()
    school = args.school.strip().lower()
    if category:
        chars = [c for c in chars if category in str(c.get("category", "")).lower()]
    if tag:
        chars = [
            c for c in chars
            if tag in json.dumps(c, ensure_ascii=False).lower()
            or tag in str(c.get("role_short", "")).lower()
        ]
    if school:
        chars = [c for c in chars if school in str(c.get("school", "")).lower()]

    if args.json:
        print(json.dumps(chars, ensure_ascii=False, indent=2))
        return 0

    print("| ID | 分类 | 姓名 | 年龄 | 学校 / 年级 | 关键词 | 视觉锚点 |")
    print("|---|---|---|---|---|---|---|")
    for c in chars:
        r = row(c)
        print(f"| `{r['id']}` | {r['category']} | {r['name']} | {r['age']} | {r['school']} | {r['tags']} | {r['look']} |")
    source = char_dir() / "character_index.json"
    try:
        source_text = source.relative_to(ROOT).as_posix()
    except ValueError:
        source_text = source.as_posix()
    print(f"\n共 {len(chars)} 位角色。数据源：{source_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
