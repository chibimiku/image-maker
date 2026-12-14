#!/usr/bin/env python
"""把投稿分组（`group_id` / `group_order`）从投稿 JSON 与发布队列里撤掉。

项目口径：**默认不分组**。只有用户当次明确说「这几张分在一组 / 作为一次投稿
一起发 / 同一作品的多页」时，才给这批 JSON 写 `group_id` + `group_order`。
批量出图、同一次任务出多张、同一批入队的图都不是分组的理由，被误合并的批次
用这个脚本拆回单张稿件。

做三件事（默认只预演，加 `--apply` 才落盘）：

1. 扫发布队列，找出 `group_id` 非空的记录，把它们各自的投稿 JSON 里的
   `group_id` / `group_order` / `group_index` 删掉；
2. 把这些队列记录的 `group_id` 清成空串、`group_order` 归 0；
3. 顺带扫 `--dir` 指定目录里**还没入队**的投稿 JSON，把同样的字段删掉
   （避免下次入队或服务启动回填时又被合并）。

用法：
    python tools/ungroup_publish.py                       # 预演全库
    python tools/ungroup_publish.py --dir data/20261214   # 再加一个目录的 JSON
    python tools/ungroup_publish.py --group noble-crown-1214 --apply
    python tools/ungroup_publish.py --uuid aff5e9aa... --apply
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB = BASE_DIR / "data" / "publish" / "publish_queue.db"
GROUP_KEYS = ("group_id", "group_order", "group_index")


def _log(message: str) -> None:
    print(message, flush=True)


def _load_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as error:
        _log(f"[skip] {path}: 读不了（{error}）")
        return None


def _strip_json(path: Path, apply: bool) -> str:
    """删掉分组字段。返回状态：stripped / unchanged / missing / bad。"""
    if not path.exists():
        return "missing"
    data = _load_json(path)
    if not isinstance(data, dict):
        return "bad"
    present = [key for key in GROUP_KEYS if key in data]
    nested = data.get("metadata")
    nested_present = isinstance(nested, dict) and "group_id" in nested
    if not present and not nested_present:
        return "unchanged"
    labels = [f"{key}={data.get(key)!r}" for key in present]
    if nested_present:
        labels.append(f"metadata.group_id={nested.get('group_id')!r}")
    for key in GROUP_KEYS:
        data.pop(key, None)
    if nested_present:
        nested.pop("group_id", None)
        if not nested:
            data.pop("metadata", None)
    _log(f"  [json] {path.name}: 去掉 {' / '.join(labels)}")
    if apply:
        text = json.dumps(data, ensure_ascii=False, indent=2)
        if not text.endswith("\n"):
            text += "\n"
        tmp = path.with_name(path.name + ".ungrouping.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    return "stripped"


def _queue_rows(db: Path, groups, uuids):
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(publish_queue)")}
        if "group_id" not in columns:
            return []
        sql = "SELECT * FROM publish_queue WHERE group_id IS NOT NULL AND group_id <> ''"
        params = []
        if groups:
            sql += " AND group_id IN (%s)" % ",".join("?" * len(groups))
            params.extend(groups)
        if uuids:
            sql += " AND uuid IN (%s)" % ",".join("?" * len(uuids))
            params.extend(uuids)
        sql += " ORDER BY group_id ASC, group_order ASC, id ASC"
        return [dict(row) for row in conn.execute(sql, params)]
    finally:
        conn.close()


def _clear_queue(db: Path, rows, apply: bool) -> int:
    if not rows or not apply:
        return 0
    conn = sqlite3.connect(str(db))
    try:
        for row in rows:
            conn.execute(
                "UPDATE publish_queue SET group_id = '', group_order = 0, "
                "updated_at = datetime('now','localtime') WHERE uuid = ?",
                [row["uuid"]],
            )
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def _scan_dir(target: Path) -> list:
    if not target.exists():
        _log(f"[skip] 目录不存在：{target}")
        return []
    return sorted(path for path in target.glob("*.json") if path.is_file())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="撤掉投稿 JSON 与发布队列里的分组字段")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="发布队列库路径")
    parser.add_argument("--dir", action="append", default=[], help="额外的投稿 JSON 目录（可重复）")
    parser.add_argument("--group", action="append", default=[], help="只处理这些 group_id（可重复）")
    parser.add_argument("--uuid", action="append", default=[], help="只处理这些 uuid（可重复）")
    parser.add_argument("--apply", action="store_true", help="真正写盘（默认只预演）")
    parser.add_argument("--no-backup", action="store_true", help="--apply 时不备份数据库")
    parser.add_argument("--json", action="store_true", help="结果输出 JSON")
    args = parser.parse_args(argv)

    db = Path(args.db)
    if not db.exists():
        _log(f"[error] 找不到队列库：{db}")
        return 2

    rows = _queue_rows(db, args.group, args.uuid)
    if not rows:
        _log("[queue] 没有带分组的记录")
    if args.apply and rows and not args.no_backup:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = db.with_name(f"{db.name}.bak-{stamp}-ungroup")
        shutil.copy2(db, backup)
        _log(f"[backup] {backup}")

    json_paths: list = []
    seen = set()
    for row in rows:
        raw = row.get("json_path") or ""
        if not raw:
            continue
        path = Path(raw)
        if not path.is_absolute():
            path = BASE_DIR / raw
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        json_paths.append(path)

    for extra in args.dir:
        for path in _scan_dir(Path(extra) if Path(extra).is_absolute() else BASE_DIR / extra):
            key = str(path).lower()
            if key in seen:
                continue
            seen.add(key)
            json_paths.append(path)

    _log(f"[plan] 队列记录 {len(rows)} 条 / JSON 候选 {len(json_paths)} 个")
    for row in rows:
        _log(f"  [queue] id={row['id']} uuid={str(row['uuid'])[:8]} group={row['group_id']} "
             f"order={row['group_order']} pixiv={row['pixiv_status']} chichipui={row['chichipui_status']}")

    stats = {"stripped": 0, "unchanged": 0, "missing": 0, "bad": 0}
    for path in json_paths:
        state = _strip_json(path, apply=args.apply)
        stats[state] = stats.get(state, 0) + 1

    cleared = _clear_queue(db, rows, apply=args.apply)
    if cleared:
        _log(f"[queue] 已把 {cleared} 条记录的 group_id 清空、group_order 归 0")

    if args.json:
        print(json.dumps({"apply": args.apply, "queue_rows": len(rows), "queue_cleared": cleared,
                          "json": stats}, ensure_ascii=False))
    else:
        _log(f"{'已处理' if args.apply else '待处理（预演）'}：JSON {stats}，队列 {cleared or len(rows)} 条")
        if not args.apply:
            _log("加 --apply 才会真正写盘。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
