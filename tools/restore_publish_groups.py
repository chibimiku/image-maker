#!/usr/bin/env python
"""把分组字段从一份队列库备份里恢复到当前队列库与投稿 JSON。

`tools/ungroup_publish.py` 拆组时会自动备份队列库。如果拆错了（例如把用户
之前已经按组分好的、甚至已经上传过的稿件一起拆掉），用这个脚本按备份原样
还原：队列的 `group_id` / `group_order` 写回去，投稿 JSON 里的
`group_id` / `group_order` 也写回去（插在 `task_hash` 之后，保持原顺序）。

用法：
    python tools/restore_publish_groups.py --from data/publish/publish_queue.db.bak-YYYYmmdd-HHMMSS-ungroup
    python tools/restore_publish_groups.py --from <备份> --group noble-crown-1214 --apply
    python tools/restore_publish_groups.py --from <备份> --uuid aff5e9aa... --apply

默认只预演；`--apply` 才写盘，并自动备份当前队列库。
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


def _log(message: str) -> None:
    print(message, flush=True)


def _rows(db: Path, groups, uuids) -> list:
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(publish_queue)")}
        if "group_id" not in columns:
            return []
        sql = "SELECT * FROM publish_queue WHERE group_id IS NOT NULL AND group_id <> ''"
        params: list = []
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


def _insert_after(data: dict, after: str, key: str, value) -> dict:
    """把 key 放到 after 之后的固定位置（重建字典，已有的同名键先摘掉）。"""
    items = [(name, val) for name, val in data.items() if name != key]
    out: dict = {}
    inserted = False
    for name, val in items:
        out[name] = val
        if name == after and not inserted:
            out[key] = value
            inserted = True
    if not inserted:
        out = {key: value, **out}
    return out


def _restore_json(path: Path, group_id: str, order: int, apply: bool) -> str:
    if not path.exists():
        return "missing"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        _log(f"[skip] {path}: 读不了（{error}）")
        return "bad"
    if not isinstance(data, dict):
        return "bad"
    # 先放 order 再放 id：这样两次重建之后顺序正好是 task_hash → group_id → group_order
    data = _insert_after(data, "task_hash", "group_order", order)
    data = _insert_after(data, "task_hash", "group_id", group_id)
    _log(f"  [json] {path.name}: 恢复 group_id={group_id} order={order}")
    if apply:
        text = json.dumps(data, ensure_ascii=False, indent=2)
        if not text.endswith("\n"):
            text += "\n"
        tmp = path.with_name(path.name + ".regrouping.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    return "restored"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="从队列库备份恢复分组字段（队列 + 投稿 JSON）")
    parser.add_argument("--from", dest="source", required=True, help="带分组信息的队列库备份")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="当前队列库")
    parser.add_argument("--group", action="append", default=[], help="只恢复这些 group_id（可重复）")
    parser.add_argument("--uuid", action="append", default=[], help="只恢复这些 uuid（可重复）")
    parser.add_argument("--apply", action="store_true", help="真正写盘（默认只预演）")
    parser.add_argument("--no-backup", action="store_true", help="--apply 时不备份当前库")
    parser.add_argument("--json", action="store_true", help="结果输出 JSON")
    args = parser.parse_args(argv)

    source = Path(args.source)
    db = Path(args.db)
    if not source.exists():
        _log(f"[error] 找不到备份库：{source}")
        return 2
    if not db.exists():
        _log(f"[error] 找不到当前队列库：{db}")
        return 2

    rows = _rows(source, args.group, args.uuid)
    _log(f"[plan] 备份里带分组的记录 {len(rows)} 条")
    for row in rows:
        _log(f"  [queue] uuid={str(row['uuid'])[:8]} group={row['group_id']} order={row['group_order']} "
             f"pixiv={row['pixiv_status']} chichipui={row['chichipui_status']}")
    if not rows:
        return 0

    if args.apply and not args.no_backup:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = db.with_name(f"{db.name}.bak-{stamp}-regroup")
        shutil.copy2(db, backup)
        _log(f"[backup] {backup}")

    stats = {"restored": 0, "missing": 0, "bad": 0}
    for row in rows:
        raw = row.get("json_path") or ""
        if raw:
            path = Path(raw)
            if not path.is_absolute():
                path = BASE_DIR / raw
            state = _restore_json(path, row["group_id"], int(row["group_order"]), args.apply)
            stats[state] = stats.get(state, 0) + 1

    if args.apply:
        conn = sqlite3.connect(str(db))
        try:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(publish_queue)")}
            with_time = "updated_at" in columns
            for row in rows:
                if with_time:
                    conn.execute(
                        "UPDATE publish_queue SET group_id = ?, group_order = ?, "
                        "updated_at = datetime('now','localtime') WHERE uuid = ?",
                        [row["group_id"], int(row["group_order"]), row["uuid"]],
                    )
                else:
                    conn.execute(
                        "UPDATE publish_queue SET group_id = ?, group_order = ? WHERE uuid = ?",
                        [row["group_id"], int(row["group_order"]), row["uuid"]],
                    )
            conn.commit()
        finally:
            conn.close()
        _log(f"[queue] 已恢复 {len(rows)} 条记录的分组字段")

    if args.json:
        print(json.dumps({"apply": args.apply, "queue_rows": len(rows), "json": stats}, ensure_ascii=False))
    else:
        _log(f"{'已恢复' if args.apply else '待恢复（预演）'}：JSON {stats}，队列 {len(rows)} 条")
        if not args.apply:
            _log("加 --apply 才会真正写盘。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
