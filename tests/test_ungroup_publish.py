"""拆分组：默认不分组，误合并的批次要能用 tools/ungroup_publish.py 拆回单张。

覆盖点：
  ① 预演（不加 --apply）不改任何文件、不改队列
  ② --apply 删掉投稿 JSON 的 group_id / group_order、队列字段清空、自动备份
  ③ 嵌套 metadata.group_id 一并清掉
  ④ 本来就没分组的记录和 JSON 保持原样（不写盘、不报错）
"""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "tools"))

import ungroup_publish as up  # noqa: E402


def _make_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """CREATE TABLE publish_queue (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   uuid TEXT UNIQUE NOT NULL,
                   image_path TEXT NOT NULL,
                   image_md5 TEXT,
                   json_path TEXT,
                   metadata TEXT,
                   pixiv_status TEXT DEFAULT 'pending',
                   chichipui_status TEXT DEFAULT 'pending',
                   created_at TEXT,
                   updated_at TEXT,
                   error_message TEXT DEFAULT '',
                   chichipui_image_path TEXT DEFAULT '',
                   group_id TEXT DEFAULT '',
                   group_order INTEGER DEFAULT 0)"""
        )
        conn.commit()
    finally:
        conn.close()


def _add(path: Path, uuid: str, json_path: Path, group_id: str, order: int = 0) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "INSERT INTO publish_queue (uuid, image_path, json_path, metadata, group_id, group_order)"
            " VALUES (?,?,?,?,?,?)",
            [uuid, str(json_path.with_suffix(".png")), str(json_path), "{}", group_id, order],
        )
        conn.commit()
    finally:
        conn.close()


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _queue_rows(path: Path):
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT uuid, group_id, group_order FROM publish_queue")]
    finally:
        conn.close()


@pytest.fixture
def case(tmp_path):
    db = tmp_path / "queue.db"
    _make_db(db)
    grouped = tmp_path / "20261214-000001-aaa-一.json"
    _write_json(grouped, {"english_description": "one", "group_id": "batch-1", "group_order": 0})
    grouped2 = tmp_path / "20261214-000002-bbb-二.json"
    _write_json(grouped2, {"english_description": "two", "group_id": "batch-1", "group_order": 1})
    nested = tmp_path / "20261214-000003-ccc-三.json"
    _write_json(nested, {"english_description": "three", "metadata": {"group_id": "batch-2"}})
    plain = tmp_path / "20261214-000004-ddd-四.json"
    _write_json(plain, {"english_description": "four"})

    _add(db, "uuid-a", grouped, "batch-1", 0)
    _add(db, "uuid-b", grouped2, "batch-1", 1)
    _add(db, "uuid-c", nested, "batch-2", 0)
    _add(db, "uuid-d", plain, "", 0)
    return {"db": db, "dir": tmp_path, "grouped": grouped, "grouped2": grouped2,
            "nested": nested, "plain": plain}


def test_dry_run_changes_nothing(case):
    before = {path: path.read_text(encoding="utf-8") for path in
              (case["grouped"], case["grouped2"], case["nested"])}
    assert up.main(["--db", str(case["db"]), "--dir", str(case["dir"]), "--json"]) == 0

    for path, text in before.items():
        assert path.read_text(encoding="utf-8") == text
    rows = {row["uuid"]: row for row in _queue_rows(case["db"])}
    assert rows["uuid-a"]["group_id"] == "batch-1"
    assert rows["uuid-c"]["group_id"] == "batch-2"


def test_apply_strips_json_and_queue(case):
    assert up.main(["--db", str(case["db"]), "--dir", str(case["dir"]), "--apply", "--json"]) == 0

    first = json.loads(case["grouped"].read_text(encoding="utf-8"))
    assert "group_id" not in first and "group_order" not in first
    assert first["english_description"] == "one"

    rows = {row["uuid"]: row for row in _queue_rows(case["db"])}
    assert rows["uuid-a"]["group_id"] == "" and rows["uuid-a"]["group_order"] == 0
    assert rows["uuid-b"]["group_id"] == ""
    backups = list(case["db"].parent.glob(case["db"].name + ".bak-*"))
    assert len(backups) == 1


def test_nested_metadata_group_id_removed(case):
    assert up.main(["--db", str(case["db"]), "--dir", str(case["dir"]), "--apply", "--json"]) == 0

    nested = json.loads(case["nested"].read_text(encoding="utf-8"))
    assert "metadata" not in nested
    assert nested["english_description"] == "three"


def test_plain_items_untouched(case):
    plain_before = case["plain"].read_text(encoding="utf-8")
    assert up.main(["--db", str(case["db"]), "--dir", str(case["dir"]), "--apply", "--json"]) == 0

    assert case["plain"].read_text(encoding="utf-8") == plain_before
    rows = {row["uuid"]: row for row in _queue_rows(case["db"])}
    assert rows["uuid-d"]["group_id"] == ""
    # 第二次跑什么都不该改（幂等）
    assert up.main(["--db", str(case["db"]), "--dir", str(case["dir"]), "--apply", "--json"]) == 0
    assert case["plain"].read_text(encoding="utf-8") == plain_before
