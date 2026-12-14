"""还原分组：从队列库备份把 `group_id` / `group_order` 写回队列与投稿 JSON。

覆盖点：
  ① 预演不写盘
  ② --apply 队列字段与 JSON 字段都恢复，键序是 task_hash → group_id → group_order
  ③ 只恢复指定 --group 的成员
  ④ 幂等：重复跑不重复插键
"""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "tools"))

import restore_publish_groups as rp  # noqa: E402


def _make_db(path: Path, rows) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """CREATE TABLE publish_queue (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   uuid TEXT UNIQUE NOT NULL,
                   image_path TEXT NOT NULL,
                   json_path TEXT,
                   metadata TEXT,
                   pixiv_status TEXT DEFAULT 'pending',
                   chichipui_status TEXT DEFAULT 'pending',
                   group_id TEXT DEFAULT '',
                   group_order INTEGER DEFAULT 0)"""
        )
        conn.executemany(
            "INSERT INTO publish_queue (uuid, image_path, json_path, group_id, group_order)"
            " VALUES (?,?,?,?,?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _groups(path: Path):
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        return {row["uuid"]: (row["group_id"], row["group_order"])
                for row in conn.execute("SELECT uuid, group_id, group_order FROM publish_queue")}
    finally:
        conn.close()


@pytest.fixture
def case(tmp_path):
    one = tmp_path / "20261214-000001-aaa-一.json"
    two = tmp_path / "20261214-000002-bbb-二.json"
    three = tmp_path / "20261214-000003-ccc-三.json"
    for path, title in ((one, "一"), (two, "二"), (three, "三")):
        _write_json(path, {"english_description": title, "task_hash": "abc12345",
                           "source_image_path": "x.png"})

    backup = tmp_path / "queue.db.bak"
    _make_db(backup, [("uuid-a", "a.png", str(one), "batch-1", 0),
                      ("uuid-b", "b.png", str(two), "batch-1", 1),
                      ("uuid-c", "c.png", str(three), "batch-2", 0)])
    live = tmp_path / "queue.db"
    _make_db(live, [("uuid-a", "a.png", str(one), "", 0),
                    ("uuid-b", "b.png", str(two), "", 0),
                    ("uuid-c", "c.png", str(three), "", 0)])
    return {"backup": backup, "live": live, "one": one, "two": two, "three": three}


def test_dry_run_keeps_everything(case):
    before = case["one"].read_text(encoding="utf-8")
    assert rp.main(["--from", str(case["backup"]), "--db", str(case["live"]), "--json"]) == 0
    assert case["one"].read_text(encoding="utf-8") == before
    assert all(group == "" for group, _ in _groups(case["live"]).values())


def test_apply_restores_queue_and_json(case):
    assert rp.main(["--from", str(case["backup"]), "--db", str(case["live"]), "--apply", "--json"]) == 0

    groups = _groups(case["live"])
    assert groups["uuid-a"] == ("batch-1", 0)
    assert groups["uuid-b"] == ("batch-1", 1)
    assert groups["uuid-c"] == ("batch-2", 0)

    data = json.loads(case["one"].read_text(encoding="utf-8"))
    keys = list(data.keys())
    assert keys.index("group_id") == keys.index("task_hash") + 1
    assert keys.index("group_order") == keys.index("group_id") + 1
    assert data["group_id"] == "batch-1" and data["group_order"] == 0
    assert data["english_description"] == "一"


def test_filter_by_group(case):
    assert rp.main(["--from", str(case["backup"]), "--db", str(case["live"]),
                    "--group", "batch-2", "--apply", "--json"]) == 0
    groups = _groups(case["live"])
    assert groups["uuid-c"] == ("batch-2", 0)
    assert groups["uuid-a"] == ("", 0)
    assert "group_id" not in json.loads(case["one"].read_text(encoding="utf-8"))


def test_idempotent(case):
    assert rp.main(["--from", str(case["backup"]), "--db", str(case["live"]), "--apply", "--json"]) == 0
    first = case["one"].read_text(encoding="utf-8")
    assert rp.main(["--from", str(case["backup"]), "--db", str(case["live"]),
                    "--apply", "--no-backup", "--json"]) == 0
    assert case["one"].read_text(encoding="utf-8") == first
