"""多图同稿：同一个 group_id 的稿件必须作为一次投稿一起发出去。

覆盖点：
  ① 投稿 JSON 里的 group_id / group_order（含 group_index 兜底）落库
  ② latest-pending 一次返回整组、按页码顺序、默认整组占位（避免重复发）
  ③ 单张稿件（无 group_id）响应保持原样
  ④ with_base64 / claim 开关
  ⑤ 组内批量状态接口、组详情接口、列表按 group_id 筛选
  ⑥ 组员缺图只标错这一张，其余照发
  ⑦ 存量记录从 metadata 回填分组字段
"""

import json
import os
import sqlite3

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

import publish_server as ps


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "DB_PATH", str(tmp_path / "queue.db"))
    monkeypatch.setattr(ps, "CONFIG_FILE", str(tmp_path / "config.json"))
    ps.save_config({"port": ps.DEFAULT_PORT, "pixiv_enabled": True})
    ps.init_db()
    return tmp_path


def enqueue(root, key, metadata, content=None, suffix="png"):
    """写一张图 + 一份同 key 的投稿 JSON，然后入队。"""
    image = root / f"{key}_000001-{key}.{suffix}"
    image.write_bytes(content or (f"image-{key}-{metadata.get('group_order', 0)}".encode()))
    json_path = root / f"20261214-000001-{key}-テスト.json"
    json_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    result = ps.add_to_queue(str(image), json_path_override=str(json_path))
    assert result["ok"], result["message"]
    return result, image


def row(item_uuid):
    with sqlite3.connect(ps.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM publish_queue WHERE uuid = ?", [item_uuid]).fetchone())


def test_publish_time_is_explicit_and_per_platform(queue):
    result, _ = enqueue(queue, "abcd0001", {})
    url = "/api/queue/" + result["uuid"]
    client = ps.flask_app.test_client()
    initial = client.get(url).json
    assert initial["pixiv_published_at"] is initial["chichipui_published_at"] is None
    body = {"platform": "chichipui", "status": "uploaded"}
    assert client.put(url + "/status", json=body).status_code == 200
    assert client.get(url).json["chichipui_published_at"] is None
    assert client.put(url + "/status", json={
        **body, "published_at": "2026-12-31T23:45:00+08:00"
    }).status_code == 200
    client.put(url + "/status", json=body)
    ps.init_db()
    saved = client.get(url).json
    assert saved["chichipui_published_at"] == "2026-12-31T15:45:00.000Z"
    assert saved["pixiv_published_at"] is None
    assert saved["created_at"] == initial["created_at"]


def test_group_publish_time_only_for_submitted_pages(queue):
    ids = [enqueue(queue, f"abcd000{i}", {"group_id": "pages"})[0]["uuid"] for i in range(3)]
    stamp = "2026-12-31T15:45:00.123Z"
    client = ps.flask_app.test_client()
    assert client.put("/api/queue/group/pages/status", json={
        "platform": "pixiv", "status": "uploaded", "published_at": stamp, "uuids": ids[0]
    }).status_code == 400
    response = client.put("/api/queue/group/pages/status", json={
        "platform": "pixiv", "status": "uploaded", "published_at": stamp, "uuids": ids[:2]
    })
    assert response.json["updated"] == 2
    items = client.get("/api/queue/group/pages?all=1").json["items"]
    assert [item["pixiv_published_at"] for item in items] == [stamp, stamp, None]
    assert all(item["chichipui_published_at"] is None for item in items)


@pytest.mark.parametrize("override", [
    {"published_at": None}, {"published_at": "2026-02-30T12:00:00Z"},
    {"published_at": "2026-12-31T12:00:00"}, {"status": "uploading"},
])
def test_invalid_publish_time_leaves_status_untouched(queue, override):
    result, _ = enqueue(queue, "abcd0001", {"group_id": "pages"})
    body = {"platform": "pixiv", "status": "uploaded",
            "published_at": "2026-12-31T12:00:00Z", **override}
    for target in (result["uuid"], "group/pages"):
        response = ps.flask_app.test_client().put(f"/api/queue/{target}/status", json=body)
        assert response.status_code == 400
    assert row(result["uuid"])["pixiv_status"] == "pending"
    assert row(result["uuid"])["pixiv_published_at"] is None


def test_group_fields_are_stored_from_metadata(queue):
    first, _ = enqueue(queue, "aaaa0001", {"group_id": " serie-a ", "group_order": 2})
    second, _ = enqueue(queue, "aaaa0002", {"group_id": "serie-a", "group_index": "1"})
    third, _ = enqueue(queue, "aaaa0003", {"group_id": "serie-b"})
    solo, _ = enqueue(queue, "aaaa0004", {"title": "no group"})

    assert (row(first["uuid"])["group_id"], row(first["uuid"])["group_order"]) == ("serie-a", 2)
    assert (row(second["uuid"])["group_id"], row(second["uuid"])["group_order"]) == ("serie-a", 1)
    assert (row(third["uuid"])["group_id"], row(third["uuid"])["group_order"]) == ("serie-b", 0)
    assert (row(solo["uuid"])["group_id"], row(solo["uuid"])["group_order"]) == ("", 0)
    assert first["group_id"] == "serie-a" and "分组 serie-a" in first["message"]


def test_latest_pending_returns_whole_group_in_page_order_and_claims_it(queue):
    orders = {"ページ二": 2, "ページ一": 1, "ページ零": 0}
    uuids = {}
    for key, order in zip(("bbbb0001", "bbbb0002", "bbbb0003"), orders.values()):
        result, _ = enqueue(queue, key, {"group_id": "series-7", "group_order": order, "title": key})
        uuids[order] = result["uuid"]

    response = ps.flask_app.test_client().get("/api/queue/latest-pending?platform=pixiv")
    payload = response.json
    assert payload["code"] == 0
    assert payload["group_id"] == "series-7"
    assert payload["group_size"] == 3
    assert payload["group_claimed"] is True

    data = payload["data"]
    assert data["group_size"] == 3
    assert [item["uuid"] for item in data["group_items"]] == [uuids[0], uuids[1], uuids[2]]
    assert [item["group_order"] for item in data["group_items"]] == [0, 1, 2]
    # 组长是第一页，它的图已经在 data.image_base64 里
    assert data["uuid"] == uuids[0]
    assert data["image_base64"]
    assert all(item["image_base64"] for item in data["group_items"])
    # 整组占位：不能留着 pending 让下一次轮询把同组另一张当新稿件再发一遍
    assert {row(u)["pixiv_status"] for u in uuids.values()} == {"uploading"}
    assert ps.flask_app.test_client().get("/api/queue/latest-pending?platform=pixiv").json["code"] == 1


def test_claim_never_leaves_group_pending(queue):
    enqueue(queue, "cccc0001", {"group_id": "series-c", "group_order": 0})
    enqueue(queue, "cccc0002", {"group_id": "series-c", "group_order": 1})
    payload = ps.flask_app.test_client().get(
        "/api/queue/latest-pending?platform=pixiv&claim=never").json
    assert payload["group_claimed"] is False
    assert payload["group_size"] == 2
    assert row(payload["data"]["uuid"])["pixiv_status"] == "pending"
    assert payload["data"]["pixiv_status"] == "pending"


def test_ungrouped_item_response_keeps_old_shape(queue):
    result, _ = enqueue(queue, "dddd0001", {"title": "solo"})
    payload = ps.flask_app.test_client().get("/api/queue/latest-pending?platform=pixiv").json
    data = payload["data"]
    assert data["uuid"] == result["uuid"]
    assert "group_items" not in data
    assert "group_size" not in data
    assert payload["group_id"] == "" and payload["group_size"] == 1
    assert payload["group_claimed"] is False
    assert row(result["uuid"])["pixiv_status"] == "pending"


def test_with_base64_zero_strips_group_member_payloads(queue):
    for order, key in enumerate(("eeee0001", "eeee0002")):
        enqueue(queue, key, {"group_id": "series-e", "group_order": order})
    payload = ps.flask_app.test_client().get(
        "/api/queue/latest-pending?platform=pixiv&with_base64=0&claim=never").json
    data = payload["data"]
    assert data["image_base64"]  # 组长那份保持原样，老插件照样能发一张
    assert "image_base64" not in data["group_items"][0]
    assert "image_base64" not in data["group_items"][1]
    assert data["group_items"][1]["uuid"]


def test_group_status_endpoint_updates_all_members(queue):
    uuids = [enqueue(queue, key, {"group_id": "series-f", "group_order": i})[0]["uuid"]
             for i, key in enumerate(("ffff0001", "ffff0002"))]
    client = ps.flask_app.test_client()

    response = client.put("/api/queue/group/series-f/status",
                          json={"platform": "pixiv", "status": "uploaded"})
    assert response.status_code == 200
    body = response.json
    assert body["updated"] == 2 and set(body["uuids"]) == set(uuids)
    assert {row(u)["pixiv_status"] for u in uuids} == {"uploaded"}
    assert {row(u)["chichipui_status"] for u in uuids} == {"pending"}

    assert client.put("/api/queue/group/series-f/status",
                      json={"platform": "pixiv", "status": "pending"}).json["code"] == 0
    assert client.put("/api/queue/group/series-f/status",
                      json={"platform": "pixiv", "status": "invalid"}).status_code == 400
    assert client.put("/api/queue/group/series-f/status",
                      json={"platform": "nope", "status": "uploaded"}).status_code == 400
    assert client.put("/api/queue/group/unknown/status",
                      json={"platform": "pixiv", "status": "uploaded"}).status_code == 404

    subset = client.put("/api/queue/group/series-f/status",
                        json={"platform": "pixiv", "status": "uploaded", "uuids": [uuids[0]]}).json
    assert subset["uuids"] == [uuids[0]]
    assert row(uuids[0])["pixiv_status"] == "uploaded"
    assert row(uuids[1])["pixiv_status"] == "pending"


def test_group_detail_and_list_filter(queue):
    uuids = [enqueue(queue, key, {"group_id": "series-g", "group_order": i})[0]["uuid"]
             for i, key in enumerate(("99990001", "99990002"))]
    enqueue(queue, "99990003", {"title": "solo"})
    client = ps.flask_app.test_client()

    detail = client.get("/api/queue/group/series-g").json
    assert detail["group_size"] == 2
    assert [item["uuid"] for item in detail["items"]] == uuids
    assert all("image_base64" not in item for item in detail["items"])

    client.put(f"/api/queue/{uuids[0]}/status", json={"platform": "pixiv", "status": "uploaded"})
    assert client.get("/api/queue/group/series-g").json["group_size"] == 1
    assert client.get("/api/queue/group/series-g?all=1").json["group_size"] == 2
    assert client.get("/api/queue/group/unknown").status_code == 404

    listing = client.get("/api/queue?group_id=series-g").json
    assert listing["total"] == 2


def test_missing_member_is_quarantined_but_rest_of_group_still_publishes(queue):
    results = [enqueue(queue, key, {"group_id": "series-h", "group_order": i})
               for i, key in enumerate(("88880001", "88880002", "88880003"))]
    broken = results[1][1]
    broken.unlink()

    payload = ps.flask_app.test_client().get("/api/queue/latest-pending?platform=pixiv").json
    assert payload["group_size"] == 2
    assert [item["uuid"] for item in payload["data"]["group_items"]] == [
        results[0][0]["uuid"], results[2][0]["uuid"]]
    assert row(results[1][0]["uuid"])["pixiv_status"] == "error"
    assert "图片文件不存在" in row(results[1][0]["uuid"])["error_message"]


def test_init_db_backfills_group_fields_for_existing_rows(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy-group.db"
    monkeypatch.setattr(ps, "DB_PATH", str(db_path))
    ps.init_db()
    image = tmp_path / "legacy.png"
    image.write_bytes(b"legacy")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """INSERT INTO publish_queue (uuid, image_path, image_md5, metadata)
               VALUES ('legacy', ?, 'hash', ?)""",
            [str(image), json.dumps({"group_id": "series-legacy", "group_index": 3})],
        )
    ps.init_db()
    assert (row("legacy")["group_id"], row("legacy")["group_order"]) == ("series-legacy", 3)


def test_gui_shows_and_edits_group_column(queue, monkeypatch):
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    result, _ = enqueue(queue, "77770001", {"group_id": "series-gui", "group_order": 4})
    monkeypatch.setattr(ps, "CONFIG_FILE", str(queue / "config.json"))
    monkeypatch.setattr(ps, "port_is_available", lambda port: False)
    window = ps.PublishServerWindow()
    try:
        assert window.table.columnCount() == 10
        assert window.table.horizontalHeaderItem(8).text() == "Pixiv 发布时间"
        assert window.table.horizontalHeaderItem(9).text() == "Chichi-pui 发布时间"
        assert window.table.horizontalHeaderItem(7).text() == "分组"
        assert window.table.item(0, 7).text() == "series-gui"
        assert "组内顺序 4" in window.table.item(0, 7).toolTip()
        window.table.item(0, 7).setText("series-gui-b")
        assert row(result["uuid"])["group_id"] == "series-gui-b"
    finally:
        window._refresh_timer.stop()
        window.close()
        window.deleteLater()
        app.processEvents()
