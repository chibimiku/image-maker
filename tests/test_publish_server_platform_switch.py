"""Pixiv 投稿开关（默认关闭）与平台显示选项。

覆盖点：
  ① 默认配置 pixiv_enabled=False：/api/config 返回 false，latest-pending?platform=pixiv 不派发，
     chichi-pui 照常派发
  ② init_db / 关闭开关时只把 pixiv 的 pending/uploading 置为 error，chichi-pui 的状态原样保留
  ③ 关闭时新入队条目 pixiv_status 直接记 error；重新打开开关后新条目恢复 pending
  ④ GUI 的「启用 Pixiv 投稿」「显示 Pixiv」「显示 Chichi-pui」控件持久化并即时生效
  ⑤ 关闭状态下的「清除已上传」按 chichi-pui=uploaded 判定（Pixiv 记 uploaded/error 均可）
"""

import json
import os
import sqlite3

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

import publish_server as ps


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "DB_PATH", str(tmp_path / "queue.db"))
    monkeypatch.setattr(ps, "CONFIG_FILE", str(tmp_path / "config.json"))
    ps.init_db()
    return tmp_path


def insert(tmp_path, name, *, pixiv="pending", chichi="pending", exists=True):
    image = tmp_path / f"{name}.png"
    if exists:
        image.write_bytes(b"image-" + name.encode())
    with sqlite3.connect(ps.DB_PATH) as conn:
        conn.execute(
            """INSERT INTO publish_queue
               (uuid, image_path, image_md5, json_path, metadata, pixiv_status, chichipui_status)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [name, str(image), "md5-" + name, str(tmp_path / f"{name}.json"),
             json.dumps({"title": name}), pixiv, chichi],
        )
    return image


def enqueue(tmp_path, key):
    image = tmp_path / f"{key}_000001-{key}.png"
    image.write_bytes(f"img-{key}".encode())
    meta = tmp_path / f"20261215-000001-{key}-t.json"
    meta.write_text(json.dumps({"title": key}), encoding="utf-8")
    result = ps.add_to_queue(str(image), json_path_override=str(meta))
    assert result["ok"], result["message"]
    return result["uuid"]


def row(item_uuid):
    with sqlite3.connect(ps.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM publish_queue WHERE uuid = ?", [item_uuid]).fetchone())


def test_switch_defaults_off_blocks_only_pixiv_dispatch(env):
    insert(env, "item")
    client = ps.flask_app.test_client()

    cfg = client.get("/api/config").json
    assert cfg["code"] == 0
    assert cfg["data"]["pixiv_enabled"] is False
    assert cfg["data"]["show_pixiv"] is True and cfg["data"]["show_chichipui"] is True

    pixiv = client.get("/api/queue/latest-pending?platform=pixiv").json
    assert pixiv["code"] == 1 and pixiv["data"] is None
    assert row("item")["pixiv_status"] == "pending"  # 没被派发也没被占位

    chichi = client.get("/api/queue/latest-pending?platform=chichipui").json
    assert chichi["code"] == 0 and chichi["data"]["uuid"] == "item"


def test_init_db_only_clears_unfinished_pixiv_status(env):
    insert(env, "p-inflight", pixiv="uploading", chichi="uploaded")
    insert(env, "c-inflight", pixiv="uploaded", chichi="uploading")
    insert(env, "both-inflight", pixiv="uploading", chichi="uploading")
    insert(env, "p-pending", pixiv="pending", chichi="uploaded")
    insert(env, "done", pixiv="uploaded", chichi="uploaded")

    ps.init_db()

    assert row("p-inflight")["pixiv_status"] == "error"
    assert row("p-inflight")["chichipui_status"] == "uploaded"
    assert row("c-inflight")["pixiv_status"] == "uploaded"
    assert row("c-inflight")["chichipui_status"] == "uploading"  # chichi 卡住的记录不动
    assert row("both-inflight")["pixiv_status"] == "error"
    assert row("both-inflight")["chichipui_status"] == "uploading"
    assert row("p-pending")["pixiv_status"] == "error"
    assert row("p-pending")["chichipui_status"] == "uploaded"
    assert row("done")["pixiv_status"] == "uploaded"


def test_enqueue_status_follows_switch_and_reenable_restores_dispatch(env):
    off_uuid = enqueue(env, "aaaa0001")
    assert row(off_uuid)["pixiv_status"] == "error"
    assert row(off_uuid)["chichipui_status"] == "pending"

    ps.save_config({"port": ps.DEFAULT_PORT, "pixiv_enabled": True})
    client = ps.flask_app.test_client()
    assert client.get("/api/config").json["data"]["pixiv_enabled"] is True

    on_uuid = enqueue(env, "aaaa0002")
    assert row(on_uuid)["pixiv_status"] == "pending"
    payload = client.get("/api/queue/latest-pending?platform=pixiv").json
    assert payload["code"] == 0 and payload["data"]["uuid"] == on_uuid


def test_gui_switches_persist_and_hide_platform_columns(env, monkeypatch):
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    insert(env, "p-inflight", pixiv="uploading", chichi="uploaded")
    monkeypatch.setattr(ps, "port_is_available", lambda port: False)
    window = ps.PublishServerWindow()
    try:
        # 默认关闭，init_db 已把 pixiv uploading 置 error，chichi 不动
        assert window.chk_pixiv_enabled.isChecked() is False
        assert row("p-inflight")["pixiv_status"] == "error"
        assert row("p-inflight")["chichipui_status"] == "uploaded"
        assert window.table.item(0, 9).text() == ""
        stamp = "2026-12-31T12:00:00.123Z"
        ps.flask_app.test_client().put("/api/queue/p-inflight/status", json={
            "platform": "chichipui", "status": "uploaded", "published_at": stamp
        })
        window._refresh_table()
        assert window.table.item(0, 9).toolTip() == stamp
        assert window.table.item(0, 9).text()
        assert window.table.item(0, 8).text() == ""

        # 显示选项：隐藏 Pixiv 列 + 筛选栏
        window.chk_show_pixiv.setChecked(False)
        assert window.table.isColumnHidden(0) is True
        assert window.table.isColumnHidden(8) is True
        assert window.table.isColumnHidden(9) is False
        assert window.table.isColumnHidden(1) is False
        assert window.filter_pixiv.isHidden() is True
        assert window.label_filter_pixiv.isHidden() is True
        assert window.filter_chichipui.isHidden() is False
        assert ps.load_config()["show_pixiv"] is False

        # 隐藏 Chichi-pui 列
        window.chk_show_chichipui.setChecked(False)
        assert window.table.isColumnHidden(1) is True
        assert window.table.isColumnHidden(9) is True
        assert window.filter_chichipui.isHidden() is True

        # 打开 Pixiv 投稿并持久化
        window.chk_pixiv_enabled.setChecked(True)
        assert ps.load_config()["pixiv_enabled"] is True

        # 关闭时把未完成的 Pixiv 任务置 error（chichi 不动）
        insert(env, "pending-pixiv", pixiv="pending", chichi="pending")
        window.chk_pixiv_enabled.setChecked(False)
        assert ps.load_config()["pixiv_enabled"] is False
        assert row("pending-pixiv")["pixiv_status"] == "error"
        assert row("pending-pixiv")["chichipui_status"] == "pending"
    finally:
        window._refresh_timer.stop()
        window.close()
        window.deleteLater()
        app.processEvents()


def test_gui_clear_uploaded_respects_disabled_switch(env, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication([])
    insert(env, "c-uploaded-p-error", pixiv="error", chichi="uploaded")
    insert(env, "c-uploaded-p-uploaded", pixiv="uploaded", chichi="uploaded")
    insert(env, "c-uploading", pixiv="error", chichi="uploading")
    insert(env, "c-pending", pixiv="error", chichi="pending")
    insert(env, "p-pending", pixiv="pending", chichi="pending")
    monkeypatch.setattr(ps, "port_is_available", lambda port: False)
    monkeypatch.setattr(ps.QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    window = ps.PublishServerWindow()
    try:
        window._clear_uploaded()
        with sqlite3.connect(ps.DB_PATH) as conn:
            left = {r[0] for r in conn.execute("SELECT uuid FROM publish_queue")}
        assert left == {"c-uploading", "c-pending", "p-pending"}
    finally:
        window._refresh_timer.stop()
        window.close()
        window.deleteLater()
        app.processEvents()
