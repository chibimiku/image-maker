# -*- coding: utf-8 -*-
"""Tests for the reference-library submodule integration in Image Maker."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "submodules" / "image-maker-reference"


_APP = None


def _qapp():
    global _APP
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    _APP = app
    return app


def test_submodule_datasets_loaded():
    from modules.reference.tag_quick_ref_tab import TagQuickRefWidget, DATA_DIR

    assert Path(DATA_DIR).resolve() == (REF / "datasets").resolve()
    _qapp()
    w = TagQuickRefWidget()
    assert w.dataset_combo.count() == 1 + len(w.datasets)
    assert len(w.datasets) >= 7
    titles = {w.dataset_combo.itemData(i) for i in range(1, w.dataset_combo.count())}
    assert "Taboo Theme Reference" in titles
    assert "Lesbian Acts and Positions" in titles
    assert "WLW Couple Life References" in titles

    w.search_input.setText("骑乘")
    w.apply_filter()
    assert "全部数据源" in w.status_label.text()


def test_widget_detail_and_media_preview():
    from PyQt6.QtCore import Qt
    from modules.reference.tag_quick_ref_tab import TagQuickRefWidget

    _qapp()
    w = TagQuickRefWidget()
    role = Qt.ItemDataRole.UserRole
    found = {}

    def find(item):
        node = item.data(0, role)
        if isinstance(node, dict) and node.get("id") in ("lesbian:tribbing", "theme:noncon"):
            found[node["id"]] = item
        for i in range(item.childCount()):
            find(item.child(i))

    for i in range(w.tree.topLevelItemCount()):
        find(w.tree.topLevelItem(i))
    assert "lesbian:tribbing" in found
    assert "theme:noncon" in found

    w.tree.setCurrentItem(found["lesbian:tribbing"])
    html = w.detail_browser.toHtml()
    assert w.copy_btn.isEnabled()
    assert ("<img" in html) or ("tribadism" in html)

    w.tree.setCurrentItem(found["theme:noncon"])
    html = w.detail_browser.toHtml()
    assert "强制" in html
    assert w.copy_btn.isEnabled()


def test_wrapper_query_cli():
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "ref_query.py"), "search", "vibrator",
         "--kind", "prop", "--json"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
    )
    assert r.returncode == 0, r.stderr.decode("utf-8", "ignore")
    data = json.loads(r.stdout.decode("utf-8"))
    assert data["ok"] and data["data"]["matched"] >= 1
    assert any(x["id"].startswith("prop:") for x in data["data"]["results"])


def test_fashion_references():
    result = subprocess.check_output(
        [sys.executable, str(ROOT / "tools/ref_query.py"), "search", "洋伞",
         "--kind", "fashion", "--media", "--json"], timeout=60,
    )
    rows = json.loads(result.decode("utf-8"))["data"]["results"]
    assert any(row["id"].startswith("fashion:sorachan_lolita-") for row in rows)
    assert all(row["kind"] == "fashion" for row in rows)

    assert all(row["library"] == "image-maker-clothes" for row in rows)
    assert any("image-maker-clothes" in m["absolute_path"] for row in rows for m in row["media"])


def test_combined_library_count():
    from modules.reference.tag_quick_ref_tab import TagQuickRefWidget
    folders = [REF, REF.with_name("image-maker-clothes")]
    datasets = []
    ids = []
    for folder in folders:
        datasets.extend(json.loads((folder / "datasets/library.json").read_text("utf8"))["datasets"])
        ids.extend(row["id"] for row in json.loads((folder / "datasets/index.json").read_text("utf8"))["records"])
    out = subprocess.check_output([sys.executable, str(ROOT / "tools/ref_query.py"), "stats", "--json"])
    assert json.loads(out)["data"]["counts"]["total"] == len(ids) == len(set(ids))
    _qapp()
    widget = TagQuickRefWidget()
    assert len(widget.datasets) == len(datasets)
    assert any("image-maker-clothes" in d["_file_path"] for d in widget.datasets)
