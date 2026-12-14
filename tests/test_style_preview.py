"""Exercise real dialogs offscreen, without API credentials or any dispatch."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication, QListWidget, QPlainTextEdit
from PyQt6.QtTest import QTest

from utils import style_preview


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("channel", ["seedream", "seedream-gemini"])
def test_official_preview_excludes_credentials_and_keeps_order(app, channel, tmp_path, monkeypatch):
    from modules.image_generation.official_image_tab import OfficialImageWidget
    from modules.others import api_backend
    from utils.styles import load_styles_file
    from pathlib import Path

    styles = load_styles_file(Path("conf/config-styles.json"))
    monkeypatch.setattr(api_backend, "get_api_config", lambda **kw: {
        "base_url": "https://new.aigc2d.com", "api_key": "private-test-key"})
    widget = OfficialImageWidget(str(tmp_path / "empty.json"), lambda: styles)
    widget.update_styles(["tinkle-style"])
    widget.style.setCurrentIndex(1)
    widget.provider.setCurrentIndex(widget.provider.findData(channel))
    widget.prompt.setPlainText("red eyes")
    stages = []
    monkeypatch.setattr(style_preview, "show_preview", lambda parent, *pages: stages.extend(pages))
    widget._preview_request()
    assert len(stages) == (2 if channel == "seedream-gemini" else 1)
    assert "private-test-key" not in str(stages)
    for stage in stages:
        page = style_preview.preview_page(**stage)
        assert "red eyes" in page.findChild(QPlainTextEdit).toPlainText()
        assert page.findChild(QListWidget).count() == len(stage["paths"]) + bool(stage.get("pending_head"))
        page.deleteLater()
    assert not widget._worker
    widget.deleteLater()


def test_offline_dialog_releases_worker_after_validation(app, tmp_path):
    from utils.style_health_dialog import HealthDialog
    dialog = HealthDialog(None, {"broken": {"ref_image": str(tmp_path / "missing.png")}}, "broken")
    dialog.single.click()
    end = time.monotonic() + 5
    while dialog.worker is not None and time.monotonic() < end:
        QTest.qWait(10)
    assert dialog.single.isEnabled() and dialog.worker is None
    assert "missing.png" in dialog.output.toPlainText()
    assert "1 项错误" in dialog.output.toPlainText()
    dialog.close()
