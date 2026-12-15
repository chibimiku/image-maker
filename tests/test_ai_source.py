# -*- coding: utf-8 -*-
"""分析 JSON 的 ai_source 标注：按首图所用 AI 通道映射。"""

import json
import os
import shutil
import tempfile
import uuid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtWidgets import QApplication

import modules.image_analysis.analysis_pipeline as pipeline
import modules.image_analysis.single_analyzer as sa
from utils.ai_source import ai_source_for_channel, ai_source_for_generation


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.mark.parametrize("channel, expected", [
    ("gemini", "Gemini"),
    ("gpt-image", "ChatGPT"),
    ("gpt", "ChatGPT"),
    ("seedream", "Seedream"),
    ("seedream-gemini", "Seedream"),   # 多 AI 流程取首图 Seedream
    ("minimax-h3", "MiniMax"),
    ("moss-image", "MOSS"),
    (" GPT-Image ", "ChatGPT"),
    ("Nano Banana 3", "Gemini"),
    ("DALL·E 3", "ChatGPT"),
    ("gemini-gpt-image", "Gemini"),
    ("mossy", ""),
    ("notgemini", ""),
    ("unknown-channel", ""),
    ("", ""),
    (None, ""),
])
def test_ai_source_for_channel(channel, expected):
    assert ai_source_for_channel(channel) == expected


@pytest.mark.parametrize("kwargs, expected", [
    ({"model_name": "gemini-3-pro-image-preview"}, "Gemini"),
    ({"model_name": "gpt-image-2.6-sunburst"}, "ChatGPT"),
    ({"api_type": "aigc-2d-gpt"}, "ChatGPT"),
    ({"model_name": "doubao-seedream-5-5-261028"}, "Seedream"),
    ({"api_type": "minimax-h3", "model_name": "MiniMax-H3-Image"}, "MiniMax"),
    ({"channel": "seedream-gemini", "model_name": "gemini-3-pro-image"}, "Seedream"),
    ({"model_name": "gemini-3-pro-image", "api_type": "openai-image"}, "Gemini"),
    ({}, ""),
])
def test_ai_source_for_generation(kwargs, expected):
    assert ai_source_for_generation(**kwargs) == expected


@pytest.mark.parametrize("args, expected", [([], ""), (["--channel", "gpt"], "ChatGPT"),
                                            (["--channel", "gemini"], "Gemini")])
def test_directory_analysis_source_does_not_trigger_generation(monkeypatch, tmp_path, args, expected):
    import sys
    from unittest.mock import Mock
    from tools import analyze_fashion as cli

    monkeypatch.setattr(sys, "argv", ["analyze_fashion", "--dir", str(tmp_path), *args])
    monkeypatch.setattr(cli, "load_config", lambda: {})
    monkeypatch.setattr(cli, "find_images", lambda _: ["sample.png"])
    analyze = Mock(return_value={"title": "sample"})
    save = Mock()
    monkeypatch.setattr(cli, "analyze_single_image", analyze)
    monkeypatch.setattr(cli, "save_result_to_source", save)
    assert cli.main() == 0
    assert analyze.call_args.args[1] == {}
    assert save.call_args.args[0]["ai_source"] == expected


def test_batch_uses_one_config_for_json_and_generation():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from modules.image_analysis.batch_analyzer import BatchAnalyzerWidget

    cfg = ("https://example.invalid", "test-secret", "gpt-image-2", "aigc-2d-gpt")
    worker = object()
    widget = SimpleNamespace(
        _active_threads=[worker], active_workers={worker: 1}, log_msg=Mock(),
        auto_gen_orig_cb=Mock(), save_to_source_dir_cb=Mock(),
        get_img_config=Mock(return_value=cfg), save_img_cfg=Mock(),
        save_result=Mock(return_value="saved.json"), generate_images=Mock(),
        current_run_json_paths=[], remove_failed_image=Mock(), current_index=0,
        current_run_total=1, update_progress=Mock(), pending_images=[],
        cancel_soft_requested=False, cancel_hard_requested=False, finish_batch_processing=Mock(),
    )
    widget.auto_gen_orig_cb.isChecked.return_value = True
    widget.save_to_source_dir_cb.isChecked.return_value = False
    BatchAnalyzerWidget.on_worker_finished(widget, worker, 1, "src.png", {"title": "sample"})
    widget.get_img_config.assert_called_once_with()
    saved = {"title": "sample", "ai_source": "ChatGPT"}
    widget.save_result.assert_called_once_with(saved, "src.png")
    widget.generate_images.assert_called_once_with(saved, cfg, analysis_json_path="saved.json")


def test_analysis_to_publish_metadata(tmp_path, monkeypatch):
    import publish_server as ps

    monkeypatch.setattr(ps, "DB_PATH", str(tmp_path / "queue.db"))
    monkeypatch.setattr(ps, "CONFIG_FILE", str(tmp_path / "config.json"))
    ps.save_config({"port": ps.DEFAULT_PORT, "pixiv_enabled": True})
    ps.init_db()
    image = tmp_path / "sample.png"
    image.write_bytes(b"test")
    path = pipeline.save_step1_analysis({"pixiv_tags": ["sample"]}, str(image), channel="seedream-gemini")
    assert ps.add_to_queue(str(image), json_path_override=path)["ok"]
    data = ps.flask_app.test_client().get("/api/queue/latest-pending?platform=pixiv").json["data"]
    assert data["metadata"]["ai_source"] == "Seedream"
    assert data["metadata"]["pixiv_tags"] == ["sample"]


def _make_widget(monkeypatch):
    monkeypatch.setattr(sa, "list_esrgan_models", lambda: ["realesrgan-x4plus"])
    widget = sa.SingleAnalyzerWidget(
        config_getter_func=lambda *_a, **_k: ("https://example.invalid/v1", "test-key", "test-model"),
        img_config_getter_func=lambda *_a, **_k: ("https://example.invalid/v1", "image-key", "image-model", "openai"),
        styles_getter_func=lambda: {"默认风格": "masterpiece"},
        save_img_cfg_callback=lambda *_a, **_k: None,
        nsfw_default_getter_func=lambda: False,
        upscale_options_getter_func=lambda: {},
        outfit_style_history_getter_func=lambda: [],
        outfit_style_default_getter_func=lambda: "",
        persist_ui_state=False,
    )
    monkeypatch.setattr(widget, "_send_system_notification", lambda *a: None)
    return widget


@pytest.mark.parametrize("channel, expected", [
    ("gpt-image", "ChatGPT"),
    ("gemini", "Gemini"),
    ("seedream", "Seedream"),
    ("seedream-gemini", "Seedream"),
])
def test_single_analyzer_saved_json_has_ai_source(qapp, monkeypatch, channel, expected):
    from types import SimpleNamespace

    from PIL import Image

    tmp, owned = _workspace()
    source = os.path.join(tmp, f"src_{channel}_{uuid.uuid4().hex[:8]}.png")
    Image.new("RGB", (8, 8), "white").save(source)
    widget = _make_widget(monkeypatch)
    widget.save_to_source_dir_cb.setChecked(True)

    try:
        thread = SimpleNamespace(
            meta_thread_no=1, meta_task_hash="abc123", meta_task_id="task_0",
            last_status="success", meta_source_snapshot=source,
            meta_style_name="", meta_wardrobe={}, meta_force_gen_targets=[],
            meta_analysis_options={"save_to_source": True, "gen_targets": [], "channel": channel},
        )
        result_json = {
            "japanese_title": "测试",
            "english_description": "a girl",
            "original_english_description": "a girl",
            "aspect_ratio": "2:3",
        }
        widget.on_process_finished(thread, result_json)
        saved_path = widget._last_saved_json_path
        assert saved_path and os.path.isfile(saved_path)
        with open(saved_path, encoding="utf-8") as handle:
            saved = json.load(handle)
        assert saved["ai_source"] == expected
    finally:
        widget.close()
        _release_workspace(tmp, owned)


def test_save_step1_analysis_accepts_channel():
    tmp, owned = _workspace()
    try:
        result = {"japanese_title": "测试", "english_description": "a girl"}
        path = pipeline.save_step1_analysis(result, os.path.join(tmp, f"a_{uuid.uuid4().hex[:8]}.png"),
                                            channel="seedream-gemini")
        with open(path, encoding="utf-8") as handle:
            saved = json.load(handle)
        assert saved["ai_source"] == "Seedream"
    finally:
        _release_workspace(tmp, owned)


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kwargs):
        return self.owner.response


class _Chat:
    def __init__(self, owner):
        self.completions = _Completions(owner)


class _FakeClient:
    def __init__(self, payload):
        body = json.dumps(payload, ensure_ascii=False)
        message = type("Message", (), {"content": body, "refusal": None})()
        choice = type("Choice", (), {"message": message, "finish_reason": "stop"})()
        self.response = type("Response", (), {"choices": [choice], "model": "m", "id": "req-1"})()
        self.chat = _Chat(self)


PAYLOAD = {
    "english_description": "a girl standing in a white dress",
    "japanese_title": "少女",
    "chinese_title": "少女",
    "booru-tags": ["1girl"],
    "pixiv_tags": ["女の子"],
}


def _workspace():
    """Return a writable directory for one test.

    CI / normal runs create a fresh temp dir. Restricted sandboxes can point
    AI_SOURCE_TEST_DIR at a directory they already allow writing to.
    """
    preset = os.environ.get("AI_SOURCE_TEST_DIR", "").strip()
    if preset:
        os.makedirs(preset, exist_ok=True)
        return preset, False
    return tempfile.mkdtemp(prefix="ai-source-"), True


def _release_workspace(path, owned):
    if owned:
        shutil.rmtree(path, ignore_errors=True)


def test_pipeline_analyze_single_image_sets_ai_source(monkeypatch):
    from PIL import Image

    tmp, owned = _workspace()
    image_path = os.path.join(tmp, f"girl_{uuid.uuid4().hex[:8]}.png")
    Image.new("RGB", (8, 8), "white").save(image_path)
    monkeypatch.setattr(pipeline, "predict_local_booru_tags", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "get_local_pixiv_tag_candidates", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "step_1_analyze_image", lambda *a, **k: dict(PAYLOAD))
    monkeypatch.setattr(pipeline, "step_2_refine_description", lambda data, *a, **k: dict(data))
    monkeypatch.setattr(pipeline, "OpenAI", lambda **k: _FakeClient(PAYLOAD))
    monkeypatch.setattr(pipeline, "calculate_closest_aspect_ratio", lambda *a, **k: "2:3")

    try:
        result = pipeline.analyze_single_image(
            image_path,
            {"base_url": "https://example.invalid/v1", "api_key": "sk", "model": "m",
             "nsfw_api_key": "secondary-test-key", "nsfw_base_url": "https://secondary.invalid/v1",
             "nsfw_model": "secondary-test-model", "generation_channel": "seedream-gemini"},
            timeout_seconds=30,
            compute_gpt_prompts=False,
        )
        assert result is not None
        assert result["ai_source"] == "Seedream"
    finally:
        _release_workspace(tmp, owned)
