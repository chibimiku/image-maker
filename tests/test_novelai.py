"""Isolated NovelAI contract, CLI and offscreen workflow tests."""
import base64
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import MagicMock
from zipfile import ZipFile

from PIL import Image
import pytest
import requests

from modules.others import novelai_api as nai
from modules.others import official_image_api as official
from tools import novelai_gen as cli

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def session(monkeypatch, tmp_path):
    for name in official.api._env_key_names(nai.PROVIDER, nai.DEFAULTS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAI_KEY", "test-token")
    client = MagicMock()
    client.__enter__.return_value = client
    monkeypatch.setattr(nai, "build_requests_session", lambda **kw: client)
    monkeypatch.setattr(official.api, "resolve_save_dir", lambda *args: str(tmp_path))
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    return client


def quota_response():
    return SimpleNamespace(status_code=200, json=lambda: {
        "active": True, "tier": 3, "expiresAt": 1800000000,
        "trainingStepsLeft": {"fixedTrainingStepsLeft": 1000, "purchasedTrainingSteps": 23},
        "paymentProcessorData": "private-details",
    })


def image_response(as_json=False):
    stream = io.BytesIO()
    Image.new("RGB", (64, 64), "blue").save(stream, format="PNG")
    image = stream.getvalue()
    if as_json:
        return SimpleNamespace(status_code=201, content=b"{",
                               json=lambda: {"images": [{"image": base64.b64encode(image).decode()}]})
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("../untrusted.png", image)
    return SimpleNamespace(status_code=201, content=archive.getvalue())


def test_quota_only_and_no_secrets(session, capsys):
    session.get.return_value = quota_response()
    assert cli.main(["--quota"]) == 0
    output = capsys.readouterr().out
    assert json.loads(output) == dict(anlas=1023, fixed=1000, purchased=23, tier=3,
                                      expires_at=1800000000, active=True)
    session.get.assert_called_once_with("https://image.novelai.net/user/subscription",
                                        headers={"Authorization": "Bearer test-token"},
                                        timeout=30, allow_redirects=False)
    session.post.assert_not_called()


@pytest.mark.parametrize("code", [401, 402, 429, 500])
def test_no_error_echo_or_retries(session, code):
    session.post.return_value = SimpleNamespace(status_code=code, json=lambda: {"message": "test-token"})
    with pytest.raises(ValueError, match=str(code)) as error:
        nai.generate(dict(nai.DEFAULTS, api_key="test-token"), "lake", print)
    assert "test-token" not in str(error.value)
    assert session.post.call_count == 1


def test_invalid_quota_is_not_zero_and_network_errors_are_sanitized(session):
    settings = dict(nai.DEFAULTS, api_key="test-token")
    session.get.return_value = SimpleNamespace(status_code=200, json=lambda: {"trainingStepsLeft": {}})
    with pytest.raises(ValueError, match="额度"):
        nai.get_quota(settings)
    session.get.side_effect = requests.Timeout("test-token")
    with pytest.raises(ValueError, match="超时") as error:
        nai.get_quota(settings)
    assert "test-token" not in str(error.value)


@pytest.mark.parametrize("as_json", [True, False])
def test_single_generation(session, as_json, tmp_path, capsys):
    session.post.return_value = image_response(as_json)
    args = ["--prompt", "{lake}, moon", "--negative-prompt", "blur", "--seed", "0", "--size", "1024x1024"]
    assert cli.main(args + ["--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    session.post.assert_not_called()
    assert cli.main(args) == 0
    output = capsys.readouterr()
    assert "test-token" not in str(output)
    path, = json.loads(output.out)["saved_files"]
    assert Path(path).parent == tmp_path and Path(path).name != "untrusted.png"
    with Image.open(path) as image:
        image.verify()
    session.post.assert_called_once()
    url, = session.post.call_args.args
    sent = session.post.call_args.kwargs
    assert url == "https://image.novelai.net/ai/generate-image"
    assert sent["headers"]["Authorization"] == "Bearer test-token"
    assert sent["allow_redirects"] is False
    assert sent["json"] == preview
    assert preview["input"] == "{lake}, moon" and "test-token" not in str(preview)
    params = preview["parameters"]
    assert params["width"] == params["height"] == 1024
    assert params["seed"] == 0 and params["n_samples"] == 1
    assert params["v4_prompt"]["caption"]["base_caption"] == preview["input"]
    assert params["v4_negative_prompt"]["caption"]["base_caption"] == params["negative_prompt"] == "blur"


@pytest.mark.parametrize("changes", [dict(size="820x1200"), dict(size="0x0"), dict(steps=0),
                                     dict(scale="nan"), dict(seed=-1), dict(api_key=""),
                                     dict(base_url="https://example.invalid"), dict(model="unknown")])
def test_bad_settings_never_send(session, changes):
    settings = dict(nai.DEFAULTS, api_key="test-token")
    settings.update(changes)
    with pytest.raises(ValueError):
        nai.generate(settings, "lake", print)
    session.post.assert_not_called()


def test_dry_run_selects_one_prompt(session, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("NAI_KEY")
    prompts = tmp_path / "test.json"
    prompts.write_text(json.dumps({"prompts": ["first", "second"]}), encoding="utf-8")
    args = ["--prompt-file", str(prompts), "--dry-run"]
    assert cli.main(args) == 1
    assert cli.main(args + ["--index", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["input"] == "second"
    prompts.write_text(json.dumps({"jobs": [{"prompt": "a lake"}]}), encoding="utf-8")
    assert cli.read_prompt(prompts) == "a lake"
    session.post.assert_not_called()
    session.get.assert_not_called()


def test_unsupported_inputs(session):
    with pytest.raises(ValueError, match="最多接收"):
        official.prepare_official_prompt(nai.PROVIDER, "lake", ["a", "b", "c"], {}, "")
    with pytest.raises(ValueError, match="画风"):
        official.prepare_official_prompt(nai.PROVIDER, "lake", [], {}, "style")
    with pytest.raises(ValueError, match="官方接口地址"):
        nai.get_quota(dict(nai.DEFAULTS, base_url="https://example.invalid", api_key="test-token"))
    session.get.assert_not_called()


def test_cli_offline_help_and_config(session, capsys, tmp_path):
    path = tmp_path / "conf/config.json"
    official.save_official_settings(nai.PROVIDER, path, {"size": "1216x832", "steps": 28})
    assert cli.main(["--check-config"]) == 0
    config = json.loads(capsys.readouterr().out)
    assert config["key_source"] == "env:NAI_KEY" and "test-token" not in str(config)
    assert config["steps"] == 28 and config["size"] == "1216x832"
    assert cli.main(["--list-models"]) == 0
    assert json.loads(capsys.readouterr().out) == list(nai.MODELS)
    assert cli.main(["--guide"]) == 0
    assert "location, very aesthetic, masterpiece, no text" in capsys.readouterr().out
    session.get.assert_not_called()
    session.post.assert_not_called()


def test_cli_paired_prompts_and_negative_precedence(session, capsys, tmp_path):
    official.save_official_settings(nai.PROVIDER, tmp_path / "conf/config.json", {"negative_prompt": "old"})
    args = ["--prompt-file", "novelai-example.json", "--index", "2", "--dry-run"]
    assert cli.main(args) == 0
    payload = json.loads(capsys.readouterr().out)["parameters"]
    assert len(payload["v4_prompt"]["caption"]["char_captions"]) == 2
    assert "human hands" in payload["v4_negative_prompt"]["caption"]["char_captions"][1]["char_caption"]
    for override in ("fog", ""):
        assert cli.main(args + ["--negative-prompt", override]) == 0
        assert json.loads(capsys.readouterr().out)["parameters"]["negative_prompt"] == override
    session.post.assert_not_called()


def test_nai_never_falls_back_to_chat(session, tmp_path, monkeypatch):
    api = official.api
    config = tmp_path / "config.json"
    config.write_text('{"current_api":"novelai"}', encoding="utf-8")
    monkeypatch.setattr(api, "UNIFIED_CONFIG_PATH", config)
    monkeypatch.delenv("IMAGE_MAKER_CURRENT_API", raising=False)
    resolved = api.get_api_config()
    assert resolved["api_key"] == "test-token" and resolved["model"] == nai.DEFAULTS["model"]
    assert api.list_available_models() == list(nai.MODELS)
    with pytest.raises(ValueError, match="官方接口生图"):
        api.generate_image_aigc2d("lake", config_snapshot=resolved)
    for channel in (None, nai.PROVIDER):
        with pytest.raises(ValueError, match="官方接口生图"):
            api.generate_image_whatai("lake", api_type=channel)
    with pytest.raises(ValueError, match="官方接口生图"):
        api.generate_image_dispatch(nai.PROVIDER, prompt="lake")
    session.post.assert_not_called()


def test_nai_source_and_batch_guard(session):
    from modules.image_analysis.batch_analyzer import BatchAnalyzerWidget
    from utils.ai_source import ai_source_for_channel
    for name in ("NAI", "Novel AI", nai.PROVIDER, *nai.MODELS):
        assert ai_source_for_channel(name) == "NovelAI"
    logs = []
    BatchAnalyzerWidget.generate_images(SimpleNamespace(log_msg=logs.append), {},
                                       (nai.BASE_URL, "test-token", nai.MODELS[0], nai.PROVIDER))
    assert "跳过自动生图" in logs[0]
    session.post.assert_not_called()


@pytest.mark.parametrize("mode", ["character", "character&style", "style"])
def test_precise_reference_cli(tmp_path, session, mode, capsys):
    path = tmp_path / "reference.png"
    Image.new("RGB", (128, 256), "red").save(path)
    args = ["--prompt", "lake", "--image", str(path), "--reference-mode", mode,
            "--reference-strength", "0.85", "--reference-fidelity", "0.8"]
    assert cli.main(args + ["--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)["parameters"]
    assert preview["director_reference_images"] == [str(path)]
    assert preview["director_reference_descriptions"][0]["caption"]["base_caption"] == mode
    assert preview["director_reference_secondary_strength_values"] == [0.2]
    assert preview["director_reference_strength_values"] == [0.85]
    session.post.assert_not_called()
    session.post.return_value = image_response()
    assert cli.main(args) == 0
    sent = session.post.call_args.kwargs["json"]["parameters"]
    raw, = sent["director_reference_images"]
    with Image.open(io.BytesIO(base64.b64decode(raw))) as image:
        assert image.size == (1024, 1536)
        assert image.getpixel((0, 0)) == (0, 0, 0)
        assert image.getpixel((512, 768)) == (255, 0, 0)
    session.post.assert_called_once()


def test_character_prompts_and_negative_file(session, capsys, tmp_path):
    negative = tmp_path / "negative.txt"
    negative.write_text("blur | scythe | human hands", encoding="utf-8")
    assert cli.main(["--prompt", "forest | girl, mage | other, mantis",
                     "--negative-prompt-file", str(negative), "--dry-run"]) == 0
    request = json.loads(capsys.readouterr().out)
    params = request["parameters"]
    assert request["input"] == "forest" and params["negative_prompt"] == "blur"
    assert [s["char_caption"] for s in params["v4_prompt"]["caption"]["char_captions"]] == [
        "girl, mage", "other, mantis"]
    assert [s["char_caption"] for s in params["v4_negative_prompt"]["caption"]["char_captions"]] == [
        "scythe", "human hands"]
    for key in ("v4_prompt", "v4_negative_prompt"):
        assert all(s["centers"] == [{"x": 0.5, "y": 0.5}] for s in params[key]["caption"]["char_captions"])
    assert cli.main(["--prompt", "forest", "--negative-prompt", "blur | spear"]) == 1
    assert cli.main(["--prompt", "forest | "]) == 1
    session.post.assert_not_called()


def test_style_preset_and_character_are_independent(session, tmp_path, capsys):
    char = tmp_path / "hero.png"
    art = tmp_path / "art.png"
    for path, color in ((char, "red"), (art, "blue")):
        Image.new("RGB", (1536, 1024), color).save(path)
    (tmp_path / "conf").mkdir()
    (tmp_path / "conf/config-styles.json").write_text(json.dumps({
        "ink": {"ref_image": str(art), "prompt_gpt": "do not inject this"},
        "disabled": {"ref_image": str(art), "enabled": False},
    }), encoding="utf-8")
    assert cli.main(["--list-styles"]) == 0
    assert json.loads(capsys.readouterr().out) == ["ink"]
    args = ["--prompt", "lake", "--style", "ink", "--style-strength", "0.7", "--style-fidelity", "0.8"]
    assert cli.main(args + ["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["parameters"]["director_reference_images"] == [str(art)]
    assert cli.main(args + ["--image", str(art)]) == 1
    assert cli.main(args + ["--image", str(char), "--reference-mode", "character&style"]) == 1
    session.post.assert_not_called()
    session.post.return_value = image_response()
    assert cli.main(args + ["--image", str(char)]) == 0
    sent = session.post.call_args.kwargs["json"]
    assert sent["input"] == "lake"
    p = sent["parameters"]
    assert [d["caption"]["base_caption"] for d in p["director_reference_descriptions"]] == ["character", "style"]
    assert p["director_reference_strength_values"] == [0.85, 0.7]
    assert p["director_reference_secondary_strength_values"] == [0.5, 0.2]
    assert [base64.b64decode(v) for v in p["director_reference_images"]] == [char.read_bytes(), art.read_bytes()]


def test_bad_reference_fails_before_upload(tmp_path, session):
    path = tmp_path / "reference.png"
    path.write_bytes(b"invalid")
    args = ["--prompt", "lake", "--image", str(path)]
    assert cli.main(args + ["--model", "nai-diffusion-4-full"]) == 1
    assert cli.main(args + ["--reference-strength", "1.2"]) == 1
    assert cli.main(args) == 1
    session.post.assert_not_called()


def test_settings_never_save_resolved_token(tmp_path):
    path = tmp_path / "config.json"
    settings = official.load_official_settings(nai.PROVIDER, path, resolve_key=True)
    assert settings["api_key"] == "test-token"
    official.save_official_settings(nai.PROVIDER, path, settings)
    assert "test-token" not in path.read_text(encoding="utf-8")


def test_bad_zip_is_not_saved_or_retried(session, tmp_path):
    session.post.return_value = SimpleNamespace(status_code=201, content=b"PK-invalid")
    assert cli.main(["--prompt", "lake"]) == 1
    session.post.assert_called_once()
    assert not list(tmp_path.iterdir())


def test_prompt_generator_tag_mode_is_opt_in(monkeypatch):
    from modules.image_generation import prompt_generator as pg

    client = MagicMock()
    monkeypatch.setattr(pg, "OpenAI", client)
    completion = client.return_value.chat.completions.create
    completion.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content='{"prompts":["sky"]}'))]
    for enabled in (False, True):
        worker = pg.TextPromptGenThread("test", "https://example.invalid", "test", "sky", "short", 1,
                                        nai_tags=enabled)
        worker.run()
        system = completion.call_args.kwargs["messages"][0]["content"]
        assert ("NovelAI" in system) == enabled
        assert ("negative_prompt" in system) == enabled
        assert (nai.DEFAULTS["model"] in completion.call_args.kwargs["messages"][1]["content"]) == enabled

    pair = {"prompt": "1girl, sky | girl, black hair", "negative_prompt": "blur | hat"}
    completion.return_value.choices = [SimpleNamespace(message=SimpleNamespace(
        content=json.dumps({"prompts": [pair]})))]
    received = []
    worker.finish_signal.connect(received.extend)
    worker.run()
    assert received == [pair]


def test_gui_prompt_to_preview_quota_and_image(session, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QApplication, QPushButton
    from PyQt6.QtTest import QTest
    from modules.image_generation.official_image_tab import OfficialImageSettings, OfficialImageWidget
    from modules.image_generation.prompt_generator import PromptGeneratorWidget
    from utils import style_preview

    app = QApplication.instance() or QApplication([])
    config = tmp_path / "config.json"
    config.write_text('{"existing": true}', encoding="utf-8")
    settings = OfficialImageSettings(config)
    settings.select_provider(nai.PROVIDER)
    settings.currentWidget().findChild(QPushButton).click()
    saved = json.loads(config.read_text(encoding="utf-8"))
    assert saved["existing"] and "test-token" not in str(saved)
    assert saved[official.CONFIG_NODE][nai.PROVIDER]["model"] == nai.DEFAULTS["model"]
    art = tmp_path / "art.png"
    Image.new("RGB", (1536, 1024), "blue").save(art)
    widget = OfficialImageWidget(config, lambda: {"ink": {"ref_image": str(art)}})
    widget.update_styles(["ink"])
    widget.prompt.setPlainText("other provider")
    grid = PromptGeneratorWidget(lambda: (), lambda: (), lambda: {}, lambda: None)
    grid.nai_requested.connect(widget.edit_nai_prompt)
    grid.populate_grid(["original"])
    cell = grid.grid_layout.itemAt(0).widget()
    cell.text_edit.setPlainText("edited text")
    cell.nai_btn.click()
    assert widget.provider.currentData() == nai.PROVIDER and widget.image_section.isHidden()
    assert widget.prompt.toPlainText() == "other provider"
    widget.nai_negative.setText("blur")
    pages = []
    monkeypatch.setattr(style_preview, "show_preview", lambda parent, page: pages.append(page))
    widget.preview_request.click()
    assert "test-token" not in str(pages)
    ref = tmp_path / "reference.png"
    Image.new("RGB", (1536, 1024), "red").save(ref)
    widget.nai_mode.setCurrentIndex(widget.nai_mode.findData("character&style"))
    widget.nai_references.set_paths([str(ref)])
    widget.preview_request.click()
    assert pages[1]["paths"] == [str(ref)]
    assert "character&style" in pages[1]["prompt"]
    widget.nai_mode.setCurrentIndex(widget.nai_mode.findData("character"))
    widget.nai_style.setCurrentIndex(widget.nai_style.findData("ink"))
    widget.preview_request.click()
    assert pages[2]["paths"] == [str(ref), str(art)]
    assert json.loads(pages[2]["prompt"])["parameters"]["director_reference_strength_values"] == [0.85, 0.7]
    widget.nai_style.setCurrentIndex(0)
    widget.nai_references.clear()
    preview = json.loads(pages[0]["prompt"])
    assert preview["input"] == "edited text" and preview["parameters"]["negative_prompt"] == "blur"
    session.get.assert_not_called()
    session.post.assert_not_called()

    def wait_done():
        end = time.monotonic() + 5
        while widget._worker is not None and time.monotonic() < end:
            QTest.qWait(10)
        assert widget._worker is None and widget.generate.isEnabled() and widget.quota_button.isEnabled()

    session.get.return_value = quota_response()
    widget.quota_button.click()
    wait_done()
    assert "1,023 Anlas" in widget.status.text()
    session.post.assert_not_called()
    session.post.return_value = image_response()
    widget.generate.click()
    wait_done()
    assert widget.files.count() == 1
    sent = session.post.call_args.kwargs["json"]
    assert 0 <= sent["parameters"].pop("seed") < 2**32
    assert sent == preview
    for item in (widget, settings, grid):
        item.close()
    app.processEvents()


def test_app_nai_channel_and_editor(session, monkeypatch, tmp_path):
    import app
    from PyQt6.QtWidgets import QApplication, QDialog, QPushButton, QTextBrowser
    from modules.image_generation import single_gen_debug_tab as debug

    qt = QApplication.instance() or QApplication([])
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"current_api": "whatup", "unrelated": 73,
                                  "apis": {"whatup": {"model": "nano-banana-2", "custom": "keep"}}}),
                      encoding="utf-8")
    for name in ("CONFIG_FILE", "CONFIG_IMAGE_FILE"):
        monkeypatch.setattr(app, name, str(config))
    monkeypatch.delenv("IMAGE_MAKER_CURRENT_API", raising=False)
    monkeypatch.setattr(debug, "SINGLE_DEBUG_UI_STATE_FILE", str(tmp_path / "debug.json"))
    window = app.AppWindow()
    window.api_type_combo.setCurrentText(nai.PROVIDER)
    assert window.generic_image_panel.isHidden() and not window.nai_panel.isHidden()
    assert "NAI_KEY" in window.nai_summary.text() and "test-token" not in window.nai_summary.text()
    assert window.get_img_config() == (nai.BASE_URL, "test-token", nai.DEFAULTS["model"], nai.PROVIDER)
    window.nai_settings_btn.click()
    settings = window.official_image_settings
    assert settings.currentWidget() == settings.pages[nai.PROVIDER]
    settings.currentWidget().findChild(QPushButton).click()
    window.nai_generate_btn.click()
    editor = window.official_image_tab
    assert window.generation_tabs.currentWidget() is editor and editor.provider.currentData() == nai.PROVIDER
    pages = []
    monkeypatch.setattr(QDialog, "exec", lambda dialog: pages.append(dialog.findChild(QTextBrowser).toPlainText()))
    editor._show_nai_guide()
    assert "very aesthetic" in pages[0]
    editor.nai_light.click()
    assert editor.nai_negative.text() == cli.read_prompt(nai.UC_LIGHT)
    grid = window.prompt_generator_tab
    assert grid.nai_tags.isChecked()
    window.single_analyzer_tab.current_refine_desc = "a sailor holding a lantern"
    window.single_analyzer_tab.preview_request.menu().actions()[-1].trigger()
    assert window.generation_tabs.currentWidget() is grid
    assert grid.keyword_input.text() == "a sailor holding a lantern"
    grid.populate_grid(["1girl, blue sky"])
    grid.grid_layout.itemAt(0).widget().gen_btn.click()
    assert editor.nai_prompt.toPlainText() == "1girl, blue sky"
    editor.nai_prompt.clear()
    editor.nai_negative.clear()
    grid.clear_grid()
    grid.populate_grid([{"prompt": "1girl, lake", "negative_prompt": "blur"}])
    pair = grid.grid_layout.itemAt(0).widget()
    pair.nai_negative.setText("watermark")
    pair.nai_btn.click()
    assert editor.nai_negative.text() == "watermark" and editor.nai_prompt.toPlainText() == "1girl, lake"
    ref = tmp_path / "character.png"
    Image.new("RGB", (16, 32), "blue").save(ref)
    single = window.single_gen_debug_tab
    assert single.channel_combo.currentText() == single.NAI_CHANNEL
    single.prompt_edit.setPlainText("1girl, lake")
    single.attach_image_paths = [str(ref)]
    single.generate_btn.click()
    assert editor.nai_prompt.toPlainText() == "1girl, lake"
    assert editor.nai_references.paths() == [str(ref)] and editor.nai_mode.currentData() == "character"
    saved = json.loads(config.read_text(encoding="utf-8"))
    assert "test-token" not in str(saved) and saved["unrelated"] == 73
    assert saved["current_api"] == nai.PROVIDER and nai.PROVIDER not in saved["apis"]
    assert saved["apis"]["whatup"]["custom"] == "keep"
    window.close()
    window = app.AppWindow()
    assert window.api_type_combo.currentText() == nai.PROVIDER and not window.nai_panel.isHidden()
    window.api_type_combo.setCurrentText("whatup")
    assert window.nai_panel.isHidden() and window.img_model_combo.currentText() == "nano-banana-2"
    assert not window.prompt_generator_tab.nai_tags.isChecked()
    assert json.loads(config.read_text(encoding="utf-8"))["current_api"] == "whatup"
    window.close()
    qt.processEvents()
    session.get.assert_not_called()
    session.post.assert_not_called()
