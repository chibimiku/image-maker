import base64
import json
from pathlib import Path

from PIL import Image
import pytest
import requests

from tools import nano_banana_gen as cli


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(cli.api, "resolve_api_key", lambda cfg, node: cfg.get("api_key", ""))
    monkeypatch.setattr(cli.api, "apply_env_nodes", lambda config: config)
    monkeypatch.setattr(cli.api, "http_post", lambda *a, **kw: pytest.fail("unexpected network call"))


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"apis":{"aigc2d":{"api_key":"fake-token","timeout":333}}}', encoding="utf8")
    return str(path)


def test_ordered_references_reach_production_backend(config, tmp_path, monkeypatch, capsys):
    refs = [tmp_path / "first.png", tmp_path / "second.png"]
    for path, color in zip(refs, ("red", "blue")):
        Image.new("RGB", (32, 32), color).save(path)
    calls = []
    output = b"x" * 2048

    def post(url, **kwargs):
        calls.append((url, kwargs))
        response = requests.Response()
        response.status_code = 200
        part = {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(output).decode()}}
        response._content = json.dumps({"candidates": [{"content": {"parts": [part]}}]}).encode()
        return response

    monkeypatch.setattr(cli.api, "http_post", post)
    target = tmp_path / "result"
    code = cli.main(["--config", config, "--prompt", "paint", "--image", str(refs[0]),
                     "--image", str(refs[1]), "--instructions", "ink", "--post-instructions", "finish",
                     "--aspect-ratio", "2:3", "--output-dir", str(target), "--prefix", "work"])
    assert code == 0
    stdout = capsys.readouterr().out
    assert "fake-token" not in stdout
    saved, = json.loads(stdout)["saved_files"]
    assert Path(saved).parent == target and Path(saved).name.startswith("work_")
    assert Path(saved).read_bytes() == output
    (url, kwargs), = calls
    assert url == "https://new.aigc2d.com/v1beta/models/gemini-nano-banana-3:generateContent"
    assert kwargs["timeout"] == 333 and kwargs["headers"]["x-goog-api-key"] == "fake-token"
    payload = kwargs["json"]
    assert payload["generationConfig"]["imageConfig"] == {"imageSize": "2K", "aspectRatio": "2:3"}
    first, a, b, last = payload["contents"][0]["parts"]
    assert first["text"].split() == ["ink", "paint"] and last == {"text": "finish"}
    assert [part["inline_data"]["data"] for part in (a, b)] == [
        cli.api.to_base64_compressed(str(path))[1] for path in refs]


def test_preview_original_plan_and_overrides(tmp_path, config, capsys):
    original = Path(config).read_bytes()
    plan = tmp_path / "job.json"
    job = dict(id="case-1", prompt="scene", instructions="style direction", post_instructions="after",
               style_key="custom", images=[], aspect_ratio="2:3", model=cli.MODEL, resolution="2K")
    plan.write_text(json.dumps(job), encoding="utf-8-sig")
    assert cli.main(["--config", config, "--plan", str(plan), "--dry-run", "--resolution", "4K",
                     "--timeout", "1800", "--json"]) == 0
    stdout = capsys.readouterr().out
    assert "fake-token" not in stdout
    row, = json.loads(stdout)["results"]
    for key in ("id", "prompt", "instructions", "post_instructions", "aspect_ratio", "model"):
        assert row[key] == job[key]
    assert row["request_timeout"] == 1800 and row["retry_limit"] == 0
    assert row["resolution"] == "4K" and not row["face_quality_boost"]
    assert Path(config).read_bytes() == original


def test_style_after_user_material_and_multiline_prompt(tmp_path, config, capsys, monkeypatch):
    material, style = tmp_path / "material.png", tmp_path / "style.png"
    for path in (material, style):
        Image.new("RGB", (32, 32)).save(path)
    monkeypatch.setattr(cli, "load_styles_file", lambda _: {
        "demo": {"enabled": True, "prompt": "ink wash", "ref_image": str(style)}})
    prompt = tmp_path / "scene.txt"
    prompt.write_text("line one\nline two", encoding="utf-8-sig")
    target = tmp_path / "output"
    assert cli.main(["--config", config, "--prompt-file", str(prompt), "--image", str(material),
                     "--output-dir", str(target), "--style", "demo", "--dry-run"]) == 0
    row, = json.loads(capsys.readouterr().out)["results"]
    assert row["reference_images"] == [str(material), str(style)]
    assert row["style_record"]["channel"] == "gemini"
    assert row["prompt"] == "line one\nline two"
    assert not target.exists()


@pytest.mark.parametrize("bad", [{"images": ["missing.png"]}, {"images": "file.png"},
                                 {"model": "x?key=1"}, {"prefix": "../bad"}, {"aspect_ratio": "bad"}])
def test_preflight_entire_batch_before_sending(bad, config, tmp_path, capsys):
    plan = tmp_path / "jobs.json"
    plan.write_text(json.dumps([{"prompt": "ok"}, dict(prompt="bad", **bad)]), encoding="utf8")
    assert cli.main(["--config", config, "--plan", str(plan)]) == 2
    assert json.loads(capsys.readouterr().out)["error"]


def test_failed_job_does_not_hide_success(config, tmp_path, capsys, monkeypatch):
    plan = tmp_path / "jobs.json"
    plan.write_text('[{"prompt":"first"},{"prompt":"second"}]', encoding="utf8")
    calls = []

    def generate(**kwargs):
        calls.append(kwargs["prompt"])
        return [] if len(calls) == 1 else ["ok.png"]

    monkeypatch.setattr(cli.api, "generate_image_aigc2d", generate)
    assert cli.main(["--config", config, "--plan", str(plan), "--output-dir", str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert calls == ["first", "second"]
    assert report["failures"] == 1 and report["results"][0]["error"]
    assert report["saved_files"] == ["ok.png"]


def test_no_key_needed_for_preview_but_required_to_send(config, capsys):
    Path(config).write_text("{}", encoding="utf8")
    args = ["--config", config, "--prompt", "test"]
    assert cli.main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["reference_images"] == []
    assert cli.main(args) == 2
    assert "api" in json.loads(capsys.readouterr().out)["error"]


def test_rejects_other_host(config, capsys):
    Path(config).write_text('{"apis":{"aigc2d":{"base_url":"https://example.org"}}}', encoding="utf8")
    assert cli.main(["--config", config, "--prompt", "test", "--dry-run"]) == 2
    assert "new.aigc2d.com" in json.loads(capsys.readouterr().out)["error"]
