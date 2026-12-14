"""tools/gpt_image2_gen.py CLI 测试（不发真实请求）。"""
import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.others import api_backend

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="
)


def load_cli_module():
    spec = importlib.util.spec_from_file_location("gpt_image2_gen_cli", REPO_ROOT / "tools" / "gpt_image2_gen.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli():
    return load_cli_module()


def test_timeout_override_updates_independent_gpt_copy(cli, tmp_path):
    path = tmp_path / "timeout.json"
    source = {"apis": {"aigc-2d-gpt": {"timeout": 600}},
              "gpt_image_workflow": {"timeout_seconds": 600, "same_as_gemini": False}}
    path.write_text(json.dumps(source), encoding="utf-8")
    temporary, cleanup = cli._config_with_timeout(str(path), "aigc-2d-gpt", 900)
    try:
        copy = json.loads(Path(temporary).read_text(encoding="utf-8"))
        assert copy["apis"]["aigc-2d-gpt"]["timeout"] == 900
        assert copy["gpt_image_workflow"]["timeout_seconds"] == 900
        assert json.loads(path.read_text()) == source
    finally:
        cleanup()


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "config-image.json"
    path.write_text(
        json.dumps(
            {
                "apis": {
                    "aigc-2d-gpt": {
                        "base_url": "https://example.invalid/v1",
                        "api_key": "test-key",
                        "model": "gpt-image-2",
                        "timeout": 30,
                        "max_retries": 0,
                    },
                    "autodl": {
                        "base_url": "https://autodl.invalid/api/v1",
                        "api_key": "autodl-key",
                        "model": "gpt-image-2",
                        "timeout": 30,
                        "max_retries": 0,
                    },
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return str(path)


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200
        self.encoding = "utf-8"

    def json(self):
        return self._payload

    @property
    def text(self):
        return json.dumps(self._payload)

    def raise_for_status(self):
        pass


def test_list_sites_prints_both_sites(cli, config_path, capsys):
    assert cli.main(["--config", config_path, "--list-sites"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "new.aigc2d" in out and "autodl" in out
    assert "aigc-2d-gpt" in out
    assert "1024x1536" in out
    assert "常用模型" in out and "gpt-image-2.5-flare" in out


def test_list_models_prints_only_gpt_image_family(cli, config_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "list_available_models",
        lambda **_kwargs: ["Kimi-K3", "gpt-image-2", "gpt-image-2.5-flare", "gpt-image-2.5-sunburst"],
    )

    assert cli.main(["--config", config_path, "--list-models"]) == cli.EXIT_OK

    out = capsys.readouterr().out
    assert "gpt-image-2.5-flare" in out
    assert "gpt-image-2.5-sunburst" in out
    assert "ChatGPT Images 2.5" in out
    assert "Kimi-K3" not in out
    assert "另有 1 个文本/视频等模型未列出" in out


def test_list_models_without_api_key_is_usage_error(cli, config_path, tmp_path, capsys):
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    payload["apis"]["aigc-2d-gpt"]["api_key"] = ""
    broken = tmp_path / "config-no-key.json"
    broken.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    assert cli.main(["--config", str(broken), "--list-models"]) == cli.EXIT_USAGE
    assert "缺少 api_key" in capsys.readouterr().out


def test_dry_run_aigc2d_shows_generations_endpoint_and_payload(cli, config_path, capsys):
    code = cli.main(["--config", config_path, "--prompt", "一只猫", "--size", "auto", "--dry-run"])
    assert code == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "https://example.invalid/v1/images/generations" in out
    assert '"size": "1440x1440"' in out
    assert "DRY-RUN" in out


def test_dry_run_with_image_switches_to_edits(cli, config_path, tmp_path, capsys):
    image = tmp_path / "ref.png"
    image.write_bytes(TINY_PNG)
    code = cli.main(["--config", config_path, "--prompt", "改背景", "--image", str(image), "--dry-run"])
    assert code == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "https://example.invalid/v1/images/edits" in out


def test_dry_run_autodl_uses_v1_images_path(cli, config_path, capsys):
    code = cli.main(["--config", config_path, "--site", "autodl", "--prompt", "一只猫", "--size", "1792x1024", "--dry-run"])
    assert code == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "https://autodl.invalid/api/v1/images/generations" in out
    assert "1792x1024" in out


def test_missing_prompt_is_usage_error(cli, config_path, capsys):
    assert cli.main(["--config", config_path]) == cli.EXIT_USAGE
    assert "需要 --prompt" in capsys.readouterr().out


@pytest.mark.parametrize("style_args", [[], ["--style", "tinkle-style"]])
def test_edit_mode_requires_image(cli, config_path, capsys, style_args):
    code = cli.main(["--config", config_path, "--mode", "edit", "--prompt", "改一下", *style_args])
    assert code == cli.EXIT_USAGE
    assert "至少需要 1 张" in capsys.readouterr().out


def test_missing_image_is_usage_error(cli, config_path, tmp_path, capsys):
    code = cli.main(["--config", config_path, "--prompt", "x", "--image", str(tmp_path / "nope.png")])
    assert code == cli.EXIT_USAGE
    assert "参考图不存在" in capsys.readouterr().out


def test_run_saves_image_via_aigc2d_channel(cli, config_path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _FakeResponse({"data": [{"b64_json": base64.b64encode(TINY_PNG).decode()}], "output_format": "png"})

    monkeypatch.setattr(api_backend, "http_post", fake_post)

    code = cli.main([
        "--config", config_path,
        "--prompt", "一位少女站在海边",
        "--size", "1024x1536",
        "--quality", "medium",
        "--output-subdir", "cli-test",
        "--prefix", "unitcli",
        "--json",
    ])

    assert code == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "SAVED " in out
    assert captured["url"] == "https://example.invalid/v1/images/generations"
    assert captured["kwargs"]["json"]["size"] == "1024x1536"
    assert captured["kwargs"]["json"]["quality"] == "medium"
    saved = list((tmp_path / "data").rglob("unitcli_*.png"))
    assert len(saved) == 1
    assert saved[0].read_bytes() == TINY_PNG
    assert '"saved_files"' in out


def test_prompt_file_supports_size_override(cli, config_path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    captured = []

    def fake_post(url, **kwargs):
        captured.append(kwargs)
        return _FakeResponse({"data": [{"b64_json": base64.b64encode(TINY_PNG).decode()}], "output_format": "png"})

    monkeypatch.setattr(api_backend, "http_post", fake_post)

    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text(
        "# 注释行\n9:16|纵向构图\n2304x1536|横向构图\n普通一行\n",
        encoding="utf-8",
    )

    code = cli.main(["--config", config_path, "--prompt-file", str(prompt_file), "--output-subdir", "cli-batch"])

    assert code == cli.EXIT_OK
    sizes = [item["json"]["size"] for item in captured]
    assert sizes == ["1088x1920", "2304x1536", "1168x1760"]  # 最后一行用站点默认比例
    assert len(list((tmp_path / "data").rglob("*.png"))) == 3


def test_run_failure_returns_exit_1(cli, config_path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def fake_post(url, **kwargs):
        return _FakeResponse({"error": {"message": "moderation_blocked"}})

    monkeypatch.setattr(api_backend, "http_post", fake_post)

    code = cli.main(["--config", config_path, "--prompt", "x", "--output-subdir", "cli-fail"])

    assert code == cli.EXIT_FAIL
    assert "失败" in capsys.readouterr().out


def test_timeout_override_writes_temp_config(cli, config_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_post(url, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return _FakeResponse({"data": [{"b64_json": base64.b64encode(TINY_PNG).decode()}], "output_format": "png"})

    monkeypatch.setattr(api_backend, "http_post", fake_post)

    code = cli.main(["--config", config_path, "--prompt", "x", "--timeout", "123", "--output-subdir", "cli-timeout"])

    assert code == cli.EXIT_OK
    assert seen["timeout"] == 123
    # 原配置文件不被改写
    assert json.loads(Path(config_path).read_text(encoding="utf-8"))["apis"]["aigc-2d-gpt"]["timeout"] == 30


@pytest.mark.parametrize('status', ['finished', 'fallback'])
def test_checkpoint_cli_uses_audit_resume_and_reports_incomplete_result(cli, monkeypatch, status):
    from utils import refine_state, gpt_image_refine
    calls = []
    monkeypatch.setattr(refine_state, 'resume_plan', lambda *a, **kw: {
        'stage': 'background', 'audit_only': True, 'remaining': ('background', 'clothing', 'whole'),
        'source': 'source.png', 'selected': 'source.png'})
    monkeypatch.setattr(gpt_image_refine, 'refine_image', lambda *a, **kw: calls.append(kw) or 'refined.jpg')
    monkeypatch.setattr(refine_state, 'find_record', lambda p: ('child-refine.json', {'status': status}))
    code = cli.main(['--refine-record', 'parent-refine.json', '--refine-resume-audit'])
    assert code == (cli.EXIT_OK if status == 'finished' else cli.EXIT_FAIL)
    assert calls[0]['resume_audit_only'] is True
    assert calls[0]['resume_record'] == 'parent-refine.json'
    assert calls[0]['start_stage'] == 'background' and not calls[0]['force_candidate']


def test_checkpoint_cli_dry_run_never_calls_refine(cli, monkeypatch):
    from utils import refine_state, gpt_image_refine
    monkeypatch.setattr(refine_state, 'resume_plan', lambda *a, **kw: {
        'stage': 'whole', 'audit_only': False, 'remaining': ('whole',),
        'source': 'source.png', 'selected': 'clothing.jpg'})
    monkeypatch.setattr(gpt_image_refine, 'refine_image', lambda *a, **kw: pytest.fail('dry-run sent a request'))
    assert cli.main(['--refine-record', 'parent-refine.json', '--dry-run']) == cli.EXIT_OK


def test_dry_run_sunburst_max_keeps_quality_and_routes_by_style_image(cli, config_path, tmp_path, capsys):
    image = tmp_path / "ref.png"
    image.write_bytes(TINY_PNG)
    code = cli.main(["--config", config_path, "--prompt", "new scene",
                    "--model", "gpt-image-2.5-sunburst", "--quality", "max",
                    "--image", str(image), "--mode", "generate", "--dry-run"])
    assert code == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "/images/edits" in out and '"quality": "max"' in out


@pytest.mark.parametrize("mode,with_material,task", [
    ("generate", False, "text"), ("generate", True, "material"), ("edit", True, "edit")])
def test_style_record_matches_backend_inputs(cli, config_path, tmp_path, monkeypatch, mode, with_material, task):
    from PIL import Image
    source = tmp_path / "user.png"
    ref = tmp_path / "style.png"
    output = tmp_path / "return.png"
    Image.new("RGB", (128, 128), "teal").save(ref)
    Image.new("RGB", (128, 128), "black").save(source)
    config = tmp_path / "styles.json"
    config.write_text(json.dumps({"ink": {"ref_image": str(ref), "prompt_gpt": "Edges: wash"}}))
    seen = []
    def fake(args, site, api_type, prompt, size):
        seen.extend(args.image)
        output.write_bytes(TINY_PNG)
        assert ("complete base image" in prompt) == (mode == "edit")
        return [str(output)]
    monkeypatch.setattr(cli, "_run_one", fake)
    args = ["--config", config_path, "--styles-file", str(config), "--style", "ink",
            "--prompt", "new shirt", "--mode", mode]
    if with_material:
        args.extend(["--image", str(source)])
    assert cli.main(args) == cli.EXIT_OK
    rec = json.loads(Path(str(output) + ".style.json").read_text(encoding="utf8"))
    assert rec["task"] == task and rec["channel"] == "gpt"
    assert [row["path"] for row in rec["references"]] == seen
    assert rec["references"][-1]["role"] == "style_full"


def test_app_settings_style_routing_and_batch_reference_order(cli, config_path, tmp_path):
    import hashlib
    from PIL import Image

    ref = tmp_path / "style.png"
    Image.new("RGB", (200, 200), "teal").save(ref)
    spec = {"role": "hair", "box": [0, 0, 0.5, 0.5],
            "source_sha256": hashlib.sha256(ref.read_bytes()).hexdigest()}
    styles = {"ink": {"prompt_gpt": "Edges: wash", "ref_image": str(ref),
                      "reference_details_enabled": True, "reference_detail_crops": [spec]}}
    config = json.loads(Path(config_path).read_text(encoding="utf8"))
    config["gpt_image2"] = {"site": "new.aigc2d", "style": "ink", "sites": {"new.aigc2d": {
        "model": "gpt-image-2.6-sunburst-c", "size": "1024x1536", "quality": "high", "n": 5}}}
    Path(config_path).write_text(json.dumps(config), encoding="utf8")
    args = cli.build_parser().parse_args(["--config", str(config_path), "--app-settings",
                                         "--image", "content.png", "--quality", "medium"])
    cli.apply_saved_image_settings(args)
    assert (args.site, args.model, args.size, args.quality, args.n) == (
        "new.aigc2d", "gpt-image-2.6-sunburst-c", "1024x1536", "medium", None)
    batch = cli._apply_style(args, [("river", None), ("street", None)], styles)
    assert len(args.image) == 3 and args.image[0] == "content.png" and args.image[-1] == str(ref)
    for prompt, _ in batch:
        assert "Image 2: hair" in prompt and "Image 3: full style reference" in prompt


def test_cli_style_applies_generation_rules_once_per_prompt(cli, config_path, tmp_path, capsys):
    ref = tmp_path / "style.png"
    ref.write_bytes(TINY_PNG)
    styles_file = tmp_path / "styles.json"
    styles_file.write_text(json.dumps({"sample": {
        "prompt_gpt": "Edges: thin blue pencil",
        "ref_image": str(ref),
        "motif_enabled": True,
        "motif_clauses": ["tiny ink flecks"],
        "repaint_clauses": ["Edit-specific clause"],
        "generation_rendering_clauses": ["Keep crisp seams on adjacent shapes."],
    }}), encoding="utf-8")
    subjects = ["wind rolling over grassy dunes", "two bicycles crossing a bridge"]
    code = cli.main(["--config", config_path, "--styles-file", str(styles_file),
                     "--style", "sample", "--prompt", subjects[0], "--prompt", subjects[1],
                     "--dry-run"])
    assert code == cli.EXIT_OK
    output = capsys.readouterr().out
    requests = [json.loads(line.split("请求体: ", 1)[1])
                for line in output.splitlines() if "请求体: " in line]
    assert len(requests) == 2 and output.count("参考图=1") == 2
    for subject, request in zip(subjects, requests):
        prompt = request["prompt"]
        assert prompt.index("OPTIONAL STYLE MOTIFS") < prompt.index(subject) < prompt.index("RENDERING LANGUAGE")
        assert prompt.count("tiny ink flecks") == 1
        assert "Keep crisp seams on adjacent shapes." in prompt
        assert "real occlusion" in prompt
        assert "Edit-specific clause" not in prompt
        assert "IMAGE ROLES" not in prompt


@pytest.mark.parametrize("model, expected", [("gpt-image-2", "1920x1088"), ("gpt-image-1.5", "1536x1024")])
def test_app_settings_auto_size_uses_selected_model(cli, config_path, tmp_path, model, expected):
    from PIL import Image

    image = tmp_path / "wide.png"
    Image.new("RGB", (160, 90)).save(image)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    config["gpt_image2"] = {"size": "auto-follow-input"}
    Path(config_path).write_text(json.dumps(config), encoding="utf-8")
    args = cli.build_parser().parse_args(["--config", config_path, "--app-settings",
                                         "--image", str(image), "--model", model])
    cli.apply_saved_image_settings(args)
    assert args.size == expected


@pytest.mark.parametrize("mode, has_linework", [("generate", True), ("edit", False)])
def test_cli_linework_uses_authoring_mode_without_preset(cli, config_path, tmp_path, capsys, mode, has_linework):
    content = tmp_path / "input.png"
    content.write_bytes(TINY_PNG)
    assert cli.main(["--config", config_path, "--mode", mode, "--prompt", "a glass vase",
                     "--image", str(content), "--dry-run"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert ("/images/edits" in out) and ("real occlusion" in out) is has_linework


@pytest.mark.parametrize("model", ["gpt-image-2.6-sunburst", "gpt-image-2.6-sunburst-c"])
@pytest.mark.parametrize("complexity, expected", [("medium", "medium"), ("auto", None)])
def test_cli_complexity_matches_dry_run_and_wire_payload(cli, config_path, tmp_path, monkeypatch, capsys,
                                                       model, complexity, expected):
    captured = []

    def fake_post(url, **kwargs):
        captured.append(kwargs["json"])
        return _FakeResponse({"data": [{"b64_json": base64.b64encode(TINY_PNG).decode()}]})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api_backend, "http_post", fake_post)
    args = ["--config", config_path, "--prompt", "test", "--model", model,
            "--complexity", complexity]
    assert cli.main([*args, "--dry-run"]) == cli.EXIT_OK
    printed = capsys.readouterr().out
    request_line = next(line.split("请求体: ", 1)[1] for line in printed.splitlines() if "请求体: " in line)
    assert json.loads(request_line).get("complexity") == expected
    assert cli.main(args) == cli.EXIT_OK
    assert len(captured) == 1 and captured[0].get("complexity") == expected
