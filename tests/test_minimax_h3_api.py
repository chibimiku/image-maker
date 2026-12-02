"""MiniMax H3-Image（api.minimax.cn）参数收敛、请求体组装、双端点路由与落盘测试。

文档：
- guides/image-generation：size=宽x高 与 aspect_ratio+area 二选一；area 默认 4K；输出默认 jpeg
- api-reference/image-generation-h3-generations|edits：/v1/images/generations|edits、1~16 张参考图
"""
import base64
import json

import pytest

from modules.others import api_backend
from modules.others.api_backend import (
    MINIMAX_H3_DEFAULT_AREA,
    MINIMAX_H3_DEFAULT_OUTPUT_FORMAT,
    MINIMAX_H3_MAX_PIXELS,
    MINIMAX_H3_MIN_PIXELS,
    MINIMAX_H3_MODEL,
    MINIMAX_H3_MODEL_HIGHSPEED,
    build_minimax_h3_payload,
    generate_image_dispatch,
    generate_image_minimax_h3,
    is_minimax_h3_api,
    minimax_h3_target_size,
    normalize_minimax_h3_area,
    normalize_minimax_h3_aspect_ratio,
    normalize_minimax_h3_model,
    normalize_minimax_h3_output_format,
    normalize_minimax_h3_size,
    resolve_minimax_h3_endpoint,
)

FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 2048


class _FakeResponse:
    def __init__(self, payload=None, status_code=200, content=b""):
        self._payload = payload if payload is not None else {}
        self.status_code = status_code
        self.encoding = "utf-8"
        self.content = content

    def json(self):
        return self._payload

    @property
    def text(self):
        return json.dumps(self._payload, ensure_ascii=False)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise api_backend.requests.exceptions.HTTPError(f"{self.status_code}", response=self)


def _config(**overrides):
    cfg = {
        "base_url": "https://api.minimax.cn",
        "api_key": "unit-test-key",
        "model": MINIMAX_H3_MODEL,
        "timeout": 30,
        "max_retries": 0,
        "resolution": "4K",
        "output_format": "png",
    }
    cfg.update(overrides)
    return cfg


def _capture_post(monkeypatch, payload, status_code=200):
    calls = []

    def _post(url, headers=None, json=None, timeout=None, **kwargs):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse(payload, status_code=status_code)

    monkeypatch.setattr(api_backend, "http_post", _post)
    return calls


# ---------------- 参数归一化 ----------------
@pytest.mark.parametrize("raw, expected", [
    ("4K", "4K"), ("4k", "4K"), ("2K", "2K"), ("1k", "1K"),
    ("4096", "4K"), ("2048", "2K"), ("1024", "1K"), ("4", "4K"),
    ("", MINIMAX_H3_DEFAULT_AREA), (None, MINIMAX_H3_DEFAULT_AREA), ("weird", MINIMAX_H3_DEFAULT_AREA),
])
def test_normalize_area(raw, expected):
    assert normalize_minimax_h3_area(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("9:16", "9:16"), ("2:3", "2:3"), ("16:9", "16:9"), ("21:9", "21:9"),
    ("300:100", "300:100"), ("1:3", "1:3"),
    ("auto", ""), ("", ""), (None, ""), ("4:1", ""), ("1:7", ""),
    ("400:1", ""), ("abc", ""), ("0:1", ""),
])
def test_normalize_aspect_ratio(raw, expected):
    assert normalize_minimax_h3_aspect_ratio(raw) == expected


def test_normalize_size_accepts_documented_range_and_rejects_outliers():
    assert normalize_minimax_h3_size("2720x1536") == "2720x1536"
    assert normalize_minimax_h3_size("auto") == ""
    assert normalize_minimax_h3_size(None) == ""
    with pytest.raises(ValueError):
        normalize_minimax_h3_size("100x100")          # 面积 < 655,360
    with pytest.raises(ValueError):
        normalize_minimax_h3_size("9000x9000")        # 面积 > 20,000,000
    with pytest.raises(ValueError):
        normalize_minimax_h3_size("4096x1024")        # 宽高比 4:1 超出 1:3~3:1
    with pytest.raises(ValueError):
        normalize_minimax_h3_size("big")


def test_normalize_model_and_output_format():
    assert normalize_minimax_h3_model("") == MINIMAX_H3_MODEL
    assert normalize_minimax_h3_model("highspeed") == MINIMAX_H3_MODEL_HIGHSPEED
    assert normalize_minimax_h3_model("MiniMax-H3-Image-Highspeed") == MINIMAX_H3_MODEL_HIGHSPEED
    assert normalize_minimax_h3_output_format(None) == MINIMAX_H3_DEFAULT_OUTPUT_FORMAT
    assert normalize_minimax_h3_output_format("JPEG") == "jpeg"
    assert normalize_minimax_h3_output_format("bmp") == "png"


def test_target_size_matches_doc_table():
    assert minimax_h3_target_size("16:9", "4K") == "5472x3072"
    assert minimax_h3_target_size("9:16", "4K") == "3072x5472"
    assert minimax_h3_target_size("1:1", "2K") == "2048x2048"
    assert minimax_h3_target_size("3:1", "4K") == "7104x2368"
    assert minimax_h3_target_size("auto", "4K") == ""


def test_endpoint_routing():
    assert resolve_minimax_h3_endpoint("https://api.minimax.cn") == \
        "https://api.minimax.cn/v1/images/generations"
    assert resolve_minimax_h3_endpoint("https://api.minimax.cn/v1") == \
        "https://api.minimax.cn/v1/images/generations"
    assert resolve_minimax_h3_endpoint("https://api.minimax.cn/v1", has_images=True) == \
        "https://api.minimax.cn/v1/images/edits"
    assert resolve_minimax_h3_endpoint("https://api.minimax.cn/v1/images/edits", has_images=True) == \
        "https://api.minimax.cn/v1/images/edits"


# ---------------- 请求体 ----------------
def test_default_payload_uses_4k_and_png():
    payload = build_minimax_h3_payload(prompt="一只橘猫", aspect_ratio="9:16")
    assert payload["model"] == MINIMAX_H3_MODEL
    assert payload["size"] == "auto"
    assert payload["aspect_ratio"] == "9:16"
    assert payload["area"] == "4K"
    assert payload["output_format"] == "png"
    assert payload["response_format"] == "url"
    assert payload["n"] == 1
    assert "images" not in payload
    assert "disable_prompt_enhanced" not in payload


def test_payload_size_and_ratio_are_mutually_exclusive():
    payload = build_minimax_h3_payload(prompt="x", size="2720x1536", aspect_ratio="16:9", area="2K")
    assert payload["size"] == "2720x1536"
    assert "aspect_ratio" not in payload
    assert "area" not in payload


def test_payload_requires_explicit_ratio_when_prompt_enhancement_is_off():
    payload = build_minimax_h3_payload(prompt="x", aspect_ratio="auto", disable_prompt_enhanced=True)
    assert payload["aspect_ratio"] == "1:1"
    assert payload["disable_prompt_enhanced"] is True


def test_payload_rejects_empty_prompt_and_long_prompt():
    with pytest.raises(ValueError):
        build_minimax_h3_payload(prompt="   ")
    with pytest.raises(ValueError):
        build_minimax_h3_payload(prompt="あ" * 32001)


def test_payload_b64_area_guard():
    with pytest.raises(ValueError):
        build_minimax_h3_payload(prompt="x", aspect_ratio="1:1", area="4K", n=2,
                                 response_format="b64_json", output_format="png")
    ok = build_minimax_h3_payload(prompt="x", aspect_ratio="1:1", area="4K",
                                  response_format="b64_json", output_format="png")
    assert ok["response_format"] == "b64_json"


def test_payload_output_compression_only_for_lossy_formats():
    jpeg = build_minimax_h3_payload(prompt="x", output_format="jpeg", output_compression=80)
    assert jpeg["output_compression"] == 80
    png = build_minimax_h3_payload(prompt="x", output_format="png", output_compression=80)
    assert "output_compression" not in png
    with pytest.raises(ValueError):
        build_minimax_h3_payload(prompt="x", output_format="webp", output_compression=180)


# ---------------- key 解析 ----------------
def test_hailuo_api_key_env_is_used(monkeypatch):
    monkeypatch.setenv("HAILUO_API_KEY", "hailuo-env-key")
    assert api_backend.resolve_api_key({"env_slug": "hailuo"}, "minimax-h3") == "hailuo-env-key"
    assert api_backend.api_key_source("minimax-h3", {"env_slug": "hailuo"}) == "env:HAILUO_API_KEY"


def test_missing_key_returns_empty(monkeypatch):
    monkeypatch.delenv("HAILUO_API_KEY", raising=False)
    result = generate_image_minimax_h3(prompt="x", config_snapshot=_config(api_key=""), return_metadata=True)
    assert result["saved_files"] == []
    assert result["raw_text"] == "missing_api_key"


# ---------------- 文生图：b64 保存 ----------------
def test_text_to_image_saves_png(monkeypatch, tmp_path):
    payload = {
        "created": 1,
        "data": [{"b64_json": base64.b64encode(FAKE_PNG).decode(), "size": "3072x5472",
                  "revised_prompt": "an enhanced prompt"}],
        "output_format": "png",
        "usage": {"generated_images": 1},
        "request_id": "req-1",
    }
    calls = _capture_post(monkeypatch, payload)
    meta = generate_image_minimax_h3(
        prompt="一只橘猫", aspect_ratio="9:16", resolution="4K", response_format="b64_json",
        save_sub_dir=str(tmp_path), file_prefix="h3", return_metadata=True,
        config_snapshot=_config())
    assert calls and calls[0]["url"] == "https://api.minimax.cn/v1/images/generations"
    assert calls[0]["headers"]["Authorization"] == "Bearer unit-test-key"
    assert calls[0]["json"]["area"] == "4K"
    assert calls[0]["json"]["output_format"] == "png"
    assert len(meta["saved_files"]) == 1
    saved = meta["saved_files"][0]
    assert saved.endswith(".png") and saved.startswith(str(tmp_path))
    with open(saved, "rb") as handle:
        assert handle.read() == FAKE_PNG
    assert meta["sizes"] == ["3072x5472"]
    assert meta["revised_prompts"] == ["an enhanced prompt"]
    assert meta["usage"]["generated_images"] == 1
    assert meta["request_id"] == "req-1"
    assert meta["failed_items"] == []


def test_url_response_is_downloaded(monkeypatch, tmp_path):
    payload = {"data": [{"url": "https://cdn.example.invalid/a.png", "size": "4096x4096"}]}
    _capture_post(monkeypatch, payload)

    def _get(url, timeout=None, headers=None, **kwargs):
        assert url == "https://cdn.example.invalid/a.png"
        return _FakeResponse(content=FAKE_PNG)

    monkeypatch.setattr(api_backend, "http_get", _get)
    files = generate_image_minimax_h3(prompt="x", save_sub_dir=str(tmp_path), config_snapshot=_config())
    assert len(files) == 1 and files[0].endswith(".png")


def test_partial_failure_keeps_successes(monkeypatch, tmp_path):
    payload = {
        "data": [
            {"error": {"code": "1027", "message": "output image failed content safety check"}},
            {"b64_json": base64.b64encode(FAKE_PNG).decode(), "size": "2048x2048"},
        ],
        "usage": {"generated_images": 1},
    }
    _capture_post(monkeypatch, payload)
    meta = generate_image_minimax_h3(prompt="x", response_format="b64_json", n=2,
                                     save_sub_dir=str(tmp_path), return_metadata=True,
                                     config_snapshot=_config())
    assert len(meta["saved_files"]) == 1
    assert meta["failed_items"][0]["code"] == "1027"


def test_b64_area_overflow_falls_back_to_url(monkeypatch, tmp_path):
    payload = {"data": [{"b64_json": base64.b64encode(FAKE_PNG).decode(), "size": "4096x4096"}]}
    calls = _capture_post(monkeypatch, payload)
    generate_image_minimax_h3(prompt="x", aspect_ratio="1:1", area="4K", n=2, response_format="b64_json",
                              save_sub_dir=str(tmp_path), config_snapshot=_config())
    assert calls[0]["json"]["response_format"] == "url"
    assert calls[0]["json"]["n"] == 2


def test_no_automatic_retry_on_server_error(monkeypatch, tmp_path):
    calls = _capture_post(monkeypatch, {"error": {"message": "boom"}}, status_code=500)
    files = generate_image_minimax_h3(prompt="x", save_sub_dir=str(tmp_path), return_metadata=True,
                                      config_snapshot=_config())
    assert len(calls) == 1
    assert files["saved_files"] == []


# ---------------- 图片编辑 ----------------
def test_image_edit_route_and_inline_reference(monkeypatch, tmp_path):
    from PIL import Image
    ref = tmp_path / "ref.png"
    Image.new("RGB", (64, 96), (200, 180, 160)).save(ref)
    payload = {"data": [{"b64_json": base64.b64encode(FAKE_PNG).decode(), "size": "3072x5472"}]}
    calls = _capture_post(monkeypatch, payload)
    files = generate_image_minimax_h3(prompt="把画风换成 tinkle", image_paths=[str(ref)], aspect_ratio="9:16",
                                      response_format="b64_json", save_sub_dir=str(tmp_path),
                                      config_snapshot=_config())
    assert calls[0]["url"] == "https://api.minimax.cn/v1/images/edits"
    images = calls[0]["json"]["images"]
    assert len(images) == 1 and images[0]["image_url"].startswith("data:image/")
    assert "base64," in images[0]["image_url"]
    assert len(files) == 1


@pytest.mark.parametrize("failure", ["missing", "corrupted"])
def test_unreadable_reference_stops_entire_request(monkeypatch, tmp_path, failure):
    from PIL import Image
    first = tmp_path / "first.png"
    Image.new("RGB", (128, 128)).save(first)
    bad = tmp_path / "second.png"
    if failure == "corrupted":
        bad.write_bytes(b"not an image")
    calls = _capture_post(monkeypatch, {})
    for images, index in (([str(first), str(bad)], 2), ([str(bad)], 1)):
        result = generate_image_minimax_h3(prompt="Keep both inputs", image_paths=images,
                                          config_snapshot=_config(), return_metadata=True)
        assert result["saved_files"] == []
        assert result["server_response_raw"] == {"error": "reference_encode_failed", "reference_index": index}
        assert not calls


def test_reference_count_is_capped(monkeypatch, tmp_path):
    from PIL import Image
    refs = []
    for index in range(18):
        path = tmp_path / f"ref{index}.png"
        Image.new("RGB", (32, 32), (index, 10, 10)).save(path)
        refs.append(str(path))
    payload = {"data": [{"b64_json": base64.b64encode(FAKE_PNG).decode(), "size": "2048x2048"}]}
    calls = _capture_post(monkeypatch, payload)
    generate_image_minimax_h3(prompt="x", image_paths=refs, response_format="b64_json",
                              save_sub_dir=str(tmp_path), config_snapshot=_config())
    assert len(calls[0]["json"]["images"]) == api_backend.MINIMAX_H3_MAX_REFERENCE_IMAGES


# ---------------- 分发 ----------------
def test_is_minimax_h3_api_and_dispatch(monkeypatch):
    assert is_minimax_h3_api("minimax-h3")
    assert is_minimax_h3_api("hailuo")
    assert not is_minimax_h3_api("aigc2d")
    captured = {}

    def _fake(**kwargs):
        captured.update(kwargs)
        return ["/tmp/fake.png"]

    monkeypatch.setattr(api_backend, "generate_image_minimax_h3", _fake)
    out = generate_image_dispatch("minimax-h3", prompt="x", face_quality_boost=True,
                                  output_format="png", aspect_ratio="9:16")
    assert out == ["/tmp/fake.png"]
    assert captured["prompt"] == "x"
    assert captured["output_format"] == "png"


def test_pixels_constants_match_doc():
    assert MINIMAX_H3_MIN_PIXELS == 655_360
    assert MINIMAX_H3_MAX_PIXELS == 20_000_000
