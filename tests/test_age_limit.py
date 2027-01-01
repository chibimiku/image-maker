# -*- coding: utf-8 -*-
"""分析链每条结果 JSON 都必须带 age_limit（all / r-15 / r-18 / r-18g）。"""
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from utils.age_limit import (AGE_LIMIT_DEFAULT, AGE_LIMIT_LEVELS, derive_age_limit,
                             describe_age_limit, ensure_age_limit, normalize_age_evidence,
                             normalize_age_limit, validate_age_limit_evidence)
from modules.image_analysis import single_analyzer as module
from modules.image_analysis import analysis_pipeline as pipeline


@pytest.mark.parametrize("raw,expected", [
    ("all", "all"), ("ALL", "all"), ("All Ages", "all"), ("general", "all"), ("全年龄", "all"),
    ("r-15", "r-15"), ("R15", "r-15"), ("R-15", "r-15"), ("r_15", "r-15"),
    ("r-18", "r-18"), ("R18", "r-18"), ("NSFW", "r-18"), ("18+", "r-18"),
    ("r-18g", "r-18g"), ("R18G", "r-18g"), ("R-18G", "r-18g"), ("guro", "r-18g"),
    ("R-18（露骨）", "r-18"), ("R-18G 猎奇", "r-18g"),
])
def test_normalize_accepts_common_spellings(raw, expected):
    assert normalize_age_limit(raw) == expected


@pytest.mark.parametrize("raw", ["", None, "unknown", "pg-13", "suggestive"])
def test_normalize_returns_default_for_unknown(raw):
    assert normalize_age_limit(raw) == ""
    assert normalize_age_limit(raw, default="r-15") == "r-15"


def test_ensure_age_limit_fills_and_repairs():
    assert ensure_age_limit({})["age_limit"] == AGE_LIMIT_DEFAULT
    assert ensure_age_limit({"age_limit": "R-18"})["age_limit"] == "r-18"
    assert ensure_age_limit({"age_limit": "??"})["age_limit"] == AGE_LIMIT_DEFAULT
    payload = {"age_limit": "r-15"}
    assert ensure_age_limit(payload) is payload
    assert ensure_age_limit(None) is None


@pytest.mark.parametrize("evidence,expected", [
    (["full_coverage", "garter_and_thighhighs", "suggestive_only"], "all"),
    (["off_shoulder_or_cleavage", "suggestive_only"], "all"),
    (["visible_underwear"], "r-15"),
    (["bare_breasts"], "r-15"),
    (["bare_buttocks"], "r-15"),
    (["mild_violence"], "r-15"),
    (["genitalia"], "r-18"),
    (["explicit_sex"], "r-18"),
    (["gore"], "r-18g"),
    (["sexual_violence"], "r-18g"),
])
def test_derive_age_limit_from_controlled_evidence(evidence, expected):
    assert derive_age_limit(evidence) == expected
    assert validate_age_limit_evidence(expected, evidence) == []


def test_ensure_age_limit_derives_from_evidence_instead_of_model_label():
    payload = {
        "age_limit": "r-15",
        "age_limit_evidence": ["full_coverage", "garter_and_thighhighs", "suggestive_only"],
    }
    assert ensure_age_limit(payload)["age_limit"] == "all"
    sidecar = {
        "age_limit": "all",
        "provenance": {"age_limit_evidence": ["visible_underwear"], "age_limit_review": "visible underwear"},
    }
    assert ensure_age_limit(sidecar)["age_limit"] == "r-15"


def test_r15_requires_visible_upgrade_evidence():
    errors = validate_age_limit_evidence(
        "r-15", ["full_coverage", "garter_and_thighhighs", "suggestive_only"])
    assert errors and "吊袜带" in errors[0]
    assert normalize_age_evidence("完整遮盖,吊袜带") == ["full_coverage", "garter_and_thighhighs"]


def test_every_level_has_a_label():
    assert set(AGE_LIMIT_LEVELS) == {"all", "r-15", "r-18", "r-18g"}
    assert all(describe_age_limit(level) for level in AGE_LIMIT_LEVELS)


def test_normalize_result_keeps_model_level():
    normalized = module._normalize_analysis_result(
        {"english_description": "x", "age_limit": "R-18"})
    assert normalized["age_limit"] == "r-18"


def test_normalize_result_inherits_previous_step_and_defaults_to_all():
    inherited = module._normalize_analysis_result(
        {"english_description": "x"}, fallback_data={"age_limit": "r-15"})
    assert inherited["age_limit"] == "r-15"
    assert module._normalize_analysis_result({"english_description": "x"})["age_limit"] == "all"


def test_step1_prompt_asks_for_the_field():
    from utils.prompt_loader import read_prompt_file
    prompt = read_prompt_file("style-analy.md")
    assert '"age_limit"' in prompt
    for level in AGE_LIMIT_LEVELS:
        assert f'"{level}"' in prompt


def test_refine_prompt_carries_input_level_and_output_field():
    from utils.prompt_loader import read_prompt_file
    prompt = read_prompt_file("refine-desc.md")
    assert "原 age_limit：{age_limit}" in prompt
    assert "原 age_limit_evidence：{age_limit_evidence}" in prompt
    assert '"age_limit": "<all | r-15 | r-18 | r-18g>"' in prompt
    assert '"age_limit_evidence"' in prompt


def test_r15_is_max_for_non_explicit_content_in_prompts():
    from utils.prompt_loader import read_prompt_file
    step1 = read_prompt_file("style-analy.md")
    assert "the maximum rating when there is" in step1
    assert "no direct genital exposure and no explicit sexual act" in step1
    assert 'do not raise' in step1 and 'non-explicit lingerie' in step1
    refine = read_prompt_file("refine-desc.md")
    assert "没有直接露出性器官、没有明确性行为的内容最高只判 r-15" in refine
    assert "不要写 r-18" in refine
    system = read_prompt_file("refine-desc-system.md")
    assert "maximum rating is r-15 when there is no direct genital" in system
    assert "do not use r-18" in system
    assert "非露骨上限" in describe_age_limit("r-15")
    assert "直接露出性器官或明确性行为" in describe_age_limit("r-18")


def _response(content):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content=content, refusal=None))])


class _Client:
    def __init__(self, call):
        self.calls = []
        self._call = call
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._call(kwargs)


def test_step2_keeps_source_level_when_editor_omits_it(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "BASE_DIR", str(tmp_path))
    source = {"english_description": "observed text", "age_limit": "r-18",
              "japanese_title": "窓辺", "chinese_title": "窗边", "pixiv_tags": [], "booru-tags": []}
    payload = {"english_description": "edited text"}
    client = _Client(lambda kwargs: _response(json.dumps(payload)))
    result = module.step_2_refine_description(source, client, "text-model")
    assert result["age_limit"] == "r-18"
    assert client.calls[0]["messages"][1]["content"].count("原 age_limit：r-18") == 1


def test_step2_accepts_reclassified_level(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "BASE_DIR", str(tmp_path))
    source = {"english_description": "observed text", "age_limit": "all",
              "japanese_title": "窓辺", "chinese_title": "窗边", "pixiv_tags": [], "booru-tags": []}
    payload = {"english_description": "edited text", "age_limit": "R-18G"}
    client = _Client(lambda kwargs: _response(json.dumps(payload)))
    result = module.step_2_refine_description(source, client, "text-model")
    assert result["age_limit"] == "r-18g"
    assert result["source_analysis"]["age_limit"] == "all"


def test_step2_derives_age_limit_from_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "BASE_DIR", str(tmp_path))
    source = {"english_description": "fully covered outfit", "age_limit": "r-15",
              "japanese_title": "窓辺", "chinese_title": "窗边", "pixiv_tags": [], "booru-tags": []}
    payload = {
        "english_description": "edited text",
        "age_limit": "r-15",
        "age_limit_evidence": ["full_coverage", "garter_and_thighhighs", "suggestive_only"],
    }
    client = _Client(lambda kwargs: _response(json.dumps(payload)))
    result = module.step_2_refine_description(source, client, "text-model")
    assert result["age_limit"] == "all"
    assert result["age_limit_evidence"] == [
        "full_coverage", "garter_and_thighhighs", "suggestive_only"]


def test_saved_json_always_has_the_field(tmp_path):
    image = tmp_path / "pic.png"
    from PIL import Image
    Image.new("RGB", (32, 32)).save(image)
    json_path = pipeline.save_result_to_source(
        {"japanese_title": "題", "english_description": "d", "aspect_ratio": "1:1"}, str(image))
    saved = json.loads(open(json_path, encoding="utf-8").read())
    assert saved["age_limit"] == "all"
    step1_path = pipeline.save_step1_analysis(
        {"english_description": "d", "age_limit": "R-15"}, str(image))
    assert json.loads(open(step1_path, encoding="utf-8").read())["age_limit"] == "r-15"


def test_step1_reads_level_from_vision_response(tmp_path, monkeypatch):
    from PIL import Image
    image = tmp_path / "src.png"
    Image.new("RGB", (64, 48)).save(image)
    monkeypatch.setattr(module, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(module, "predict_local_booru_tags", lambda *a, **k: [])
    client = _Client(lambda kwargs: _response(json.dumps(
        {"english_description": "a person", "age_limit": "R-15"})))
    result = module.step_1_analyze_image(str(image), client, "vision-model", use_fallback=False)
    assert result["age_limit"] == "r-15"


def test_step1_falls_back_to_all_when_vision_omits_field(tmp_path, monkeypatch):
    from PIL import Image
    image = tmp_path / "src.png"
    Image.new("RGB", (64, 48)).save(image)
    monkeypatch.setattr(module, "BASE_DIR", str(tmp_path))
    logs = []
    client = _Client(lambda kwargs: _response(json.dumps({"english_description": "a person"})))
    result = module.step_1_analyze_image(str(image), client, "vision-model",
                                         use_fallback=False, log_callback=logs.append)
    assert result["age_limit"] == "all"
    assert any("age_limit" in line for line in logs)
