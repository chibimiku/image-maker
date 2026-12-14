# -*- coding: utf-8 -*-
"""gpt-image 短版画风说明（prompt_gpt）的回归用例。

覆盖：
- prompt_gpt 的读写与 normalize_style_entry / build_style_entry 的向后兼容
- gpt-image 通道的取用优先级（prompt_gpt > prompt_compressed > prompt）
- 字段版转换规则的校验（缺字段 / 太长 / 主体词泄漏 / 非字段行）
- 宽松修复（超长时的字段级收口）
- build_ref_gen_params 在 gpt-image 通道下确实改用 prompt_gpt
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.style_gpt import (  # noqa: E402
    FIELD_KEYS,
    build_conversion_prompts,
    compose_prompt_gpt,
    format_prompt_gpt,
    is_gpt_image_api_type,
    parse_fields,
    repair_prompt_gpt,
    repair_prompt_gpt_lenient,
    resolve_style_prompt,
    style_prompt_gpt,
    validate_prompt_gpt,
)
from utils.styles import (  # noqa: E402
    MODE_OFF,
    build_ref_gen_params,
    build_style_entry,
    enabled_style_names,
    normalize_style_entry,
    style_motif_prompt,
    style_enabled,
    style_prompt,
    style_prompt_compressed,
)

GOOD_FIELDS = {
    "Palette": "pale pastel, very low saturation, clean white, cool shadows",
    "Lighting": "bright high-key, soft even ambience, minimal contrast",
    "Brushwork": "transparent watercolour washes, delicate fine lineart",
    "Edges": "soft thin contours, often lost where washes fade",
    "Texture": "subtle paper grain, tiny floating droplets and bubbles",
    "Composition density": "low, generous empty space around the subject",
    "Detail level": "restrained, crisp accents only at focal points",
    "Avoid": "heavy shading, thick outlines, saturated dark colour",
}
GOOD_TEXT = format_prompt_gpt(GOOD_FIELDS)


@pytest.mark.parametrize("value", ["manga colour with purposeful accents", "composed transparent washes"])
def test_rendering_words_do_not_trigger_subject_substrings(value):
    fields = dict(GOOD_FIELDS, Brushwork=value)
    assert validate_prompt_gpt(format_prompt_gpt(fields))[0]


@pytest.mark.parametrize("value", ["a man", "a girl", "POSE", "her outfit", "少女服装"])
def test_subject_words_still_rejected_at_boundaries(value):
    fields = dict(GOOD_FIELDS, Brushwork=value)
    ok, errors = validate_prompt_gpt(format_prompt_gpt(fields))
    assert not ok
    assert any("主体/角色词" in error for error in errors)


def test_api_type_detection():
    assert is_gpt_image_api_type("aigc-2d-gpt")
    assert is_gpt_image_api_type("AIGC_2D_GPT")
    assert is_gpt_image_api_type("gpt-image-2")
    assert not is_gpt_image_api_type("aigc2d")
    assert not is_gpt_image_api_type("")
    assert not is_gpt_image_api_type(None)


def test_normalize_style_entry_reads_prompt_gpt():
    entry = normalize_style_entry({"prompt": "full", "prompt_gpt": "short", "prompt_gemini": "gemini"})
    assert entry["prompt"] == "full"
    assert entry["prompt_gpt"] == "short"
    assert entry["prompt_gemini"] == "gemini"
    # 别名与旧格式
    assert normalize_style_entry({"prompt": "x", "prompt_short": "y"})["prompt_gpt"] == "y"
    assert normalize_style_entry("just a string")["prompt_gpt"] == ""
    assert normalize_style_entry(None)["prompt_gpt"] == ""


def test_build_style_entry_roundtrip():
    entry = build_style_entry("full", ref_image="r.png", prompt_compressed="c", prompt_gpt="g")
    assert entry == {"prompt": "full", "enabled": True, "ref_image": "r.png",
                     "prompt_compressed": "c", "prompt_gpt": "g"}
    assert build_style_entry("full") == {"prompt": "full", "enabled": True}
    with_motif = build_style_entry("full", motif_clauses=["small butterflies"], motif_enabled=True)
    assert with_motif["motif_clauses"] == ["small butterflies"]
    assert with_motif["motif_enabled"] is True


def test_enabled_styles_default_on_and_filter_disabled_entries():
    styles = {
        "legacy": "old prompt",
        "on": {"prompt": "x", "enabled": True},
        "off": {"prompt": "y", "enabled": False},
    }
    assert style_enabled(styles, "legacy") is True
    assert style_enabled(styles, "off") is False
    assert enabled_style_names(styles) == ["legacy", "on"]
    assert normalize_style_entry(styles["off"])["enabled"] is False


def test_optional_motifs_are_low_weight_generation_only_text():
    styles = {"tid": {"prompt": "FULL", "motif_enabled": True,
                       "motif_clauses": ["a few butterflies", "small water droplets"]}}
    motif = style_motif_prompt(styles, "tid")
    assert "OPTIONAL STYLE MOTIFS" in motif
    assert "a few butterflies" in motif
    assert "never alter identity" in motif
    assert motif in style_prompt(styles, "tid")
    styles["tid"]["motif_enabled"] = False
    assert style_motif_prompt(styles, "tid") == ""


def test_style_prompt_gpt_and_resolve_priority():
    styles = {"tid": {"prompt": "FULL", "prompt_compressed": "COMP", "prompt_gpt": "GPT"}}
    assert style_prompt_gpt(styles, "tid") == "GPT"
    # gpt-image 通道：prompt_gpt 优先
    assert resolve_style_prompt(styles, "tid", api_type="aigc-2d-gpt") == "GPT"
    # 其它通道（gemini）：仍然用全量
    assert resolve_style_prompt(styles, "tid", api_type="aigc2d") == "FULL"
    # 缺 prompt_gpt 时 gpt 通道退回压缩版，再退回全量
    no_gpt = {"tid": {"prompt": "FULL", "prompt_compressed": "COMP"}}
    assert resolve_style_prompt(no_gpt, "tid", api_type="aigc-2d-gpt") == "COMP"
    only_full = {"tid": {"prompt": "FULL"}}
    assert resolve_style_prompt(only_full, "tid", api_type="aigc-2d-gpt") == "FULL"
    assert resolve_style_prompt({}, "missing", api_type="aigc-2d-gpt") == ""


def test_compose_prompt_gpt_contains_subject_and_role_split():
    text = compose_prompt_gpt(GOOD_TEXT, "A girl stands in shallow water.")
    assert GOOD_TEXT in text
    assert "A girl stands in shallow water." in text
    assert "rendering only" in text
    assert len(text) > len(GOOD_TEXT)


@pytest.mark.parametrize("content_count", [0, 1, 3])
def test_attached_style_image_drives_rendering_without_copying_content(content_count):
    from utils.styles import compose_style_prompt, ordered_reference_images
    subject = "A silver-haired knight in silver armour, side view, 35mm lens."
    prompt = compose_style_prompt(GOOD_TEXT, subject, style_ref_attached=True,
                                  content_image_count=content_count)
    images = ordered_reference_images([f"content-{i}.png" for i in range(content_count)],
                                      "style.png", style_ref_attached=True)
    assert images[-1] == "style.png"
    assert prompt.index("STYLE AUTHORITY") < prompt.index("Palette:") < prompt.index(subject)
    assert "LAST attached image" in prompt
    assert "actual painting method" in prompt
    assert "do not override the reference's painting method" in prompt
    assert "never copy those from the style image" in prompt
    if content_count:
        assert f"FIRST {content_count} image(s) are CONTENT REFERENCES" in prompt
    else:
        assert "composition must come ENTIRELY from the text above" in prompt


def test_style_text_without_image_does_not_claim_visual_reference():
    from utils.styles import compose_style_prompt
    assert compose_style_prompt(GOOD_TEXT, "Subject", style_ref_attached=False) == GOOD_TEXT + "\n\nSubject"


def test_parse_and_format_fields_are_stable():
    assert parse_fields(GOOD_TEXT) == GOOD_FIELDS
    assert format_prompt_gpt(GOOD_FIELDS) == GOOD_TEXT
    # 大小写与全角冒号容错
    loose = "palette：warm pastel\nLighting: soft key"
    parsed = parse_fields(loose)
    assert parsed["Palette"] == "warm pastel"
    assert parsed["Lighting"] == "soft key"


def test_validate_accepts_good_text():
    ok, errors = validate_prompt_gpt(GOOD_TEXT)
    assert ok, errors


@pytest.mark.parametrize(
    "broken,expect",
    [
        (GOOD_TEXT.replace("Edges: soft thin contours, often lost where washes fade\n", ""), "缺字段"),
        (GOOD_TEXT.replace("Palette: pale pastel", "Palette: the girl with pink hair has", 1), "主体"),
        ("Some prose without fields at all", "缺字段"),
    ],
)
def test_validate_rejects_bad_text(broken, expect):
    ok, errors = validate_prompt_gpt(broken)
    assert not ok, errors
    assert any(expect in e for e in errors), errors


def test_duplicate_field_keeps_last_value():
    duplicated = GOOD_TEXT + "\nPalette: warm cream, mid saturation"
    ok, errors = validate_prompt_gpt(duplicated)
    assert ok, errors
    assert parse_fields(duplicated)["Palette"] == "warm cream, mid saturation"
    # 重排后只剩一份（最后出现的值）
    assert repair_prompt_gpt(duplicated).count("Palette:") == 1


def test_validate_rejects_subject_words():
    bad = format_prompt_gpt({**GOOD_FIELDS, "Palette": "pink hair, glossy eyes, saturated"})
    ok, errors = validate_prompt_gpt(bad)
    assert not ok
    assert any("主体" in e for e in errors)


def test_length_target_is_advisory_but_runaway_fields_and_totals_are_rejected():
    from utils.style_gpt import prompt_gpt_length_notes
    fields = {k: "x" * 70 for k in FIELD_KEYS}
    fields["Lighting"] = "y" * 169
    text = format_prompt_gpt(fields)
    assert validate_prompt_gpt(text) == (True, [])
    assert len(prompt_gpt_length_notes(text)) == 2
    assert not validate_prompt_gpt(format_prompt_gpt(dict(fields, Lighting="y" * 241)))[0]
    assert not validate_prompt_gpt(format_prompt_gpt({k: "x" * 140 for k in FIELD_KEYS}))[0]


def test_validate_rejects_too_long():
    long_text = format_prompt_gpt({k: "very long value, " * 12 for k in FIELD_KEYS})
    ok, errors = validate_prompt_gpt(long_text)
    assert not ok
    assert any("太长" in e for e in errors)


def test_repair_lenient_shortens_total():
    long_text = format_prompt_gpt({k: "very long value, " * 12 for k in FIELD_KEYS})
    repaired = repair_prompt_gpt_lenient(long_text)
    ok, errors = validate_prompt_gpt(repaired)
    assert ok, errors
    assert len(repaired) < len(long_text)


def test_repair_keeps_field_order():
    shuffled = "Lighting: soft key\nPalette: pale pastel\n" + "\n".join(
        f"{k}: value {i}" for i, k in enumerate(FIELD_KEYS[2:])
    )
    repaired = repair_prompt_gpt(shuffled)
    keys = [line.split(":", 1)[0] for line in repaired.splitlines()]
    assert keys == list(FIELD_KEYS)


def test_build_ref_gen_params_uses_prompt_gpt_for_gpt_channel(tmp_path):
    ref = tmp_path / "style.png"
    ref.write_bytes(b"fake")
    styles = {
        "tid": {
            "prompt": "FULL SPEC",
            "prompt_compressed": "COMPRESSED SPEC",
            "prompt_gpt": GOOD_TEXT,
            "ref_image": str(ref),
        }
    }
    head_gpt, post_gpt, refs = build_ref_gen_params(styles, "tid", MODE_OFF, api_type="aigc-2d-gpt")
    assert head_gpt == GOOD_TEXT
    assert post_gpt == ""
    assert refs == []

    head, _post, _refs = build_ref_gen_params(styles, "tid", MODE_OFF, api_type="aigc2d")
    assert head == "FULL SPEC"

    # priority 模式下 gpt 通道也用短版（并不再叠加压缩版）
    head_prio, _post, refs_prio = build_ref_gen_params(styles, "tid", "priority", api_type="aigc-2d-gpt")
    assert GOOD_TEXT in head_prio
    assert "COMPRESSED SPEC" not in head_prio
    assert refs_prio == [str(ref)]


def test_reference_priority_brackets_image_with_concise_instructions(tmp_path):
    from utils.styles import (REF_PRIORITY_POSTAMBLE, build_ref_gen_params,
                              build_style_ref_instruction)
    ref = tmp_path / "style.png"
    ref.write_bytes(b"fake")
    styles = {"style": {"prompt": "FULL " * 1000, "prompt_compressed": "COMPACT TARGET",
                         "ref_image": str(ref)}}
    head, post, refs = build_ref_gen_params(styles, "style", "priority", api_type="aigc2d")
    assert "COMPACT TARGET" in head
    assert build_style_ref_instruction() not in head
    assert post == REF_PRIORITY_POSTAMBLE
    assert refs == [str(ref)]


def test_gemini_reference_priority_keeps_character_style_identity_anchor(tmp_path):
    ref = tmp_path / "style.png"
    ref.write_bytes(b"fake")
    styles = {"style": {"prompt": "FULL", "prompt_compressed": "LEGACY COMPRESSED",
                         "prompt_gpt": GOOD_TEXT, "ref_image": str(ref)}}
    head, post, _refs = build_ref_gen_params(styles, "style", "priority", api_type="aigc2d")
    assert GOOD_TEXT in head
    assert "LEGACY COMPRESSED" not in head
    assert "multi-panel design" in post


def test_gemini_reference_priority_prefers_dedicated_gemini_anchor(tmp_path):
    ref = tmp_path / "style.png"
    ref.write_bytes(b"fake")
    styles = {"style": {"prompt": "FULL", "prompt_compressed": "LEGACY COMPRESSED",
                         "prompt_gpt": GOOD_TEXT, "prompt_gemini": "FACE EYES HAIR ANCHOR",
                         "ref_image": str(ref)}}
    head, _post, _refs = build_ref_gen_params(styles, "style", "priority", api_type="aigc2d")
    assert "FACE EYES HAIR ANCHOR" in head
    assert "LEGACY COMPRESSED" not in head
    assert GOOD_TEXT not in head


def test_conversion_prompts_mention_8_fields():
    system, user = build_conversion_prompts("tid", "long spec text", has_image=True)
    for key in FIELD_KEYS:
        assert key in system
    assert "long spec text" in user
    assert "AUTHORITATIVE" in user
    assert "<subject>" not in user
