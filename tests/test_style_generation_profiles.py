"""Offline regressions for per-model choices, input ownership and output provenance."""
import copy
import json
from pathlib import Path

import pytest
from PIL import Image

from utils.analysis_gen import build_first_pass_request
from utils.seedream_style import build_seedream_style_request
from utils.style_generation import (content_rule, plan_style, save_style_records, seedream_record,
                                    style_record, supports_eye_hair)
from utils.style_reference import file_hash
from utils.styles import build_ref_gen_params


@pytest.mark.parametrize("name", [
    "tinkle-style", "puracotte-style-v2", "shiratamaco-v2-style", "sakura-shiori-crystal",
    "waterink-style", "kishida-mel-style", "noir-art-style",
])
def test_bundled_eye_hair_matches_original_and_preserves_auto(name, monkeypatch):
    from utils.styles import load_styles_file
    root = Path(__file__).resolve().parents[1]
    catalog = root / "submodules/image-maker-artstyle/config-styles.json"
    if not catalog.is_file():
        pytest.skip("artstyle submodule not initialized")
    monkeypatch.chdir(root)
    styles = load_styles_file(catalog)
    assert supports_eye_hair(name, styles[name])
    _, before = plan_style(styles, name, "gemini")
    assert before["sample"] == "preset"
    refs = {}
    for mode in ("eye_hair", "gray_eye_hair"):
        _, _, paths = build_ref_gen_params(styles, name, "priority", style_sample=mode)
        assert len(paths) == 3 and paths[0] == styles[name]["ref_image"]
        refs[mode] = paths[1:]
    for original, gray in zip(refs["eye_hair"], refs["gray_eye_hair"]):
        with Image.open(original) as rgb, Image.open(gray) as mono:
            assert min(rgb.size) >= 32 and rgb.size == mono.size
            assert rgb.convert("L").convert("RGB").tobytes() == mono.convert("RGB").tobytes()


@pytest.fixture
def entry(tmp_path):
    source = tmp_path / "full.png"
    Image.new("RGB", (240, 240), (8, 140, 92)).save(source)
    digest = file_hash(source)
    return dict(prompt="soft stroke", prompt_gpt="soft stroke", ref_image=str(source),
                prompt_gemini="Preserve source hair/eye colours and identity.",
                repaint_clauses=["Keep the source iris colour.", "preserve source length, bangs and colour."],
                reference_details_enabled=True,
                reference_detail_crops=[dict(role="face_eyes", box=[0, 0, .8, .8], source_sha256=digest)],
                eye_hair=dict(face_eyes=[.2, .2, .5, .5], hair=[.2, .6, .6, .9], source_sha256=digest))


def test_candidate_is_hash_bound_and_only_enabled_for_its_channel(entry):
    from tools.check_style_profiles import check_preset
    hair = dict(role="hair", box=[.2, .6, .6, .9], source_sha256=file_hash(entry["ref_image"]))
    entry.update(reference_candidates={"long": hair}, generation_profiles={"gemini": {"candidate": "long"}})
    styles = {"ink": entry}
    before = copy.deepcopy(styles)
    context = {}
    _, post, paths = build_ref_gen_params(styles, "ink", "priority", style_context=context)
    assert "Image 3" in post and len(paths) == 3
    assert context["plan"]["candidate"] == "long"
    assert len(build_ref_gen_params(styles, "ink", "priority", style_sample="preset")[2]) == 2
    assert len(build_first_pass_request(styles, "ink", {}, content_text="red eyes")["image_paths"]) == 2
    assert styles == before
    hair["source_sha256"] = "stale"
    with pytest.raises(ValueError, match="哈希"):
        build_ref_gen_params(styles, "ink", "priority")
    _, errors, _ = check_preset(styles, "ink", False)
    assert any("候选" in row[1] for row in errors)


def test_brief_rule_is_scoped_to_auto_text(entry):
    styles = {"ink": entry}
    for sample, expected in [("auto", True), ("preset", False)]:
        req = build_first_pass_request(styles, "ink", {}, content_text="red eyes", style_sample=sample)
        assert ("The brief decides" in req["prompt"]) is expected
        assert "red eyes" in req["prompt"]
    assert "The brief decides" not in content_rule(plan_style(styles, "ink", "gpt", "auto", "edit")[1])


def test_automatic_choices_are_model_specific_and_do_not_mutate_style(entry):
    entry["generation_profiles"] = dict(gpt={"sample": "eye_hair"}, gemini={"sample": "full"},
                                        seedream={"sample": "gray_eye_hair"})
    styles = {"ink": entry}
    before = copy.deepcopy(styles)
    result = build_first_pass_request(styles, "ink", {}, content_text="red eyes")
    assert result["style_record"]["sample"] == "eye_hair"
    assert result["style_record"]["requested"] == "auto"
    assert result["image_paths"][-1] == entry["ref_image"]
    assert [x.get("detail") for x in result["style_record"]["references"]] == ["face_eyes", "hair", None]
    assert "Image 3: full style" in result["prompt"]
    assert build_ref_gen_params(styles, "ink", "priority")[2] == [entry["ref_image"]]
    assert len(build_ref_gen_params(styles, "ink", "priority", style_sample="preset")[2]) == 2
    legacy = build_first_pass_request(styles, "ink", {}, content_text="red eyes", style_sample="preset")
    assert len(legacy["image_paths"]) == 2
    assert legacy["style_record"]["strategy_sha256"] != result["style_record"]["strategy_sha256"]
    prompt, refs = build_seedream_style_request(styles, "ink", "red eyes", [])
    assert len(refs) == 3
    info = seedream_record(styles, "ink", "auto", refs, 0, prompt, {"model": "SD", "api_key": "private"})
    assert all(r["grayscale"] for r in info["references"][:2])
    assert "private" not in json.dumps(info)
    assert styles == before


@pytest.mark.parametrize("sample", ["eye_hair", "gray_eye_hair"])
def test_order_and_pixel_treatment_match_actual_attachments(entry, sample):
    styles = {"ink": entry}
    ctx = {}
    h, p, paths = build_ref_gen_params(styles, "ink", "priority", style_sample=sample, style_context=ctx)
    record = style_record(ctx["plan"], ctx["entry"], paths, prompt=[h, "brief", p])
    assert [r["role"] for r in record["references"]] == ["style_full", "style_detail", "style_detail"]
    assert "Image 3" in p + h
    for i, path in enumerate(paths[1:], 1):
        with Image.open(path) as crop:
            pixel = crop.getpixel((1, 1))
        assert (len(set(pixel)) == 1) == (sample == "gray_eye_hair")
        assert record["references"][i]["sha256"] == file_hash(path)
    g = build_first_pass_request(styles, "ink", {}, content_text="x", style_sample=sample)
    assert g["image_paths"] == paths[1:] + paths[:1]


def test_gemini_pilot_only_for_text_and_auto(entry):
    styles = {"tinkle-style": entry}
    def head(**kwargs):
        return build_ref_gen_params(styles, "tinkle-style", "priority", "aigc2d", **kwargs)[0]
    assert "Follow the user's text" in head()
    for kwargs in (dict(style_sample="preset"), dict(task="material"), dict(task="edit")):
        assert entry["prompt_gemini"] in head(**kwargs)
    assert build_ref_gen_params(styles, "tinkle-style", "off", style_sample="eye_hair")[2] == []


def test_gpt_pilot_changes_only_first_pass_style_fields(entry):
    name = "shiratamaco-v2-style"
    scene = "preserve source length, bangs and colour. Read a book."
    def first(**kwargs):
        return build_first_pass_request({name: entry}, name, {}, content_text=scene, **kwargs)
    req = first()
    assert scene in req["prompt"]
    assert "requested iris colour" in req["prompt"]
    assert "forehead coverage" in req["prompt"]
    assert req["clauses"] == entry["repaint_clauses"]
    assert "source iris colour" in first(style_sample="preset")["prompt"]
    with_content = first(content_image_path=entry["ref_image"])
    assert "source iris colour" in with_content["prompt"]
    assert with_content["style_record"]["task"] == "material"
    assert with_content["style_record"]["references"][0]["role"] == "content"
    assert not with_content["style_record"]["brief_override"]


def test_edit_preserves_base_and_record_has_only_allowlisted_data(entry, tmp_path):
    entry["api_key"] = "not-a-real-key"
    styles, plan = plan_style({"ink": entry}, "ink", "gpt", task="edit")
    assert "complete base image" in content_rule(plan)
    f = entry["ref_image"]
    record = style_record(plan, styles["ink"], [f, f], 1, prompt="private input", model="example")
    assert [x["role"] for x in record["references"]] == ["base_image", "style_full"]
    assert record["version"] and len(record["preset_sha256"]) == 64
    dest = tmp_path / "out.png"
    dest.write_bytes(Path(f).read_bytes())
    save_style_records([dest], record)
    raw = Path(str(dest) + ".style.json").read_text(encoding="utf8")
    assert "private input" not in raw and "not-a-real-key" not in raw
    assert json.loads(raw) == record


def test_content_before_style_never_becomes_style_authority(entry):
    for task in ("material", "edit"):
        ctx = {}
        head, post, paths = build_ref_gen_params({"tinkle-style": entry}, "tinkle-style", "priority",
                                                 task=task, content_paths=["subject"], style_context=ctx)
        assert "Preserve source hair/eye" in head
        assert "Image 1: content reference" in post
        assert "Image 2: full style reference" in post and "Image 3: face_eyes" in post
        assert ("complete base image" in post) == (task == "edit")
        assert ctx["plan"]["task"] == task and len(paths) == 2


def test_review_records_only_fed_images():
    from utils.style_generation import record_retry
    rec = {"references": [{"path": "style.png"}]}
    assert record_retry(rec, {"prompt": "after", "reference_policy": "keep"})["references"] == rec["references"]
    retry = record_retry(rec, {"prompt": "after"})
    assert retry["original_references"] == rec["references"] and retry["references"] == []


def test_rejects_unapproved_crops_before_dispatch(entry):
    assert supports_eye_hair("ink", entry)
    entry["eye_hair"]["source_sha256"] = "stale"
    assert not supports_eye_hair("ink", entry)
    with pytest.raises(ValueError, match="哈希"):
        build_ref_gen_params({"ink": entry}, "ink", "priority", style_sample="eye_hair")
    del entry["eye_hair"]
    with pytest.raises(ValueError, match="未配置"):
        plan_style({"ink": entry}, "ink", "gpt", "eye_hair")
    entry["generation_profiles"] = {"gpt": {"sample": "bad"}}
    with pytest.raises(ValueError, match="取样"):
        plan_style({"ink": entry}, "ink", "gpt")


def test_seedream_text_only_and_hybrid_stage_separation(entry, tmp_path, monkeypatch):
    from modules.others import seedream_gemini as hybrid
    monkeypatch.setattr(hybrid.official.api, "get_api_config", lambda **kw: {})
    entry["generation_profiles"] = {"hybrid": {"sample": "eye_hair"}}
    styles = {"ink": entry}
    def prepare(sample):
        return hybrid.prepare(tmp_path / "example.json", "test", [], styles, "ink",
                              style_sample=sample, dry_run=True)
    a, b = prepare("auto"), prepare("preset")
    assert a["seedream"] == b["seedream"]
    assert len(a["references"]) == 3 and len(b["references"]) == 1
    entry["seedream_generation"] = {"style_images_enabled": False}
    plan = prepare("auto")
    assert plan["references"] == plan["seedream"]["images"] == []
