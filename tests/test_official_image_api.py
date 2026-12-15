import base64
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from modules.others import official_image_api as official
from utils import styles as style_config
from utils.style_reference import file_hash


def _png(color="red"):
    buffer = io.BytesIO()
    Image.new("RGBA", (128, 192), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _intercept_images(monkeypatch, tmp_path, data):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(status_code=200, json=lambda: {"data": [data]})

    monkeypatch.setattr(official.api, "http_post", post)
    monkeypatch.setattr(official.api, "resolve_save_dir", lambda *args: str(tmp_path))
    return calls


def test_moss_native_text_request_downloads_without_api_key(monkeypatch, tmp_path):
    calls = _intercept_images(monkeypatch, tmp_path, {"url": "https://output.example/moss.png"})
    downloads = []

    def download(url, **options):
        downloads.append((url, options))
        return _png()

    monkeypatch.setattr(official.api, "_download_image_with_referer_retry", download)
    settings = {**official.DEFAULTS[official.MOSS], "api_key": "moss-key",
                "size": "1248x1664", "seed": "0", "guidance_scale": "0", "num_inference_steps": "30"}
    files = official.generate_official_image(official.MOSS, settings, "Paint a lake", [], log=lambda _: None)
    assert Path(files[0]).read_bytes() == _png()
    url, sent = calls[0]
    assert url == "https://api.mosi.cn/v1/images/generations"
    assert sent["headers"]["Authorization"] == "Bearer moss-key"
    assert sent["json"] == {
        "model": "moss-image-sft-1.0", "prompt": "Paint a lake", "size": "1248x1664", "n": 1,
        "response_format": "url", "prompt_enhance": False, "output_watermark": {"enabled": False},
        "seed": 0, "guidance_scale": 0.0, "num_inference_steps": 30,
    }
    assert downloads == [("https://output.example/moss.png", {"timeout_s": 120})]
    with pytest.raises(ValueError, match="只接收文字"):
        official.generate_official_image(official.MOSS, settings, "Paint a lake", ["reference"], log=lambda _: None)
    assert len(calls) == 1


def _moss_centered_layout():
    return {
        "summary": {"caption": "Anime illustration of a bookshop."},
        "items": [{"label": "text", "caption": "Two lines on the sign.", "text": "星夜\n書店",
                   "bbox": [-400, -200, -300, 200]}],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }


@pytest.mark.parametrize("pixel_draft", [False, True])
def test_moss_layout_sends_compact_json_and_disables_enhancement(monkeypatch, tmp_path, pixel_draft):
    calls = _intercept_images(monkeypatch, tmp_path, {"url": "https://output.example/moss.png"})
    monkeypatch.setattr(official.api, "_download_image_with_referer_retry", lambda url, **opts: _png())
    expected = _moss_centered_layout()
    layout = deepcopy(expected)
    if pixel_draft:
        layout.update(width=768, height=1024, bbox_coord_space="abs", bbox_format="xyxy")
        layout["items"][0]["bbox"] = [184.25, 112.25, 583.75, 211.75]
    settings = {**official.DEFAULTS[official.MOSS], "api_key": "moss-key",
                "size": "768x1024", "prompt_enhance": True}
    files = official.generate_official_image(
        official.MOSS, settings, json.dumps(layout, indent=4), [], log=lambda _: None, moss_layout=True)

    assert len(files) == 1
    url, sent = calls[0]
    assert url == "https://api.mosi.cn/v1/images/generations"
    assert sent["json"]["prompt"] == json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    assert sent["json"]["prompt_enhance"] is False
    assert sent["json"]["output_watermark"] == {"enabled": False}
    assert sent["json"]["size"] == "768x1024"


def test_moss_layout_rejects_invalid_inputs_before_request(monkeypatch, tmp_path):
    calls = _intercept_images(monkeypatch, tmp_path, {})
    settings = {**official.DEFAULTS[official.MOSS], "api_key": "moss-key"}
    layout = _moss_centered_layout()
    oversized = deepcopy(layout)
    oversized["summary"]["caption"] = "星" * 4000
    layout["items"][0]["bbox"] = [-400, -513, -300, 200]
    for source, error in [
        ("{", "布局 JSON 格式错误"),
        (json.dumps(layout), "bbox 顺序无效或超出"),
        (json.dumps(oversized), "上限为 4000 字符"),
    ]:
        with pytest.raises(ValueError, match=error):
            official.generate_official_image(
                official.MOSS, settings, source, [], log=lambda _: None, moss_layout=True)
    assert not calls


def test_seedream_edit_preserves_three_references_and_wires_only_ark_fields(monkeypatch, tmp_path):
    payload_image = _png("green")
    calls = _intercept_images(monkeypatch, tmp_path, {"b64_json": base64.b64encode(payload_image).decode("ascii")})
    bottom = tmp_path / "bottom.png"
    reference = tmp_path / "reference.png"
    bottom.write_bytes(_png("blue"))
    reference.write_bytes(_png("red"))
    entry = {"ref_image": str(reference), "prompt_gpt": "Use delicate contours.",
             "seedream_generation": {"expanded_reference_scope": True, "rendering_prompt": "Jewel irises.",
                                     "surface_rendering_prompt": "Draw fine stitched edges."},
             "reference_details_enabled": True,
             "reference_detail_crops": [{"role": "face_eyes", "box": [0, 0, .5, .5],
                                         "source_sha256": file_hash(reference)}]}
    settings = {**official.DEFAULTS[official.SEEDREAM], "api_key": "ark-key",
                "size": "1248x1664", "response_format": "b64_json", "background": "transparent"}
    prompt, images = official.prepare_official_prompt(
        official.SEEDREAM, "Adjust the light in Image 1.", [str(bottom)], {"test-style": entry}, "test-style")
    assert images[0] == str(bottom)
    assert images[-1] == str(reference)
    assert "Image 2: face and eyes (grayscale):" in prompt
    assert "Preserve the content image's character identity" in prompt
    assert "as the painting canvas" not in prompt
    assert "Skin painting:" not in prompt and "Eye painting:" not in prompt
    assert "relative highlight intensity as context" not in prompt
    assert "Jewel irises." not in prompt
    assert "iris proportions and highlight placement." in prompt
    assert "Draw fine stitched edges." in prompt
    assert "only to clothing or accessories the request asks to change" in prompt
    files = official.generate_official_image(official.SEEDREAM, settings, prompt, images, log=lambda _: None)
    assert Path(files[0]).read_bytes() == payload_image
    url, sent = calls[0]
    assert url == "https://ark.cn-beijing.volces.com/api/v3/images/generations"
    assert sent["headers"]["Authorization"] == "Bearer ark-key"
    assert set(sent["json"]) == {"model", "prompt", "image", "size", "background", "output_format",
                                 "watermark", "response_format"}
    assert sent["json"]["watermark"] is False
    assert all(base64.b64decode(data.split(",", 1)[1]) == Path(path).read_bytes()
               for data, path in zip(sent["json"]["image"], images, strict=True))


@pytest.mark.parametrize("name, cue", [
    ("tinkle-style", "finest parallel strands"),
    ("shiratamaco-v2-style", "almost point-like mouth"),
    ("kishida-mel-style", "round dark irises"),
    ("waterink-style", "untouched paper slivers"),
    ("sakura-shiori-crystal", "refracted glints"),
])
def test_seedream_drawing_first_is_scoped_to_auto_and_preserves_attachments(tmp_path, name, cue):
    ref = tmp_path / "art.png"
    ref.write_bytes(_png())
    entry = dict(ref_image=str(ref), prompt_gpt="Draw in fine strokes.",
                 reference_details_enabled=True, reference_detail_crops=[
                     dict(role="face_eyes", box=[0, 0, .5, .5], source_sha256=file_hash(ref))])
    styles = {name: entry}
    scene = "A side part, red eyes and one braid."

    def build(images=None, **kwargs):
        return official.prepare_official_prompt(official.SEEDREAM, scene, images or [], styles, name, **kwargs)

    before, paths = build(style_sample="preset")
    after, actual = build()
    assert paths == actual and len(paths) == 2
    assert after.count(scene) == 1 and after.count(cue) == 1
    assert after.index("Image 1:") < after.index("Image 2:") < after.index(cue) < after.index(scene)
    assert "Eye painting:" in after and len(after) < len(before)
    assert build(hybrid_base=True) == (before, paths)
    assert build([str(ref)]) == build([str(ref)], style_sample="preset")
    assert cue not in build(style_sample="full")[0]
    marker = "Optional character design"
    assert after.count(marker) == 1
    assert marker not in before and marker not in build([str(ref)])[0]
    entry["seedream_generation"] = {"look_preference": "Prefer a single ribbon."}
    custom, _ = build()
    assert "Prefer a single ribbon." in custom and scene in custom
    entry["seedream_generation"]["look_preference"] = ""
    disabled, _ = build()
    assert marker not in disabled and cue in disabled
    entry["seedream_generation"] = {"drawing_signature": ""}
    assert build() == (before, paths)


@pytest.mark.parametrize("name, cue", [
    ("tid", "arcing tapered upper line"),
    ("sheya-style", "pointed outer wedge"),
    ("ha9siro-luminous", "short prismatic streaks"),
])
def test_seedream_full_prompt_separates_face_drawing_from_pose(tmp_path, name, cue):
    ref = tmp_path / "face.png"
    ref.write_bytes(_png())
    entry = dict(ref_image=str(ref), prompt_gpt="Fine lines.", reference_details_enabled=True,
                 reference_detail_crops=[dict(role="face_eyes", box=[0, 0, .5, .5],
                                              source_sha256=file_hash(ref))])
    scene = "露额短卷发，红瞳，头向右转，目光落在纸鹤上。"

    def build(images=(), **kwargs):
        return official.prepare_official_prompt(official.SEEDREAM, scene, list(images), {name: entry}, name, **kwargs)

    prompt, paths = build()
    manual, baseline = build(style_sample="preset")
    assert paths == baseline and len(paths) == 2
    assert prompt.count(scene) == 1 and cue in prompt
    assert "part of one eye through the fringe" not in prompt
    assert "forehead and eyebrow visibility" in prompt and "bangs, hair volume" not in prompt
    guard = "position, head turn and tilt"
    assert guard in prompt and guard not in manual
    assert build(hybrid_base=True) == (manual, baseline)
    assert guard not in build([str(ref)])[0]
    assert guard not in build(style_sample="full")[0]
    entry["seedream_generation"] = {"portrait_eye_prompt": "Custom eyes.", "hair_rendering_prompt": "Custom locks."}
    custom, _ = build()
    assert "Custom eyes." in custom and cue not in custom
    assert "Custom locks." in custom


def test_seedream_supplement_order_integrity_and_manual_override(tmp_path):
    from utils.style_generation import seedream_record
    ref = tmp_path / "primary.png"
    ref.write_bytes(_png())
    works = []
    for color in ("green", "blue"):
        path = tmp_path / f"{color}.png"
        path.write_bytes(_png(color))
        works.append(dict(path=str(path), sha256=file_hash(path)))
    name = "tinkle-style"
    profile = {"additional_works": works}
    styles = {name: dict(ref_image=str(ref), prompt_gpt="Fine lines.", seedream_generation=profile,
                        reference_details_enabled=True, reference_detail_crops=[
                            dict(role="face_eyes", box=[0, 0, .5, .5], source_sha256=file_hash(ref))])}

    def build(images=None, **kwargs):
        return official.prepare_official_prompt(official.SEEDREAM, "Black bob.", images or [], styles, name, **kwargs)

    prompt, paths = build()
    assert paths[1:] == [w["path"] for w in works] + [str(ref)]
    assert "Images 2 and 3:" in prompt and "Image 4:" in prompt
    record = seedream_record(styles, name, "auto", paths, 0, prompt, {})
    assert [r["role"] for r in record["references"]] == [
        "style_detail", "style_supplement", "style_supplement", "style_full"]
    for _, other in (build(style_sample="preset"), build(style_sample="full"),
                     build(hybrid_base=True), build([str(ref)])):
        assert not set(other).intersection(w["path"] for w in works)
    profile["additional_works"] = works[:1]
    assert "Image 2: overall painting technique" in build()[0]
    profile["additional_works"] = []
    assert build()[1] == [paths[0], paths[-1]]
    profile["additional_works"] = works[:1] * 2
    with pytest.raises(ValueError, match="重复"):
        build()
    profile["additional_works"] = works
    Path(works[0]["path"]).write_bytes(_png("purple"))
    with pytest.raises(ValueError, match="哈希"):
        build()


def test_seedream_style_keeps_character_design_separate_from_grayscale_face_reference(tmp_path):
    reference = tmp_path / "style.png"
    reference.write_bytes(_png())
    style = {"enabled": True, "ref_image": str(reference), "prompt_gpt": "Wash and ink.",
             "reference_details_enabled": True,
             "reference_detail_crops": [{"role": "face_eyes", "box": [0, 0, .5, .5],
                                         "source_sha256": file_hash(reference)}]}
    text = "An adult with green eyes and one high chestnut ponytail reading beside a window."
    prompt, images = official.prepare_official_prompt(official.SEEDREAM, text, [], {"ink": style}, "ink")
    assert images[1] == str(reference)
    assert len(images) == 2
    assert "Image 1: face and eyes (grayscale):" in prompt
    assert "Image 2: overall painting method, edge handling and light treatment." in prompt
    assert "Use Image 2 as the painting canvas" in prompt
    assert "Keep each subject's specified complexion, iris colour" in prompt
    assert "make independent choices" in prompt
    assert "the number, position and kind of ponytails, braids or buns wherever specified" in prompt
    assert text in prompt
    with Image.open(images[0]) as detail, Image.open(images[1]) as original:
        r, g, b = detail.convert("RGB").getpixel((0, 0))
        assert r == g == b
        assert original.convert("RGB").getpixel((0, 0)) == (255, 0, 0)
    with pytest.raises(ValueError, match="只.*启用"):
        official.prepare_official_prompt(official.SEEDREAM, text, [], {"ink": {**style, "enabled": False}}, "ink")

    style["seedream_generation"] = {
        "expanded_reference_scope": True, "rendering_prompt": "Reflect lilac light within local colours.",
        "eye_rendering_prompt": "Draw a thin arc with one crisp catchlight.",
        "motif_rendering_prompt": "Use short perforated paper accents near a quiet edge.",
        "surface_rendering_prompt": "Lay narrow reflections on the requested metal clasp.",
    }
    expanded, expanded_images = official.prepare_official_prompt(official.SEEDREAM, text, [], {"ink": style}, "ink")
    assert expanded_images == images
    assert "lower-lid weight, iris proportions and internal light/dark pattern" in expanded
    assert "Image 2: overall painting method: line weight and edge hierarchy" in expanded
    assert expanded.index("Image 1: face and eyes") < expanded.index("Eye drawing from this crop:") < expanded.index("Image 2:")
    assert "Draw a thin arc with one crisp catchlight." in expanded
    assert "Eye painting: Draw a thin arc with one crisp catchlight." in expanded
    assert expanded.index("Eye painting:") < expanded.index("Requested scene:")
    assert "relative highlight intensity as context" in expanded
    assert "Use the requested iris colour, gaze, expression and eye opening." in expanded
    text_only_crop, _ = official.prepare_official_prompt(
        official.SEEDREAM, text, [], {"ink": {**style, "reference_details_enabled": False}}, "ink")
    assert "Eye drawing from this crop" not in text_only_crop
    assert "Reflect lilac light within local colours." in expanded
    assert "use visible garments and accessories" in expanded
    assert "Lay narrow reflections on the requested metal clasp." in expanded
    assert "accessory count or placement" in expanded
    assert "short perforated paper accents" not in expanded
    assert f"Requested scene:\n{text}" in expanded
    assert expanded.endswith("Transfer how outlines, highlights and shadows are drawn in the character's own colours.")
    style.update(motif_enabled=True, motif_clauses=["small paper flourishes"])
    decorated, _ = official.prepare_official_prompt(official.SEEDREAM, text, [], {"ink": style}, "ink")
    assert "short perforated paper accents" in decorated
    assert "excludes decoration, follow that direction" in decorated

    style["motif_enabled"] = False
    style["seedream_generation"]["motif_clauses"] = ["translucent flowers near the frame edge"]
    style["seedream_generation"]["default_design_prompt"] = "For unspecified heels, use clear crystal."
    style["seedream_generation"]["style_prompt"] = "Clean jewel-tone shadows with pale glazes."
    provider_motifs, _ = official.prepare_official_prompt(official.SEEDREAM, text, [], {"ink": style}, "ink")
    assert "translucent flowers near the frame edge" in provider_motifs
    assert "small paper flourishes" not in provider_motifs
    assert "Clean jewel-tone shadows with pale glazes." in provider_motifs
    assert "Wash and ink." not in provider_motifs
    assert "Defaults for unspecified design details: For unspecified heels, use clear crystal." in provider_motifs
    assert f"Follow the requested scene for every explicit detail.\n\nRequested scene:\n{text}" in provider_motifs
    edited, _ = official.prepare_official_prompt(official.SEEDREAM, text, [str(reference)], {"ink": style}, "ink")
    assert "translucent flowers near the frame edge" not in edited
    assert "For unspecified heels, use clear crystal." not in edited


def test_seedream_hybrid_cli_resumes_with_only_original_assets_and_head_crop(monkeypatch, tmp_path, capsys):
    from modules.others import seedream_gemini as hybrid
    from tools import seedream_gen

    monkeypatch.setattr(seedream_gen, "ROOT", tmp_path)
    monkeypatch.setattr(seedream_gen, "load_styles_file", lambda _: {})
    monkeypatch.setattr(hybrid.official.api, "get_api_config", lambda **_: {"api_key": "stub"})
    monkeypatch.setattr(official, "load_official_settings", lambda *_args, **_kwargs: {
        **official.DEFAULTS[official.SEEDREAM], "api_key": "ark-stub",
    })
    sample = tmp_path / "product.png"
    original = tmp_path / "seedream.png"
    final = tmp_path / "generated.png"
    sample.write_bytes(_png("red"))
    original.write_bytes(_png("blue"))
    Image.new("RGB", (128, 192), "green").save(final, format="JPEG")
    calls = []

    def first(provider, settings, prompt, images, **kwargs):
        calls.append((provider, prompt, images))
        return [str(original)]

    def second(**kwargs):
        calls.append(kwargs)
        return [str(final)]

    monkeypatch.setattr(official, "generate_official_image", first)
    monkeypatch.setattr(official.api, "generate_image_aigc2d", second)
    monkeypatch.setattr(official.api, "resolve_save_dir", lambda *_: str(tmp_path))
    args = ["--hybrid", "--prompt", "Draw the astrologer wearing the dress from Image 1.", "--image", str(sample)]
    assert seedream_gen.main([*args, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["gemini"]["reference_images"] == [str(sample), "<Seedream 头脸裁片>"]
    assert "stub" not in str(preview) and not calls

    assert seedream_gen.main(args) == 0
    first_result = json.loads(capsys.readouterr().out)
    assert first_result["status"] == "awaiting_head_box"
    assert first_result["seedream_file"] == str(original)
    assert not first_result["saved_files"] and len(calls) == 1

    assert seedream_gen.main([*args, "--seedream-image", str(original), "--head-box", ".25", ".1", ".75", ".45"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(calls) == 2 and result["saved_files"] == [str(final.with_suffix(".jpg"))]
    assert calls[1]["model"] == hybrid.DEFAULT_MODEL and calls[1]["aspect_ratio"] == "2:3"
    assert calls[1]["image_paths"] == [str(sample), result["head_reference"]]
    assert "Image 2 is a cropped Seedream head study" in calls[1]["prompt"]
    with Image.open(result["head_reference"]) as crop:
        assert crop.size == (64, 68)


def test_seedream_hybrid_resume_keeps_style_rules_and_only_detail_references(monkeypatch, tmp_path):
    from functools import partial
    from modules.others import seedream_gemini as hybrid
    from utils import seedream_style

    preset = tmp_path / "style.png"
    material = tmp_path / "dress.png"
    preset.write_bytes(_png("blue"))
    material.write_bytes(_png("green"))
    monkeypatch.setattr(official.api, "get_api_config", lambda **_: {})
    monkeypatch.setattr(seedream_style, "detail_reference_paths", partial(
        seedream_style.detail_reference_paths, cache_dir=tmp_path / "crops"))
    styles = {"ink": {"ref_image": str(preset), "prompt_gpt": "Fine tinted contours.",
                      "reference_details_enabled": True, "reference_detail_crops": [
                          {"source_sha256": file_hash(preset), "role": "face_eyes", "box": [0, 0, .5, .5]},
                      ], "seedream_generation": {"skin_rendering_prompt": "Luminous pale skin."}}}
    plan = hybrid.prepare(tmp_path / "config.json", "Use the dress in Image 1.", [str(material)], styles, "ink",
                          skip_seedream=True, dry_run=True)
    preview = hybrid.describe(plan)
    assert preview["seedream"] is None
    images = preview["gemini"]["reference_images"]
    assert images[0] == str(material) and len(images) == 3 and str(preset) not in images
    with Image.open(images[1]) as crop:
        pixel = crop.getpixel((0, 0))
        assert crop.size == (64, 96) and len(set(pixel)) == 1
    prompt = preview["gemini"]["prompt"]
    assert "Fine tinted contours." in prompt and "Luminous pale skin." in prompt
    assert "Image 2 is a grayscale art-style study" in prompt and "Image 3 is a cropped Seedream head study" in prompt


def test_seedream_generation_can_override_style_crops_without_changing_edits(tmp_path):
    reference = tmp_path / "style.png"
    bottom = tmp_path / "bottom.png"
    reference.write_bytes(_png("blue"))
    bottom.write_bytes(_png("green"))
    source_hash = file_hash(reference)
    styles = {"ink": {
        "ref_image": str(reference),
        "reference_details_enabled": True,
        "reference_detail_crops": [{"role": "face_eyes", "box": [0, 0, .5, .5], "source_sha256": source_hash}],
        "seedream_generation": {"reference_detail_crops": [
            {"role": "material", "box": [.5, .5, 1, 1], "source_sha256": source_hash},
        ]},
    }}

    prompt, images = official.prepare_official_prompt(official.SEEDREAM, "Paint a new scene.", [], styles, "ink")
    assert len(images) == 2 and images[-1] == str(reference)
    assert "Image 1: surface rendering:" in prompt
    with Image.open(images[0]) as crop:
        assert crop.getpixel((0, 0)) == (0, 0, 255)

    edit, edit_images = official.prepare_official_prompt(
        official.SEEDREAM, "Edit the scene.", [str(bottom)], styles, "ink")
    assert len(edit_images) == 3 and edit_images[0] == str(bottom) and edit_images[-1] == str(reference)
    assert "Image 2: face and eyes (grayscale):" in edit


def test_seedream_text_style_skips_preset_images_and_keeps_user_content(tmp_path):
    bottom = tmp_path / "original.png"
    bottom.write_bytes(_png())
    entry = {"ref_image": str(tmp_path / "absent.png"), "prompt_gpt": "Shared rendering.",
             "seedream_generation": {"style_images_enabled": False, "text_style_prompt": "Deep plum shadows.",
                                     "skin_rendering_prompt": "Use broad warm facial planes.",
                                     "portrait_eye_prompt": "Keep a single narrow reflected light.",
                                     "surface_rendering_prompt": "Local gloss on specified leather."}}
    style = {"test": entry}
    text = "Change the light around the adult in Image 1."
    prompt, images = official.prepare_official_prompt(official.SEEDREAM, text, [str(bottom)], style, "test")
    assert images == [str(bottom)]
    assert "Image 1: content reference" in prompt
    assert "Deep plum shadows." in prompt and "Local gloss on specified leather." in prompt
    assert "Shared rendering." not in prompt and "Image 2:" not in prompt
    assert "Skin painting:" not in prompt
    assert "Eye painting:" not in prompt
    generated, empty = official.prepare_official_prompt(official.SEEDREAM, "Paint a new dress.", [], style, "test")
    assert empty == []
    assert "Skin painting: Use broad warm facial planes." in generated
    assert "Eye painting: Keep a single narrow reflected light." in generated
    assert "relative highlight intensity as context" not in generated
    assert "as the painting canvas" not in generated


def test_seedream_bundled_features_follow_motif_switch_and_edit_scope(tmp_path):
    reference = tmp_path / "style.png"
    reference.write_bytes(_png())
    content = tmp_path / "content.png"
    content.write_bytes(_png("blue"))
    name = "fuzichoco-v2"
    entry = {
        "ref_image": str(reference),
        "prompt_gpt": "Paint with transparent washes.",
        "motif_enabled": True,
        "motif_clauses": ["small floating picture-frame borders"],
    }
    styles = {name: entry}
    scene = "A blue teapot on a shelf."

    prompt, images = official.prepare_official_prompt(official.SEEDREAM, scene, [], styles, name)
    assert "extravagant chroma" in prompt
    assert "distinct, saturated layers" in prompt
    assert "translucent butterfly-shaped light accents" in prompt
    assert "omit them when the brief calls for undecorated space" in prompt
    assert "small floating picture-frame borders" not in prompt
    assert images == [str(reference)]

    edit, edit_images = official.prepare_official_prompt(official.SEEDREAM, scene, [str(content)], styles, name)
    assert "only where the edit requests a change" in edit
    assert "distinct, saturated layers" in edit
    assert "small floating picture-frame borders" in edit
    assert "translucent butterfly-shaped light accents" not in edit
    assert edit_images == [str(content), str(reference)]

    entry["motif_enabled"] = False
    plain, _ = official.prepare_official_prompt(official.SEEDREAM, scene, [], styles, name)
    assert "OPTIONAL STYLE MOTIFS:" not in plain
    assert "distinct, saturated layers" in plain

    entry["seedream_generation"] = {"feature_rendering_prompt": "Use cel shading.", "motif_clauses": []}
    entry["motif_enabled"] = True
    custom, _ = official.prepare_official_prompt(official.SEEDREAM, scene, [], styles, name)
    assert "Use cel shading." in custom
    assert "distinct, saturated layers" not in custom
    assert "OPTIONAL STYLE MOTIFS:" not in custom


def test_seedream_bundled_portrait_profile_can_be_overridden(tmp_path):
    reference = tmp_path / "style.png"
    reference.write_bytes(_png())
    name = "say-hana-v4"
    entry = {"ref_image": str(reference)}
    scene = "A portrait beside a window."
    prompt, images = official.prepare_official_prompt(official.SEEDREAM, scene, [], {name: entry}, name)
    assert images == [str(reference)]
    assert "Use Image 1 as the painting canvas" in prompt
    assert "painted porcelain" in prompt and "broad painted upper-lid stroke" in prompt
    assert "relative highlight intensity as context" in prompt
    entry["seedream_generation"] = {
        "skin_rendering_prompt": "Soft local pink shading.",
        "portrait_eye_prompt": "One dark arc and one small glint.",
    }
    override, _ = official.prepare_official_prompt(official.SEEDREAM, scene, [], {name: entry}, name)
    assert "Skin painting: Soft local pink shading." in override
    assert "Eye painting: One dark arc and one small glint." in override
    assert "painted porcelain" not in override and "broad painted upper-lid stroke" not in override


def test_seedream_tinkle_eye_and_hair_guides_apply_to_new_scene(tmp_path):
    reference = tmp_path / "style.png"
    reference.write_bytes(_png())
    name = "tinkle-style"
    styles = {name: {"ref_image": str(reference), "seedream_generation": {"expanded_reference_scope": True}}}
    scene = "An adult with chestnut hair in a low braided bun and violet eyes."

    prompt, images = official.prepare_official_prompt(official.SEEDREAM, scene, [], styles, name)
    assert images == [str(reference)]
    assert "small sclera wedges" in prompt and "bottom of the iris" in prompt
    assert "Hair painting: Paint the hair in thin flat locks" in prompt
    assert "Use the scene's hair accessories only." in prompt
    assert "Keep the requested hair colour, length and arrangement." in prompt
    assert prompt.index("Hair painting:") < prompt.index("Requested scene:")
    assert "full straight-across bangs from temple to temple" in prompt
    assert "Follow any explicit front hairstyle" in prompt
    assert "short rounded lower face" in prompt

    edit, _ = official.prepare_official_prompt(
        official.SEEDREAM, "Change the window colour.", [str(reference)], styles, name)
    assert "Eye painting:" not in edit and "Hair painting:" not in edit
    assert "Defaults for unspecified design details" not in edit

    styles[name]["seedream_generation"]["default_design_prompt"] = "Use a side part when left open."
    override, _ = official.prepare_official_prompt(official.SEEDREAM, scene, [], styles, name)
    assert "Use a side part when left open." in override
    assert "full straight-across bangs from temple to temple" not in override


def test_seedream_bundled_puracotte_and_text_only_satou_guides(tmp_path):
    reference = tmp_path / "style.png"
    reference.write_bytes(_png())
    styles = {
        "puracotte-style-v2": {"ref_image": str(reference), "prompt_gpt": "Shared style."},
        "satou_kuuki-style-v2": {"seedream_generation": {"style_images_enabled": False}},
    }
    scene = "A close portrait of an adult with amber eyes."
    puracotte, images = official.prepare_official_prompt(official.SEEDREAM, scene, [], styles, "puracotte-style-v2")
    assert images == [str(reference)]
    assert "Reserve the clearest small-scale contrast for the visible irises" in puracotte
    assert "dark translucent upper iris band" in puracotte
    assert "Shared style." not in puracotte

    satou, images = official.prepare_official_prompt(official.SEEDREAM, scene, [], styles, "satou_kuuki-style-v2")
    assert images == []
    assert "Hair painting: Model the locks in broad warm planes" in satou


def test_style_loader_uses_pinned_presets_until_local_file_exists(monkeypatch, tmp_path):
    local = tmp_path / "local.json"
    bundled = tmp_path / "bundled.json"
    bundled_styles = {"tinkle-style": {"ref_image": "submodules/image-maker-artstyle/references/tinkle.png"}}
    bundled.write_text(json.dumps(bundled_styles), encoding="utf-8")
    monkeypatch.setattr(style_config, "_BUNDLED_STYLES_FILE", bundled)
    assert style_config.load_styles_file(local) == bundled_styles

    local_styles = {"custom-style": {"prompt": "local brushwork"}}
    local.write_text(json.dumps(local_styles), encoding="utf-8")
    assert style_config.load_styles_file(local) == local_styles


def test_settings_are_saved_per_provider_and_keep_other_nodes(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    baseline = {"current_api": "aigc2d", "apis": {
        "aigc2d": {"model": "existing"}, "minimax-h3": {"resolution": "1K"}}}
    config_path.write_text(json.dumps(baseline), encoding="utf-8")
    monkeypatch.setenv("MOSS_API_KEY", "environment-moss")
    assert official.load_official_settings(official.MINIMAX, config_path)["area"] == "1K"
    assert official.load_official_settings(official.SEEDREAM, config_path)["watermark"] is False
    assert official.load_official_settings(official.MOSS, config_path)["watermark"] is False
    for provider, changes in (
        (official.MINIMAX, {"area": "2K"}),
        (official.MOSS, {"seed": "42", "api_key": "local-moss", "watermark": True}),
        (official.SEEDREAM, {"background": "transparent"}),
    ):
        official.save_official_settings(provider, config_path, changes)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    assert data["current_api"] == baseline["current_api"]
    assert data["apis"] == baseline["apis"]
    assert official.load_official_settings(official.MINIMAX, config_path)["area"] == "2K"
    assert "seed" not in official.load_official_settings(official.SEEDREAM, config_path)
    assert "background" not in official.load_official_settings(official.MOSS, config_path)
    moss_settings = official.load_official_settings(official.MOSS, config_path)
    assert official._moss_payload(moss_settings, "Paint a lake")["output_watermark"] == {"enabled": True}
    assert official.load_official_settings(official.MOSS, config_path, resolve_key=True)["api_key"] == "environment-moss"
    assert data[official.CONFIG_NODE][official.MOSS]["api_key"] == "local-moss"


@pytest.mark.parametrize("provider", official.DEFAULTS)
def test_official_api_rejects_aigc2d_endpoint(monkeypatch, provider):
    settings = deepcopy(official.DEFAULTS[provider])
    settings.update(api_key="key", base_url="https://new.aigc2d.com/v1")
    monkeypatch.setattr(official.api, "http_post", lambda *a, **kw: pytest.fail("unexpected network call"))
    with pytest.raises(ValueError, match="官方接口地址"):
        official.generate_official_image(provider, settings, "exterior", [], log=lambda _: None)
