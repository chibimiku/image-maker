"""Both single-image channels must separate the subject's geometry from style samples."""
from PIL import Image

from utils.style_reference import append_gpt_style_details, file_hash
from utils.styles import build_ref_gen_params


def test_face_and_hair_roles_follow_transmission_order(tmp_path):
    full = str(tmp_path / "style.png")
    Image.new("RGB", (144, 144), "teal").save(full)
    style = dict(prompt="paint", ref_image=full, reference_details_enabled=True,
                 reference_detail_crops=[
                     dict(role=role, box=box, source_sha256=file_hash(full))
                     for role, box in [("face_eyes", [0, 0, .5, .5]),
                                       ("hair", [.5, .5, 1, 1])]])
    scene = "Side part, red eyes looking down at a book."
    _, post, refs = build_ref_gen_params({"a": style}, "a", "priority", "aigc2d")
    prompt, paths = append_gpt_style_details(scene, ["subject", full], style, full, 1)
    assert paths == ["subject", *refs[1:], full]
    assert "Image 1: full style reference" in post
    assert "Image 1: content reference" in prompt and "Image 4: full style reference" in prompt
    assert scene in prompt
    for text in (prompt, post):
        for clause in ("Image 2: face_eyes", "Image 3: hair", "requested target",
                       "closed lids and occlusion", "requested eye colour", "hair parting"):
            assert clause in text

    style["reference_details_enabled"] = False
    assert append_gpt_style_details(scene, [full], style, full) == (scene, [full])
    _, post, refs = build_ref_gen_params({"a": style}, "a", "priority", "aigc2d")
    assert refs == [full] and "REFERENCE ROLE MAP" not in post
