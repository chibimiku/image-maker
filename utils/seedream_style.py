"""Seedream's numbered image roles for style-led illustration."""

from functools import lru_cache
import json
from pathlib import Path

from utils.style_gpt import style_prompt_gpt
from utils.style_reference import detail_reference_paths
from utils.styles import is_wardrobe_style, motif_prompt_from_clauses, normalize_style_entry, style_enabled, style_motif_prompt


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PORTRAIT_PROFILES = _PROJECT_ROOT / "prompts/seedream/portrait-rendering.json"
_TONAL_PROFILES = _PROJECT_ROOT / "prompts/seedream/tonal-rendering.json"
_TONAL_FIELDS = (
    ("values", "Light and dark"),
    ("colour", "Colour relationships"),
    ("contrast", "Contrast and edges"),
)
_DETAIL_ROLES = {
    "face_eyes": "face and eyes (grayscale): approximate eyelid curve, iris proportions and highlight placement",
    "hair": "hair rendering (grayscale): broad fringe rhythm, strand grouping and edge taper",
    "material": "surface rendering: texture, shading and reflected light",
}
_EXPANDED_FACE_ROLE = (
    "face and eyes (grayscale): copy the drawing treatment of the upper-lid curvature and taper, "
    "outer and inner corners, lower-lid weight, iris proportions and internal light/dark pattern, "
    "catchlight shapes, nose and mouth simplification, blush edges, and the layering of fringe strands"
)
_FULL_REFERENCE_ROLE = "overall painting method, edge handling and light treatment"
_EXPANDED_FULL_ROLE = (
    "overall painting method: line weight and edge hierarchy, shape of hair highlights, "
    "separation of lit and shadow planes, colour layering, and fabric or paper treatment"
)
_EXPANDED_DRAWING_GUIDE = (
    "Carry the references' drawing treatment through the complete scene. Use their eye rendering and facial "
    "simplification, group the existing hairstyle into locks with the reference's stroke rhythm and edge softness, "
    "and paint cloth with the reference's level of texture and light transmission. Keep the requested facial "
    "features, hairstyle, colours, outfit, pose, framing and setting. When the request specifies hair around "
    "the face or excludes decoration, follow that direction. Use the style's lighting within local colours."
)
_SCENE_RENDERING_GUIDE = (
    "The scene brief defines the subjects, pose, framing, setting, objects and their colours. "
    "The style reference and preset define how to paint everything, including the far background. "
    "Translate descriptive camera terms into the preset's treatment of spatial depth, focal contrast and edges. "
    "Keep the requested scene recognizable within that treatment. Follow any explicit instruction to retain "
    "a particular optical effect or composition."
)
_LOCAL_COLOUR_SCOPE = (
    "The brief supplies the local colours of the subject, objects and setting and any explicit lighting "
    "conditions. Use plausible colours for unspecified objects. Treat named hues in reference images and "
    "style notes as examples of relative colour, not as required colours for this scene. Transfer the "
    "distribution of light and dark, where saturation is concentrated, relative warmth and coolness, "
    "and the strength and placement of contrasts. Render those relationships within the brief's hues. "
    "Keep each specified hue visibly identifiable under the chosen lighting and reflected colour."
)
_CANVAS_GUIDE = (
    "Use Image {index} as the painting canvas reference for visual treatment. Build the actual picture on a "
    "blank canvas from the brief. Transfer the balance of broad light and dark masses, line weight and edge "
    "changes, surface texture, and the rhythm of detail and open areas. Use the requested framing, pose, "
    "placement, character designs and local colours. Keep the depicted people, props and scenery to those "
    "specified by the brief. Do not insert any reference image content as a background, layer or cutout. "
    "Use detail crops only for features present in the requested scene."
)
_PORTRAIT_SCOPE = (
    "Apply these drawing choices only to faces, eyes and skin that are visible in the requested scene. "
    "Keep each subject's specified complexion, iris colour, age, expression, gaze and head angle. "
    "Use the preset's skin values and colour relationships within the specified complexion. "
    "Keep occluded or closed eyes as requested."
)
_SURFACE_SCOPE = (
    "Use these clothing and accessory cues on the items already specified or visible: how folds, seams, "
    "layered edges, textile grain and reflections are depicted. Keep the garment cut, materials, colours, "
    "coverage, layers and accessory count or placement from the request or assigned content image. "
    "Apply ornament treatment to existing decoration. Follow explicit requests to change any of these."
)


@lru_cache(maxsize=2)
def _read_profiles(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _tonal_guide(defaults, overrides):
    profile = dict(defaults)
    if isinstance(overrides, dict):
        profile.update({key: value.strip() for key, value in overrides.items()
                        if isinstance(value, str) and value.strip()})
    return "\n".join(f"{label}: {profile[key]}" for key, label in _TONAL_FIELDS if profile.get(key))


def _portrait_guide(profile, defaults, has_reference):
    skin = profile.get("skin_rendering_prompt") or defaults.get("skin")
    eyes = profile.get("portrait_eye_prompt") or defaults.get("eyes") or profile.get("eye_rendering_prompt")
    if not (skin or eyes or has_reference):
        return ""
    lines = [_PORTRAIT_SCOPE]
    if skin:
        lines.append(f"Skin painting: {skin}")
    if eyes:
        lines.append(f"Eye painting: {eyes}")
    if has_reference:
        lines.append(
            "Use the full reference for skin illumination, coloured transitions and facial simplification, "
            "and any face crop for eyelid and iris brushwork. Keep the requested subject's features and local colours."
        )
    return "\n".join(lines)


def build_seedream_style_request(styles, style_name, content, content_images):
    """Borrow drawing treatment while maintaining the subject's design."""
    entry = styles.get(style_name)
    if entry is None or not style_enabled(styles, style_name) or is_wardrobe_style(style_name, entry):
        raise ValueError(f"Seedream 只能选择已启用的画风预设：{style_name}")
    normalized = normalize_style_entry(entry)
    images = list(content_images)
    profile = entry.get("seedream_generation") if isinstance(entry, dict) else None
    profile = profile if isinstance(profile, dict) else {}
    style_text = (
        str(profile.get("style_prompt") or "").strip() or style_prompt_gpt(styles, style_name)
        or normalized["prompt_compressed"] or normalized["prompt"]
    )
    default_design = str(profile.get("default_design_prompt") or "").strip() if not images else ""
    default_guide = (
        f"Defaults for unspecified design details: {default_design} "
        "Follow the requested scene for every explicit detail."
        if default_design else ""
    )
    local_motifs = profile.get("motif_clauses")
    motif = (motif_prompt_from_clauses(local_motifs) if not images and isinstance(local_motifs, list)
             else style_motif_prompt(styles, style_name))
    surface = str(profile.get("surface_rendering_prompt") or "").strip()
    surface_guide = f"Clothing and accessory rendering: {surface} {_SURFACE_SCOPE}" if surface else ""
    if images and surface_guide:
        surface_guide += " For an edit, apply the style treatment only to clothing or accessories the request asks to change."
    use_style_images = profile.get("style_images_enabled") is not False
    reference = normalized["ref_image"] if use_style_images else ""
    defaults = _read_profiles(_PORTRAIT_PROFILES).get(style_name, {}) if not images else {}
    portrait = _portrait_guide(profile, defaults, bool(reference)) if not images else ""
    colour_scope = _LOCAL_COLOUR_SCOPE if not images else ""
    tonal = (
        _tonal_guide(_read_profiles(_TONAL_PROFILES).get(style_name, {}), profile.get("tonal_rendering"))
        if not images else ""
    )
    if not use_style_images:
        text_style = str(profile.get("text_style_prompt") or "").strip() or style_text
        content_roles = "\n".join(
            f"Image {index}: content reference. Use it as assigned by the request."
            for index in range(1, len(images) + 1)
        )
        return "\n\n".join(filter(None, (
            content_roles, colour_scope, text_style, motif, surface_guide, default_guide,
            f"Requested scene:\n{content}", tonal, portrait,
        ))), images
    if not reference:
        return "\n\n".join(filter(None, (
            colour_scope, content, style_text, motif, surface_guide, default_guide, tonal, portrait,
        ))), images
    reference = str(_PROJECT_ROOT / reference)
    if not Path(reference).is_file():
        raise ValueError(f"Seedream 画风全图不存在：{reference}")

    details = detail_reference_paths(entry, reference, grayscale_roles=("face_eyes", "hair"))
    content_count = len(images)
    expanded = not content_count and profile.get("expanded_reference_scope") is True
    roles = [
        f"Image {index}: content reference. Use it as assigned by the request."
        for index in range(1, content_count + 1)
    ]
    for detail in details:
        images.append(detail["path"])
        role = detail["role"]
        treatment = _EXPANDED_FACE_ROLE if expanded and role == "face_eyes" else _DETAIL_ROLES[role]
        detail_role = f"Image {len(images)}: {treatment}."
        if role == "face_eyes" and not content_count:
            detail_role += (
                " Eye drawing from this crop: use the eyelid sweep, lash spacing, "
                "iris value pattern and catchlight shape and scale. "
                "Use the requested iris colour, gaze, expression and eye opening. "
                "Treat a hidden, foreshortened or closed eye as limited evidence."
            )
        roles.append(detail_role)
    images.append(reference)
    full_treatment = _EXPANDED_FULL_ROLE if expanded else _FULL_REFERENCE_ROLE
    if surface:
        full_treatment += (
            "; use visible garments and accessories to study fold transitions, fabric finishes, fastenings "
            "and ornament linework"
        )
    roles.append(f"Image {len(images)}: {full_treatment}.")
    canvas = _CANVAS_GUIDE.format(index=len(images)) if not content_count else ""

    if content_count:
        design_rule = (
            "Preserve the content image's character identity, facial features, hair and eye colours, "
            "and the number, position and kind of ponytails, braids or buns unless the request changes them. "
            "Use the style images for the drawing and painting treatment."
        )
    else:
        design_rule = (
            "Build the character from the requested scene. Keep its hair and eye colours, hair length, "
            "and the number, position and kind of ponytails, braids or buns wherever specified. "
            "For unspecified colours and tied-hair arrangements, make independent choices appropriate "
            "to the scene. The style may guide the approximate face and eye contours, soft or sharp "
            "eye corners, bangs, hair volume and strand shapes. Treat these as choices of drawing style."
        )
    identity_guard = (
        "Character design comes from the content. Do not transfer the style character's hair or eye colours, "
        "ponytail or braid arrangement, headwear, hair accessories, ears or facial identity. "
        "Transfer how outlines, highlights and shadows are drawn in the character's own colours."
    )
    rendering = (entry.get("generation_rendering_clauses") or []) if isinstance(entry, dict) else []
    guide = "\n".join(str(clause).strip() for clause in rendering if str(clause).strip())
    drawing_guide = _EXPANDED_DRAWING_GUIDE if expanded else ""
    rendering_prompt = str(profile.get("rendering_prompt") or "").strip() if expanded else ""
    motif_rendering = str(profile.get("motif_rendering_prompt") or "").strip() if expanded and motif else ""
    scene_rendering = ""
    if not content_count:
        scene_rendering = _SCENE_RENDERING_GUIDE
        scene_style = str(profile.get("scene_rendering_prompt") or defaults.get("scene") or "").strip()
        if scene_style:
            scene_rendering += f"\nScene painting in this preset: {scene_style}"
    return "\n\n".join(filter(None, (
        "\n".join(roles), canvas, design_rule, colour_scope, style_text, guide, motif, drawing_guide,
        rendering_prompt, motif_rendering,
        surface_guide, default_guide,
        f"Requested scene:\n{content}", scene_rendering, tonal, portrait, identity_guard,
    ))), images
