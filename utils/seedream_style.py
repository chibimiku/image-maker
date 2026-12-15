"""Seedream's numbered image roles for style-led illustration."""

from functools import lru_cache
import json
from pathlib import Path

from utils.prompt_loader import read_prompt_file
from utils.style_gpt import style_prompt_gpt
from utils.style_reference import detail_reference_paths, file_hash, sample_roles
from utils.styles import is_wardrobe_style, motif_prompt_from_clauses, normalize_style_entry, style_enabled, style_motif_prompt


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PORTRAIT_PROFILES = "seedream/portrait-rendering.json"
_TONAL_PROFILES = "seedream/tonal-rendering.json"
_FEATURE_PROFILES = "seedream/style-features.json"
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
    "placement, character designs and local colours. Use the brief for people, props and scenery. "
    "Add only the optional accents described in this prompt and omit them when the brief calls for undecorated space. "
    "Do not insert any reference image content as a background, layer or cutout. "
    "Use detail crops only for features present in the requested scene."
)
_PORTRAIT_SCOPE = (
    "Apply these drawing choices only to faces, eyes and skin that are visible in the requested scene. "
    "Keep each subject's specified complexion, iris colour, age, expression, gaze and head angle. "
    "Use the preset's skin values and colour relationships within the specified complexion. "
    "Keep occluded or closed eyes as requested."
)
_EYE_SCOPE = (
    "Keep the requested iris hue, gaze, eyelid opening and expression. Apply this treatment to visible eyes "
    "at the requested framing scale. Match the preset's balance of iris contrast and reflections."
)
_SURFACE_SCOPE = (
    "Use these clothing and accessory cues on the items already specified or visible: how folds, seams, "
    "layered edges, textile grain and reflections are depicted. Keep the garment cut, materials, colours, "
    "coverage, layers and accessory count or placement from the request or assigned content image. "
    "Apply ornament treatment to existing decoration. Follow explicit requests to change any of these."
)


@lru_cache(maxsize=3)
def _read_profiles(path):
    return json.loads(read_prompt_file(path))


def _tonal_guide(defaults, overrides):
    profile = dict(defaults)
    if isinstance(overrides, dict):
        profile.update({key: value.strip() for key, value in overrides.items()
                        if isinstance(value, str) and value.strip()})
    return "\n".join(f"{label}: {profile[key]}" for key, label in _TONAL_FIELDS if profile.get(key))


def _portrait_guides(profile, defaults, has_reference):
    skin = profile.get("skin_rendering_prompt") or defaults.get("skin")
    eyes = profile.get("portrait_eye_prompt") or defaults.get("eyes") or profile.get("eye_rendering_prompt")
    hair = defaults.get("hair")
    if not (skin or eyes or hair or has_reference):
        return "", ""
    lines = [_PORTRAIT_SCOPE]
    if skin:
        lines.append(f"Skin painting: {skin}")
    if has_reference:
        lines.append(
            "Use the full reference for skin illumination, coloured transitions and facial simplification, "
            "and any face crop for facial brushwork. Keep the requested subject's features and local colours."
        )
    details = []
    if eyes:
        details.append(f"Eye painting: {eyes} {_EYE_SCOPE}")
    if hair:
        details.append(f"Hair painting: {hair} Keep the requested hair colour, length and arrangement.")
    return "\n".join(details), "\n".join(lines)


def _style_settings(styles, style_name):
    """Borrow drawing treatment while maintaining the subject's design."""
    entry = styles.get(style_name)
    if entry is None or not style_enabled(styles, style_name) or is_wardrobe_style(style_name, entry):
        raise ValueError(f"Seedream 只能选择已启用的画风预设：{style_name}")
    normalized = normalize_style_entry(entry)
    profile = entry.get("seedream_generation") if isinstance(entry, dict) else None
    profile = profile if isinstance(profile, dict) else {}
    features = _read_profiles(_FEATURE_PROFILES).get(style_name, {})
    return entry, normalized, profile, features


def _style_text(styles, style_name, normalized, profile, features):
    return (
        str(profile.get("style_prompt", features.get("style_prompt")) or "").strip()
        or style_prompt_gpt(styles, style_name)
        or normalized["prompt_compressed"] or normalized["prompt"]
    )


def style_tonal_guide(styles, style_name):
    entry = styles.get(style_name)
    profile = entry.get("seedream_generation") if isinstance(entry, dict) else None
    overrides = profile.get("tonal_rendering") if isinstance(profile, dict) else None
    return _tonal_guide(_read_profiles(_TONAL_PROFILES).get(style_name, {}), overrides)


def seedream_head_redraw_style(styles, style_name, *, style_sample="auto"):
    """Carry explicit drawing treatment and portrait details into a fresh redraw."""
    if not style_name:
        return "", [], ""
    from utils.style_generation import plan_style
    styles, plan = plan_style(styles, style_name, "hybrid", style_sample, "material")
    style_sample = plan["sample"]
    entry, normalized, profile, features = _style_settings(styles, style_name)
    use_images = profile.get("style_images_enabled") is not False
    text = _style_text(styles, style_name, normalized, profile, features)
    if not use_images:
        text = str(profile.get("text_style_prompt") or "").strip() or text
    details, skin = _portrait_guides(profile, _read_profiles(_PORTRAIT_PROFILES).get(style_name, {}), False)
    tonal = style_tonal_guide(styles, style_name)
    surface = str(profile.get("surface_rendering_prompt") or "").strip()
    rendering = (entry.get("generation_rendering_clauses") or []) if isinstance(entry, dict) else []
    lines = (
        text, details, skin, tonal, "\n".join(str(clause).strip() for clause in rendering if str(clause).strip()),
        str(profile.get("rendering_prompt", features.get("rendering_prompt")) or "").strip(),
        str(profile.get("feature_rendering_prompt", features.get("feature_rendering_prompt")) or "").strip(),
        f"Clothing and accessory rendering: {surface} {_SURFACE_SCOPE}" if surface else "",
    )
    reference = normalized["ref_image"] if use_images else ""
    full = ""
    if reference and style_sample != "preset":
        full = str((_PROJECT_ROOT / reference).resolve())
        if not Path(full).is_file():
            raise ValueError(f"画风全图不存在：{full}")
    crops = []
    if style_sample != "full" and reference and isinstance(entry, dict) and entry.get("reference_details_enabled") is True:
        specs = profile.get("reference_detail_crops", entry.get("reference_detail_crops")) or []
        portrait_specs = [spec for spec in specs if isinstance(spec, dict) and spec.get("role") in {"face_eyes", "hair"}]
        if portrait_specs:
            crops = detail_reference_paths(
                {**entry, "reference_detail_crops": portrait_specs}, _PROJECT_ROOT / reference,
                grayscale_roles=("face_eyes", "hair"),
            )
    return "\n\n".join(filter(None, lines)), crops, full


def _additional_works(profile, features, reference):
    """Only use bundled works with their original primary image. Never fetch at generation time."""
    custom = "additional_works" in profile
    works = profile.get("additional_works", features.get("additional_works", []))
    if not isinstance(works, list) or len(works) > 2:
        raise ValueError("Seedream 补充作品应为最多两幅的列表")
    if not works:
        return []
    primary = file_hash(reference)
    if not custom and primary != features.get("primary_sha256"):
        return []
    seen = {primary}
    paths = []
    for work in works:
        if not isinstance(work, dict) or not isinstance(work.get("path"), str) or not work["path"]:
            raise ValueError("Seedream 补充作品需要 path 和 sha256")
        path = _PROJECT_ROOT / work["path"]
        if not path.is_file() and not custom:
            return []  # optional local artwork pack absent on a clean checkout
        if not path.is_file() or file_hash(path) != work.get("sha256"):
            raise ValueError(f"Seedream 补充作品缺失或哈希不符：{path}")
        if work["sha256"] in seen:
            raise ValueError("Seedream 补充作品不能重复或与主图相同")
        seen.add(work["sha256"])
        paths.append(str(path))
    return paths


def _drawing_first(roles, signature, profile, defaults, style_text, rendering, surface,
                   default_guide, content):
    """One pass over the preset's actual painting cues, then the unmodified scene."""
    eyes = profile.get("portrait_eye_prompt") or defaults.get("eyes") or profile.get("eye_rendering_prompt")
    skin = profile.get("skin_rendering_prompt") or defaults.get("skin")
    hair = profile.get("hair_rendering_prompt") or defaults.get("hair")
    return "\n\n".join(filter(None, (
        "\n".join(roles),
        "Draw the entire scene in the full reference's hand. The crops magnify its brushwork. "
        "Rebuild the face in the requested view, carrying over eye geometry, facial simplification, "
        "stroke rhythm and the way edges disappear into light.",
        signature, style_text,
        f"Eye painting: {eyes}" if eyes else "",
        f"Hair painting: {hair}" if hair else "",
        f"Skin painting: {skin}" if skin else "",
        *rendering,
        f"Clothing and accessory rendering: {surface}" if surface else "",
        default_guide,
        f"Requested scene:\n{content}",
        "Keep the specified identity, hair arrangement, colours, expression, gaze and composition. "
        "Use the reference for how to draw these features. Adapt its light and dark relationships "
        "to the requested colours. Optional accents may fill unspecified details.",
    )))


def build_seedream_style_request(styles, style_name, content, content_images, *, style_sample="auto",
                                 hybrid_base=False):
    """Borrow drawing treatment while maintaining the subject's design."""
    images = list(content_images)
    from utils.style_generation import plan_style
    styles, plan = plan_style(styles, style_name, "seedream", style_sample, "edit" if images else "text")
    style_sample = plan["sample"]
    entry, normalized, profile, features = _style_settings(styles, style_name)
    style_text = _style_text(styles, style_name, normalized, profile, features)
    feature_rendering = str(
        profile.get("feature_rendering_prompt", features.get("feature_rendering_prompt")) or ""
    ).strip()
    if images and feature_rendering:
        feature_rendering = "Use this rendering treatment only where the edit requests a change. " + feature_rendering
    default_design = ""
    if not images:
        default_design = str(profile.get("default_design_prompt", features.get("default_design_prompt")) or "").strip()
    default_guide = (
        f"Defaults for unspecified design details: {default_design} "
        "Follow the requested scene for every explicit detail."
        if default_design else ""
    )
    local_motifs = profile.get("motif_clauses")
    if not images and isinstance(local_motifs, list):
        motif = motif_prompt_from_clauses(local_motifs)
    elif not images and normalized["motif_enabled"] and "motif_clauses" in features:
        motif = motif_prompt_from_clauses(features["motif_clauses"])
    else:
        motif = style_motif_prompt(styles, style_name)
    surface = str(profile.get("surface_rendering_prompt") or "").strip()
    surface_guide = f"Clothing and accessory rendering: {surface} {_SURFACE_SCOPE}" if surface else ""
    if images and surface_guide:
        surface_guide += " For an edit, apply the style treatment only to clothing or accessories the request asks to change."
    use_style_images = profile.get("style_images_enabled") is not False
    reference = normalized["ref_image"] if use_style_images else ""
    defaults = _read_profiles(_PORTRAIT_PROFILES).get(style_name, {}) if not images else {}
    portrait_details, portrait = _portrait_guides(profile, defaults, bool(reference)) if not images else ("", "")
    colour_scope = _LOCAL_COLOUR_SCOPE if not images else ""
    tonal = style_tonal_guide(styles, style_name) if not images else ""
    if not use_style_images:
        text_style = str(profile.get("text_style_prompt") or "").strip() or style_text
        content_roles = "\n".join(
            f"Image {index}: content reference. Use it as assigned by the request."
            for index in range(1, len(images) + 1)
        )
        return "\n\n".join(filter(None, (
            content_roles, colour_scope, text_style, portrait_details, feature_rendering, motif, surface_guide,
            default_guide, f"Requested scene:\n{content}", tonal, portrait,
        ))), images
    if not reference:
        return "\n\n".join(filter(None, (
            colour_scope, content, style_text, portrait_details, feature_rendering, motif, surface_guide, default_guide,
            tonal, portrait,
        ))), images
    reference = str(_PROJECT_ROOT / reference)
    if not Path(reference).is_file():
        raise ValueError(f"Seedream 画风全图不存在：{reference}")

    detail_entry = entry
    if not images and "reference_detail_crops" in profile:
        detail_entry = {**entry, "reference_detail_crops": profile["reference_detail_crops"]}
    details = ([] if style_sample == "full" else
               detail_reference_paths(detail_entry, reference, grayscale_roles=("face_eyes", "hair")))
    content_count = len(images)
    expanded = not content_count and profile.get("expanded_reference_scope") is True
    auto_face = (not content_count and not hybrid_base and plan["requested"] == "auto"
                 and style_sample == "preset" and any(item["role"] == "face_eyes" for item in details))
    face_rules = defaults.get("auto_face") if auto_face else None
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
                " Eye drawing from this crop: use the eyelid sweep and taper, lash spacing, "
                "iris value pattern and the shape, size and placement of catchlights. "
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
    if not content_count:
        roles[-1] += (
            " For eyes that are clearly visible in this image, use their shapes, iris colour separation and "
            "relative highlight intensity as context. Translate those relationships into the requested iris hue."
        )
    canvas = _CANVAS_GUIDE.format(index=len(images)) if not content_count else ""

    if content_count:
        design_rule = (
            "Preserve the content image's character identity, facial features, hair and eye colours, "
            "and the number, position and kind of ponytails, braids or buns unless the request changes them. "
            "Use the style images for the drawing and painting treatment."
        )
    elif face_rules is not None:
        portrait_defaults = {**defaults, **face_rules}
        if profile.get("hair_rendering_prompt"):
            portrait_defaults["hair"] = profile["hair_rendering_prompt"]
        portrait_details, portrait = _portrait_guides(profile, portrait_defaults, True)
        design_rule = (
            "Build the character from the requested scene. Draw the face anew at the requested "
            "position, head turn and tilt. Aim the eyes at the requested target independently of "
            "the reference gaze. Adapt lid curves and iris shapes to that view and expression. "
            "Keep the specified hair and eye colours, hair length, texture, parting, forehead and "
            "eyebrow visibility, and the number, position and kind of ponytails, braids or buns. "
            "Apply fringe brushwork only where the chosen hairstyle has a fringe."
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
    rendering_prompt = ""
    if expanded:
        rendering_prompt = str(profile.get("rendering_prompt", features.get("rendering_prompt")) or "").strip()
    motif_rendering = str(profile.get("motif_rendering_prompt") or "").strip() if expanded and motif else ""
    scene_rendering = ""
    if not content_count:
        scene_style = str(profile.get("scene_rendering_prompt") or defaults.get("scene") or "").strip()
        signature = str(profile.get("drawing_signature", features.get("drawing_signature")) or "").strip()
        if signature and auto_face:
            compact_roles = [f"Image {i}: {_DETAIL_ROLES[item['role']]}."
                             for i, item in enumerate(details, 1)]
            works = _additional_works(profile, features, reference)
            if works:
                start = len(images)
                images[-1:-1] = works
                label = (f"Image {start}: overall painting technique in another work."
                         if len(works) == 1 else
                         f"Images {start} and {start + 1}: overall painting technique in two other works.")
                compact_roles.append(label + " Borrow shared strokes only. Keep the requested viewpoint and design.")
            compact_roles.append(f"Image {len(images)}: {_EXPANDED_FULL_ROLE}.")
            preference = str(profile.get("look_preference", features.get("look_preference")) or "").strip()
            if preference:
                suggestion = (
                    "Optional character design, only for an existing human character with an open design. "
                    "Apply each suggestion independently only where both the scene and any preset defaults "
                    "leave that feature unspecified. Preserve established identities, requested hair length, "
                    "parting, forehead visibility, texture, hair and eye colours, pose and framing. "
                    + preference
                )
                default_guide = "\n".join(filter(None, (default_guide, suggestion)))
            return _drawing_first(
                compact_roles, signature, profile, defaults, style_text,
                (feature_rendering, guide, motif, rendering_prompt, motif_rendering, scene_style),
                surface, default_guide, content), images
        if style_sample != "preset":
            # Retain preset-specific cues, collapse repeated generic canvas and colour instructions.
            return "\n\n".join(filter(None, (
                sample_roles(len(images), details, 1),
                f"Requested scene:\n{content}",
                style_text, tonal, portrait_details, portrait, feature_rendering, guide, rendering_prompt,
                surface_guide, scene_style, default_guide, motif, motif_rendering, identity_guard,
            ))), images
        scene_rendering = _SCENE_RENDERING_GUIDE
        if scene_style:
            scene_rendering += f"\nScene painting in this preset: {scene_style}"
    return "\n\n".join(filter(None, (
        "\n".join(roles), canvas, design_rule, colour_scope, style_text, portrait_details, feature_rendering, guide, motif,
        drawing_guide,
        rendering_prompt, motif_rendering,
        surface_guide, default_guide,
        f"Requested scene:\n{content}", scene_rendering, tonal, portrait, identity_guard,
    ))), images
