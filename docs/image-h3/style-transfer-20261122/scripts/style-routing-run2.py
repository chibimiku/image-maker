import json
from pathlib import Path
import sys
import time

import generate as api

ROOT = Path(__file__).resolve().parent
api.URL = "http://127.0.0.1:8191"
api.ROOT = ROOT / "style-routing-runtime"
BASE = "river-tinkle-viewer-facing-source_00001_.png"
STYLE = "tinkle-bangs-reference.png"
OTHER = "tinkle-fullbody-candidate.png"
MASK = "style-routing-head-mask.png"
MASK2 = "style-routing-head-mask-v2.png"
EYE = "tinkle-eye-reference.png"
PROMPT = (
    "Edit <Picture 1>. Keep its seated pose, three-quarter gaze, exact frame, face shape, eye spacing, "
    "muted rose-brown irises, chestnut braid, ivory shirt, blue skirt, and riverside layout. "
    "Use the drawing technique in <Picture 2> for the fringe, eyes and luminosity only. "
    "Paint fine densely packed, nearly straight parallel filaments inside a continuous chestnut fringe, "
    "with slim gaps only at the tips. Give the eyes a higher rounded upper eyelid and a fine tapered "
    "outer lash line. Preserve the original pigment while adding pale translucent lower-iris shading "
    "and small layered white catchlights. Paint thin luminous highlights and slightly translucent "
    "edges with the base image's blue-green afternoon palette. Preserve the base's facial features, "
    "silhouette, gaze and placement of all objects."
)


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def native():
    graph = json.loads((ROOT / "tinkle-eye-style-final.workflow.json").read_text())
    graph["9"]["inputs"]["image"] = BASE
    graph["10"]["inputs"]["image"] = STYLE
    graph["4"]["inputs"].update(prompt=PROMPT, width=1664, height=2496)
    graph["6"]["inputs"].update(seed=48126541, steps=6, cfg=1.0, denoise=1.0)
    return graph


def encode_base(graph):
    graph["20"] = node("VAEEncode", pixels=["9", 0], vae=["3", 0])
    graph["6"]["inputs"]["latent_image"] = ["20", 0]
    return graph


def ensure_pack(name, image):
    info = api.call("/object_info/MiniMaxH3RefModsLoader")["MiniMaxH3RefModsLoader"]
    options = info["input"]["required"]["mod_1"][0]
    if not any(entry in (name, name + ".safetensors") for entry in options):
        graph = json.loads((ROOT / "tinkle-eye-style-final.workflow.json").read_text())
        extract = {k: graph[k] for k in ("3",)}
        extract["10"] = node("LoadImage", image=image)
        extract["11"] = node("BExplainsCreateH3ImageRefMod", vae=["3", 0], name=name,
                             **{"images.image_0": ["10", 0]})
        (api.ROOT / ("style-routing-refmod-create-" + name + ".workflow.json")).write_text(
            json.dumps(extract, indent=2) + "\n")
        job = api.call("/prompt", {"prompt": extract})["prompt_id"]
        for _ in range(240):
            record = api.call(f"/history/{job}").get(job)
            if record:
                if record["status"]["status_str"] != "success":
                    raise RuntimeError(record["status"])
                print(f"created pack {name}: {job}", flush=True)
                break
            time.sleep(.5)
        info = api.call("/object_info/MiniMaxH3RefModsLoader")["MiniMaxH3RefModsLoader"]
        options = info["input"]["required"]["mod_1"][0]
    picked = next((entry for entry in options if entry in (name, name + ".safetensors")), None)
    if picked is None:
        raise RuntimeError(f"pack {name} missing; options={options}")
    return picked


def apply_pack(graph, pack, retention):
    settings = {"show_info": False}
    for i in range(1, 9):
        settings.update({f"mod_{i}": pack if i == 1 else "(none)", f"strength_{i}": 1.0, f"copies_{i}": 1})
    graph["12"] = node("MiniMaxH3RefModsLoader", **settings)
    graph["13"] = node("MiniMaxH3RefModApply", conditioning=["11", 0], mods=["12", 0], override=False,
                       retention=retention, curve_direction="constant", scramble_seed=-1,
                       curve_shape="linear", curve_value=1.0)
    graph["5"]["inputs"]["conditioning"] = ["13", 0]
    graph["6"]["inputs"]["positive"] = ["13", 0]
    return graph


def base_append(graph):
    graph["4"]["inputs"].pop("vae", None)
    graph["11"] = node("BExplainsH3ImageReferences", conditioning=["4", 0], vae=["3", 0],
                       **{"images.image_0": ["9", 0]})
    graph["5"]["inputs"]["conditioning"] = ["11", 0]
    graph["6"]["inputs"]["positive"] = ["11", 0]
    return graph


CARDS = {
    "h20-card-eye": "card-eye-tight.png",
    "h21-card-face": "card-face-nohat.png",
    "h22-card-hair": "card-hair-right.png",
    "h23-card-frill": "card-frill.png",
    "h24-card-full": "card-fullbody.png",
}


def mask_v2_graph(style_image):
    graph = encode_base(native())
    if style_image != STYLE:
        graph["10"]["inputs"]["image"] = style_image
    graph["21"] = node("LoadImage", image=MASK2)
    graph["22"] = node("ImageToMask", image=["21", 0], channel="red")
    graph["23"] = node("SetLatentNoiseMask", samples=["20", 0], mask=["22", 0])
    graph["6"]["inputs"]["latent_image"] = ["23", 0]
    graph["6"]["inputs"]["denoise"] = .8
    return graph


CHANNEL_CLAUSE = (
    "Close the skin-coloured channels inside the fringe: neighbouring strands touch or nearly touch along the "
    "upper and middle lengths so the hair reads as one continuous chestnut mass, with only slim separate gaps "
    "at the very tips. Draw fine parallel filament lines inside that mass and keep every strand end needle-shaped."
)
EYE_CLAUSE = (
    "Make both eyes clearly larger, with a high rounded upper lid lifted above the top of the iris and a thin "
    "tapered outer lash line carrying three separate lash strokes. Build each iris in layers: dark wine-brown "
    "at the top, translucent pale rose at the bottom, one large white catchlight and several small bright "
    "points near the lower half, while keeping the original rose-brown pigment."
)
PROMPTS = {
    "h30-prompt-hair": PROMPT + " " + CHANNEL_CLAUSE,
    "h31-prompt-eye": PROMPT + " " + EYE_CLAUSE,
    "h32-prompt-both": PROMPT + " " + CHANNEL_CLAUSE + " " + EYE_CLAUSE,
}


HIGH = {
    "h40-hi15-d100": (1.5, 1.0),
    "h41-hi20-d100": (2.0, 1.0),
    "h42-hi15-d080": (1.5, 0.8),
    "h43-hi20-d080": (2.0, 0.8),
}
HIGH_PROMPTS = {
    "h44-hi20-both": ("h32-prompt-both", 2.0, 1.0),
    "h45-hi20-eyeonly": ("h31-prompt-eye", 2.0, 1.0),
}


def highres_graph(scale, denoise, prompt):
    """One-shot generation on a larger canvas: no crop, no post paste-back.

    The whole picture is sampled once; the head mask only decides where the sampler is
    allowed to repaint. Higher canvas = more latent cells on the head = room for fine strands.
    """
    width = int(round(1664 * scale / 32)) * 32
    height = int(round(2496 * scale / 32)) * 32
    graph = json.loads((ROOT / "tinkle-eye-style-final.workflow.json").read_text())
    graph["9"] = node("LoadImage", image=BASE)
    graph["10"] = node("LoadImage", image=STYLE)
    graph["30"] = node("ImageScale", image=["9", 0], upscale_method="lanczos",
                       width=width, height=height, crop="disabled")
    graph["4"]["inputs"].update(prompt=prompt, width=width, height=height, vae=["3", 0])
    graph["4"]["inputs"]["images.image_1"] = ["30", 0]
    graph["4"]["inputs"]["images.image_2"] = ["10", 0]
    graph["20"] = node("VAEEncode", pixels=["30", 0], vae=["3", 0])
    graph["21"] = node("LoadImage", image=MASK2)
    graph["22"] = node("ImageScale", image=["21", 0], upscale_method="lanczos",
                       width=width, height=height, crop="disabled")
    graph["23"] = node("ImageToMask", image=["22", 0], channel="red")
    graph["24"] = node("SetLatentNoiseMask", samples=["20", 0], mask=["23", 0])
    graph["6"]["inputs"].update(seed=48126541, steps=6, cfg=1.0, denoise=denoise, latent_image=["24", 0])
    return graph


KEEP = (
    "Edit <Picture 1>. Keep its exact frame, seated pose, three-quarter gaze, face shape, chestnut braid, ivory "
    "shirt, dusty-blue skirt and the riverside layout, and keep the original blue-green afternoon palette. "
    "Do not tint the whole picture violet and do not turn it into a photo or 3D render."
)
TOTAL = {
    "h50-total-min": KEEP + " Draw <Picture 1> in the drawing technique of <Picture 2>.",
    "h51-total-style": KEEP + (
        " Match the drawing technique of <Picture 2> across the whole picture: thin even outlines of a single "
        "weight, soft gradient colouring with two or three flat shadow layers, gem-like highlights with a few "
        "small bright points, slightly translucent edges, hair drawn as separated bundles that taper at the "
        "tips, dense fine detail along every edge, and a gentle bloom over the lit areas."),
    "h52-total-artist": KEEP + (
        " Paint it as if by the same artist who painted <Picture 2>: same line weight, same shading model, "
        "same highlight language, same level of ornament, same handling of light."),
    "h53-total-bare": KEEP + " Use the drawing technique in <Picture 2> for the rendering of <Picture 1>.",
}


WHOLE = {
    "h60-whole-d050": 0.50,
    "h61-whole-d060": 0.60,
    "h62-whole-d070": 0.70,
}


FEATURES = (
    "Edit <Picture 1>. The woman has chestnut-brown eyes, long black-brown hair worn in a single braid with "
    "straight bangs across the forehead, and a layered lace dress. Keep her seated pose and the riverside setting."
)
SPEC_NUM = (
    " Follow the measured drawing rules taken from <Picture 2>: line weight 0.16% of the canvas width; flat cel "
    "shading with 8 discrete colour layers and no airbrush gradients; specular highlights as many small separate "
    "dots covering 5.8% of the frame; iris 42 by 38 px, aspect 1.12, iris width 20% of face width, eye centres "
    "56% down the face, interocular distance 2.7 iris widths; hair strands in long parallel bundles with "
    "highlights broken into short dashes; figure about 5 heads tall."
)
SPEC_QUAL = (
    " Follow the drawing rules taken from <Picture 2>: thin even outlines; flat cel shading in a few discrete "
    "layers instead of airbrush gradients; highlights as many small separate dots rather than one broad gloss; "
    "round irises about one fifth of the face width, with the eye line just above the middle of the face and "
    "wide-set eyes; hair rendered as long parallel bundles whose highlights break into short dashes; a large "
    "head relative to the body, about five heads tall."
)
FEATURE_PROMPTS = {
    "h70-feat-only": FEATURES + " Render it in the style of <Picture 2>.",
    "h71-feat-keep": FEATURES + " Keep the frame, composition and colour palette of <Picture 1>. "
                                "Render it in the style of <Picture 2>.",
    "h72-spec-numeric": FEATURES + SPEC_NUM,
    "h73-spec-qualitative": FEATURES + SPEC_QUAL,
}



# ---------------------------------------------------------------- round 7: artstyle config dimensions
CONFIG_FACE = (
    " Portrait grammar follows <Picture 2>: a soft rounded head; the face is dominated by very large, vertically elongated oval "
    "eyes; the nose is reduced to a dot or a barely visible soft shadow; the mouth is tiny and delicate; a soft airbrushed blush "
    "sits high on pale cheeks. Irises are multi-layered jewel-like gradients with a moist glossy surface - one large sharp white "
    "catchlight plus smaller floating dots, microscopic stars and translucent secondary reflections. Upper lashes are thick, dark "
    "and styled into sharp sweeping spikes; lower lashes are sparse and very fine; eyebrows are ultra-thin and minimal."
)
CONFIG_HAIR = (
    " Hair follows <Picture 2>: massive sweeping ribbon-like tendrils that break into organised groups of finely tapered strands; "
    "silky and weightless, with smooth gradients that shift toward translucent tips; the fringe is piecey with needle-fine tapered "
    "strands and a feathered hem; a prominent glossy curved highlight runs across the crown; no halos or glowing rings."
)
CONFIG_RENDER = (
    " Rendering follows <Picture 2>: never pure black line art - coloured contours that blend into the local shading; airbrushed "
    "gradients on skin and soft fabrics but razor-sharp cel edges on fine detail such as overlapping strands and lace cut-outs; "
    "deeply saturated chromatic shadows against controlled luminous highlights; a pervasive soft glow with strong occlusion in the "
    "crevices; palette leaning pastel but deeply saturated - vivid pink, cool blue, soft violet, luminous white. Sheer organza or "
    "tulle layers keep the layer beneath faintly visible, hems catch coloured transmitted light, opaque linings stay opaque. "
    "No white haze, no blown highlights, no whole-image whitening."
)
CONFIG_DENSITY = (
    " Detail density follows <Picture 2>: the frame is close to horror vacui - fine secondary detail on every surface, small "
    "colour-matched ribbon bows and narrow scalloped lace edging at existing seams are authorised, while the base garment, "
    "coverage, silhouette and main colours stay unchanged. Small translucent petals and crystalline accents may appear, but the "
    "character, costume, props and background of <Picture 2> must not be copied."
)
GEMINI_ORIGINAL = (
    " Match the reference's rounded moe face, tiny nose/mouth, large vertically open jewel irises, moist layered gradients and "
    "unequal catchlights. Preserve source hair/eye colours and identity. Use grouped flowing hair with curved glossy highlights, "
    "tapered locally coloured outlines and saturated chromatic shadows; keep finely drawn scalloped lace openings readable. Use "
    "semi-transparent organza/tulle overlays: underlying colour stays faintly visible, overlapping layers become denser, hems and "
    "folds catch coloured transmitted light. Keep opaque linings, skin and identity colours intact; no global whitening or "
    "unintended exposure. Keep the base garment, coverage, silhouette and main colours; no costume replacement or copied reference "
    "ornaments. Do not copy reference character, costume, props, background or text."
)

CONFIG_LOCK = (
    " Keep the skin tone, hair colour and garment colours of <Picture 1> exactly as they are: borrow only the line weight, "
    "the cel-edge sharpness, the highlight language and the shadow saturation of <Picture 2>, not its pink-violet cast. "
    "No purple or magenta wash over the picture, no white haze."
)
FEATURE_PROMPTS["h84-config-locked"] = FEATURES + CONFIG_FACE + CONFIG_HAIR + CONFIG_RENDER + CONFIG_LOCK


# ---------------------------------------------------------------- round 8: no palette, add the hair-cast shadow
CONFIG_RENDER_NC = (
    " Rendering follows <Picture 2>: never pure black line art - contours take the colour of the local shading; airbrushed "
    "gradients on skin and soft fabrics but razor-sharp cel edges on fine detail such as overlapping strands and lace "
    "cut-outs; shading arrives in discrete flat layers rather than one smooth render; highlights stay unclipped and any "
    "bloom is selective. Do not borrow the palette of <Picture 2>: every colour stays as it is in <Picture 1>."
)
CONFIG_SHADOW = (
    " Shadow structure follows <Picture 2>: the hair casts a shadow layer onto the skin - a flat band one step darker than "
    "the skin, sitting directly under the fringe hem, tracing the zig-zag of the strand tips, with a crisp edge and no "
    "airbrushed falloff; the side hair casts a softer darker band down the cheek and jaw; and inside the hair each bundle "
    "rests on a darker under-layer so the mass reads in two values instead of one flat tone."
)

CONFIG_FACE_SOFT = (
    " Portrait grammar follows <Picture 2>: a soft rounded head; the face is dominated by very large, vertically elongated oval "
    "eyes; the nose is reduced to a dot or a barely visible soft shadow; the mouth is tiny and delicate. Keep the blush faint - "
    "a pale wash high on the cheekbones, never a red patch. Irises are multi-layered jewel-like gradients with a moist glossy "
    "surface - one large sharp white catchlight plus smaller floating dots and microscopic stars. Upper lashes are thick, dark "
    "and styled into sharp sweeping spikes; lower lashes are sparse and very fine; eyebrows are ultra-thin and minimal."
)
CONFIG_SHADOW_HARD = (
    " Shadow structure follows <Picture 2>: the hair casts a flat two-value shadow onto the skin - one solid tone about one step "
    "darker than the base skin, with a hard clean edge that traces the zig-zag of the strand tips, no gradient falloff and no "
    "airbrushed blur; a second softer tone only along the side hair at the cheek; and inside the hair every bundle sits on a "
    "darker under-layer, so the mass reads in two flat values."
)
FEATURE_PROMPTS["h93-soft-blush-hard-shadow"] = FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD


CONFIG_EYE_SHAPE = (
    " Eye shape follows <Picture 2> exactly: the eye opening is a tall vertical oval, clearly taller than wide "
    "(height about 1.3x its width), with a high convex upper lid; the iris is round (width/height about 1.1) and fills "
    "the opening from lid to lid so only a hairline of white remains at the inner corner; do not widen the eye "
    "horizontally, no white triangle beside the iris, no long horizontal almond outline."
)
FEATURE_PROMPTS["h94-vertical-eye"] = FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + CONFIG_EYE_SHAPE

# ---------------------------------------------------------------- round 10: relational eye wording + generalisation
REL_EYE = (
    " Eye shape is copied from <Picture 2> as a relationship, not as a fixed ideal: match the width-to-height ratio of the "
    "eye opening, its tilt and its lid curvature to what <Picture 2> shows - if the reference opening is taller than wide, "
    "keep it taller than wide; if it is wide, keep it wide. Match the visible white in the same proportion the reference "
    "shows, and keep the iris filling the opening by the same amount. Do not substitute a generic anime eye of your own."
)
REL_EYE_IRIS = REL_EYE + (
    " The iris itself follows the reference's own elongation: keep its long axis pointing the same way (vertical or "
    "horizontal) and its long-to-short ratio the same as the reference iris."
)
ABS_EYE = (
    " Eye shape follows <Picture 2> exactly: the eye opening is a tall vertical oval, clearly taller than wide "
    "(height about 1.3x its width), with a high convex upper lid; the iris is round (width/height about 1.1) and fills "
    "the opening from lid to lid so only a hairline of white remains at the inner corner; do not widen the eye "
    "horizontally, no white triangle beside the iris, no long horizontal almond outline."
)
FEATURE_PROMPTS["h95-rel-eye"] = FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + REL_EYE
FEATURE_PROMPTS["h96-rel-eye-iris"] = FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + REL_EYE_IRIS
FEATURE_PROMPTS["h97-abs-eye"] = FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + ABS_EYE
FEATURE_PROMPTS["h98-generalize-fuzi"] = FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + REL_EYE_IRIS
FEATURE_PROMPTS["h99-generalize-sheya"] = FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + REL_EYE_IRIS
STYLE_OVERRIDE = {
    "h98-generalize-fuzi": "ref-fuzichoco.png",
    "h99-generalize-sheya": "ref-sheya.png",
}


# ---------------------------------------------------------------- round 11: sclera amount/position + catchlight structure
SCLERA_REL = (
    " Sclera is copied from <Picture 2> in amount and position: leave white only where the reference leaves it - the same "
    "corner (inner or outer), the same upper or lower side, the same narrow shape - and let it cover the same fraction of the "
    "eye opening as in the reference. Do not spread it into a wide triangle beside the iris or a strip above or below it, and "
    "do not add white where the reference has none."
)
HIGHLIGHT_REL = (
    " Catchlights are copied from <Picture 2> in number, size, position and hardness: the primary reflection has the same "
    "relative size as the reference's and sits at the same offset from the iris centre (same side, same height); keep the same "
    "count and spread of small secondary dots and micro-stars, and the same edge hardness - crisp where the reference is crisp, "
    "soft where it is soft. Do not add sparkles and do not enlarge the reflection beyond what the reference shows."
)
HIGHLIGHT_NUM = (
    " For calibration: in <Picture 2> the white occupies roughly a third of the eye opening and is split between the inner "
    "corner, the outer corner and the upper edge rather than piled into one triangle; the catchlights are a few dozen small "
    "dots covering well under one percent of the iris plus one soft larger reflection - keep those proportions, not more."
)
FEATURE_PROMPTS["h100-sclera-catchlight"] = (FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD
                                             + REL_EYE_IRIS + SCLERA_REL + HIGHLIGHT_REL)
FEATURE_PROMPTS["h101-sclera-catchlight-num"] = (FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD
                                                 + REL_EYE_IRIS + SCLERA_REL + HIGHLIGHT_REL + HIGHLIGHT_NUM)


CATCHLIGHT_HARD = (
    " Catchlights in the reference are few and hard: one primary reflection plus a small handful of crisp glitter dots with "
    "hard boundaries, not a field of dozens of soft sparkles, and no soft bloom inside the eye. Copy that count and that "
    "hardness rather than sprinkling extra highlights over the iris."
)
SCLERA_POS = (
    " The white sits mostly where the lid lifts - the upper inner side - with at most a sliver along the lower lid; it must "
    "not run as a band under the iris. Copy the reference's placement."
)
FEATURE_PROMPTS["h102-hard-catchlight"] = (FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + REL_EYE_IRIS
                                           + SCLERA_REL + HIGHLIGHT_REL + CATCHLIGHT_HARD + SCLERA_POS)
FEATURE_PROMPTS["h103-hard-catchlight-num"] = (FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + REL_EYE_IRIS
                                               + SCLERA_REL + HIGHLIGHT_REL + CATCHLIGHT_HARD + SCLERA_POS
                                               + " For calibration: roughly ten to twenty crisp dots, not a hundred.")


FACE_NO_HL = (
    " Portrait grammar follows <Picture 2>: a soft rounded head; the face is dominated by very large eyes whose width-to-height "
    "ratio, tilt and lid curvature copy the reference; the nose is reduced to a dot or a barely visible soft shadow; the mouth "
    "is tiny and delicate; the blush is a pale wash high on the cheekbones, never a red patch. Upper lashes are thick, dark and "
    "styled into sharp sweeping spikes; lower lashes are sparse and very fine; eyebrows are ultra-thin and minimal."
)
IRIS_REL = (
    " The iris and its highlights copy <Picture 2> one for one: the same number of separate highlights as the reference, the "
    "same relative size for the main reflection, the same edge hardness - crisp where the reference is crisp - and the same "
    "long-axis direction and elongation for the iris itself. Do not scatter extra tiny dots or soft glow that the reference "
    "does not have."
)
FEATURE_PROMPTS["h104-few-hard-catchlights"] = (FEATURES + FACE_NO_HL + CONFIG_HAIR + CONFIG_SHADOW_HARD
                                                + IRIS_REL + SCLERA_REL + SCLERA_POS)
FEATURE_PROMPTS["h105-few-hard-num"] = (FEATURES + FACE_NO_HL + CONFIG_HAIR + CONFIG_SHADOW_HARD
                                        + IRIS_REL + SCLERA_REL + SCLERA_POS
                                        + " For calibration: the reference carries about thirty separate highlights per iris, "
                                          "not hundreds, and each one has a hard boundary.")


H94_PROMPT = FEATURE_PROMPTS["h94-vertical-eye"]


def highres_route(route):
    """current best configuration (2x canvas + mask + round-9 prompt) under another route"""
    graph = highres_graph(2.0, 1.0, H94_PROMPT)
    if route in ("r2", "r3"):
        graph["4"]["inputs"].pop("vae", None)
        graph["11"] = node("BExplainsH3ImageReferences", conditioning=["4", 0], vae=["3", 0],
                           **{"images.image_0": ["30", 0]})
        graph["5"]["inputs"]["conditioning"] = ["11", 0]
        graph["6"]["inputs"]["positive"] = ["11", 0]
    if route == "r3":
        apply_pack(graph, ensure_pack("tinkle-style-routing-test", STYLE), 1.0)
    return graph


ROUTE_CASES = {
    "h106-route2-hi": "r2",
    "h107-route3-hi": "r3",
}


# ---------------------------------------------------------------- round 13: reference ownership (H3 Studio semantics)
KEEP_ALL = (
    " Treat <Picture 1> as the owned reference for identity, pose and composition at fully_preserved retention: keep her face, "
    "hair, braid, seated pose, camera angle, framing, garment shape and the riverside layout exactly."
)
OWN_STYLE_TIGHT = (
    " Treat <Picture 2> as the owned reference for style only, at attribute_transfer retention: transfer line weight, cel "
    "shading, the highlight language and the eye-drawing grammar; do not transfer its character, costume, props, background or "
    "colour palette - every colour stays as in <Picture 1>."
)
OWN_STYLE_WIDE = (
    " Treat <Picture 2> as the owned reference for style, lighting and texture at attribute_transfer retention: transfer line "
    "weight, cel shading, highlight language, key-light direction and surface detail; keep the colour palette of <Picture 1> "
    "and do not transfer its character, costume, props or background."
)
OWN_STYLE_REFONLY = (
    " Treat <Picture 2> as reference_only: read it for the drawing technique and nothing else - no identity, no costume, no "
    "props, no background, no palette."
)
FEATURE_PROMPTS["h110-ownership-style"] = FEATURES + KEEP_ALL + OWN_STYLE_TIGHT + CONFIG_FACE_SOFT + CONFIG_SHADOW_HARD
FEATURE_PROMPTS["h111-ownership-wide"] = FEATURES + KEEP_ALL + OWN_STYLE_WIDE + CONFIG_FACE_SOFT + CONFIG_SHADOW_HARD
FEATURE_PROMPTS["h112-ownership-refonly"] = FEATURES + KEEP_ALL + OWN_STYLE_REFONLY + CONFIG_FACE_SOFT + CONFIG_SHADOW_HARD


# ownership sentence added on top of the full round-9 clause stack (isolates the ownership effect)
FEATURE_PROMPTS["h113-ownership-on-h94"] = (FEATURES + KEEP_ALL + OWN_STYLE_TIGHT + CONFIG_FACE_SOFT + CONFIG_HAIR
                                            + CONFIG_SHADOW_HARD + REL_EYE_IRIS + SCLERA_REL + SCLERA_POS)

FEATURE_PROMPTS.update({
    "h90-shadow-only": FEATURES + CONFIG_FACE + CONFIG_HAIR + CONFIG_SHADOW + CONFIG_RENDER_NC,
    "h91-shadow-nocolor": FEATURES + CONFIG_FACE + CONFIG_HAIR + CONFIG_SHADOW,
    "h92-shadow-lock": FEATURES + CONFIG_FACE + CONFIG_HAIR + CONFIG_SHADOW + CONFIG_RENDER_NC + CONFIG_LOCK,
})


CONFIG_EYE_SHAPE = (
    " Eye shape follows <Picture 2> exactly: the eye opening is a tall vertical oval, clearly taller than wide "
    "(height about 1.3x its width), with a high convex upper lid; the iris is round (width/height about 1.1) and fills "
    "the opening from lid to lid so only a hairline of white remains at the inner corner; do not widen the eye "
    "horizontally, no white triangle beside the iris, no long horizontal almond outline."
)
FEATURE_PROMPTS["h94-vertical-eye"] = FEATURES + CONFIG_FACE_SOFT + CONFIG_HAIR + CONFIG_SHADOW_HARD + CONFIG_EYE_SHAPE
FEATURE_PROMPTS.update({
    "h80-config-full": FEATURES + CONFIG_FACE + CONFIG_HAIR + CONFIG_RENDER + CONFIG_DENSITY,
    "h81-config-face": FEATURES + CONFIG_FACE,
    "h82-config-render": FEATURES + CONFIG_RENDER,
    "h83-gemini-original": FEATURES + GEMINI_ORIGINAL,
})


def build(case):
    if case in ROUTE_CASES:
        graph = highres_route(ROUTE_CASES[case])
    elif case in FEATURE_PROMPTS:
        graph = highres_graph(2.0, 1.0, FEATURE_PROMPTS[case])
    elif case in WHOLE:
        graph = encode_base(native())
        graph["4"]["inputs"]["prompt"] = TOTAL["h51-total-style"]
        graph["6"]["inputs"]["denoise"] = WHOLE[case]
    elif case in TOTAL:
        graph = highres_graph(2.0, 1.0, TOTAL[case])
    elif case in HIGH_PROMPTS:
        prompt_key, scale, denoise = HIGH_PROMPTS[case]
        graph = highres_graph(scale, denoise, PROMPTS[prompt_key])
    elif case in HIGH:
        scale, denoise = HIGH[case]
        graph = highres_graph(scale, denoise, PROMPTS["h30-prompt-hair"])
    elif case == "h33-mask-100-hairclause":
        graph = mask_v2_graph(STYLE)
        graph["4"]["inputs"]["prompt"] = PROMPTS["h30-prompt-hair"]
        graph["6"]["inputs"]["denoise"] = 1.0
    elif case == "h34-crop-panel":
        graph = json.loads((ROOT / "tinkle-eye-style-final.workflow.json").read_text())
        graph["9"]["inputs"]["image"] = "panel-head.png"
        graph["10"]["inputs"]["image"] = STYLE
        graph["4"]["inputs"].update(prompt=PROMPTS["h30-prompt-hair"], width=1920, height=2240)
        graph["6"]["inputs"].update(seed=48126541, steps=6, cfg=1.0, denoise=1.0)
    elif case in PROMPTS:
        graph = mask_v2_graph(STYLE)
        graph["4"]["inputs"]["prompt"] = PROMPTS[case]
    elif case in CARDS:
        graph = mask_v2_graph(CARDS[case])
    elif case in ("h15-a-seed2", "h16-maskv2-seed2"):
        graph = encode_base(native()) if case == "h16-maskv2-seed2" else native()
        if case == "h16-maskv2-seed2":
            graph["21"] = node("LoadImage", image=MASK2)
            graph["22"] = node("ImageToMask", image=["21", 0], channel="red")
            graph["23"] = node("SetLatentNoiseMask", samples=["20", 0], mask=["22", 0])
            graph["6"]["inputs"]["latent_image"] = ["23", 0]
            graph["6"]["inputs"]["denoise"] = .8
        graph["6"]["inputs"]["seed"] = 77114419
    elif case in ("h13-maskv2-080", "h14-maskv2-eye-080"):
        graph = encode_base(native())
        if case == "h14-maskv2-eye-080":
            graph["10"]["inputs"]["image"] = EYE
        graph["21"] = node("LoadImage", image=MASK2)
        graph["22"] = node("ImageToMask", image=["21", 0], channel="red")
        graph["23"] = node("SetLatentNoiseMask", samples=["20", 0], mask=["22", 0])
        graph["6"]["inputs"]["latent_image"] = ["23", 0]
        graph["6"]["inputs"]["denoise"] = .8
    elif case == "h1-a-repeat":
        graph = native()
    elif case == "h2-c-repeat":
        graph = native()
        graph["4"]["inputs"].pop("vae", None)
    elif case.startswith("h") and "-denoise-" in case:
        strength = int(case.rsplit("-", 1)[1]) / 100.0
        graph = encode_base(native())
        graph["6"]["inputs"]["denoise"] = strength
    elif case.startswith("h") and "-mask-" in case:
        strength = int(case.rsplit("-", 1)[1]) / 100.0
        graph = encode_base(native())
        graph["21"] = node("LoadImage", image=MASK)
        graph["22"] = node("ImageToMask", image=["21", 0], channel="red")
        graph["23"] = node("SetLatentNoiseMask", samples=["20", 0], mask=["22", 0])
        graph["6"]["inputs"]["latent_image"] = ["23", 0]
        graph["6"]["inputs"]["denoise"] = strength
    elif case in ("h8-refmod-other-100", "h9-refmod-other-070", "h10-refmod-bangs-070"):
        graph = base_append(native())
        if case == "h10-refmod-bangs-070":
            apply_pack(graph, ensure_pack("tinkle-style-routing-test", STYLE), .7)
        else:
            retention = 1.0 if case == "h8-refmod-other-100" else .7
            apply_pack(graph, ensure_pack("tinkle-fullbody-ref", OTHER), retention)
    else:
        raise SystemExit(f"unknown case {case}")
    if case in STYLE_OVERRIDE:
        graph["10"]["inputs"]["image"] = STYLE_OVERRIDE[case]
    graph["8"]["inputs"]["filename_prefix"] = "style-routing-" + case
    return graph


def main():
    api.wait_for_server()
    cases = sys.argv[1:] or ["h1-a-repeat", "h2-c-repeat"]
    for case in cases:
        label = "style-routing-" + case
        target = api.ROOT / (label + ".result.json")
        if target.exists():
            print(target.read_text(), flush=True)
            continue
        try:
            result = api.generate(label, build(case))
        except Exception as error:
            (api.ROOT / (label + ".error.txt")).write_text(str(error) + "\n")
            print(label, repr(error), flush=True)
        else:
            target.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
