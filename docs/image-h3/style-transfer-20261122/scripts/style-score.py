"""Repeatable style / fidelity scoring for the H3 style-routing experiment.

Every candidate gets the same treatment, and two anchors calibrate the numbers:
Source (the riverside base) and TinkleArt (the style source).  The style axis is then
expressed on a scale where 0 = the base picture and 1 = tinkle itself.

F  fidelity to the base
    lpips      LPIPS(candidate, source)             lower is closer
    ssim       mean SSIM(candidate, source)
    outside    mean |diff| outside the v2 head mask (0 after the image-level composite)
    F          clip(1 - lpips / 0.60, 0, 1)

S  structural similarity to the tinkle drawing, measured on the head
    eye_edge      mean gradient magnitude in the eye band        (line density)
    eye_spec      share of L > 0.88 in the eye band              (catchlights)
    eye_contrast  mean local std in the eye band                 (cel shading layers)
    hair_coh      structure-tensor coherence in the fringe band  (strand parallelism)
    hair_spec     share of L > 0.88 in the fringe band           (translucency)
    fringe_closed 1 - (skin-coloured pixel share in the fringe band) / (source value)
                  the base has 23% skin showing through the fringe, tinkle has 0%
    S_raw         weighted mean, weights below
    S             0 at the source, 1 at tinkle

C  palette drift from the base in Lab (higher = more of the card's colour)
CLIP  cosine to the tinkle art and to the source, ViT-B/32
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import sobel, uniform_filter

ROOT = Path(__file__).resolve().parent
TINKLE_ART = Path(r"D:\code\image-maker\data\style-ref\tinkle-fullbody-candidate.png")
SOURCE = ROOT / "tinkle-viewer-facing-source.png"
MASK2 = ROOT / "style-routing-head-mask-v2.png"

SRC_EYE = (544, 608, 1440, 1120)
SRC_HAIR = (560, 140, 1520, 900)
SRC_FRINGE = (560, 300, 1480, 640)
TINK_EYE = (360, 320, 670, 490)
TINK_HAIR = (830, 50, 1240, 760)
TINK_FRINGE = (360, 290, 700, 430)

WEIGHTS = {"eye_edge": .22, "eye_spec": .15, "eye_contrast": .10,
           "hair_coh": .18, "hair_spec": .08, "fringe_closed": .27}


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def crop(arr, box):
    x0, y0, x1, y1 = box
    return arr[y0:y1, x0:x1]


def gray(arr):
    return arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def edge_density(arr):
    g = gray(arr)
    return float(np.hypot(sobel(g, 0), sobel(g, 1)).mean())


def coherence(arr):
    g = gray(arr)
    gx, gy = sobel(g, 0), sobel(g, 1)
    jxx, jyy, jxy = uniform_filter(gx * gx, 9), uniform_filter(gy * gy, 9), uniform_filter(gx * gy, 9)
    return float((np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)).mean())


def specular(arr):
    return float((gray(arr) > 0.88).mean())


def local_contrast(arr):
    g = gray(arr)
    m = uniform_filter(g, 8)
    return float(np.sqrt(np.clip(uniform_filter(g * g, 8) - m * m, 0, None)).mean())


def skin_ratio(arr):
    import cv2
    bgr = (np.clip(arr, 0, 1)[..., ::-1] * 255).astype(np.uint8)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    H, S, V = hsv[..., 0] * 2.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    skin = (H >= 6) & (H <= 42) & (S >= 0.05) & (S <= 0.50) & (V >= 0.75)
    return float(skin.mean())


def lab_mean(arr):
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.9505
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.0888
    d = 6 / 29
    f = np.where(np.stack([x, y, z], -1) > d ** 3, np.cbrt(np.stack([x, y, z], -1)),
                 np.stack([x, y, z], -1) / (3 * d * d) + 4 / 29)
    return np.array([116 * f[..., 1].mean() - 16, 500 * (f[..., 0] - f[..., 1]).mean(),
                     200 * (f[..., 1] - f[..., 2]).mean()])


def ssim(a, b):
    g1, g2 = gray(a), gray(b)
    mu1, mu2 = uniform_filter(g1, 11), uniform_filter(g2, 11)
    s11 = uniform_filter(g1 * g1, 11) - mu1 * mu1
    s22 = uniform_filter(g2 * g2, 11) - mu2 * mu2
    s12 = uniform_filter(g1 * g2, 11) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return float(m.mean())


class Models:
    def __init__(self):
        import clip
        import lpips
        self.clip_model, self.preprocess = clip.load("ViT-B/32", device="cpu")
        self.lpips = lpips.LPIPS(net="alex", verbose=False).eval()

    @staticmethod
    def _t(arr):
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0) * 2 - 1

    def lpips_dist(self, a, b):
        with torch.no_grad():
            ta = torch.nn.functional.interpolate(self._t(a), size=(384, 256), mode="bilinear", align_corners=False)
            tb = torch.nn.functional.interpolate(self._t(b), size=(384, 256), mode="bilinear", align_corners=False)
            return float(self.lpips(ta, tb).item())

    def embed(self, arr):
        with torch.no_grad():
            im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
            e = self.clip_model.encode_image(self.preprocess(im).unsqueeze(0))
            return torch.nn.functional.normalize(e, dim=-1).squeeze(0).numpy()


def metrics(arr, boxes, source_fringe_ratio):
    eye, hair, fringe = (crop(arr, boxes["eye"]), crop(arr, boxes["hair"]), crop(arr, boxes["fringe"]))
    return {
        "eye_edge": edge_density(eye),
        "eye_spec": specular(eye),
        "eye_contrast": local_contrast(eye),
        "hair_coh": coherence(hair),
        "hair_spec": specular(hair),
        "fringe_skin": skin_ratio(fringe),
        "fringe_closed": float(np.clip(1 - skin_ratio(fringe) / source_fringe_ratio, 0, 1)),
    }


SRC_BOXES = {"eye": SRC_EYE, "hair": SRC_HAIR, "fringe": SRC_FRINGE}
TINK_BOXES = {"eye": TINK_EYE, "hair": TINK_HAIR, "fringe": TINK_FRINGE}


def raw_style(values, reference):
    parts = {}
    for key, weight in WEIGHTS.items():
        if key == "fringe_closed":
            parts[key] = (values[key], 1.0)
        else:
            parts[key] = (values[key], reference["fringe_skin"] if False else reference[key])
    scores = {k: float(np.clip(1 - abs(v[0] - v[1]) / (abs(v[1]) + 1e-6), 0, 1)) for k, v in parts.items()}
    total = sum(scores[k] * WEIGHTS[k] for k in WEIGHTS)
    detail = {k: {"value": round(parts[k][0], 4), "ref": round(parts[k][1], 4), "score": round(scores[k], 3)}
              for k in WEIGHTS}
    detail["fringe_skin_share"] = {"value": round(values["fringe_skin"], 4), "ref": 0.0, "score": None}
    return total, detail


SKIP = ("head-mask", "sheet-", "grid-", "comparison", "detail")
FAMILY = [
    ("a-native", "round1 route"), ("b-base-only", "round1 route"), ("c-vision-only", "round1 route"),
    ("d-refmod", "round1 route"), ("e-refmod-040", "round1 route"), ("f-zetalvx", "round1 route"),
    ("g-vyrekai", "round1 route"),
    ("denoise", "denoise"), ("mask", "mask"), ("card", "style card"), ("refmod", "refmod"),
    ("prior", "prior local"),
]


def family_of(label):
    if label.startswith("h") and "denoise" in label:
        return "denoise"
    if "mask" in label:
        return "mask"
    if "card" in label:
        return "style card"
    if "refmod" in label or "repeat" in label or "seed2" in label:
        return "refmod/control"
    if label.startswith("tinkle-viewer"):
        return "prior local"
    return "round1 route"


def main():
    models = Models()
    base = load_rgb(SOURCE)
    tink = load_rgb(TINKLE_ART)
    mask = np.asarray(Image.open(MASK2).convert("L"), dtype=np.float32) / 255.0
    outside = mask <= (2 / 255)

    src_vals = metrics(base, SRC_BOXES, 1.0)
    src_vals["fringe_closed"] = 0.0
    tink_vals = metrics(tink, TINK_BOXES, src_vals["fringe_skin"])
    src_raw, _ = raw_style(src_vals, tink_vals)
    tink_raw, _ = raw_style(tink_vals, tink_vals)
    print(f"anchor source raw={src_raw:.3f} tinkle raw={tink_raw:.3f} "
          f"source fringe_skin={src_vals['fringe_skin']:.3f} tinkle fringe_skin={tink_vals['fringe_skin']:.4f}")

    base_clip, tink_clip = models.embed(base), models.embed(tink)
    rows = {
        "Source": {"file": SOURCE.name, "fidelity_F": 1.0, "lpips": 0.0, "ssim": 1.0,
                   "outside_mask_mean_abs_diff": 0.0, "style_S": 0.0, "detail": {},
                   "lab_deltaE_from_base": 0.0, "clip_to_tinkle_art": round(float(base_clip @ tink_clip), 4),
                   "clip_to_source": 1.0, "family": "anchor"},
        "TinkleArt": {"file": TINKLE_ART.name, "fidelity_F": None, "lpips": None, "ssim": None,
                      "outside_mask_mean_abs_diff": None, "style_S": 1.0, "detail": {},
                      "lab_deltaE_from_base": round(float(np.linalg.norm(lab_mean(tink) - lab_mean(base))), 2),
                      "clip_to_tinkle_art": 1.0, "clip_to_source": round(float(tink_clip @ base_clip), 4),
                      "family": "anchor"},
    }
    skipped = []
    for path in sorted(ROOT.glob("*.png")):
        name = path.name
        if any(k in name for k in SKIP):
            continue
        if not name.startswith(("style-routing-", "tinkle-viewer-")):
            continue
        label = name.replace("style-routing-", "").replace("_00001_", "").replace(".png", "")
        label = label.replace("-composite", " [comp]")
        if label == "h34-crop-panel":
            # the raw repainted panel is an intermediate artifact, only its composite is comparable
            skipped.append((name, "panel intermediate"))
            continue
        if label in rows:
            continue
        raw_native = load_rgb(path)
        native_skin = None
        if raw_native.shape != base.shape:
            if not name.startswith("style-routing-"):
                skipped.append((name, raw_native.shape[:2]))
                continue
            sx = raw_native.shape[1] / base.shape[1]
            sy = raw_native.shape[0] / base.shape[0]
            band = (int(SRC_FRINGE[0] * sx), int(SRC_FRINGE[1] * sy),
                    int(SRC_FRINGE[2] * sx), int(SRC_FRINGE[3] * sy))
            native_skin = round(skin_ratio(crop(raw_native, band)), 4)
            # high-resolution runs are scored at the base canvas so the numbers stay comparable
            im = Image.fromarray((np.clip(raw_native, 0, 1) * 255).astype(np.uint8))
            arr = np.asarray(im.resize((base.shape[1], base.shape[0]), Image.LANCZOS), dtype=np.float32) / 255.0
        else:
            arr = raw_native
        style, detail = raw_style(metrics(arr, SRC_BOXES, src_vals["fringe_skin"]), tink_vals)
        normalized = (style - src_raw) / max(tink_raw - src_raw, 1e-6)
        lp = models.lpips_dist(arr, base)
        emb = models.embed(arr)
        rows[label] = {
            "file": name,
            "fidelity_F": round(float(np.clip(1 - lp / 0.60, 0, 1)), 3),
            "lpips": round(lp, 4),
            "ssim": round(ssim(arr, base), 4),
            "outside_mask_mean_abs_diff": round(float(np.abs(arr - base)[outside].mean()), 5),
            "style_S": round(float(normalized), 3),
            "style_raw": round(float(style), 3),
            "detail": detail,
            "lab_deltaE_from_base": round(float(np.linalg.norm(lab_mean(arr) - lab_mean(base))), 2),
            "clip_to_tinkle_art": round(float(emb @ tink_clip), 4),
            "clip_to_source": round(float(emb @ base_clip), 4),
            "fringe_skin_native": native_skin,
            "native_size": list(raw_native.shape[:2]),
            "family": family_of(label),
        }
        print(f"{label:30s} F={rows[label]['fidelity_F']:.3f} S={normalized:+.3f} "
              f"skin={detail['fringe_skin_share']['value']:.3f} closed={detail['fringe_closed']['value']:.3f} "
              f"dE={rows[label]['lab_deltaE_from_base']:4.1f}")

    (ROOT / "style-score.json").write_text(json.dumps(
        {"anchors": {"source_raw": round(float(src_raw), 4), "tinkle_raw": round(float(tink_raw), 4),
                     "source_fringe_skin": round(src_vals["fringe_skin"], 4),
                     "tinkle_fringe_skin": round(tink_vals["fringe_skin"], 4)},
         "weights": WEIGHTS, "rows": rows, "skipped": skipped}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print("skipped (size mismatch):", skipped)
    print("rows:", len(rows))


if __name__ == "__main__":
    main()
