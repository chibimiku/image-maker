"""Extract a measured style spec from the style reference (v3).

Hand-marked: one eye band, the face box, and the crown/chin/figure lines.
Measured inside them: iris size and aspect, interocular distance, line weight, cel layers,
specular dots, hair strand coherence, key-light direction, palette.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label, sobel, uniform_filter

ROOT = Path(__file__).resolve().parent
TINKLE = Path(r"D:\code\image-maker\data\style-ref\tinkle-fullbody-candidate.png")

EYE_BAND = (330, 300, 580, 500)
FACE_BOX = (350, 300, 560, 545)
CROWN_Y, CHIN_Y = 180, 545
FIG_TOP, FIG_BOTTOM = 70, 1880
HAIR_BAND = (700, 90, 1240, 700)


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def gray(a):
    return a @ np.array([.299, .587, .114], dtype=np.float32)


def to_lab(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    x = (r * .4124 + g * .3576 + b * .1805) / .9505
    y = r * .2126 + g * .7152 + b * .0722
    z = (r * .0193 + g * .1192 + b * .9505) / 1.0888
    xyz = np.stack([x, y, z], -1)
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def line_width(a, mask=None):
    g = gray(a)
    mag = np.hypot(sobel(g, 0), sobel(g, 1))
    edges = mag > max(np.quantile(mag, 0.93), 0.05)
    if mask is not None:
        edges &= mask
    if not edges.any():
        return 0.0
    return float(np.median(2 * distance_transform_edt(edges)[edges]))


def palette(a, k=8):
    lab = to_lab(a).reshape(-1, 3)
    s = lab[:: max(1, lab.shape[0] // 20000)]
    rng = np.random.default_rng(0)
    c = s[rng.choice(len(s), k, replace=False)]
    for _ in range(25):
        ids = ((s[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        for i in range(k):
            m = ids == i
            if m.any():
                c[i] = s[m].mean(0)
    share = np.bincount(ids, minlength=k) / len(s)
    return [{"lab": [round(float(v), 1) for v in c[i]], "share": round(float(share[i]), 3)}
            for i in np.argsort(-share) if share[i] > 0.02]


def specular(a):
    lum = gray(a)
    m = lum > 0.92
    lab, n = label(m)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    sizes = sizes[sizes >= 3]
    return {"count": int(sizes.size), "mean_px": round(float(sizes.mean()), 1) if sizes.size else 0.0,
            "coverage": round(float(m.mean()), 4)}


def iris(a):
    x0, y0, x1, y1 = EYE_BAND
    sub = a[y0:y1, x0:x1]
    bgr = (np.clip(sub, 0, 1)[..., ::-1] * 255).astype(np.uint8)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    H, S, V = hsv[..., 0] * 2, hsv[..., 1] / 255, hsv[..., 2] / 255
    m = (H > 195) & (H < 245) & (S > 0.45) & (V > 0.25)
    lab, n = label(m)
    found = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if xs.size < 200:
            continue
        found.append({"w": int(xs.max() - xs.min() + 1), "h": int(ys.max() - ys.min() + 1),
                      "cx": float(xs.mean()) + x0, "cy": float(ys.mean()) + y0, "px": int(xs.size)})
    found = sorted(found, key=lambda b: -b["px"])[:2]
    if len(found) < 2:
        return {"detected": len(found), "blobs": found}
    found.sort(key=lambda b: b["cy"])
    a_, b_ = found
    iris_w = (a_["w"] + b_["w"]) / 2
    iris_h = (a_["h"] + b_["h"]) / 2
    dist = float(np.hypot(a_["cx"] - b_["cx"], a_["cy"] - b_["cy"]))
    face_w = FACE_BOX[2] - FACE_BOX[0]
    face_h = FACE_BOX[3] - FACE_BOX[1]
    return {
        "detected": 2,
        "iris_w_mean": round(iris_w, 1), "iris_h_mean": round(iris_h, 1),
        "iris_aspect": round(iris_w / iris_h, 3),
        "interocular_px": round(dist, 1),
        "interocular_over_iris_w": round(dist / iris_w, 3),
        "iris_w_over_face_w": round(iris_w / face_w, 3),
        "iris_band_y_in_face": round(((a_["cy"] + b_["cy"]) / 2 - FACE_BOX[1]) / face_h, 3),
        "eye_opening_est_px": round(iris_h * 1.25, 1),
        "blobs": found,
    }


def hair_coh(hair):
    g = gray(hair)
    gx, gy = sobel(g, 0), sobel(g, 1)
    jxx, jyy, jxy = uniform_filter(gx * gx, 9), uniform_filter(gy * gy, 9), uniform_filter(gx * gy, 9)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return float(coh.mean())


def main():
    a = load(TINKLE)
    h, w = a.shape[:2]
    hair = a[HAIR_BAND[1]:HAIR_BAND[3], HAIR_BAND[0]:HAIR_BAND[2]]
    head_h = CHIN_Y - CROWN_Y
    fig_h = FIG_BOTTOM - FIG_TOP
    lum = gray(a)
    wx = np.clip(lum - np.quantile(lum, .9), 0, None)
    spec = {
        "source": TINKLE.name, "canvas": [w, h],
        "eyes": iris(a),
        "face_box": FACE_BOX,
        "lines": {"median_width_px": round(line_width(a), 2),
                  "width_rel_to_canvas": round(line_width(a) / w, 5),
                  "hair_width_px": round(line_width(hair), 2)},
        "shading": {"layers": palette(a, 8)},
        "specular": specular(a),
        "hair": {"band": HAIR_BAND, "strand_coherence": round(hair_coh(hair), 4),
                 "edge_density": round(float(np.hypot(sobel(gray(hair), 0), sobel(gray(hair), 1)).mean()), 4)},
        "light": {"brightest_centroid_x": round(float((np.mgrid[0:h, 0:w][1] * wx).sum() / wx.sum() / w), 3),
                  "brightest_centroid_y": round(float((np.mgrid[0:h, 0:w][0] * wx).sum() / wx.sum() / h), 3),
                  "luminance_rms": round(float(lum.std()), 4)},
        "proportions": {"crown_y": CROWN_Y, "chin_y": CHIN_Y, "figure_top": FIG_TOP, "figure_bottom": FIG_BOTTOM,
                        "head_h": head_h, "figure_h": fig_h,
                        "head_to_body": round(head_h / fig_h, 3), "heads_tall": round(fig_h / head_h, 2)},
    }
    (ROOT / "style-spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    e, li, pr, sp = spec["eyes"], spec["lines"], spec["proportions"], spec["specular"]
    top = "、".join(str(c["lab"]) for c in spec["shading"]["layers"][:4])
    txt = [
        f"Eyes: iris {e['iris_w_mean']}x{e['iris_h_mean']} px, aspect {e['iris_aspect']} (round, not a narrow slit); "
        f"eye opening about {e['eye_opening_est_px']} px tall; iris width is {e['iris_w_over_face_w']} of face width; "
        f"eye centres sit {e['iris_band_y_in_face']} down the face; interocular distance "
        f"{e['interocular_over_iris_w']}x iris width.",
        f"Line: {li['median_width_px']} px at {w} px canvas ({li['width_rel_to_canvas'] * 100:.2f}% of width); "
        f"{li['hair_width_px']} px inside the hair.",
        f"Shading: flat cel layers from {len(spec['shading']['layers'])} dominant clusters ({top}); no airbrush gradients.",
        f"Speculars: {sp['count']} separate bright dots, mean {sp['mean_px']} px, {sp['coverage'] * 100:.2f}% of the frame.",
        f"Hair: strand coherence {spec['hair']['strand_coherence']}, edge density {spec['hair']['edge_density']} — "
        "long parallel bundles, highlights break into short dashes.",
        f"Proportions: head {pr['head_h']} px vs figure {pr['figure_h']} px, {pr['heads_tall']} heads tall.",
    ]
    (ROOT / "style-spec.prompt.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in e.items() if k != "blobs"}, ensure_ascii=False))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
