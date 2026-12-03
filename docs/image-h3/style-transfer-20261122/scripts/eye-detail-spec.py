"""Measure the sclera split and the catchlight structure of a reference eye pair.

For each iris blob:
  sclera_quadrants   white-pixel share of the eye opening, split inner / outer / upper / lower
  hl_count           number of separate bright blobs inside the iris
  hl_area_ratio      total bright area / iris area
  hl_primary_ratio   largest blob / iris area
  hl_primary_angle   direction of that blob from the iris centre (deg, 0 = right, 90 = down)
  hl_primary_dist    distance from the iris centre, in iris radii
  hl_edge_sharpness  mean gradient magnitude on the largest blob's boundary (higher = harder)
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_fill_holes, label, sobel

ROOT = Path(__file__).resolve().parent
REFS = {
    "h104-few-hard-catchlights": Path("style-routing-h104-few-hard-catchlights_00001_.png"),
    "h105-few-hard-num": Path("style-routing-h105-few-hard-num_00001_.png"),
    "h102-hard-catchlight": Path("style-routing-h102-hard-catchlight_00001_.png"),
    "h103-hard-catchlight-num": Path("style-routing-h103-hard-catchlight-num_00001_.png"),
    "h96-rel-eye-iris": Path("style-routing-h96-rel-eye-iris_00001_.png"),
    "h100-sclera-catchlight": Path("style-routing-h100-sclera-catchlight_00001_.png"),
    "h101-sclera-catchlight-num": Path("style-routing-h101-sclera-catchlight-num_00001_.png"),
    "tinkle": Path(r"D:\code\image-maker\data\style-ref\tinkle-fullbody-candidate.png"),
    "fuzichoco": Path(r"D:\code\image-maker\data\style-ref\fuzichoco.png"),
    "sheya": Path(r"D:\code\image-maker\data\style-ref\sheya.png"),
}


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def hsv(a):
    bgr = (np.clip(a, 0, 1)[..., ::-1] * 255).astype(np.uint8)
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    return h[..., 0] * 2, h[..., 1] / 255, h[..., 2] / 255


def irises(a, roi):
    x0, y0, x1, y1 = roi
    sub = a[y0:y1, x0:x1]
    H, S, V = hsv(sub)
    mask = (V < 0.62) & (S > 0.18)
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if xs.size < 200:
            continue
        w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if max(w, h) / max(min(w, h), 1) > 3.2:
            continue
        out.append((xs.size, lab == i, w, h))
    out.sort(key=lambda t: -t[0])
    return sub, out[:2]


def analyse_eye(sub, mask, w, h):
    H, S, V = hsv(sub)
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    r = max(w, h) / 2
    # sclera: near-neutral bright pixels within 1.6 radii of the iris centre
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    near = ((xx - cx) ** 2 + (yy - cy) ** 2) < (1.6 * r) ** 2
    white = (V > 0.80) & (S < 0.15) & near & ~binary_dilation(mask, iterations=1)
    quad = {"inner": 0.0, "outer": 0.0, "upper": 0.0, "lower": 0.0}
    if white.any():
        wys, wxs = np.nonzero(white)
        dx, dy = wxs - cx, wys - cy
        total = white.sum()
        quad["outer"] = float(((dx > 0) & (np.abs(dx) >= np.abs(dy))).sum() / total)
        quad["inner"] = float(((dx < 0) & (np.abs(dx) >= np.abs(dy))).sum() / total)
        quad["lower"] = float(((dy > 0) & (np.abs(dy) > np.abs(dx))).sum() / total)
        quad["upper"] = float(((dy < 0) & (np.abs(dy) > np.abs(dx))).sum() / total)
    iris_px = float(mask.sum())
    white_px = float(white.sum())
    sclera_share = white_px / (white_px + iris_px + 1e-6)
    # catchlights inside the iris
    filled = binary_fill_holes(mask)
    hl = (V > 0.82) & filled
    lab, n = label(hl)
    blobs = []
    g = np.hypot(sobel(V, 0), sobel(V, 1))
    for i in range(1, n + 1):
        m = lab == i
        size = float(m.sum())
        if size < 6:
            continue
        bys, bxs = np.nonzero(m)
        bcy, bcx = bys.mean(), bxs.mean()
        edge = binary_dilation(m, iterations=1) & ~m
        sharp = float(g[edge].mean()) if edge.any() else 0.0
        blobs.append({"size": size, "angle": round(math.degrees(math.atan2(bcy - cy, bcx - cx)) % 360, 1),
                      "dist_r": round(float(np.hypot(bcx - cx, bcy - cy) / (r + 1e-6)), 3),
                      "sharp": round(sharp, 3)})
    blobs.sort(key=lambda b: -b["size"])
    top = blobs[0] if blobs else None
    return {
        "sclera_share": round(sclera_share, 4),
        "sclera_quadrants": {k: round(v, 2) for k, v in quad.items()},
        "hl_count": len(blobs),
        "hl_area_ratio": round(sum(b["size"] for b in blobs) / (iris_px + 1e-6), 4),
        "hl_primary_ratio": round(top["size"] / (iris_px + 1e-6), 4) if top else 0.0,
        "hl_primary_angle": top["angle"] if top else None,
        "hl_primary_dist_r": top["dist_r"] if top else None,
        "hl_edge_sharpness": top["sharp"] if top else 0.0,
        "hl_small_dots": sum(1 for b in blobs[1:] if b["size"] < top["size"] * 0.25) if top else 0,
    }


def main():
    out = {}
    for name, path in REFS.items():
        a = load(path)
        h, w = a.shape[:2]
        sub, found = irises(a, (0, 0, w, int(h * 0.55)))
        if not found:
            print(name, "no irises")
            continue
        per_eye = [analyse_eye(sub, m, bw, bh) for _, m, bw, bh in found]
        keys = ["sclera_share", "hl_count", "hl_area_ratio", "hl_primary_ratio", "hl_edge_sharpness", "hl_small_dots"]
        agg = {k: round(float(np.mean([e[k] for e in per_eye])), 4) for k in keys}
        agg["sclera_quadrants"] = {q: round(float(np.mean([e["sclera_quadrants"][q] for e in per_eye])), 2)
                                   for q in ("inner", "outer", "upper", "lower")}
        agg["hl_primary_angle"] = round(float(np.mean([e["hl_primary_angle"] for e in per_eye
                                                       if e["hl_primary_angle"] is not None])), 1)
        agg["hl_primary_dist_r"] = round(float(np.mean([e["hl_primary_dist_r"] for e in per_eye
                                                        if e["hl_primary_dist_r"] is not None])), 3)
        out[name] = agg
        print(f"{name:11s} sclera {agg['sclera_share']:.3f} {agg['sclera_quadrants']}  "
              f"hl n={agg['hl_count']} area {agg['hl_area_ratio']:.3f} primary {agg['hl_primary_ratio']:.3f} "
              f"@{agg['hl_primary_angle']:.0f}deg d={agg['hl_primary_dist_r']:.2f}r sharp {agg['hl_edge_sharpness']:.2f}")
    (ROOT / "eye-detail-spec.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote eye-detail-spec.json")


if __name__ == "__main__":
    main()
