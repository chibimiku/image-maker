"""Eye-shape metrics v3: separate the lash line from the iris, fit an ellipse to the iris,
and build the eye opening from iris + adjacent sclera.

Reported per case (mean over both eyes):
  iris_ellipse_ratio   major/minor axis from the second moments of the iris blob (>1 = elongated)
  iris_orientation_deg long axis angle, 0 = horizontal, 90 = vertical
  eye_w_over_h         eye-opening bounding box width / height (<1 = taller than wide)
  sclera_share         white pixels / (iris + white) inside the opening
  iris_share           iris pixels / (iris + white)
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label

ROOT = Path(__file__).resolve().parent
TINKLE = Path(r"D:\code\image-maker\data\style-ref\tinkle-fullbody-candidate.png")
BASE = ROOT / "tinkle-viewer-facing-source.png"
ROI_BASE = (560, 600, 1460, 1090)
ROI_TINKLE = (330, 300, 700, 560)

CASES = ["h81-config-face", "h93-soft-blush-hard-shadow", "h94-vertical-eye",
         "h95-rel-eye", "h96-rel-eye-iris", "h97-abs-eye", "h98-generalize-fuzi", "h99-generalize-sheya"]


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def hsv(a):
    bgr = (np.clip(a, 0, 1)[..., ::-1] * 255).astype(np.uint8)
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    return h[..., 0] * 2, h[..., 1] / 255, h[..., 2] / 255


def blobs(mask, min_px):
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if xs.size < min_px:
            continue
        out.append((xs, ys, lab == i))
    return out


def ellipse_stats(xs, ys):
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.stack([xs - cx, ys - cy]))
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    major, minor = math.sqrt(evals[order[0]] + 1e-9), math.sqrt(evals[order[1]] + 1e-9)
    v = evecs[:, order[0]]
    angle = math.degrees(math.atan2(v[1], v[0])) % 180
    return major / minor, angle


def analyse(a, roi):
    x0, y0, x1, y1 = roi
    sub = a[y0:y1, x0:x1]
    H, S, V = hsv(sub)
    iris_all = (V < 0.62) & (S > 0.18)
    dark = V < 0.55
    results = []
    for xs, ys, m in sorted(blobs(iris_all, 200), key=lambda b: -b[0].size)[:4]:
        ratio, angle = ellipse_stats(xs, ys)
        if ratio > 3.2:          # a long thin lash line, not an iris
            continue
        bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
        w, h = bx1 - bx0 + 1, by1 - by0 + 1
        pad = int(max(w, h) * 0.55)
        ys_lo, ys_hi = max(0, by0 - pad), min(sub.shape[0], by1 + pad)
        xs_lo, xs_hi = max(0, bx0 - pad), min(sub.shape[1], bx1 + pad)
        near = binary_dilation(m, iterations=int(max(6, w * 0.55)))
        white = (V > 0.80) & (S < 0.15) & (H > 150) | ((V > 0.86) & (S < 0.12))
        white = white & near
        white[:ys_lo] = False
        white[ys_hi:] = False
        white[:, :xs_lo] = False
        white[:, xs_hi:] = False
        opening = binary_dilation(m, iterations=int(max(2, w * 0.12))) | white
        oys, oxs = np.nonzero(opening)
        if oxs.size < 50:
            continue
        ow, oh = oxs.max() - oxs.min() + 1, oys.max() - oys.min() + 1
        total = oxs.size
        results.append({
            "iris_ellipse_ratio": round(float(ratio), 3),
            "iris_orientation_deg": round(float(angle), 1),
            "iris_w": int(w), "iris_h": int(h),
            "eye_w_over_h": round(float(ow / oh), 3),
            "sclera_share": round(float(white.sum() / max(total, 1)), 4),
            "iris_share": round(float(m.sum() / max(total, 1)), 4),
        })
    if not results:
        return None
    keys = ["iris_ellipse_ratio", "iris_orientation_deg", "eye_w_over_h", "sclera_share", "iris_share"]
    out = {k: round(float(np.mean([r[k] for r in results])), 4) for k in keys}
    out["iris_w"] = round(float(np.mean([r["iris_w"] for r in results])), 1)
    out["iris_h"] = round(float(np.mean([r["iris_h"] for r in results])), 1)
    out["n_eyes"] = len(results)
    return out


def main():
    out = {}
    for name, path, roi in [("tinkle_reference", TINKLE, ROI_TINKLE), ("base", BASE, ROI_BASE)]:
        r = analyse(load(path), roi)
        out[name] = r
        if r:
            print(f"{name:22s} ellipse {r['iris_ellipse_ratio']:.2f} @ {r['iris_orientation_deg']:.0f}deg  "
                  f"eye w/h {r['eye_w_over_h']:.2f}  sclera {r['sclera_share']:.3f}  iris {r['iris_share']:.3f}")
    for case in CASES:
        path = ROOT / f"style-routing-{case}_00001_.png"
        if not path.exists():
            continue
        a = load(path)
        h, w = a.shape[:2]
        sx, sy = w / 1664, h / 2496
        roi = (int(ROI_BASE[0] * sx), int(ROI_BASE[1] * sy), int(ROI_BASE[2] * sx), int(ROI_BASE[3] * sy))
        r = analyse(a, roi)
        out[case] = r
        if not r:
            print(f"{case:22s} failed")
            continue
        print(f"{case:22s} ellipse {r['iris_ellipse_ratio']:.2f} @ {r['iris_orientation_deg']:.0f}deg  "
              f"eye w/h {r['eye_w_over_h']:.2f}  sclera {r['sclera_share']:.3f}  iris {r['iris_share']:.3f}")
    (ROOT / "eye-shape-v3.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote eye-shape-v3.json")


if __name__ == "__main__":
    main()
