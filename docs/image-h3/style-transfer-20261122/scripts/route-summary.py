"""Group every case of the experiment by technical route and summarise what each route bought.

Routes (as set up by the first session):
  R1 native dual reference   both pictures go into Qwen3-VL and into the VAE reference latents
  R2 base-only VAE anchor    base picture in Qwen + VAE, style picture only in Qwen
  R3 RefMod                  the style picture's VAE latent saved to disk and re-applied as a mod
  R4 vision only             both pictures in Qwen, no VAE reference at all (the causal control)
  R5 local repaint + paste   crop repaint pasted back (banned by the user on 2026-11-22)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SCORE = json.loads((ROOT / "lora-style-score.json").read_text(encoding="utf-8"))["rows"]
EYE = json.loads((ROOT / "eye-shape-v3.json").read_text(encoding="utf-8"))

R1 = {"a-native", "h1-a-repeat", "f-zetalvx",
      "h3-denoise-080", "h4-denoise-060", "h5-denoise-040", "h11-denoise-030",
      "h6-mask-060", "h12-mask-080", "h7-mask-100", "h13-maskv2-080", "h14-maskv2-eye-080",
      "h33-mask-100-hairclause", "h40-hi15-d100", "h41-hi20-d100", "h42-hi15-d080", "h43-hi20-d080",
      "h44-hi20-both", "h45-hi20-eyeonly", "h50-total-min", "h51-total-style", "h52-total-artist",
      "h53-total-bare", "h60-whole-d050", "h61-whole-d060", "h62-whole-d070",
      "h70-feat-only", "h71-feat-keep", "h72-spec-numeric", "h73-spec-qualitative",
      "h80-config-full", "h81-config-face", "h82-config-render", "h83-gemini-original", "h84-config-locked",
      "h90-shadow-only", "h91-shadow-nocolor", "h92-shadow-lock", "h93-soft-blush-hard-shadow",
      "h94-vertical-eye", "h95-rel-eye", "h96-rel-eye-iris", "h97-abs-eye",
      "h98-generalize-fuzi", "h99-generalize-sheya",
      "h100-sclera-catchlight", "h101-sclera-catchlight-num", "h102-hard-catchlight",
      "h103-hard-catchlight-num", "h104-few-hard-catchlights", "h105-few-hard-num"}
R2 = {"b-base-only"}
R3 = {"d-refmod", "e-refmod-040", "h8-refmod-other-100", "h9-refmod-other-070", "h10-refmod-bangs-070"}
R4 = {"c-vision-only", "h2-c-repeat"}
R5 = {"h34-crop-panel [comp]", "h34-crop-panel", "tinkle-viewer-bangs-final", "tinkle-viewer-eyes-final",
      "tinkle-viewer-eye-local", "tinkle-viewer-eye-rendering", "tinkle-viewer-gaze-straight-bangs"}

LABEL = {"R1": "①原生双参考（两图进 Qwen+VAE）",
         "R2": "②底图进 VAE、画风图只进 Qwen",
         "R3": "③H3 Image RefMod（画风 latent 存盘再注入）",
         "R4": "④两图都不进 VAE（因果对照）",
         "R5": "⑤局部重绘+回贴（已禁用）"}


def route_of(label):
    base = label.replace(" [comp]", "")
    if base in {x.replace(" [comp]", "") for x in R1}:
        return "R1"
    if base in R2:
        return "R2"
    if base in R3:
        return "R3"
    if base in R4:
        return "R4"
    if label in R5 or base in {x.replace(" [comp]", "") for x in R5}:
        return "R5"
    return None


def stats(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return {"n": len(vals), "mean": round(float(np.mean(vals)), 4), "max": round(float(np.max(vals)), 4),
            "min": round(float(np.min(vals)), 4)}


def main():
    groups = {}
    for label, row in SCORE.items():
        if label in ("Source", "TinkleArt"):
            continue
        r = route_of(label)
        if r is None:
            continue
        row = dict(row)
        row["label"] = label
        groups.setdefault(r, []).append(row)

    keys = ["clip_head_sim_tinkle", "clip_style_delta_cos", "dinov2_style_delta_cos",
            "gram_toward_tinkle", "lpips_base"]
    out = {}
    print(f"{'route':46s} {'n':>3s}  head CLIP (mean/max)   CLIP-L Δ  DINOv2 Δ  Gram↑   LPIPS")
    for r in ("R1", "R2", "R3", "R4", "R5"):
        rows = groups.get(r, [])
        if not rows:
            continue
        s = {k: stats(rows, k) for k in keys}
        out[r] = {"label": LABEL[r], "n": len(rows), "stats": s,
                  "best_head": max(rows, key=lambda x: x["clip_head_sim_tinkle"])["label"],
                  "best_clip": max(rows, key=lambda x: x["clip_style_delta_cos"])["label"],
                  "best_gram": max(rows, key=lambda x: x["gram_toward_tinkle"])["label"]}
        print(f"{LABEL[r]:46s} {len(rows):3d}  {s['clip_head_sim_tinkle']['mean']:.4f} / "
              f"{s['clip_head_sim_tinkle']['max']:.4f}      "
              f"{s['clip_style_delta_cos']['mean']:+.3f}   {s['dinov2_style_delta_cos']['mean']:+.3f}   "
              f"{s['gram_toward_tinkle']['mean']:+.3f}  {s['lpips_base']['mean']:.3f}")

    # the three route-defining comparisons at identical prompt/seed/canvas
    pairs = [("a-native", "b-base-only", "①→② 去掉画风图的 VAE 锚定"),
             ("a-native", "c-vision-only", "①→④ 连底图的 VAE 锚定也去掉"),
             ("a-native", "d-refmod", "①→③ RefMod 重放画风 latent"),
             ("a-native", "f-zetalvx", "①→ZETALVX 归一化槽位"),
             ("h13-maskv2-080 [comp]", "h34-crop-panel [comp]", "掩膜一次成图 → 裁块回贴")]
    print()
    for a, b, why in pairs:
        if a in SCORE and b in SCORE:
            print(f"{why:34s} head {SCORE[a]['clip_head_sim_tinkle']:.4f} vs "
                  f"{SCORE[b]['clip_head_sim_tinkle']:.4f} | CLIPΔ {SCORE[a]['clip_style_delta_cos']:+.3f} vs "
                  f"{SCORE[b]['clip_style_delta_cos']:+.3f} | LPIPS {SCORE[a]['lpips_base']:.4f} vs "
                  f"{SCORE[b]['lpips_base']:.4f}")

    (ROOT / "route-summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nwrote route-summary.json")


if __name__ == "__main__":
    main()
