"""Turn the LoRA-style metrics into a scoreboard, a Pareto plot and the round-5 report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "lora-style-score.json").read_text(encoding="utf-8"))
ROWS = DATA["rows"]

FAMILY = {
    "a-native": "第一轮路由", "b-base-only": "第一轮路由", "c-vision-only": "第一轮路由",
    "d-refmod": "第一轮路由", "e-refmod-040": "第一轮路由", "f-zetalvx": "第一轮路由",
    "g-vyrekai": "第一轮路由",
}
KEY = ["h3-denoise-080", "h4-denoise-060", "h5-denoise-040", "h11-denoise-030",
       "h13-maskv2-080 [comp]", "h33-mask-100-hairclause [comp]", "h41-hi20-d100", "h44-hi20-both",
       "h45-hi20-eyeonly", "h50-total-min", "h51-total-style", "h52-total-artist", "h53-total-bare",
       "h60-whole-d050", "h61-whole-d060", "h62-whole-d070", "a-native", "c-vision-only", "g-vyrekai",
       "tinkle-viewer-bangs-final", "tinkle-viewer-eyes-final", "Source", "TinkleArt"]


def fam(label):
    if label in ("Source", "TinkleArt"):
        return "锚点"
    if label in FAMILY:
        return FAMILY[label]
    if "denoise" in label or "whole" in label:
        return "整图/降噪"
    if "mask" in label or "hi2" in label or "hi1" in label or "crop" in label:
        return "掩膜/大画布"
    if "total" in label or "prompt" in label:
        return "提示词变体"
    if "card" in label or "refmod" in label or "repeat" in label or "seed2" in label:
        return "其他"
    if label.startswith("tinkle-viewer"):
        return "旧方案"
    return "其他"


def zscore(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    mu, sd = v.mean(), v.std() + 1e-9
    return lambda x: None if x is None else float((x - mu) / sd)


def main():
    labels = [k for k in KEY if k in ROWS and "clip_style_delta_cos" in ROWS[k]]
    g_c = zscore([ROWS[k]["clip_style_delta_cos"] for k in labels])
    g_d = zscore([ROWS[k]["dinov2_style_delta_cos"] for k in labels])
    g_g = zscore([ROWS[k]["gram_toward_tinkle"] for k in labels])
    l_c = zscore([ROWS[k]["clip_head_sim_tinkle"] for k in labels])
    l_d = zscore([ROWS[k]["dinov2_head_sim_tinkle"] for k in labels])

    table = []
    for k in labels:
        r = ROWS[k]
        glob = np.mean([g_c(r["clip_style_delta_cos"]), g_d(r["dinov2_style_delta_cos"]),
                        g_g(r["gram_toward_tinkle"])])
        loc = np.mean([l_c(r["clip_head_sim_tinkle"]), l_d(r["dinov2_head_sim_tinkle"])])
        table.append({
            "case": k, "family": fam(k),
            "clip_delta": r["clip_style_delta_cos"], "dino_delta": r["dinov2_style_delta_cos"],
            "gram_toward": r["gram_toward_tinkle"], "clip_head": r["clip_head_sim_tinkle"],
            "dino_head": r["dinov2_head_sim_tinkle"], "lpips": r["lpips_base"],
            "global_score": None if r["lpips_base"] is None else round(glob, 3),
            "local_score": None if r["lpips_base"] is None else round(loc, 3),
        })

    if not any(t["case"] == "Source" for t in table):
            table.append({"case": "Source", "family": "锚点", "clip_delta": 0.0, "dino_delta": 0.0,
                      "gram_toward": 0.0, "clip_head": ROWS["Source"]["clip_head_sim_tinkle"],
                      "dino_head": ROWS["Source"]["dinov2_head_sim_tinkle"], "lpips": 0.0,
                  "global_score": round(float(g_c(0.0) + g_d(0.0) + g_g(0.0)) / 3, 3),
                      "local_score": round(float(l_c(ROWS["Source"]["clip_head_sim_tinkle"])
                                                  + l_d(ROWS["Source"]["dinov2_head_sim_tinkle"])) / 2, 3)})
    lines = ["| 组 | 族 | CLIP-L 风格Δ余弦 | DINOv2 风格Δ余弦 | Gram 向 tinkle | 头部 CLIP | 头部 DINO | 全局画风分 | 局部画风分 | LPIPS 保真损失 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for t in sorted(table, key=lambda x: -(x["global_score"] if x["global_score"] is not None else -9)):
        lines.append("| {} | {} | {:+.3f} | {:+.3f} | {:+.3f} | {:.4f} | {:.4f} | {} | {} | {} |".format(
            t["case"], t["family"], t["clip_delta"], t["dino_delta"], t["gram_toward"],
            t["clip_head"], t["dino_head"], t["global_score"], t["local_score"],
            "—" if t["lpips"] is None else f"{t['lpips']:.3f}"))
    (ROOT / "lora-scoreboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote lora-scoreboard.md")

    # Pareto: fidelity (x, inverted) vs global style (y)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=150)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"第一轮路由": "#1f77b4", "整图/降噪": "#2ca02c", "掩膜/大画布": "#9467bd",
              "提示词变体": "#ff7f0e", "旧方案": "#d62728", "锚点": "#000000", "其他": "#7f7f7f"}
    for ax, ykey, title in (
            (axes[0], "dino_delta", "DINOv2 全局风格Δ余弦（越大越像 tinkle）"),
            (axes[1], "global_score", "综合全局画风分（z 分数合成）")):
        for t in table:
            if t["lpips"] is None or t[ykey] is None:
                continue
            ax.scatter(t["lpips"], t[ykey], s=46, c=colors.get(t["family"], "#555"),
                       edgecolors="white", linewidths=.6, zorder=3)
        for name in ("h3-denoise-080", "h44-hi20-both", "h51-total-style", "h61-whole-d060",
                     "h62-whole-d070", "a-native", "Source"):
            t = next((x for x in table if x["case"] == name), None)
            if t and t["lpips"] is not None and t[ykey] is not None:
                ax.annotate(name.replace("-", " "), (t["lpips"], t[ykey]), textcoords="offset points",
                            xytext=(5, 5), fontsize=7.6)
        ax.set_xlabel("LPIPS 保真损失（越小越保真）")
        ax.set_title(title) if False else ax.set_ylabel(title)
        ax.grid(alpha=.25, linestyle="--")
    for fam_name, c in colors.items():
        axes[0].scatter([], [], c=c, label=fam_name, s=36, edgecolors="white")
    axes[0].legend(frameon=True, framealpha=.92, fontsize=7.5, loc="upper left")
    fig.suptitle("H3 画风迁移：保真 × 画风（LoRA 式评估口径）")
    fig.tight_layout()
    fig.savefig(ROOT / "lora-style-pareto.png")
    print("wrote lora-style-pareto.png")
    return table


if __name__ == "__main__":
    main()
