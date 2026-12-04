"""Turn style-score.json into a Pareto plot and a readable scoreboard."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "style-score.json").read_text(encoding="utf-8"))
ROWS = DATA["rows"]
ANCHORS = DATA["anchors"]

COLORS = {
    "round1 route": "#1f77b4",
    "denoise": "#2ca02c",
    "mask": "#9467bd",
    "style card": "#ff7f0e",
    "refmod/control": "#7f7f7f",
    "prior local": "#d62728",
    "anchor": "#000000",
}
MARKERS = {"round1 route": "o", "denoise": "s", "mask": "^", "style card": "D",
           "refmod/control": "x", "prior local": "P", "anchor": "*"}
LABEL = {
    "a-native": "A native", "c-vision-only": "C vision-only", "g-vyrekai": "G vyrekai",
    "h3-denoise-080": "denoise .80", "h5-denoise-040": "denoise .40", "h11-denoise-030": "denoise .30",
    "h13-maskv2-080 [comp]": "mask .80", "h16-maskv2-seed2 [comp]": "mask .80 seed2",
    "h22-card-hair [comp]": "card hair", "h23-card-frill [comp]": "card frill",
    "h24-card-full [comp]": "card full", "h20-card-eye [comp]": "card eye",
    "h34-crop-panel [comp]": "crop panel 1.0 (banned)", "h33-mask-100-hairclause [comp]": "mask 1.0 +hair clause",
    "h41-hi20-d100": "2x canvas d1.0", "h44-hi20-both": "2x +both clauses", "h43-hi20-d080": "2x d0.8",
    "h40-hi15-d100": "1.5x d1.0", "h45-hi20-eyeonly": "2x +eye only",
    "tinkle-viewer-bangs-final": "prior bangs-final", "tinkle-viewer-eyes-final": "prior eyes-final",
    "Source": "source", "TinkleArt": "tinkle art",
}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(11, 7.2), dpi=150)
OFFSET = {
    "Source": (-38, -14), "TinkleArt": (6, -14), "a-native": (8, 4), "c-vision-only": (8, 4),
    "g-vyrekai": (-58, 8), "h3-denoise-080": (8, 4), "h5-denoise-040": (8, 4),
    "h11-denoise-030": (8, 4), "h13-maskv2-080 [comp]": (10, -12),
    "h16-maskv2-seed2 [comp]": (10, -16), "h22-card-hair [comp]": (10, 6),
    "h23-card-frill [comp]": (10, -10), "h24-card-full [comp]": (-72, 8),
    "h20-card-eye [comp]": (10, 0), "h34-crop-panel [comp]": (8, 6),
    "h33-mask-100-hairclause [comp]": (10, -16),
    "tinkle-viewer-bangs-final": (-40, 10), "tinkle-viewer-eyes-final": (-40, -16),
}

for label, row in ROWS.items():
    if row.get("fidelity_F") is None or row["family"] == "anchor" and label.startswith("Tinkle"):
        continue
    fam = row["family"]
    ax.scatter(row["fidelity_F"], row["style_S"], s=64 if fam == "anchor" else 42,
               c=COLORS.get(fam, "#333"), marker=MARKERS.get(fam, "o"),
               edgecolors="white", linewidths=.6, zorder=3)
    if label in LABEL:
        ax.annotate(LABEL[label], (row["fidelity_F"], row["style_S"]), textcoords="offset points",
                    xytext=OFFSET.get(label, (7, 5)), fontsize=8.2, color="#111")

ax.annotate("tinkle art: S = 1 (off scale)", (0.70, 0.435), fontsize=8.5, color="#000")
for fam, color in COLORS.items():
    if fam == "anchor":
        continue
    ax.scatter([], [], c=color, marker=MARKERS[fam], label=fam, s=36, edgecolors="white")
ax.scatter([], [], c="#000", marker="*", s=70, label="anchor", edgecolors="white")
ax.legend(frameon=True, framealpha=.92, fontsize=8, loc="upper left")
ax.set_xlabel("F  保真度（1 - LPIPS/0.6，1 = 与底图一致）")
ax.set_ylabel("S  画风相似度（0 = 底图，1 = tinkle 原画）")
ax.set_title("H3 画风迁移：保真 × 画风 的帕累托分布（同一底图、同一裁片、同一种子）")
ax.grid(alpha=.25, linestyle="--")
ax.set_xlim(0.55, 1.03)
ax.set_ylim(-0.03, 0.46)
fig.tight_layout()
fig.savefig(ROOT / "style-pareto.png")
print("wrote style-pareto.png")

ORDER = [
    "TinkleArt", "Source", "h34-crop-panel [comp]", "h34-crop-panel",
    "tinkle-viewer-bangs-final", "h11-denoise-030", "h5-denoise-040", "h4-denoise-060",
    "h33-mask-100-hairclause [comp]", "h32-prompt-both [comp]", "h30-prompt-hair [comp]",
    "h13-maskv2-080 [comp]", "h13-maskv2-080", "h14-maskv2-eye-080 [comp]",
    "h22-card-hair [comp]", "h23-card-frill [comp]", "h24-card-full [comp]", "h20-card-eye [comp]",
    "h21-card-face [comp]", "h6-mask-060 [comp]", "h44-hi20-both", "h41-hi20-d100", "h7-mask-100 [comp]", "h12-mask-080 [comp]",
    "h16-maskv2-seed2 [comp]", "h15-a-seed2", "a-native", "b-base-only", "c-vision-only",
    "g-vyrekai", "tinkle-viewer-eyes-final",
]
rows = [(k, ROWS[k]) for k in ORDER if k in ROWS]
lines = ["| 组 | F 保真 | S 画风 | 刘海缝隙（皮肤占比） | ΔE 配色漂移 | LPIPS |",
         "|---|---|---|---|---|---|"]
for k, r in sorted(rows, key=lambda kv: -(kv[1]["style_S"] or 0)):
    skin = (r.get("detail", {}).get("fringe_skin_share") or {}).get("value")
    lines.append("| {} | {} | {} | {} | {} | {} |".format(
        k, r["fidelity_F"] if r["fidelity_F"] is not None else "-", r["style_S"],
        f"{skin:.3f}" if isinstance(skin, float) else "-",
        r["lab_deltaE_from_base"], r["lpips"] if r["lpips"] is not None else "-"))
(ROOT / "scoreboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote scoreboard.md", len(rows), "rows")
print("anchors:", ANCHORS)
