"""Build a single-page HTML report with thumbnails, metrics and links."""
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "html-assets"
ASSETS.mkdir(exist_ok=True)
SCORE = json.loads((ROOT / "lora-style-score.json").read_text(encoding="utf-8"))["rows"]
EYE = json.loads((ROOT / "eye-shape-v3.json").read_text(encoding="utf-8"))
ROUTE = json.loads((ROOT / "route-summary.json").read_text(encoding="utf-8"))
SPEC = json.loads((ROOT / "eye-detail-spec.json").read_text(encoding="utf-8"))

HEAD_BOX = (330, 0, 1620, 1520)
EYE_BOX = (560, 600, 1460, 1090)


def make_thumb(src, name, box, width):
    with Image.open(ROOT / src) as im:
        im = im.convert("RGB")
        b = box
        if im.width != 1664 and box != (0, 0, 0, 0):
            sx, sy = im.width / 1664, im.height / 2496
            b = (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy))
        im = im.crop(b) if box != (0, 0, 0, 0) else im
        h = round(im.height * width / im.width)
        out = ASSETS / name
        im.resize((width, h), Image.LANCZOS).save(out, quality=88)
        return out.name


CASES = [
    # key, file, label, note
    ("source", "tinkle-viewer-facing-source.png", "底图（内容参考）", "1664×2496，整个实验的固定内容基准"),
    ("a-native", "style-routing-a-native.png", "A 路线①原生双参考", "1× 画布、denoise 1.0、无掩膜"),
    ("b-base-only", "style-routing-b-base-only.png", "B 路线②画风图只进 Qwen", "与 A 平均差 1.72/255"),
    ("d-refmod", "style-routing-d-refmod.png", "D 路线③RefMod", "与 A 逐像素相同"),
    ("c-vision-only", "style-routing-c-vision-only.png", "C 路线④两图都不进 VAE", "唯一看得出差别的路线"),
    ("h70", "style-routing-h70-feat-only_00001_.png", "只写固有特征", "CLIP-L Δ 0.148 / 头部 0.722"),
    ("h72", "style-routing-h72-spec-numeric_00001_.png", "从参考图量的数值规则", "主反射与发丝高光开始落地"),
    ("h81", "style-routing-h81-config-face_00001_.png", "config 人脸维度", "头部 0.7508，宝石虹膜成形"),
    ("h82", "style-routing-h82-config-render_00001_.png", "反例：只写渲染/配色", "整张被染紫，Lab 漂移 7.87"),
    ("h93", "style-routing-h93-soft-blush-hard-shadow_00001_.png", "淡腮红 + 发下阴影", "紫调消失、发缘出现暗带"),
    ("h94", "style-routing-h94-vertical-eye_00001_.png", "竖眼型条款（当前最好）", "头部 0.7548 / CLIP-L Δ 0.315"),
    ("h105", "style-routing-h105-few-hard-num_00001_.png", "高光给数字", "主反射 8.6%、锐度 0.68"),
    ("h110", "style-routing-h110-ownership-style_00001_.png", "ownership：style 专责", "头部 0.7412"),
    ("h111", "style-routing-h111-ownership-wide_00001_.png", "ownership：style+光照+材质", "头部 0.7405"),
    ("h112", "style-routing-h112-ownership-refonly_00001_.png", "ownership：reference_only", "头部 0.7409"),
    ("h113", "style-routing-h113-ownership-on-h94_00001_.png", "ownership 叠加在 h94 上", "头部 0.7282，反而稀释"),
    ("h106-route2-hi", "style-routing-h106-route2-hi_00001_.png", "路线② @ 当前配置", "与 h94 平均差 0.89/255"),
    ("h107-route3-hi", "style-routing-h107-route3-hi_00001_.png", "路线③ @ 当前配置", "与 h94 逐像素相同"),
]

ROUTE_TABLE = []
for r, name in (("R1", "①原生双参考"), ("R2", "②底图进VAE/画风只进Qwen"), ("R3", "③RefMod"),
                ("R4", "④两图都不进VAE"), ("R5", "⑤局部重绘+回贴（禁用）")):
    d = ROUTE.get(r)
    if not d:
        continue
    s = d["stats"]
    ROUTE_TABLE.append((name, d["n"], s["clip_head_sim_tinkle"], s["clip_style_delta_cos"],
                        s["dinov2_style_delta_cos"], s["gram_toward_tinkle"], s["lpips_base"], d["best_head"]))

OWNERSHIP = ["h94-vertical-eye", "h110-ownership-style", "h111-ownership-wide",
             "h112-ownership-refonly", "h113-ownership-on-h94"]
OWNERSHIP_ROWS = [
    ("h94 无 ownership（当前最好）", "h94-vertical-eye"),
    ("h110 ownership: style 专责", "h110-ownership-style"),
    ("h111 ownership: style+光照+材质", "h111-ownership-wide"),
    ("h112 ownership: reference_only", "h112-ownership-refonly"),
    ("h113 ownership 叠加在 h94 条款上", "h113-ownership-on-h94"),
]
ROUTE_COMPARE = ["a-native", "b-base-only", "d-refmod", "c-vision-only", "h106-route2-hi", "h107-route3-hi"]


def fmt(v, d=4, plus=False):
    if v is None:
        return "—"
    return f"{v:+.{d}f}" if plus else f"{v:.{d}f}"


def main():
    cards = []
    for key, src, label, note in CASES:
        head = make_thumb(src, f"{key}-head.jpg", HEAD_BOX, 700)
        full = make_thumb(src, f"{key}-full.jpg", (0, 0, 0, 0), 420)
        row = SCORE.get(key.replace("h", "h"), {})
        cards.append({"key": key, "label": label, "note": note, "head": head, "full": full,
                      "head_clip": row.get("clip_head_sim_tinkle"),
                      "clip_delta": row.get("clip_style_delta_cos"),
                      "lpips": row.get("lpips_base")})

    rows_html = "\n".join(
        f"<tr><td>{name}</td><td>{n}</td>"
        f"<td>{fmt(st['mean'])} <span class='dim'>/ 峰值 {fmt(st['max'])}</span></td>"
        f"<td>{st2['mean']:+.3f}</td><td>{st3['mean']:+.3f}</td><td>{st4['mean']:+.3f}</td><td>{st5['mean']:.3f}</td>"
        f"<td class='dim'>{best}</td></tr>"
        for name, n, st, st2, st3, st4, st5, best in ROUTE_TABLE)

    def find_card(key):
        short = key.split("-")[0]
        for c in cards:
            if c["key"] == key or c["key"] == short:
                return c
        return None

    def case_rows(keys):
        out = []
        for k in keys:
            full = find_card(k)
            if full is None:
                row = SCORE.get(k, SCORE.get(k.split("  ")[0], {}))
                out.append(f"<tr><td>{k}</td><td>{fmt(row.get('clip_head_sim_tinkle'))}</td>"
                           f"<td>{fmt(row.get('clip_style_delta_cos'), 3, True)}</td>"
                           f"<td>{fmt(row.get('lpips_base'), 4)}</td><td class='dim'>—</td></tr>")
                continue
            out.append(f"<tr><td>{full['label']}</td><td>{fmt(full['head_clip'])}</td>"
                       f"<td>{fmt(full['clip_delta'], 3, True)}</td><td>{fmt(full['lpips'], 4)}</td>"
                       f"<td class='dim'>{full['note']}</td></tr>")
        return "\n".join(out)

    def ownership_rows():
        out = []
        for label, key in OWNERSHIP_ROWS:
            r = SCORE.get(key, {})
            out.append(f"<tr><td>{label}</td><td>{fmt(r.get('clip_head_sim_tinkle'))}</td>"
                       f"<td>{fmt(r.get('clip_style_delta_cos'), 3, True)}</td>"
                       f"<td>{fmt(r.get('lpips_base'), 4)}</td><td class='dim'>—</td></tr>")
        return "\n".join(out)

    card_html = "\n".join(f"""
      <figure class="card">
        <a href="html-assets/{c['head']}" target="_blank"><img src="html-assets/{c['head']}" alt="{c['label']}" loading="lazy"></a>
        <figcaption><b>{c['label']}</b><br><span class="dim">{c['note']}</span><br>
        头部 CLIP <b>{fmt(c['head_clip'])}</b> · CLIP-L Δ <b>{fmt(c['clip_delta'], 3, True)}</b> ·
        LPIPS <b>{fmt(c['lpips'], 4)}</b><br>
        <a class="mini" href="html-assets/{c['full']}" target="_blank">看整幅</a></figcaption>
      </figure>""" for c in cards)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>H3 画风迁移实验报告</title>
<style>
  :root {{ --fg:#1a1a1a; --dim:#6b7280; --line:#e5e7eb; --accent:#2563eb; --bg:#fafafa; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg);
         font: 15px/1.65 "Microsoft YaHei","PingFang SC",system-ui,sans-serif; }}
  header {{ background:#fff; border-bottom:1px solid var(--line); padding:28px 32px 22px; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  h2 {{ margin:34px 0 12px; font-size:19px; padding-bottom:6px; border-bottom:1px solid var(--line); }}
  h3 {{ margin:22px 0 8px; font-size:15px; }}
  main {{ max-width:1280px; margin:0 auto; padding:0 32px 80px; }}
  .lead {{ color:var(--dim); max-width:900px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:18px 0 4px; }}
  .kpi {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi b {{ display:block; font-size:19px; }}
  .kpi span {{ color:var(--dim); font-size:12.5px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid var(--line);
           border-radius:10px; overflow:hidden; font-size:13.5px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
  th {{ background:#f3f4f6; font-weight:600; }}
  tr:last-child td {{ border-bottom:none; }}
  .dim {{ color:var(--dim); font-size:12.5px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:14px; }}
  .card {{ margin:0; background:#fff; border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
  .card img {{ display:block; width:100%; height:auto; }}
  .card figcaption {{ padding:9px 11px 12px; font-size:13px; }}
  .mini {{ color:var(--accent); text-decoration:none; font-size:12.5px; }}
  figure.wide {{ margin:16px 0 0; background:#fff; border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
  figure.wide img {{ display:block; margin:0 auto; max-width:100%; max-height:70vh; width:auto; height:auto; }}
  figure.wide figcaption {{ padding:8px 12px; font-size:12.5px; color:var(--dim); }}
  ul {{ padding-left:20px; }}
  li {{ margin:5px 0; }}
  code {{ background:#f3f4f6; padding:1px 5px; border-radius:4px; font-size:12.5px; }}
  footer {{ color:var(--dim); font-size:12.5px; padding:24px 32px; border-top:1px solid var(--line); background:#fff; }}
</style>
</head>
<body>
<header>
  <h1>H3 Image 画风迁移实验 · 汇总页</h1>
  <p class="lead">105 个生成配置（h1–h113 分段 + 第一轮 7 组），固定底图、固定画风参考、固定种子 48126541。
  目标是判断：<b>只靠参考图与文字，能不能把 tinkle 的画法搬到一张河边底图上</b>，以及三条技术路线各自值多少。</p>
  <div class="kpis">
    <div class="kpi"><b>0.7598</b><span>头部 CLIP 最高（h106-route2-hi，底图 0.7009；h94 为 0.7548，属噪声级差异）</span></div>
    <div class="kpi"><b>+0.317</b><span>CLIP-L 风格 Δ 最高（h81 人脸维度）</span></div>
    <div class="kpi"><b>0.007</b><span>刘海缝隙最低（h41，底图 0.117）</span></div>
    <div class="kpi"><b>≈0</b><span>路线①②③ 之间的差异（像素级）</span></div>
  </div>
</header>
<main>

<h2>一、三句话结论</h2>
<ul>
  <li><b>路线不构成变量</b>：①原生双参考、②画风图只进 Qwen、③RefMod 在像素级等效——③ 与 ① 的 RGB sha256 完全相同，② 只差 0.89–1.72/255。只有 ④（两图都不进 VAE）看得出差别，画面明显变软。</li>
  <li><b>真正的杠杆是提示词维度与分辨率</b>：只写固有特征时头部 0.722；加上 config 的人脸维度到 0.751；换 2× 画布 + 竖眼条款到 0.7548。跨度比路线差异大一个数量级。</li>
  <li><b>reference ownership 在 H3 上没有增益</b>：把参考图按 identity/style 职责标注（H3 Studio 的语义）后头部掉到 0.740–0.741，叠加在既有条款上更掉到 0.728——标记越细，注意力越被"保留什么"占走。</li>
</ul>

<h2>二、路线对比</h2>
<h3>五条路线归纳（各路线内部的均值）</h3>
<table>
  <thead><tr><th>路线</th><th>组数</th><th>头部 CLIP（均值/峰值）</th><th>CLIP-L Δ</th><th>DINOv2 Δ</th><th>Gram↑</th><th>LPIPS</th><th>该路线峰值组</th></tr></thead>
  <tbody>
  {rows_html}
  </tbody>
</table>
<figure class="wide">
  <a href="sheet-routes.jpg" target="_blank"><img src="sheet-routes.jpg" alt="路线对比"></a>
  <figcaption>上两行：第一轮同条件（1× 画布、denoise 1.0）的 A/B/D/C 全图与眼部——A/B/D 几乎不可分，C 明显更软。
  下两行：当前最优配置下 h94（路线①）/ h106（路线②）/ h107（路线③）与它们的差异图（×8 放大）。点图看原尺寸。</figcaption>
</figure>
<h3>同条件路线数据</h3>
<table>
  <thead><tr><th>组</th><th>头部 CLIP</th><th>CLIP-L Δ</th><th>LPIPS</th><th>说明</th></tr></thead>
  <tbody>
  {case_rows(ROUTE_COMPARE)}
  </tbody>
</table>

<h2>三、reference ownership（H3 Studio 语义）</h2>
<p class="lead">H3 Studio 的角色词表：<code>identity / character / face / style / composition / pose / outfit / object / environment / color_palette / lighting / texture</code>，
保留级别 <code>fully_preserved / partially_preserved / attribute_transfer / reference_only</code>。
我没有直接跑它整套 Director（自带 loader、routing 与 20 步采样档位，会污染对比），而是把这套"职责 + 保留级别"的语义搬到我们固定的图（2× 画布 + 掩膜 + 6 步）上复现。</p>
<table>
  <thead><tr><th>组</th><th>头部 CLIP</th><th>CLIP-L Δ</th><th>LPIPS</th><th>说明</th></tr></thead>
  <tbody>
  {ownership_rows()}
  </tbody>
</table>
<figure class="wide">
  <a href="sheet-ownership-eyes.jpg" target="_blank"><img src="sheet-ownership-eyes.jpg" alt="ownership 眼部"></a>
  <figcaption>眼部特写：ownership 三版（h110/h111/h112）眼裂明显比 h94 小、内侧露白更多；h113 把 ownership 叠加在 h94 条款上，反而两头都不占。</figcaption>
</figure>
<figure class="wide">
  <a href="sheet-ownership-head.jpg" target="_blank"><img src="sheet-ownership-head.jpg" alt="ownership 头部"></a>
  <figcaption>头部近景对照。</figcaption>
</figure>

<h2>四、提示词演进（每步换来什么）</h2>
<div class="grid">
{card_html}
</div>

<h2>五、指标说明与口径</h2>
<table>
  <thead><tr><th>指标</th><th>定义</th><th>怎么读</th></tr></thead>
  <tbody>
    <tr><td>头部 CLIP</td><td>头部裁剪（330,0)-(1620,1520）的 CLIP ViT-L/14 余弦，与 tinkle 原画头部的对应值</td><td>底图 0.7009，越高越像；本实验峰值 0.7548</td></tr>
    <tr><td>CLIP-L 风格 Δ</td><td>cos(emb(候选)−emb(底图), emb(tinkle)−emb(底图))</td><td>内容归一的"往 tinkle 方向移动量"，0 = 底图</td></tr>
    <tr><td>DINOv2 Δ</td><td>同一 Δ 口径，换 DINOv2 ViT-S/14 特征</td><td>偏纹理，对整幅画风更敏感</td></tr>
    <tr><td>Gram↑</td><td>ResNet50 layer2/3/4 归一化 Gram 距离相对底图的收敛量</td><td>经典风格统计量，不看内容</td></tr>
    <tr><td>LPIPS</td><td>与底图的感知距离</td><td>越小越保真；本实验 1× 全重绘约 0.21，掩膜版约 0.04</td></tr>
    <tr><td>刘海缝隙</td><td>刘海带内肤色像素占比</td><td>底图 0.117、tinkle 0.000；h41 做到 0.007</td></tr>
  </tbody>
</table>
<p class="dim">口径提醒：CLIP-L/DINOv2 的"全局"分只对整图重绘敏感，掩膜类结果在它上面接近 0——所以本页同时列头部 CLIP 与全图指标，避免单指標误判。</p>

<h2>六、可下载的原始材料</h2>
<ul>
  <li><a href="h3-route-summary.docx">路线归纳报告（docx）</a> · <a href="route-summary.json">路线数据（json）</a></li>
  <li><a href="h3-style-round9-report.docx">第九轮：竖眼型</a> · <a href="h3-style-round10-report.docx">第十轮：相对表述与泛化</a> · <a href="h3-style-round11-report.docx">第十一轮：眼白与高光</a></li>
  <li><a href="lora-style-score.json">四族指标全量（99 组）</a> · <a href="eye-shape-v3.json">眼型指标</a> · <a href="eye-detail-spec.json">眼白/高光结构</a></li>
  <li><a href="style-routing-results.json">结果总档（round1–round12）</a> · <a href="README.md">目录说明</a></li>
</ul>
</main>
<footer>生成时间 {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')} · 本页所有图片均为本地文件，点图可看原尺寸。</footer>
</body>
</html>"""
    out = ROOT / "h3-style-report.html"
    out.write_text(html, encoding="utf-8")
    print("wrote", out.name, out.stat().st_size, "bytes;", len(cards), "cards")


if __name__ == "__main__":
    main()
