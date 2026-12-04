"""Report for the H3-Image editing tests."""
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent

ROWS = [
    ("① 改表情", "e01", "把「手指抵唇」改成睁大眼的惊讶表情，嘴微张", "✓ 达成", "表情到位，但背景与人物的取景比例被重排（H3 的 edits 是整图再生成）"),
    ("② 站姿 → 跑步", "e02", "改成跨步跑动：一腿前一腿后、手臂摆动、裙摆与头发拖出运动感", "✓ 达成", "姿态与动势都成立，身份、服装、配色保持"),
    ("③ 侧面视角（首版）", "e03", "「改成完整侧脸」", "✗ 未达成", "出成四分之三回望，双眼仍可见"),
    ("③b 纯侧面（改写）", "e03b", "「只看到一只眼、远侧眼与脸隐藏、鼻唇下巴形成清晰剪影、耳朵居中」", "✓ 达成", "真侧脸，但构图从全身收到半身"),
    ("④ 单膝蹲 + 剑撑地", "e04", "单膝跪地、双手扶剑柄、剑尖插地、头微低", "✓ 达成", "本轮最好的一张，手脚结构无畸形"),
    ("⑤ 加柱子并攀爬", "e05", "加一根风化石柱，双手抱柱、一脚蹬柱、身体向上伸", "✓ 基本达成", "更接近「抱着柱子」而非「正在向上爬」"),
    ("⑥ 走向远处的门（首版）", "e06", "「走向远处的门」", "✗ 未达成", "人物仍占满画面且正面朝向镜头，只在背景加了个门"),
    ("⑥b 走远（改写）", "e06b", "「背影、人物占画面高度不到五分之一、位于下三分之一、门在上三分之一、中间是大片空地」", "✓ 达成", "背影+小人物+远处大门都成立，但场景从雪庭院换成了雪中门廊"),
    ("⑦ 被冰傀儡袭击", "e07", "冰傀儡从右侧扑来、冰屑飞溅、她转身防御", "✓ 达成", "傀儡材质（半透明蓝冰）与她的小体型对比成立"),
    ("⑧ 被冰傀儡打倒", "e08", "她侧躺在地、一手撑地挡在前、傀儡俯身压上", "✓ 达成", "倒地姿态与遮挡关系都正确，无多肢"),
    ("⑨ 换装（图2 的裙子）", "e09", "把她的服装换成图2 的裙子，图2 只提供服装设计，风格仍按图1", "✓ 达成", "酒红丝绒胸衣+黑边层叠裙+奶油内衬，与参考同配色同结构；猫耳、银发、蓝眼、过膝袜、雪夜背景全部保留；参考图的绿条纹与金属饰件未完全复刻"),
]

FACTS = [
    ("任务数", "9 项主任务 + 2 项改写复跑，共 11 张输出"),
    ("输入", "角色图 1696×2528（正面站姿、猫耳银发少女、蓝白蕾丝裙）；换装另加裙子参考 816×1456"),
    ("模型", "MiniMax-H3-Image（本仓已接的开源权重：W4A8 主模型 + NVFP4 编码器 + FP16 VAE），ComfyUI 隔离实例"),
    ("画布/采样", "1664×2496（2:3，与源图同比例）、euler/simple 6 步、CFG 1.0、denoise 1.0、seed 48126541、输出 PNG"),
    ("单张耗时", "19–33 s（换装因两张参考 32.7 s）"),
    ("提示词结构", "「保持同一角色：脸/瞳色/发色发型/体型/肤色 + 保持图1 的二次元画法与配色」+「只改 X」；换装时明确「图2 只提供服装设计，不要画图2 的人与背景」"),
]

CONCLUSIONS = [
    "**增删物体、改动作、加互动角色是强项**：加剑并改成单膝撑地（④）、加石柱并抱住（⑤）、加冰傀儡袭击（⑦）、打倒倒地（⑧）全部一次成功，手脚结构与遮挡关系都没有崩。",
    "**换装是强项**：图2 只当服装设计表时，酒红丝绒+黑边层叠裙被正确搬过来，同时保住了猫耳银发蓝眼的身份、过膝袜、雪夜背景与整张的二次元画法。参考图里的绿条纹与金属饰件没有完全复刻，属于细节级丢失。",
    "**改镜头视角与人物在画幅里的比例是弱项**：只说「侧面」「走向远处」，H3 会给你四分之三回望和一张仍在画面中央的正面像——它倾向于保持「人物可辨识、占满画面」。",
    "**弱项可以用可判定的视觉条件救回来**：把「侧面」写成「只看到一只眼、远侧脸隐藏、鼻唇下巴成剪影」，把「走远」写成「背影、占画面高度不到 1/5、位于下三分之一、门在上三分之一」，两项立刻达成。这是本次最可操作的结论。",
    "**每次编辑都是整图再生成**，不是像素级局部修改：即使提示词写「保持构图与背景不变」，改表情那一张的背景与取景比例也变了。要锁背景只能走掩膜/局部重绘（但按上一轮的结论，那会把画风也锁住）。",
    "**身份保持很好**：11 张里脸型、瞳色、发色发型、服装主色都没有漂移；只有③b 因为改成半身构图而裁掉了下半身。",
    "**代价**：源图 1696×2528 被统一到 1664×2496；⑦⑧ 这类新增角色的图会把画面填满，构图变紧。要更大的画布可以走 2× 画布（3328×4992），单张约 60–90 s。",
]


def md_table(h, rows):
    out = ["| " + " | ".join(h) + " |", "|" + "|".join(["---"] * len(h)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def add_table(doc, h, rows, size=8.5):
    t = doc.add_table(rows=1, cols=len(h))
    t.style = "Light Grid Accent 1"
    for i, x in enumerate(h):
        t.rows[0].cells[i].text = str(x)
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)


def write_md():
    lines = ["# H3-Image 图像编辑能力测试（2026-11-22）", "",
             "以 `Generated x1-Image December 05, 2025 - 1_46AM.png` 里的猫耳银发少女为主角，逐条测试 H3-Image 的 edits 能力，"
             "最后测试换装（`x1-Firefly 20231228232620.png` 的裙子）。", "",
             "## 一、实验条件", "",
             md_table(["项", "值"], FACTS), "",
             "## 二、逐项结果", "",
             md_table(["任务", "代号", "要求", "判定", "备注"], ROWS), "",
             "## 三、结论", ""] + [f"{i+1}. {c}" for i, c in enumerate(CONCLUSIONS)] + [""]
    lines += ["## 四、图", "",
              "`sheet-edits-all.jpg`（11 张总览）· `sheet-edits-dress.jpg`（换装三联：角色源图 / 裙子参考 / 结果）", ""]
    lines += ["## 五、复现", "", "```bash",
              "# 远端 8191 隔离实例（脚本与输入已在 runtime/input）",
              "/root/h3-image-venv/bin/python -u h3-edits-run.py e01-expression e02-running e03-profile \\",
              "  e04-kneel-sword e05-climb-pillar e06-walk-door e07-golem-attack e08-knocked-down e09-dress-swap \\",
              "  e03b-profile-strict e06b-walk-away",
              "```", ""]
    (ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote README.md")


def write_docx():
    d = Document()
    d.styles["Normal"].font.name = "Microsoft YaHei"
    d.styles["Normal"].font.size = Pt(10)
    d.add_heading("H3-Image 图像编辑能力测试（2026-11-22）", level=0).alignment = WD_ALIGN_PARAGRAPH.LEFT
    d.add_paragraph("以猫耳银发少女为主角（源图 Generated x1-Image December 05 2025），逐条测试 H3-Image 的编辑能力，"
                    "最后用另一张图的裙子做换装。")
    d.add_heading("一、实验条件", level=1)
    add_table(d, ["项", "值"], FACTS)
    d.add_heading("二、逐项结果", level=1)
    add_table(d, ["任务", "代号", "要求", "判定", "备注"], ROWS)
    d.add_picture(str(ROOT / "sheet-edits-all.jpg"), width=Cm(15.5))
    d.add_paragraph("图 1  源图 + 八项编辑 + 两项改写复跑。")
    d.add_picture(str(ROOT / "sheet-edits-dress.jpg"), width=Cm(14.0))
    d.add_paragraph("图 2  换装三联：角色源图 / 裙子参考 / 结果。")
    d.add_heading("三、结论", level=1)
    for c in CONCLUSIONS:
        d.add_paragraph(c.replace("**", ""), style="List Bullet")
    out = ROOT / "h3-edits-report.docx"
    d.save(out)
    print("wrote", out.name, out.stat().st_size)


if __name__ == "__main__":
    write_md()
    write_docx()
