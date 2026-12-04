"""Contact sheets for the H3 editing tests."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 17)

ORDER = [
    ("源图", "h3edit-source.png"),
    ("① 改表情", "h3edit-e01_expression.png"),
    ("② 站姿 → 跑步", "h3edit-e02_running.png"),
    ("③ 侧面视角", "h3edit-e03_profile.png"),
    ("④ 单膝蹲＋剑撑地", "h3edit-e04_kneel_sword.png"),
    ("⑤ 加柱子并攀爬", "h3edit-e05_climb_pillar.png"),
    ("⑥ 走向远处的门", "h3edit-e06_walk_door.png"),
    ("⑦ 被冰傀儡袭击", "h3edit-e07_golem_attack.png"),
    ("⑧ 被冰傀儡打倒", "h3edit-e08_knocked_down.png"),
    ("③b 纯侧面（改写）", "h3edit-e03b_profile_strict.png"),
    ("⑥b 走远（改写）", "h3edit-e06b_walk_away.png"),
]


def tile(path, w):
    with Image.open(path) as im:
        im = im.convert("RGB")
        h = round(im.height * w / im.width)
        return im.resize((w, h), Image.LANCZOS)


def grid(out, items, cols, w):
    tiles = [(label, tile(ROOT / name, w)) for label, name in items]
    rows = (len(tiles) + cols - 1) // cols
    th = max(t.height for _, t in tiles) + 28
    canvas = Image.new("RGB", (cols * (w + 10) + 10, rows * (th + 10) + 10), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    for i, (label, t) in enumerate(tiles):
        r, c = divmod(i, cols)
        x, y = 10 + c * (w + 10), 10 + r * (th + 10)
        canvas.paste(t, (x, y + 26))
        draw.text((x + 2, y + 4), label, fill=(10, 10, 10), font=FONT)
    canvas.save(ROOT / out, quality=93)
    print("wrote", out, canvas.size)


grid("sheet-edits-1.jpg", ORDER[:5], 5, 300)
grid("sheet-edits-2.jpg", [ORDER[0]] + ORDER[6:], 5, 300)
grid("sheet-edits-all.jpg", ORDER, 5, 300)

# dress swap: source / dress ref / result
DRESS = Path(r"D:\workspace\2023works\x1-Firefly 20231228232620.png")
items = [("角色源图", ROOT / "h3edit-source.png"), ("裙子参考", DRESS), ("换装结果", ROOT / "h3edit-e09_dress_swap.png")]
tiles = [(l, tile(p, 360)) for l, p in items]
th = max(t.height for _, t in tiles) + 28
canvas = Image.new("RGB", (3 * 370 + 10, th + 10), (250, 250, 250))
draw = ImageDraw.Draw(canvas)
for i, (label, t) in enumerate(tiles):
    x = 10 + i * 370
    canvas.paste(t, (x, 36))
    draw.text((x + 2, 8), label, fill=(10, 10, 10), font=FONT)
canvas.save(ROOT / "sheet-edits-dress.jpg", quality=93)
print("wrote sheet-edits-dress.jpg", canvas.size)
