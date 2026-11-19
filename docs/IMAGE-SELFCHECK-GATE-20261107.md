# 出图后自检闸门（Image Self-Check Gate）

2026-11-07 建立。**以后每批图跑完，先过这道闸门再交付。**

目的很简单：把这两周踩过的坑全部编成可机检的规则，跑完图先让 VLM 看一遍，明显问题当场判出来，按严重级决定「重跑 / edit 修 / 直接收」。不再靠人一张张盯。

---

## 一、入口

```bash
# 单张
python tools/image_selfcheck_gate.py --image <png/jpg> --spec <spec.json>

# 批量（推荐）
python tools/image_selfcheck_gate.py --batch <manifest.json> --votes 2

# 只生成 spec 不检查（先 dry 一遍 prompt）
python tools/image_selfcheck_gate.py --image X --spec Y --dry-run   # 未实现，见下
```

- **通道**：`aigc2d` / **`gemini-2.5-flash`**（视觉，JSON 输出稳、8–15 秒/次）
  > `gemini-3-pro-preview` 也能用但输出带思考段落，解析麻烦；`gemini-3-pro-image-preview` 会直接 CONTENT_BLOCKED。
- **多次投票**：`--votes N`（默认 2）。同一图问 N 次，**严格多数**才采纳（2 轮→2 票，3 轮→2 票）。这是为了压 VLM 抖动。
- **产物**：`selfcheck/selfcheck-<image>.json`（单张）+ `selfcheck/selfcheck-summary.json`（批量）。

---

## 二、规则表

| code | 项目 | 严重级 | 动作 | 说明 |
|---|---|---|---|---|
| **A1** | 人数 | hard | regen | 画面人数与设定不符（多画/少画） |
| **A2** | 发型结构 | hard | regen | 如双马尾画成单马尾 |
| **A3** | 发色 | soft | edit | 如柠檬金画成银灰 |
| **A4** | 瞳色 | soft | edit | 如应红瞳画成蓝瞳 |
| **A5** | 服装结构 | hard | regen | 上下装类型/长度/开衩/配件不对 |
| **A6** | 道具归属 | hard | regen | 拿了别人的招牌道具（乌噜抱面包篮） |
| **A7** | 多人比例 | soft | edit | 身高/头身比差太多 |
| **B1** | 全身入镜 | **soft** | edit | 脚或鞋被裁 / 被裙摆遮住（**判得不准，见第四节**） |
| **B2** | 构图偏离 | soft | edit | 该全身画成半身/特写 |
| **B3** | 朝向 | soft | edit | 该露脸却全是侧背 |
| **B4** | 主体大小 | warn | accept | 主体过小/过大但可用 |
| **C1** | 手指数 | hard | regen | 多指/缺指 |
| **C2** | 手成蹼 | hard | regen | 手指粘成一片 |
| **C3** | 腿脚关节 | hard | regen | 两腿并成一只脚、踝无折角 |
| **C4** | 六趾 | soft | edit | 趾数不对 |
| **C5** | 握持 | soft | edit | 武器穿手/悬空 |
| **C6** | 细节级 | warn | accept | 手指偏细长、鞋跟被遮一角 |
| **D1** | 文字 | hard | regen | 画面里有字/数字/水印/签名 |
| **D2** | 参考图排版 | hard | regen | 多宫格、方向标注、纯白三视图底被抄进来 |
| **D3** | 边框 | soft | edit | 边框/多框/画中画 |
| **E1** | 场景元素 | soft | edit | 指定怪物/道具没出现 |
| **E2** | 怪物形态 | soft | edit | 木乃伊画成骷髅獠牙 |
| **E3** | 怪物数量 | warn | accept | 过多/过少但不影响主体 |
| **F1** | 画风迁移 | soft | edit | 脸型/眼睛偏离参考 |
| **F2** | 脸偏幼 | warn | accept | tinkle 参考图固有，不算缺陷 |

**动作含义**：`regen` = 带修正提示词整张重画；`edit` = 走 Gemini edit 通道局部改；`accept` = 收下并记录。

---

## 三、spec 怎么写

```json
{
  "name": "crossgate-desert-ruins-02",
  "orientation": "16:9 horizontal wallpaper",
  "must_show_full_body": true,
  "must_show_faces": true,
  "characters": [
    {
      "key": "green_buns_girl",
      "name": "Lei",
      "hair": "vivid green",
      "hair_style": "two big bun covers with red-and-white ball ornaments and gold bell tassels, plus two short side tails",
      "eyes": "dark brown",
      "outfit": "sleeveless red stand-collar cheongsam top with gold-green phoenix embroidery, wide cream sash with purple bead, long red cheongsam panel slit high at both hips",
      "props_ok": "curved broadsword, or a torch during exploration; nothing else"
    }
  ],
  "scene": "buried desert temple corridor, massive columns, sand, braziers",
  "monsters": "white bandaged mummies with glowing red eyes; small vivid-green bats"
}
```

**三条写 spec 的硬要求**（吃过亏）：

1. **用外观当 key，不要靠 left/right 判人** —— VLM 会把左右搞反，进而报"道具互换"的假警。闸门 prompt 里已写死「identify by appearance, not by screen position，左右互换不算缺陷」。
2. **`props_ok` 给允许集合，不要只写一个** —— 探索场景拿火把是合理的，只写 `spear` 会误报 A6。
3. **`hair` 要写排除项** —— 例如梅古写 `lemon blonde — warm yellow, definitely not silver or grey`，否则 A3 看不出来。

---

## 四、实测可靠性（这轮用沙漠遗迹 3 张验的）

| 检查项 | 可靠性 | 实测情况 |
|---|---|---|
| A1 人数 | ✅ 稳 | 三轮全部正确报 2 |
| A2 发型结构 | ✅ 稳 | 准确描述"两个丸子+两条侧马尾" |
| A3/A4 发色/瞳色 | ✅ 稳 | 准确报 `vivid green / lemon blonde / dark brown / amber` |
| A5 服装结构 | ✅ 稳 | 能看出旗袍摆、腰封、开衩 |
| **B1 脚是否被裁** | ⚠️ **不准** | 同一张图两轮 [False, True] 平票；加了"鞋完整可见+脚下有地面"双字段后，01（真被裙摆遮住）反而被放过。**结论：B1 只作提示，最终人眼看** |
| D1 文字 | ✅ 稳 | 三轮都报 false |
| D2 参考图排版 | ✅ 稳 | 未被误报 |

**B1 已经降级为 soft**（原 hard），触发时不自动重跑，只标出来等人工确认。

---

## 五、已修掉的两个闸门自身 bug

1. **多数票阈值算错**：`need = (len(rounds)+1)//2` → 2 轮时只需要 1 票就算采纳，导致单轮误报直接判死。改成 `len(rounds)//2 + 1`（严格多数）。
2. **平票一刀切判失败**：`full_body` 用 `sum*2 > len` 时 1:1 平票判 False → 误杀。改成 `>=`（平票按通过，宁放过不误杀）。

---

## 六、接到出图脚本里

在跑图的循环末尾加一段：

```python
from tools.image_selfcheck_gate import check_one

GATE_SPEC = {...}                     # 该批的 spec
r = check_one(saved_path, GATE_SPEC, out_dir, votes=2)
if r["verdict"] == "hard":
    # 带问题清单重跑一次（把 r["problems"] 里的 detail 拼进 prompt 的负面段）
    regenerate_with_fix(saved_path, r["problems"])
elif r["verdict"] == "soft":
    # 走 gemini edit，把 detail 转成"只改这一处"的指令
    edit_with_fix(saved_path, r["problems"])
else:
    accept(saved_path)
```

跑完在 batch 汇总里输出 `selfcheck-summary.json`，每张的 `verdict / action / problems` 一目了然。

---

## 七、跑完的判定口径

- **hard**：至少一项 hard → **必须重画**，不许带着硬伤交付
- **soft**：无 hard 但有 soft → **edit 修一轮**，修完再过一次闸门（最多 2 轮）
- **pass**：只有 warn 或无问题 → 收
- **unknown**：VLM 调用失败 → 标 `manual`，人眼看

---

## 八、已知局限（写在这里免得下次又踩）

1. **B1 不可靠**：VLM 分不清"鞋贴边"和"鞋被裁"，也看不出"脚被裙摆遮住"。这条只能人眼定。
2. **左右位置**：VLM 经常把左右搞反，spec 里必须按外观标识。
3. **tinkle 脸偏幼**：这是参考图固有属性，F2 固定 accept，不参与判定。
4. **单次调用有抖动**：同一图两次结论可能相反，所以默认 2 票、必要时 3 票。
5. **`gemini-3-pro-image-preview` 不能当复核模型**：会被上游以 safety policy 直接 400。
