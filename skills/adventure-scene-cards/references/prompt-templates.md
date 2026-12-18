# 提示词模板与修法

## 组成（固定顺序）

`附件角色与职责 → 角色可见锚点 → 场景/动作 → 怪物与状态 → 构图/镜头 → 画风/渲染 → 负面约束`

`plan_adventure.py` 已按此拼装：

1. **头部**：`Image 1 is the character reference sheet for {label}. Use Image 1 ONLY for her identity ... do not copy the sheet layout, poses, number of figures, or plain background.`
   有 `style` 时追加：`The following images are style references only: use them for line quality, ... do not copy the style-reference character's face, hair, clothing, or pose.`
2. **状态标题**：探索 / 遭遇 / 被击败。
3. **Scene**：场景总描写（英文、具体可见物件与光源）。
4. **Monster**（遭遇/被击败）：怪物描写。
5. **角色块**：`{desc}. {eye_lock} {动作/状态}`。
6. **构图句**：`framing`，默认：
   - explore：`She is alone, fully visible in the middle ground, with the environment receding into darkness behind her. Dramatic atmospheric lighting from the scene's own light sources, deep shadows, rich jewel-tone colours.`
   - encounter：`Dynamic confrontation composition: the character and the monster both clearly in frame, the monster looming from one side or above, camera slightly low, dramatic backlighting and rim light, dust and debris in the air.`
   - defeat：`Dramatic defeat composition: the character is down or held in the foreground, the monster dominant above or around her, low camera angle, tense chiaroscuro lighting, torn fabric and small wounds visible.`
7. **尾部**：`Vertical 2:3 dark-fantasy storytelling card illustration, one coherent scene with one character. ... No text, no watermark, no border, no frame, no collage, no extra characters.`

## 角色块写法

```text
id:        qingjia_knight
label:     the adult elf knight
desc:      the adult elf knight with long golden blonde hair, bright blue eyes, pointed elf ears and fair skin,
           wearing a thin silver circlet crown, ... exact outfit ...
eye_lock:  Her eyes are bright blue.
weapon:    her slender silver longsword
damage:    Her teal armor is scratched and smeared with grime, her translucent train torn, ...
```

- 服装以**当前锚图**为准逐件写：颜色、结构、花纹、鞋子。不要只写“华丽裙子”。
- 固定侧别/不可镜像的饰物（左侧花饰、左颊疤、左手法杖）要明写 `on her own left / in her left hand`。
- **每张卡都写死发色/瞳色/服装主色**，否则画风参考图会把人染色带偏。
- 有两套以上服装时，spec 里为本次选一套，并说明取哪张参考图；不要把三视图里的默认服装当成所有场景的服装。
- 被击败状态的 `damage` 要保留角色辨认度（别把服装/发色改到认不出），除非用户明确要更重口。

## 怪物与状态

- 每场景 2–3 种；每种怪物写清**可见外形**（体型、材质、眼睛/牙/肢/发光等），不要只写名字。
- `encounter`：怪物出现/逼近 + 角色举武器/后撤/注视；保持张力，画面同时出现角色与本怪物。
- `defeat`：姿态明确（倒地/被压/被缠/被钳制），武器脱手或失效，服装有 `damage`、有轻伤；不要把角色画成毫无关联的另一套衣服。
- 探索：每个角色一条独特动作（与性格/道具相关），并让场景光源参与构图。
- 可用的占位符：`{weapon}`、`{damage}`（脚本用字符串替换，不会当 format 解析）。
- `aftermath`（可选状态，BAD ENDING 后日谈）：只有写了 `aftermath` 文本的怪物才会多生成 1 张（同怪物目录，prefix `aftermath`）。适合画「被拘束、囚犯化、苗床化之后」的静置场面；写清拘束方式（粘液/虫丝/肢体）、头部低垂、眼神与姿态。
- `aftermath_corner`（可选状态，墙角坐姿囚禁）：同样只在写了文本的怪物上生成 1 张（prefix `aftermath_corner`）。适合「被关在洞窟角落、抱膝坐着、背靠石壁、低头像囚犯」的静置场面。

## 常见问题与修法（改 spec 对应句后重跑该张）

| 症状 | 修法 |
|---|---|
| 角色被画成画风参考角色/发色瞳色跑偏 | 强化 `eye_lock` 与 `desc`；头图职责句更明确；必要时换一个更中性的画风参考/降低风格权重 |
| 出现多个人物/拼板 | 尾句加 `one coherent scene with one single character, no collage`；头部强调不要复制参考图人数；减少“参考图”数量和描述 |
| 角色服装缺件/串件 | 把缺件写成具体英文结构句（颜色+材质+位置）；参考图换为包含该服装的锚图；加 `do not replace or invent outfit parts` |
| 场景不对（变成了另一种地方） | 场景描述只保留可见物件+光色；把关键词放在段落开头；避免与画风参考背景冲突 |
| 怪物太弱/看不清 | 怪物描述放到 Scene 后独立段落，写体型对比（looming over her / taller than her）；构图句强调 both in frame |
| 探索/遭遇/被击败区分不明显 | 检查标题/姿态/构图是否明确；`encounter` 必须“双方在画面中”，`defeat` 必须“角色倒地/被制、怪物主导” |
| 出现文字/水印/边框 | 尾句保持 `No text, no watermark, no border, no frame, no collage`；不要放产品参考图/带字图当内容参考 |
| 手/翅膀/法杖结构崩 | 简化该卡姿态描述（少用“双手交叠”等复杂动作）；重跑单张；必要时以通过的上一版图作为编辑底图做定点修（仍保持单角色单画面） |

## 画风与通道备注

- Nano Banana 3：`tools/nano_banana_gen.py --plan ...`，plan 里 `style` 预设名、`images` 是内容参考，画风参考由工具的 `--style`/plan 自动追加。
- 角色锚图和画风参考图要**分别编号并说明用途**（脚本头部已做）；不要把画风参考的角色当主角。
- 头部只描述图片职责；正文才是身份、场景、动作、构图的唯一依据。
