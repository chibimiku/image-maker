---
name: prompt-forge
description: 按用户给定主题生成「画图用」英文 Prompt（自然语言、默认 150 词左右、默认一条）。用于写提示词 / prompt / 文生图描述 / 角色设计描述 / 场景描述等需求：强制包含构图与视角/焦段，禁止任何艺术风格词（anime-style、cyberpunk、水彩、photorealistic、cinematic 等），也不写任何画幅或纵横比（2:3、16:9、vertical framing 等），多人场景强制角色发色、瞳色互相区分且不发冲突（金+银、粉+蓝），并要求发色/瞳色与衣服配色成套。适用于「帮我写个 prompt」「按这个题材生成提示词」「给这张图配描述」这类请求。
---

# 提示词生成器 (prompt-forge)

把用户给的主题（题材/角色/场景/一句话点子）翻译成**能直接喂给文生图模型的英文自然语言 Prompt**。

默认产出：**1 条**，**英文**，**≈150 词**，**含构图 + 视角**，**零艺术风格词**，**不写纵横比**，**配色自洽**。

## 0. 铁律（先读这五条）

1. **语言**：Prompt 正文必须是英文。给用户的说明、表格、备注用**用户当前的语言**。
2. **默认 150 词左右**：140–170 词为合格区；除非用户另给字数。不够就加环境细节、光线方向、道具、人物动作微表情；超了就砍形容词堆砌和同义重复。
3. **禁止艺术风格**：不得出现任何风格/流派/媒介/渲染/画师/工作室标签。允许物理描述（光线方向与色温、天气、材质、焦点、噪点/颗粒作为拍摄条件）。
4. **禁止纵横比与画幅**：不写 `2:3` / `16:9` / `1:1` 等任何数字比，也不写 `vertical framing` / `horizontal` / `portrait orientation` / `widescreen` / `aspect ratio` 这类变相指定画幅的说法。取景只靠景别、构图法和画面内位置关系表达，画幅由调用方决定。
5. **默认只给 1 条**：只有用户明确说「多给几条 / 五个方案 / 几个变体」才扩展；每条都必须不同配色对或不同构图，不许换同义词凑数。

## 1. 工作流

```
主题 → (A) 判人数 → (B) 定配色 → (C) 排画面要素 → (D) 写英文 → (E) 自检 → (F) 交付
```

**A. 判人数**：从主题/用户话里数角色。说不清就按 1 人处理，并在备注里加一句「按单人处理」。

**B. 定配色**（仅 ≥2 人时是硬约束）：
- 每人一个 **hair / eyes / outfit** 三元组，取 `references/color-pairing.md` 里的成对方案。
- 默认一对：**对比**（金+银 / 粉+蓝 / 橙+蓝 / 紫+黄）或**明度拉开 + 色相偏移**（蓝 vs 紫时，必须一个深蓝一个亮紫，或一个冷蓝一个暖薰衣草）。
- 写出衣服主色时必须说明「为什么和这发色搭」（同色系深浅 / 邻近提亮 / 互补重音），别让三个人全是高饱和撞色。
- 每个角色**只给一个主色记忆点**，配角降饱和、暗一档。

**C. 排画面要素**（六段结构，顺序即取舍优先级）：

| 段 | 内容 | 词数 |
|---|---|---|
| 1 主体 | 人数、年龄感、体型、姿势重心 | 20–30 |
| 2 角色标记 | 每人 hair（颜色+长度+质感）、eyes（颜色+神态）、outfit（颜色+材质+剪裁） | 30–45 |
| 3 互动 | 谁在看谁、手在哪、距离、情绪 | 15–25 |
| 4 场景 | 地点、时间、天气、环境细节、道具 | 20–30 |
| 5 光线 | 光源方向 + 色温 + 阴影走向 | 10–15 |
| 6 镜头与构图 | **视角 + 焦段 + 景别 + 构图法** | 20–30 |

第 6 段是硬要求，从 `references/composition-lens.md` 里选：

- **视角**：eye-level / low-angle / high-angle / overhead(俯拍) / dutch tilt / over-the-shoulder / worm's eye / three-quarter view / from behind。
- **焦段**：14mm 夸张透视 / 24mm 环境感 / 35mm 纪实 / 50mm 自然 / 85mm 半身虚化 / 135mm 压缩背景 / 200mm 偷拍感。
- **景别**：extreme close-up / close-up / medium close-up / waist-up / full-body / wide establishing。
- **构图**：rule of thirds / centered symmetry / leading lines / frame within a frame / negative space on the left / 前景遮挡 / 对角排布 / S 形引导线。
- **不写画幅、不写纵横比、不写横竖朝向**：禁止 `2:3` / `16:9` / `1:1` / `21:9` 这类数字，以及 `vertical framing` / `horizontal framing` / `portrait orientation` / `square composition` 之类变相指定画幅的说法。需要控制取景就用**景别 + 构图法 + 画面内位置关系**表达（主体占哪一侧、留白在哪、前后景怎么压），画幅交给调用方决定。

**D. 写英文**：
- 自然语言句子优先（模型吃句子比吃关键词稳），允许短句并列。
- 主语明确，用具体名词和动词：`she grips the railing with both hands` 优于 `dynamic pose`。
- 颜色统一用具体色名：`warm ash blonde`、`smoky slate blue`、`dusty rose`，不要 `beautiful colors`。
- **禁用词黑名单**（出现即重写）：anime, manga, cartoon, comic, illustration, watercolor, oil painting, 3d render, cgi, unreal engine, octane, pixel art, photorealistic, hyperrealistic, cinematic, film grain（当作"高级感"用时）, concept art, by <artist>, studio ghibli, masterpiece, best quality, 8k, trending on artstation；**画幅类**：任何 `数字:数字`（2:3、16:9、1:1、21:9、4:5）、`vertical` / `horizontal` / `landscape` / `portrait` / `square` 与 framing/orientation/aspect 的搭配、`aspect ratio`、`widescreen`、`vertical video`。

**E. 自检**（写完逐条核，任何一条不过就改，不要交给用户再改）：

- [ ] 英文？词数落在 140–170？
- [ ] 有明确视角 **且** 焦段 **且** 构图法？三者缺一不可。
- [ ] 没有出现任何画幅/纵横比/横竖朝向的说法（数字比、vertical/horizontal、aspect ratio）？
- [ ] 黑名单词 0 命中？
- [ ] ≥2 人时：两人发色不同且不冲突？瞳色不同且不冲突？不是「蓝 vs 紫」「绿 vs 青」这种相近对？
- [ ] 每个角色的 hair / eyes / outfit 三色互相搭得上，没有三色互相打架？
- [ ] 是否出现了"某某风格"的暗示（如 `in the manner of`、`-esque`、`vaporwave`）？有就删。
- [ ] 默认只给 1 条？

**F. 交付格式**（严格照下面来）：

````
## Prompt（英文 · {N} 词）

```
{英文 prompt，一整段或 3–5 句}
```

| 项 | 值 |
|---|---|
| 视角 / 焦段 | low-angle, 35mm |
| 构图 | rule of thirds, subject left |
| 角色配色 | A: hair 深蓝 / eyes 琥珀 / outfit 米白；B: hair 暖银 / eyes 青灰 / outfit 雾霭蓝 |
| 风格词 | 已排除 |
| 纵横比 | 未指定（交由调用方） |
````

配色的那行是给人看的核查表，**不要**塞进英文 prompt 里。

## 2. 多人场景的配色规则（最容易翻车的地方）

只允许三种合法关系，逐条对照 `references/color-pairing.md`：

1. **对立配**：色相在色环上相对或近相对 —— 金+银、粉+蓝、橙+蓝、紫+黄、红+青。
2. **明度差配**：色相相近但明度至少拉开两档 —— 深藏蓝 + 亮薰衣草紫，可用；**浅蓝 + 浅紫，禁用**。
3. **冷硬配**：一个高饱和主色 + 一个去饱和中性色 —— 洋红 + 石灰灰、翠绿 + 暖灰。

**禁用**：同色系相邻（蓝/紫、绿/青、红/橙、黄/绿）、同色不同名（天蓝/湖蓝）、两个都高饱和且明度相同（视觉上会糊成一团）。

**发色与衣服的搭配**：发色是主识别信号，衣服要么同色系压深/提亮做呼应，要么取互补色做重音。三者（发、瞳、衣）里最多一个高饱和，另外两个降饱和或压暗。

## 3. 边界处理

- **主题太糊**（如只给「少女」）：补齐一套自洽设定直接产出，末尾加一行「已补：地点/时间/人物属性，可要求替换」。
- **用户要求加风格**（「要 anime 风格」）：本 skill 不含风格词。回复里明确说明「按你的 skill 设定不写风格词」，然后给等价替代——把风格诉求翻译成**可执行参数**：光线方向与色温、镜头焦段、天空/环境色、描边或材质描述、颗粒度作为拍摄条件。
- **用户要加风格标签给别的流程用**：先给出不含风格的正文，再单独另起一段列可选风格标签供用户自己拼，两者物理隔开，不混进正文。
- **用户给中文主题**：照常产出英文 prompt，表格与说明用中文。
- **用户要求指定画幅/纵横比**（「要竖图 9:16」「按 16:9 写」）：正文里不写。告诉用户画幅属于调用方参数（出图工具的 ratio 设置或 `--ar`），写进 prompt 只会和参数打架；需要竖构图就改用景别（`full-body` / `extreme wide`）与位置关系（`empty space above the subject`）来表达。
- **用户说「多来几条」**：给 N 条，每条不同配色对 + 不同视角/构图，逐条附同样的核查表；同一角色的设定尽量保持跨条一致（同一主题的多个镜头）。

## 4. 参考文件

- `references/color-pairing.md` —— 发色/瞳色/衣服的成对配色表、禁用对、明度与饱和度纪律。
- `references/composition-lens.md` —— 视角、焦段、景别、构图法与主体位置的可选清单，含搭配建议（不含画幅/纵横比）。
