# Cross Gate 八角色 · 横向三视图任务指引（给 codex 执行）

> **2026-11-07 用户确认后的执行修订（优先于下方旧模板）**：用户授权加工、筛选、修订素材；成品采用现代游戏/动画人设比例，约 6.5–7 头身，不保留游戏 Q 版比例。每角一张匹配的原版造型图负责正面细节，另一张去文字八方向 sprite 拼图仅负责侧背结构、色块与配件位置。严格正交平视、正/右侧/背、空手、同尺度、白底无字。使用项目已有 `generate_image_aigc2d_gpt`，显式 `n=1, return_metadata=True`，自动重试为 0。首轮八角各一次，每角最多两次本地执行尝试，失败和重发留账；若沙箱拒绝连接须记为本地传输失败，不当作模型响应。八方向资料不能决定高清不可见细节，不明确处采用保守且三视图一致的补全。同图生成也必须目检比例和细节一致性。
>
> 冻结输入与修订后的完整英文描述：`data/test-result/20261107/crossgate-turnaround/prepared-inputs.json`；可复跑脚本同目录 `run_turnaround.py --dry-run|--only <slug>`。旧 4.2 角色段不再直接使用。校正包括：绫女浅黄后脑蝴蝶结、萌子蓝背心裙/白衬衫/棕靴、乌噜白色红边宽袖衣/绿色前襟/棕靴；葛蕾丝选原始银金发绿短衣图，排除蓝发持剑错配与现代妖精改版；阿咪排除混入的梅古图；莎拉选旧版白头巾/白围裙蓝裙图，排除现代束胸改版。梅古采用用户原始图，保留金属护甲与白色分片长外衣结构。

> 写于 2026-11-07。这是**任务书**，不是结果。执行者读完本文即可动手，不需要再问。
> 目标：用 **gpt-image 通道**，以每个角色已导出的八方向 sprite 为参考图，**一次请求生成一张图，图内横向并排「正面 / 侧面 / 背面」三个视图**。
> 一次出三视图（而不是分三次）的唯一目的是：**同一张画布内三个视图天然共享同一套比例、配色与细节，角色一致性最好**。

---

## 0. 死规矩（先看这段）

1. **一次请求 = 一个角色 = 一张图**，图里必须正好 **3 个身影**（正面、侧面、背面），横向排列。
2. **不要分三次各画一个视图**，也不要把三个视图拆成三张图。必须在同一张画布上一次生成。
3. **参考图只借角色造型与配色**，严禁让模型把参考图的排版（八宫格、方向标注、文字、深色底）抄进成品。
4. **成品图里不能有任何文字**（不要角色名、不要 Front/Side/Back 标注、不要水印）。
5. 8 个角色各跑一次，**共 8 次图片请求**。每条请求 `retry_limit = 0`（只发一次，模型侧不要自动重试，由脚本显式决定要不要重发）。
6. 不改动任何生产代码、配置、画风库，不 commit，不重启 app。

---

## 1. 输入素材（已就绪，直接用）

根目录：`D:\code\image-maker\data\20261107\crossgate-characters\34-named-refs\`

| # | 目录 | 角色 | 中文 / 日文 / 英文 | anime id | 参考图 |
|---|---|---|---|---|---|
| 01 | `01-meg/` | 梅古（美古） | メグ / Meg | 105329 | `eightdirs-named.png` |
| 02 | `02-lei/` | 丽（小媚） | レイ / Lei | 105353 | 同上 |
| 03 | `03-ayame/` | 绫女（凌女） | アヤメ / Ayame | 106275 | 同上 |
| 04 | `04-moe/` | 萌子 | モエ / Moe | 105280 | 同上 |
| 05 | `05-grace/` | 葛蕾丝（女精灵） | グレイス / Grace | 106375 | 同上 |
| 06 | `06-ami/` | 阿咪（女战士） | アミ / Ami | 105303 | 同上 |
| 07 | `07-sara/` | 莎拉（面包房少女） | セーラ / Sara | 106250 | 同上 |
| 08 | `08-uru/` | 乌噜（乌鲁） | ウル / Uru | 105253 | 同上 |

每个目录里还有：
- `dir0.png` … `dir7.png`：单方向透明底 sprite（`dir4`＝正面、`dir0`＝背面、`dir2`＝右侧、`dir6`＝左侧、1/3/5/7＝四个斜角）
- `card.md`：该角色的名字与外观说明

**附件选哪个**：默认用 `eightdirs-named.png`（八方向 + 名字在一张图上，信息最全）。如果模型把它的排版/文字抄进成品，改传 `dir4.png` + `dir0.png` + `dir2.png` 三张单方向图（GPT 通道 `image[]` 最多 16 张）。

---

## 2. 接口与参数（照抄，别自己发挥）

调用项目已有的 GPT 通道函数：

```python
from modules.others.api_backend import generate_image_aigc2d_gpt
```

| 项 | 值 | 说明 |
|---|---|---|
| 通道 | `aigc-2d-gpt`（默认） | `api_type` 不传即可，函数默认就是这个 |
| 模型 | `gpt-image-2.6-sunburst` | 走 `config["model"]`，也可显式 `model="gpt-image-2.6-sunburst"` |
| 尺寸 | **`size="1536x1024"`** | GPT 只有 3 档：`1024x1024` / `1536x1024`（横）/ `1024x1536`（竖）。三视图必须选**横**这档 |
| 画质 | `quality="max"` | 2.6 系列支持 max（`supports_max_quality()`） |
| 请求方式 | 带图 → 自动走 `POST /v1/images/edits`（multipart `image[]`） | 不要自己拼 generations 请求 |
| 超时 | `timeout=600`（配置默认） | 单张 max 画质常见 2–5 分钟 |
| 重试 | `IMAGE_MAKER_IMAGE_MAX_RETRIES=0` | 环境变量置 0，禁掉模型侧自动重试 |
| 张数 | `n=1` | 一次一张，8 个角色 = 8 张 |

调用骨架：

```python
paths = generate_image_aigc2d_gpt(
    prompt=PROMPT,
    image_paths=[str(ref_png)],
    model="gpt-image-2.6-sunburst",
    size="1536x1024",
    quality="max",
    mode="edit",              # 带参考图，显式走 edits
    save_sub_dir="crossgate-turnaround",
    file_prefix=f"{order:02d}-{slug}",
    config_path=None,         # 用默认 conf/config.json
)
```

> `save_sub_dir` 会把产物落到 `data/<今天>/<save_sub_dir>/`；文件前缀带序号与 slug，方便回查。

---

## 3. 输出规范

```
data/<YYYYMMDD>/crossgate-turnaround/
├─ 01-meg_<HHMMSS>-<hex>.jpg        ← 梅古 三视图
├─ 02-lei_<HHMMSS>-<hex>.jpg
├─ ...
├─ 08-uru_<HHMMSS>-<hex>.jpg
└─ manifest.json                     ← 每张的 slug / 角色名 / anime id / prompt / 尺寸 / 用时 / 原始响应路径
```

证据（必须留）：

```
data/test-result/<YYYYMMDD>/crossgate-turnaround/
├─ README.md            这次跑了什么、结果如何、已知偏差
├─ prompts/<slug>.txt   8 条 prompt 原文（逐字，便于复跑）
├─ refs/                实际传给接口的参考图（软链或副本，证明用的哪张）
├─ finals.json          最终 8 张的路径 / 尺寸 / sha256
├─ contact-sheet.jpg    8 张拼一张总览
└─ run-console.log      完整控制台
```

---

## 4. Prompt 模板

### 4.1 公共段（每条都要带）

英文，按项目 `/prompt-forge` 口径：自然语言、不写画幅比例、不写艺术风格词（不要 anime style / cel shaded / watercolor / cyberpunk 这类）。

```
Three full-body views of one single character, arranged left to right on one plain white canvas: a front view, a side profile facing right, and a back view. All three figures stand straight, arms relaxed at the sides, feet resting on one shared horizontal ground line, at identical scale and identical height, with even spacing and no overlap.

Keep the exact hairstyle, hair color, costume cut, accessories, and color scheme of the character shown in the attached reference sheet. Ignore the reference sheet's grid layout, direction labels, caption text and dark background — take only the character design.

Flat even lighting, no cast shadow, no background scenery or props, clean closed outlines, crisp edges, matte finish. Identical proportions across the three views so they can be used as a modeling turnaround sheet. Exactly three figures, nothing else in frame. No text, no letters, no numbers, no watermark, no border.
```

### 4.2 每角色的角色段（插在公共段第 2 段位置，或紧接其后）

> 写法：把该角色的外观写死，避免模型自由发挥。

| slug | 角色段（英文） |
|---|---|
| `01-meg` | `A young woman with a short ash-blonde bob, pale skin, half-lidded sharp eyes; wearing a long open white coat with a deep crimson lining, a fitted dark bodice underneath, a narrow belt, and knee-high white boots.` |
| `02-lei` | `A petite young woman with vivid green hair tied into two short low tails with red-and-white ball ornaments, a green headband; wearing a short red Chinese-style jacket with gold cloud trim and frog buttons over a green apron skirt, cloth shoes.` |
| `03-ayame` | `A young woman with long straight chestnut-brown hair and a large pale-pink ribbon at the back of her head; wearing a violet Japanese-style sleeveless short robe with a wide pink sash, layered skirt panels patterned with pink zigzag waves.` |
| `04-moe` | `A quiet young girl with lavender-purple hair, a red bow at the side of her head; wearing a plain blue floor-length dress with white lace puff sleeves and a lace hem, a huge red bow at the small of her back, red shoes.` |
| `05-grace` | `A slender elf woman with long silver-white hair, long pointed ears, a thin gold circlet; wearing a dark olive-green sleeveless short tunic with white lace trim, gold armlets and waist chain, tall white boots.` |
| `06-ami` | `A cheerful young woman with golden-blonde hair cut into spiky tufts, short bangs; wearing an orange-red sleeveless dress, a white capelet over the shoulders, a yellow waist sash, a large round gold medallion on her chest, white knee socks and brown boots.` |
| `07-sara` | `A small girl with orange-gold hair in two thick braids, wearing a white soft headscarf, a white short-sleeve blouse with a white apron over a blue ankle-length skirt with white lace hem, brown lace-up boots.` |
| `08-uru` | `A very small girl with bright red hair in two round buns, big round eyes; wearing a red short top with a green apron-like skirt, a wide sash, red legwear and small shoes.` |

### 4.3 组装

```
{公共段第1段（三视图布局）}

{角色段}

{公共段第2段（借造型不借排版）}
{公共段第3段（光与线）}
```

一条完整 prompt 约 150–190 词。

---

## 5. 执行步骤

1. **准备**：读 `34-named-refs/manifest.json` 拿到 8 个 slug / 角色名 / anime id；确认 8 个 `eightdirs-named.png` 都存在且可解码。
2. **冻结输入**：把实际要传的参考图复制到 `data/test-result/<日期>/crossgate-turnaround/refs/`，记 sha256（防止中途换图）。
3. **写脚本** `data/test-result/<日期>/crossgate-turnaround/run_turnaround.py`，要求：
   - `--dry-run`：只打印 8 条 prompt 与参数，不发请求
   - `--only <slug>`：只跑一个角色
   - 默认跑全部 8 个，串行（不要并发，避免互相抢配额）
   - 每条记录：开始/耗时/返回路径/尺寸/usage 原文/错误原文
   - 单条失败（无返回、HTTP 错误、内容拦截）**不要静默跳过**，写进 console 与 manifest
4. **跑**：`IMAGE_MAKER_IMAGE_MAX_RETRIES=0 python run_turnaround.py --dry-run` 先确认 8 条 prompt，再实跑。
5. **逐张目检**（必须看图，不要只看有没有文件）：
   - 是不是**正好 3 个身影**
   - 三个是不是**同一个人**（发型/发色/服装/配色一致）
   - **正面是不是正面、侧面是不是侧面、背面是不是背面**（别把两个正面当一个正一个侧）
   - 有没有把参考图的格子/文字/深底抄进来
   - 有没有文字、水印
   - 手脚手指数量、武器是否误入（这批是**空手**，不该出现武器）
6. **不合格的**：按下面第 6 节处理，最多重发 1 次。
7. **收尾**：生成 `contact-sheet.jpg`、`finals.json`、`README.md`，把 8 张成品路径写进 `manifest.json`。

---

## 6. 失败处理

| 现象 | 处理 |
|---|---|
| 只画出 1–2 个身影 | prompt 第 1 段加 `exactly three full-body figures, no duplicates, no extra poses`；把 `1536x1024` 保持横档不变 |
| 三个视图是同一个朝向 | 明确写 `the second figure is a strict side profile, the third is seen from directly behind` |
| 抄了参考图网格/文字 | 参考图从 `eightdirs-named.png` 换成 `dir4.png` + `dir0.png` + `dir2.png` 三张单图 |
| 出现了武器 | prompt 加 `hands empty, no weapon, no shield` |
| 角色跑偏（发色/服装不对） | 角色段改写成更硬的词组，并把参考图换成 `dir4.png`（正面单图，无干扰） |
| 上游 504 / 超时 / 连接中断 | 原样重发一次；再失败就记 `failed` 并保留原始响应 |
| 内容被拦 | 记录 `PROHIBITED_CONTENT` 原文，简化 prompt 里关于身体/衣料部位的措辞后重发一次 |

**每个角色最多 2 次请求**。两次都不行就记失败，写清原因，不要无限重试。

---

## 7. 验收标准

- [ ] 8 张成品，全部 `1536×1024`
- [ ] 每张正好 3 个身影，横向排列，同一水平线、同一比例
- [ ] 三个视图分别是 正 / 侧 / 背
- [ ] 同一张图内三者是同一角色（发型、发色、服装、配色一致）
- [ ] 无文字、无水印、无参考图排版残留
- [ ] 空手（无武器）
- [ ] 与 `34-named-refs/<slug>/eightdirs-named.png` 的角色特征对得上（至少：发色、发型轮廓、服装主色、标志性配件）
- [ ] `manifest.json` / `finals.json` / `prompts/` / `contact-sheet.jpg` 齐全

---

## 8. 禁止事项

- 不许把三视图拆成三张图分三次生成
- 不许一次请求跑多个角色（一张图里塞两个人或两个角色）
- 不许改 `conf/config.json`、不许改画风库、不许改生产代码
- 不许 commit / push
- 不许用 Gemini 通道替代（这次明确要 gpt-image）
- 不许在 prompt 里写画幅比例（`16:9`、`3:2`、`landscape` 这类），尺寸由 `size` 参数控制
- 不许在 prompt 里写艺术风格词
- 不许只凭「文件生成成功」就判定通过，必须看图

---

## 9. 参考：为什么一张图出三视图

分三次生成时，模型每次都会重新猜比例、发色深浅、衣褶位置，三张拼在一起常出现「头大一圈」「肩窄一寸」「配色偏一个色阶」。同一张画布内三个视图共享同一次采样，比例与配色天然对齐——这正是三视图能当建模/绘画参考的前提。代价是单张分辨率被三分，所以选了 GPT 的横档 `1536×1024`（每个视图约占 512 宽），这也是为什么要求「三个身影同一比例、同一水平线、不重叠」，好让后期能直接按等分裁切。
