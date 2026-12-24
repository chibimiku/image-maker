---
name: pose-from-image
description: 把已有参考图（人物照片 / 插画 / 图集）转成姿势参考图：Nano Banana 3 一次生成 2 栏拼版（左白模线稿 + 右灰度深度图），按中线切分并统一 3:4 取景裁成 900×1200，写入 submodules/image-maker-poses/<category>/{image,depth,catalog.json} 并更新 INDEX.md；Nano 失败时用 Seedream 兜底。触发词：输入图做成姿势、图片转姿势、参考图转姿势、pose from image、白模线稿+深度、加到姿势库、bitch_pose。
---

# 输入参考图 → 姿势参考（白模线稿 + 深度图）

用户给一张或一批人物参考图，要求「做成姿势参考」「转成白模线稿+深度」「加进姿势库」时使用本技能。每张输入图产出**一对** `900×1200` 的 `image/<id>.png`（无脸白模线稿）与 `depth/<id>.webp`（同姿势灰度深度图），并带一条 `catalog.json` 记录。

**从 Image Maker 仓库根目录运行**（含 `tools/nano_banana_gen.py`；不在仓库根时设 `IMAGE_MAKER_ROOT` 或 `cd` 回去）。

## 路径约定

- 姿势库：`submodules/image-maker-poses/`（总索引 `INDEX.md`，分类 `<category>/{image,depth,catalog.json}`）
- 从主仓根目录用 `python -X utf8 tools/ref_query.py poses "动作词" --json` 查重。新增姿势用 `bdsm_pose`（含原 `imprisonment`）、`bitch_pose`（含原 `sexy_pose`）或 `yuri_pose`。旧名只用于检索。
- 参考库：`submodules/image-maker-reference/`（数据集 `datasets/<分类>/<kind>.json`，图片 `media/<kind>/images/`，其余说明 `sources/<kind>/`）
- 本技能脚本：`skills/pose-from-image/scripts/pose_from_image.py`
- 提示词模板：`skills/pose-from-image/references/sheet_prompt.md`
- 双人提示词模板：`skills/pose-from-image/references/sheet_prompt_duo.md`（源图有两个人时用 `generate --prompt-file` 指定）
- 线稿风格参考图：`skills/pose-from-image/references/style_ref_lineart.png`
- 中间产物（原始拼版 / 切分 / 日志）：放 `reports/` 或 `data/<日期>/pose-from-image/<batch>/`；`reports/` 已被姿势库 `.gitignore` 忽略

## 开始前先读

1. `submodules/image-maker-poses/INDEX.md` —— **读取顺序：INDEX.md → 目标分类 `catalog.json` → `原图`/`深度图`**；确认目标分类目录、条目数、现有字段与来源口径。
2. 目标分类已有的 `catalog.json`（若存在）：看 schema、编号规律、`源ID`/`源图` 去重，避免重复入库。
3. 仓库根 `AGENTS.md` 顶部规则（交付必须内嵌图片；只在用户明确要求时 commit/push）。

## 流程

以下用 PowerShell 示例；`$py = ".venv\Scripts\python.exe"`，`$tool = "skills/pose-from-image/scripts/pose_from_image.py"`，`$ws = "data/20261221/pose-from-image/<batch>"`。

### 1) prepare —— 建立 jobs.json

从参考库数据集（自动映射元数据 + 自动跳过已入库条目）：

```powershell
& $py $tool prepare `
  --dataset submodules/image-maker-reference/datasets/people/bitch_pose.json `
  --category bitch_pose `
  --workspace data/20261221/pose-from-image/bitch
```

- 自动字段：`id` = `<prefix>_<分组>_P###`（如 `bitch_gesture_P001`；prefix 由 `kind` 推导，`bitch_pose` → `bitch`），`体系`、`分组`、`分类`、`姿势名称`、`标签`、`英文`、`说明`、`源ID`、`源图`、`原帖`。
- 已有同 `id` / `源ID` / `源图` 的条目会跳过；要强制重做加 `--force-include`。
- 任意图片目录：`--images <dir> --category <category> --id-prefix <prefix> [--meta meta.json]`；`meta.json` 按文件名或词干映射 `{id, 体系, 分组, 分类, 姿势名称, 角度, 标签, 英文, 说明, 源ID, 原帖}`。
- 参考库图片未解包时先 `python submodules/image-maker-reference/tools/unpack_media.py`。

### 2) generate —— 生成 2 栏拼版

```powershell
& $py $tool generate --workspace $ws            # 每条：Nano Banana 3（2K、3:2）；被拦截/失败自动 Seedream 兜底（2304×1536）
& $py $tool generate --workspace $ws --dry-run  # 只写 prompts/ 并打印命令，不联网
```

- **通道优先级**：先 `gemini-nano-banana-3`（Nano Banana 3），失败/被拦截（451 等）再 Seedream（`doubao-seedream-5-5-261028`）；GPT 不作首选。可用 `--model`、`--resolution`、`--aspect-ratio`、`--seedream-size`、`--only id,id`、`--limit N` 覆盖；`--force` 重做已有拼版；`--no-fallback` 关闭兜底。
- 每次调用输入：`Image 1` = 源参考图（姿势来源），`Image 2` = 线稿风格参考 `references/style_ref_lineart.png`。提示词模板见 `references/sheet_prompt.md`：
  - 左栏：把输入图的人转成**无脸白模（球关节人偶）线稿**，保留姿势、构图和必要的道具（椅/梁/镣铐/链/绳等），去掉衣服、发型、五官、颜色、背景；
  - 右栏：**同姿势、同轮廓、同机位、同取景**的灰度深度图，深灰背景铺满到四边，无白边；
  - 布局：3:2 横图，左右两个 3:4 等宽面板；**严格留白**（人物/道具离四边 ≥6%，不触框、不越过中线），无文字。
- **双人源图**（闺蜜 / 百合 / 双人合照）：用 `--prompt-file skills/pose-from-image/references/sheet_prompt_duo.md`，要求左右两栏各保留两个白模、保持左右相对位置与接触点；单主体模板会把第二个人删掉。双人源图禁止裁成单人再转，除非用户明确只要其中一人。
- 输出：`<ws>/sheets/<id>.png`；`<ws>/prompts/<id>.txt`（实际提示词）。断点续跑会自动跳过已有拼版。`jobs.json` 记录 `api`（来源：`Nano Banana 3` / `Seedream`）与 `status`。
- 若某条被内容拦截或画坏，可单独重做：`generate --workspace $ws --only <id> --force`，或修改 `prompts/<id>.txt`/`jobs.json` 的 `prompt` 字段后重跑。

### 3) split —— 切分与统一取景

```powershell
& $py $tool split --workspace $ws
```

- 以**列均值最大跌落**检测左右面板中线（3:2 等分回退 `w/2`）。
- 若两栏都有等宽外框，可用 `split --symmetric-panels --only <id>` 按深度面板镜像裁出线稿。检查两张图头顶、手脚和道具的位置是否一致。
- 用左栏线稿主体 bbox 加 10% 边距算 3:4 取景框（自动收在面板内），**左右两栏使用同一取景比例**，分别裁切后缩放为 900×1200；保存 `split/<id>.png`（RGB PNG）与 `split/<id>.webp`（灰度 WebP）。
- 若切分后仍触框（内容贴边），`split` 会按 0.90 / 0.84 / 0.78 的比例整体缩小并在外侧补白（线稿）/补深灰（深度）直到过 QA，并在 `qa.json` 记录 `padded_scale`；这是兜底，源图取景先按模板要求留白。
- 写入 `<ws>/qa.json`：`depth_white_band_frac`、`depth_edge_mean`、`content_margins_ltrb`、`min_margin_px`、`ok`。

### 4) qa —— 门禁

```powershell
& $py $tool qa --workspace $ws
& $py $tool qa --category <category>     # 查已入库分类：文件存在 / 900×1200 / depth 白边 / 留白
```

通过标准：
- 图片与深度图均为 **900×1200**；
- **depth 四边不能有白色**：外圈 2% 面积内近白（>235）像素占比 ≤ 1%，边缘均值 ≤ 150；
- 线稿四边留白（最小边距 ≥ 6px），人物/道具不触框；
- depth 与 image 同姿势同取景、在 `depth/` 里是**灰度** WebP。

不通过时：用更严格的留白/无白边提示重生成该条（`--only`），或用 `--force` 重跑；**白边 depth 不能入库**（深度图里白色=最近，白边会污染姿势/深度控制）。若仅被内容拦截，保持 Seedream 兜底结果并在 catalog `来源` 里如实标注。

### 5) install —— 写入姿势库 + 更新索引

```powershell
& $py $tool install --workspace $ws          # 可加 --dry-run
```

- 复制到 `submodules/image-maker-poses/<category>/image/<id>.png` 与 `depth/<id>.webp`。
- 合并 `<category>/catalog.json`：已存在同 `id` 跳过（`--force` 覆盖）；新条目按以下字段顺序写入：
  `id, 体系, 姿势编号, 分组, 分类, 姿势名称, 角度, 缩略图, 原图, 深度图, 检索, 标签, 英文, 说明, 来源, 生成日期, 源ID, 源图, 原帖`
  - `原图` = `image/<id>.png`，`深度图` = `depth/<id>.webp`，`缩略图` 同 `原图`；
  - `检索` = `id 体系 分组 分类 姿势名称 英文 标签... 角度`；
  - `来源` = 该条实际生成接口（`Nano Banana 3` / `Seedream`）。
- **手动更新 `submodules/image-maker-poses/INDEX.md`**（install 只打印提醒）：目录结构表加 `<category>/` 四行（分类目录、catalog、image、depth）、分类索引表加一行（分类、索引链接、说明、条目数）、如有主题/分组表则补充；保持顶部「AGENT 读取顺序」节不变。
- 未采用候选放 `废稿/`、实验脚本/原始拼版放 `reports/`（均在子模块 `.gitignore`，不要提交）。需要提交时只在用户明确要求后 `git -C submodules/image-maker-poses add ... && commit`，再更新主仓库子模块指针。

## 编号与元数据

- `id`：`<prefix>_<分组 slug>_P###`（分组连字符转下划线，P 从 001 递增；例如 `bitch_wb_history_travel_P001`）。
- 保留来源元数据：`源ID`（参考库条目 id）、`源图`（仓库根相对路径）、`原帖`（来源链接）、`标签`、`英文`、`说明`；这些是后续检索与溯源字段，不要丢。
- 新分类默认 `体系` = 数据集标题（如 `Bitch Pose`），`角度` 默认 `正面`，可在 `jobs.json` / `--meta` 里逐条覆盖。

## 常见坑

- **单主体 vs 双人**：单人源图用默认模板（只保留一个人）；明确要保留双人互动时改用 `sheet_prompt_duo.md`，不要裁掉同伴，也不要让模型把两人合成一人。
- **别把输入图的衣服/头发/脸带进线稿**：提示词要求转成无脸球关节白模，并去掉背景与衣着；若模型保留衣物，提高提示词约束或换一张更干净的裁切输入。
- **严格留白**：模型容易画出触框人物；v3 提示词要求四边 ≥6% 留白，`split` 的 `min_margin_px` 会检出触框项，需重生成。
- **depth 白边**：右栏深度必须深灰铺到边；白边=最近会污染控制，QA 不通过就重生成/裁切，不要直接入库。
- **取最新输出要按 mtime**：按文件名拼接 `jpg`+`png` 排序会让旧 png 盖掉新 jpg（历史踩坑）；脚本解析 CLI 的 `saved_files` 并按需转换，不依赖文件名顺序。
- **面板中线**：用列均值最大跌落检测，3:2 等分时回退 `w/2`，不要写死偶数宽度。
- **大批量**：分批执行，`generate`/`split`/`install` 可重复运行（跳过已完成）；每条失败单独记状态，不中断整批。
- **内容审核**：Nano Banana 3 对部分参考图会返回 HTTP 451；按优先级自动 Seedream 兜底，不要换 GPT 或降级成简版提示词。
- **不擅自提交**：只有用户明确说要提交时才 commit/push；交付时按仓库 `AGENTS.md` 用 Markdown 内嵌结果图（`![](相对仓库根的路径)`）。

## 文件

- `scripts/pose_from_image.py` — `prepare / generate / split / install / qa` 五个子命令
- `references/sheet_prompt.md` — 2 栏拼版提示词模板（左白模线稿 / 右深度；严格留白）
- `references/style_ref_lineart.png` — 白模线稿风格参考
