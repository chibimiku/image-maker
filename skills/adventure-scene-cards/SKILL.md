---
name: adventure-scene-cards
description: 按 data/char 角色人设批量生成「角色×场景×怪物」黑暗冒险场景卡（探索/遭遇/被击败），按「人-场景-怪物」三级目录输出，并产出 spec、任务计划、manifest.json、README.md、index.html 与角色预览图。用户要求“按角色人设画场景+怪物冒险卡”“人-场景-怪物三级目录”“girls-guro 那种场景卡流水线”时使用；若用户未提供画风、场景、怪物定义（类型/具体怪物/场景配对）或输出目录，必须先询问用户。
---

# 冒险场景卡流水线（人 → 场景 → 怪物）

把 `data/char` 的角色人设变成可复用、可浏览的冒险卡目录：每张卡只有一位角色；每个场景有探索卡；每种怪物有遭遇卡与被击败卡。本 skill 覆盖从询问到交付的完整流程：**需求检查 → 读角色 → 写 spec → 计划/预检 → 试画 → 并行生成 → 清单/预览/QA → 交付**。

从 Image Maker 仓库根目录工作。脚本在 `skills/adventure-scene-cards/scripts/`。

## 铁律（开始前读）

1. **缺失项必须问用户，不能自行假设**。下列任一项用户没给，就先发问，收到回答后再写 spec / 生图：
   - **画风**（画风预设名或文字画风，例如 `tinkle-style`）
   - **场景**（场景列表，中文名或简述均可）
   - **怪物定义与组合**（每个场景 2–3 种：怪物名称/类型/简要设定；以及每个场景分别对应哪些怪物）
   - **输出目录**（输出根目录）
   可按 `references/requirements-checklist.md` 的模板提问；可以附推荐，但必须得到用户确认或补充。用户说“你来定”的项可以直接提案并执行，不再重复问。
2. 其它明显缺失（选哪几个角色、角色数量与条件不符）也要先问。
3. 模型/通道：用户指定时按指定入口；未指定时用 **Nano Banana 3**（`tools/nano_banana_gen.py`，默认 `gemini-nano-banana-3`）。用户指定 Seedream / GPT / MOSS / H3 时，按下文“其它通道”处理。
4. 默认卡片状态（用户未改）：每个角色每个场景 = **探索 1 张 + 每怪物 遭遇 1 张 + 被击败 1 张**；默认每场景 **2–3 种**怪物。可选后日谈状态：在 `states` 加入 `aftermath`（被拘束/囚犯化）或 `aftermath_corner`（墙角坐姿囚禁），并只给需要的怪物写对应文本，就会在同怪物目录多生成 1 张（prefix 同状态名）。
5. 一张卡只有一位角色。角色参考图只负责身份/服装；画风参考图只负责画法。角色锚点（发色、瞳色、服装、左右侧饰品、武器/法杖）每张提示词都写死。
6. 所有产物必须写进用户确认的输出根目录；不要散落到别处。
7. 缺图、失败、多余候选必须补齐/清理/记录；最终 `manifest.json` 的 `missing` 必须为 `[]`。
8. 输出根目录已存在且非空时，不擅自覆盖旧批次；先说明，另起子目录或询问。

## 第 0 步：读角色（可和提问同时做）

加载 `character-image` skill（若环境有），按它读：
- `data/char/README.md`、`data/char/character_index.json`
- 目标分类的 `README.md` 与 `characters.json`
- 角色的 `character-card*.md` 与锚图（`anchors/` / `人设图/`）

为每个角色写一个 spec 角色块：`id`、`ref`、`label`、`desc`、`eye_lock`、`weapon`、`damage`。
- `ref`：当前代表锚图（三视图或全身立绘）的仓库相对路径；先核对文件存在，并打开看一眼。
- `desc`：英文，写清画面可见的身份锚点与**本次服装**（发色发型、瞳色、耳朵、服装结构、可辨认配饰）。不要把整段人设塞进去。
- `eye_lock`：一句英文锁瞳色（例：`Her eyes are vivid amethyst purple, not blue.`）。
- `weapon`：场景里她的武器/道具/空手描述（例：`her slender silver longsword`、`her cute heart-topped fairy wand`、`her empty hands`）。
- `damage`：被击败状态下的服装破损/污损描述（保留识别度，如“裙摆破、手套脏、发丝散乱”）。

## 第 1 步：写 spec.json

把用户确认的答案写进 `<OUT>/spec.json`（UTF-8）。最小结构：

```json
{
  "output_root": "data/YYYYMMDD/<batch-name>",
  "style": "tinkle-style",
  "model": "gemini-nano-banana-3",
  "aspect_ratio": "2:3",
  "resolution": "2K",
  "workers": 4,
  "states": ["explore", "encounter", "defeat"],
  "characters": [
    {"id": "char_id", "name_zh": "角色名", "ref": "data/char/.../anchor.png",
     "label": "the adult ...", "desc": "the adult ...", "eye_lock": "Her eyes are ...",
     "weapon": "her ...", "damage": "Her ... is torn ..."}
  ],
  "scenes": [
    {"id": "01-underground-cave", "name_zh": "地下洞穴",
     "desc": "A remote damp limestone cavern ...",
     "explore": {"char_id": "She stops on a narrow ledge ...", "default": "She explores ..."},
     "monsters": [
       {"id": "01-giant-bats", "name_zh": "洞穴巨蝠群", "desc": "a shrieking swarm of ...",
        "encounter": "The bats descend ... She raises {weapon} ...",
        "defeat": "... {weapon} ... {damage} ..."}
     ]}
  ]
}
```

要点：
- `id` 只用小写字母、数字、`-`、`_`，且不能含 `__`（`__` 是结果 ID 分隔符）。场景/怪物 id 用 `NN-` 前缀保排序。
- `style` 字段必须存在；用户无画风预设时写 `""` 表示不用预设（但用户必须在需求阶段给出画风描述，用它写进画面描述）。
- `explore` 可以是字符串，或 `{角色id: 动作描写, "default": ...}`；同一场景每个角色都可以单独写探索动作。
- 场景可选 `"characters": ["角色id", ...]`：只给列出的角色生成这个场景（用于不同角色走不同的场景线；不写则默认所有角色都走该场景）。
- 怪物 `encounter` / `defeat` 文本支持 `{weapon}`、`{damage}` 占位符。
- 其它可选覆盖：`framing`（`explore/encounter/defeat` 构图句）、`titles`（每状态标题句）、`prompt_tail`（尾部句，支持 `{aspect}`、`{genre}`）、`genre`（默认 `dark-fantasy`）。
- 完整可运行示例：`examples/spec.example.json`。提示词写法与模板：`references/prompt-templates.md`。

## 第 2 步：生成计划并干跑预检

```powershell
.\.venv\Scripts\python.exe skills\adventure-scene-cards\scripts\plan_adventure.py --spec <OUT>\spec.json
.\.venv\Scripts\python.exe tools\nano_banana_gen.py --plan <OUT>\jobs\worker_0.json --dry-run
```

- `plan_adventure.py` 产出：`<OUT>/jobs/all_jobs.json`、`worker_N.json`、`<OUT>/catalog.json`、`<OUT>/spec.json`。
- 期望卡片数：角色数 × 场景数 ×（探索 1） + 角色数 × Σ(每场景怪物数 × 该状态的遭遇/击败卡数)。
- 用 `--dry-run` 逐个检查所有 `worker_*.json`；有错先改 spec，预检全通过才可正式调用（收费）。

## 第 3 步：试画与目检（首次或换画风/换角色时）

先只挑 2–3 张（至少覆盖探索、遭遇、被击败各 1 张）跑真实生成，用 `read_image` 检查：
- 角色是否能辨认（发/瞳/服装/配饰/侧别）；有没有被画风参考角色带偏；
- 是否只有 1 个角色；场景与怪物是否符合设定；状态（探索/遭遇/被击败）是否一眼可辨；
- 有没有多人物、文字、水印、边框、肢体崩坏、服装结构错误。
不对就改 spec 里的对应文字后重跑，不要带着问题铺全量。常见问题与修法见 `references/prompt-templates.md`。

## 第 4 步：并行批量生成

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File skills\adventure-scene-cards\scripts\run_workers.ps1 -Root <OUT> -Workers 4 -Timeout 600 -RetryLimit 1
```

- 等价做法：对每个 `worker_N.json` 启动一个后台进程：
  `.\.venv\Scripts\python.exe tools/nano_banana_gen.py --plan <OUT>\jobs\worker_N.json --timeout 600 --retry-limit 1`
  stdout 重定向到 `<OUT>\jobs\worker_N.out.json`，stderr 到 `<OUT>\jobs\worker_N.err.log`。
- 并发 3–4 路；单张约 40–100 秒；不要在前台阻塞，用后台 job 跟踪。
- 有失败不要立刻全量重跑：下一步的 `build_manifest.py` 会写出只含缺图任务的 `jobs/retry.json`。

## 第 5 步：manifest / 预览 / 验收

```powershell
.\.venv\Scripts\python.exe skills\adventure-scene-cards\scripts\build_manifest.py --root <OUT>
.\.venv\Scripts\python.exe skills\adventure-scene-cards\scripts\make_previews.py --root <OUT>
```

- 缺图为 0 时 `build_manifest.py` 退出码 0；有缺图退出码 1 并生成 `jobs/retry.json`。
- 补跑：`.\.venv\Scripts\python.exe tools\nano_banana_gen.py --plan <OUT>\jobs\retry.json --timeout 600 --retry-limit 1`，然后重跑 `build_manifest.py`，直到 `missing == []`。
- 验收清单见 `references/pipeline-and-qa.md`。至少检查：总数；每角色每场景卡数一致；`missing == []`；`manifest.json` 中 `candidate_count` 无重复候选；抽样看图和每角色 `_preview/<char_id>.jpg` 总览。

## 第 6 步：交付

最终目录（示例）：

```text
<OUT>/
  <character>/
    <scene>/
      00_explore/explore_<HHMMSS>-<hash>.<ext>
      <monster>/
        encounter_<HHMMSS>-<hash>.<ext>
        defeated_<HHMMSS>-<hash>.<ext>
  _preview/<character>.jpg
  manifest.json      # 每条：角色/场景/怪物/状态/文件/sha256/bytes/prompt
  README.md          # 结构、场景怪物表、复用说明
  index.html         # 本地缩略图浏览页
  spec.json          # 本批完整定义
  catalog.json       # 名称/来源/统计
  jobs/              # all_jobs.json、worker_N.json、retry.json、日志
```

交付回复必须：
- 先给结果：总数、角色 × 场景 × 怪物、状态分布、模型/画风、缺图 0；
- **用仓库相对路径 Markdown 图片语法内嵌**每个角色的 `_preview/<character>.jpg`（或代表性样张），不能只给链接；
- 给出 `manifest.json`、`index.html`、`README.md`、`spec.json` 的路径/链接与目录树；
- 说明重跑/补图方法（改 spec → plan → 只跑 retry）。

## 其它通道

本 skill 的计划脚本与 `run_workers.ps1` 面向 `tools/nano_banana_gen.py` 的 plan 格式（默认）。用户指定其它通道时：
- **Seedream**：按仓库 `AGENTS.md` 的 Seedream 流程，把每张任务变成 `tools/seedream_gen.py --style ... --prompt ...` 调用；仍使用同一 `spec` / 目录结构 / manifest 流程。
- **GPT / MOSS / H3 / 其它**：按对应仓库入口逐张调用；在 spec 中记录 `model` 并把实际调用方式写进交付说明。不要为了套脚本改写用户指定的模型。

## 参考文件

- `references/requirements-checklist.md`：缺失项提问模板与“什么算已提供”
- `references/prompt-templates.md`：角色/场景/怪物/状态提示词模板、常见问题修法
- `references/pipeline-and-qa.md`：命令、命名、验收、补图、清理细节
- `examples/spec.example.json`：1 角色 × 1 场景 × 2 怪物的完整可运行示例
- `scripts/plan_adventure.py`、`scripts/run_workers.ps1`、`scripts/build_manifest.py`、`scripts/make_previews.py`
