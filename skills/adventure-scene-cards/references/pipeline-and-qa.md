# 流水线命令、命名与验收

## 目录与命名（人 → 场景 → 怪物）

```text
<OUT>/
  <character_id>/
    <NN-scene-id>/
      00_explore/
        explore_<HHMMSS>-<hex>.<ext>        # 每个角色每场景 1 张（states 含 explore 时）
      <NN-monster-id>/
        encounter_<HHMMSS>-<hex>.<ext>      # 遭遇
        defeated_<HHMMSS>-<hex>.<ext>       # 被击败
  _preview/
    <character_id>.jpg                      # 每角色 5 列×场景行 的总览图
  jobs/
    all_jobs.json
    worker_0.json ... worker_N.json
    worker_N.out.json / worker_N.err.log
    retry.json                              # 仅缺图时生成
  catalog.json
  spec.json
  manifest.json
  README.md
  index.html
```

- 任务 ID：`<char>__<scene>__explore` 或 `<char>__<scene>__<monster>__<state>`；`state` 取 `explore | encounter | defeat`。
- 文件名前缀：`explore` / `encounter` / `defeated`（由 `nano_banana_gen.py` 追加时间与哈希）。
- 扩展名可能是 `.png` 或接口返回的 `.jpg`；以 `manifest.json` 的实际路径为准，不要按后缀猜。

## 命令清单（仓库根目录）

```powershell
# 1) 写 spec.json 后生成任务计划（会创建 <OUT>/jobs、catalog.json、spec.json）
.\.venv\Scripts\python.exe skills\adventure-scene-cards\scripts\plan_adventure.py --spec <OUT>\spec.json

# 2) 全部 worker 干跑预检（不收费）
Get-ChildItem <OUT>\jobs\worker_*.json | ForEach-Object {
  .\.venv\Scripts\python.exe tools\nano_banana_gen.py --plan $_.FullName --dry-run | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "dry-run failed: $($_.Name)" }
}

# 3) 并行正式生成（PowerShell，后台建议用 job/Start-Process）
pwsh -NoProfile -ExecutionPolicy Bypass -File skills\adventure-scene-cards\scripts\run_workers.ps1 -Root <OUT> -Workers 4 -Timeout 600 -RetryLimit 1

# 4) 汇总 manifest/README/index.html；有缺图时写 jobs/retry.json 且退出码 1
.\.venv\Scripts\python.exe skills\adventure-scene-cards\scripts\build_manifest.py --root <OUT>

# 5) 缺图补跑（只跑缺的）
.\.venv\Scripts\python.exe tools\nano_banana_gen.py --plan <OUT>\jobs\retry.json --timeout 600 --retry-limit 1
.\.venv\Scripts\python.exe skills\adventure-scene-cards\scripts\build_manifest.py --root <OUT>

# 6) 每角色总览图
.\.venv\Scripts\python.exe skills\adventure-scene-cards\scripts\make_previews.py --root <OUT>
```

说明：
- 并发 3–4 路，每张约 40–100 秒。4 角色 × 10 场景 × 5 张 = 200 张约 40–90 分钟，用后台 job 跟踪，不要前台死等。
- `--retry-limit 1` 只对可重试失败做一次重试；超时 600 秒；失败项会继续执行后续任务。
- 若需重新试画单张：把 `all_jobs.json` 里对应项单独写成 `jobs/single.json`（数组），跑 `--plan`；不要全量重跑。
- 重跑时不要删除已成功图片；`build_manifest.py` 会选每个目录中最新候选并记录 `candidate_count`。

## 验收清单

`build_manifest.py` 输出后检查：
1. `manifest.json`：`missing == []`；`total == expected`（角色数 × 场景数 × 每场景卡片数）。
2. 每角色每场景卡片数一致：默认 = 1 + 2 × 怪物数（探索 + 每怪物遭遇/被击败；若 `states` 改过按公式算）。
3. 状态分布：探索 = 角色×场景；遭遇 = 击败 = 角色×Σ怪物数（默认）。
4. 所有文件可打开（Pillow `Image.open().verify` 或 `read_image`）；尺寸一致（如 2:3 → 约 1696×2528）。
5. `candidate_count` 理想全为 1；>1 表示同前缀有多张（重跑），保留最新、记录说明；不要同一格混用两张。
6. 目检抽样：
   - 每角色看 `_preview/<char_id>.jpg` 总览（场景×5 列）确认无缺格；
   - 每场景至少放大看 1 张探索 + 1 张遭遇 + 1 张被击败；
   - 检查角色身份锚点（发/瞳/服装/配饰侧别）、怪物可见、画面只有 1 个角色、无文字水印边框；
   - 被击败卡要有明显落败姿态与怪物主导，不能只是普通站立。
7. 抽查 prompt / 图像一致性：`manifest.json` 每条记录带 `prompt`、`sha256` 与 `file`，能按 `spec.json` 重放。

发现问题后的处理：
- 角色/服装/场景/怪物偏了：改 `spec.json` 对应场/角色的描述 → 重跑 `plan_adventure.py`（或只把坏掉的 job 写成单独 plan 文件）→ `build_manifest.py` 选最新候选 → 如果同目录出现多余旧候选，确认旧图不再用后可移入 `_superseded/`（保留，不直接删）。
- 缺图：`build_manifest.py` 生成的 `jobs/retry.json` 直接跑，完成后重跑 manifest。
- 全量重跑会重复计费；先看 `missing` 和 `candidate_count`，优先只补缺/坏项。

## 输出根目录已存在旧批次

- 不要覆盖。先查看 `<OUT>` 是否为空、是否有旧 `manifest.json`；向用户说明后另起子目录（如 `<OUT>-v2`）或征得同意再写。
- `jobs/`、`catalog.json`、`spec.json`、`manifest.json`、`README.md`、`index.html`、`_preview/` 是派生文件，可重跑脚本重建；原始图片不要随意删。

## 清理（收尾）

- 删除试跑/临时目录、无用的 `single.json`、错误日志可保留于 jobs 作为溯源。
- 保留 `spec.json`、`jobs/all_jobs.json`、`manifest.json`（含每条 prompt 与 sha256）供“备后续使用”。
- 不要动旧版本原图；如需替换，新图放入目标目录后由 manifest 取最新，旧图移 `_superseded/` 留档。

## 交付内嵌（仓库规则）

- 最终回复用仓库相对路径的 Markdown 图片：`![角色名 场景×怪物总览](data/.../_preview/<char_id>.jpg)`；多角色逐张内嵌；不要只给路径文字。
- 同时给出 `manifest.json` / `index.html` / `README.md` 的路径与总数、缺图 0、模型/画风。
- 需要发布/分组时按 `AGENTS.md` 的投稿规则另做，不在本 skill 范围；默认不写 `group_id`。
