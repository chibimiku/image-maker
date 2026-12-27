# DeepSeek 任务书｜R04 双腿外展姿势转绘与入库

在 `C:\code\image-maker` 仓库根目录执行。处理 R04 全部 30 条，逐条记录结果。将合格的无脸白模线稿和相对深度图写入 `submodules/image-maker-poses/bdsm_pose/`，更新索引，让主目录 Agent 能按中文动作、分组和 ID 找到两张图。试转成功后继续处理余项，不用凑满 30 对。

## 1. 先核对现场

1. 依次完整阅读 `PROJECT_REQUIREMENTS.md`、`AGENTS.md`、`skills/pose-from-image/SKILL.md`、`skills/qwen21-nsfw-pose/SKILL.md`。查看姿势库 `INDEX.md`、`bdsm_pose/catalog.json` 和 `bdsm_pose/README.md`，再读 `skills/pose-from-image/scripts/pose_from_image.py`。用当前 PATH 的 `python`，PowerShell 不给 Python 套管道或重定向。
2. 查看主仓和子模块的 Git 状态。交接时全库 286 对，bdsm_pose 87 对，其中 r03 有 20 对，r04 尚未入库。以执行时的磁盘为准。保留历史修改，不动 R03、其他分类或旧图，不执行提交、推送、投稿。
3. 只用下列本机批次目录。先核对清单的 30 个 ID、路径和 SHA-256。文件如在另一台机器缺失，请先取得原批次，避免另找同名图替代。

| 文件 | 用法 |
|---|---|
| [数据清单](../data/20261226/pose-from-image/bdsm-research-04/dataset/catalog.json) | `image` 相对清单目录，`source` 为出处，`url` 为图像链接。保留作者、许可、哈希 |
| [本地图册](../data/20261226/pose-from-image/bdsm-research-04/dataset/gallery.html) | 初选后打开原图核对。不要遍历上一级的 pool |
| [已验证的元数据](../data/20261226/pose-from-image/bdsm-research-04/r04-meta.json) | 按文件词干映射，用 `--images` 和 `--meta`。例如 R04-003 对应 bdsm_r04_P003。分组固定 r04，不随失败或跳过重新编号 |

原图分为横向展开 8、正面分膝 8、倒置分腿 5、侧向伸展 9。标签和描述是初稿，按实际画面校正。重点保留双腿向两边展开的方向、幅度、屈伸和透视。

## 2. 授权与分批

先按本次用户指令和当前仓库规则核对参考图上传、通道与额度。本文件不授予上传或消费权限。R04-003、005、015 有明确 CC 许可，另外 27 张标为仅本地查阅、许可未核实。未经确认可用于相应处理的图片留在本地，记录待处理原因，不公开分发原图。不要沿用 R03 的单次授权。若缺少必要授权，一次说明涉及的图片和通道，先完成能做的本地检查。

- 优先 Nano Banana 3。工具默认会把失败项交给 Seedream，只有两个通道均获本批授权才去掉下例的 `--no-fallback`。遇明确内容拒绝记录并跳过，不绕过审核。超时先查实际落盘和请求状态，避免重复计费。
- 单人先试 R04-003，再选已获授权的 001、009 核对横向展开和分膝。其余按 4–6 张分批。R04-015 是上下错层，020 是双人倒悬，单独用双人模板。005、018 等有旁人或遮挡，先判断主体。013 足部藏在身后，028 支撑腿出框，不凭空补足。
- 只处理明确成年主体，输出中性、无脸、无发的关节人偶。视觉能力不足时保留待人工复核状态，不凭自动 QA 判定动作准确。

## 3. 命令与断点

以下为 PowerShell 示例。首次创建工作区，续跑时沿用原来的日期路径。先按目标 ID、源 ID、源图路径、原帖和哈希查重。已有 jobs.json 时先核对已有拼版、失败记录和采用清单，重复 prepare 会覆盖进度。

```powershell
$base = 'data/20261226/pose-from-image/bdsm-research-04'
$ws = "data/$(Get-Date -Format yyyyMMdd)/pose-from-image/bdsm-r04"
$tool = 'skills/pose-from-image/scripts/pose_from_image.py'
$duo = 'skills/pose-from-image/references/sheet_prompt_duo.md'
if (-not (Test-Path "$ws/jobs.json")) {
    python -X utf8 -u $tool prepare --workspace $ws --category bdsm_pose --images "$base/dataset/images" --meta "$base/r04-meta.json"
}
$ids = 'bdsm_r04_P003'
python -X utf8 -u $tool generate --workspace $ws --only $ids --no-fallback --dry-run
```

核对 `jobs.json`、`prompts/` 和附件顺序。图 1 为对应原图，图 2 为 `skills/pose-from-image/references/style_ref_lineart.png`，只借线稿风格。正文和附件正确且有授权后执行下段。每批改 `$ids` 为逗号分隔的待处理 ID，先预检再正式生成。双人批的两次 generate 都追加 `--prompt-file $duo`。不要并发写同一 jobs.json。

```powershell
python -X utf8 -u $tool generate --workspace $ws --only $ids --no-fallback
python -X utf8 -u $tool split --workspace $ws --only $ids
python -X utf8 -u $tool qa --workspace $ws
```

核对每条状态、实际模型及文件。进程退出成功也可能有失败项。两栏同尺寸且带对称边框时，可针对单个 ID 用 `split --symmetric-panels` 复切，对比前后再选。保留原始拼版和失误记录。不要整批强制重跑。

## 4. 逐对验收后再安装

把原图、线稿、深度图并排查看。每条在工作区 `review.json` 记录源 ID、目标 ID、实际通道、采用文件、结论及原因。核对以下四项。

- **动作**　髋、左右膝、踝、脚尖方向和支撑点与源图一致。横劈叉不能缩成普通站姿，分膝不能变并腿，倒置不得翻正。双人保留两副完整结构和原接触点。
- **配对**　白模与深度的轮廓、左右、机位、取景、腿间负空间和必要道具一致。警惕深度图套用风格图的坐姿、人物合并、多肢、头发残留、文字和边框。
- **规格**　同 ID 的 900×1200 PNG 白底线稿和灰度 WebP 深度图。近亮远暗，线稿最小留白 ≥6 px。深度外圈 2% 的近白像素占比 ≤1%，边缘均值 ≤150。自动检查通过后仍须目视复核。
- **溯源**　核对实际动作名称、标签、角度、英文、说明、源 ID、源图、原帖和真实生成通道。按清单在分类 README 补作者、许可链接及转绘说明。避免把采集说明或许可文字画进图中。

**install 不会替你剔除不合格的拼版。** 只把已核准的 ID 写入 `$approved`，清单为空就跳过。核对预演数量、ID 和目标目录后才执行正式安装。

```powershell
$approved = ''  # 填入通过复核的 ID，英文逗号分隔
if ($approved.Trim()) {
    python -X utf8 -u $tool install --workspace $ws --only $approved --dry-run
}
```

预演无误后在同一个非空判断内去掉 `--dry-run` 再执行。保留未采用图、原始照片和报告在工作区。不要用 `--force` 覆盖已入库项目。

## 5. 更新主目录入口并交付

更新子模块 `bdsm_pose/catalog.json`、`bdsm_pose/README.md` 和 `INDEX.md`。按实际采用集重算分类、分组、通道与全库数量，补 r04 行和可打开的配对样例。已有 r04 行时合并，避免重复。保留旧分类别名。

```powershell
python -X utf8 -u $tool qa --category bdsm_pose
python -X utf8 tools/ref_query.py poses --category bdsm_pose --group r04 --limit 40 --json
python -X utf8 tools/ref_query.py poses "双腿外展" --category bdsm_pose --limit 40 --json
python -X utf8 tools/ref_query.py poses "分腿" --category bdsm_pose --limit 40 --json
python -m pytest -q -p no:cacheprovider tests/test_paired_poses.py
```

按采用清单逐一验证检索结果的 ID、image 和 depth，确认两个文件均能解码且尺寸正确。历史条目 `prison_hands_up_P002_diag_seedream` 曾有边缘均值超标，单独报告，不能掩盖新增错误。

交付时覆盖全部 30 个源 ID，按新增入库、已存在、待授权、调用失败、质检未过或待复核分列，合计应为 30。附实际新增配对、检索结果、索引路径、复核记录与剩余原因。注明哪些结果来自哪个模型，未核实费用不要估算。
