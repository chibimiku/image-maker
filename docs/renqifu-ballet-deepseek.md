# DeepSeek 任务书｜舞颜六色芭蕾参考加工

DeepSeek，请直接在本机仓库执行这份任务。你负责读取素材、检查原图、运行工具、写入结果并验收。拿到任务后立即从第一阶段开始，完成后自动继续所有可执行步骤，最后直接向用户交付文件。不要转派其他助手，也不要只输出计划或命令。如果没有本地文件或终端权限，请说明缺少的能力和未执行的步骤。

## 第一阶段 · 复核首批样本

在 C:\code\image-maker 按 PROJECT_REQUIREMENTS.md、AGENTS.md 和 docs/renqifu-ballet-deepseek.md 继续。先做本地首批复核。读取 data/20261225/pose-from-image/renqifu 下的 queue.json、jobs.json、costume.json 和 pilot.jpg，打开 8 个样本原图。逐项核对下表。P030 先查原视频第 1 秒前后各 0.5 秒，每 0.1 秒比较一次，保留原帧和时间码。没有清楚的托举接触点就暂缓。复核四条服装初标，将结果另存为工作区 review-01.json 和带编号的对照图。逐项报告可用、需换帧或暂缓及理由。不要上传、付费生成、安装入库或提交。个别样本暂缓时，记录原因并继续处理其他条目。

## 工作区和输入

- 工作区为 `data/20261225/pose-from-image/renqifu/`。编号沿用[本地图册](../submodules/image-maker-reference/media/ballet/renqifu/index.html)的全局序号。用 ID 选择任务，jobs.json 的顺序按文件名排列。
- [总清单](../data/20261225/pose-from-image/renqifu/queue.json)含原帖、路径、时间码、尺寸和 SHA-256。34 个动作和 29 个服装条目共 62 张不同图片。P034 与 C063 共用一帧，保留两个用途。29 个服装条目不等于 29 套。
- [姿势任务](../data/20261225/pose-from-image/renqifu/jobs.json)记录来源。[服装初标](../data/20261225/pose-from-image/renqifu/costume.json)是服装字段的工作副本。原始数据在 `data/fashion-collector/renqifu/`，已采集 261 帖、782 张照片、42 段视频。不能据此声称覆盖全部历史。不要重抓。
- [首批对照图](../data/20261225/pose-from-image/renqifu/pilot.jpg)上排动作，下排服装。只提取动作和服饰结构，保留原件及来源。不同舞者不能合建为同一角色。

| ID | 重点 | 验收依据 |
|---|---|---|
| RQ_P002 | 扶把侧抬腿 | 核对扶把手、足尖和抬腿方向，把杆保留接触段 |
| RQ_P010 | 正面单腿平衡 | 核对支撑脚、外开膝、收起的脚与双肘间距 |
| RQ_P017 | 侧面分腿大跳 | 双脚离地，保留前后腿方向、躯干倾角与手臂张角 |
| RQ_P030 | 双人托举 | 下方舞者头手遮挡，先复核视频。换帧须另存并记录新时间码、哈希和任务版本 |
| RQ_C035 | 白色平盘裙 | 记录侧后方裙摆厚度、展开角度与腰线，不推断内部裙撑 |
| RQ_C043 | 足尖鞋 | 记录鞋头、缎带走向和手部遮挡，不推断打结方式 |
| RQ_C061、RQ_C062 | 粉紫练功服 | 同视频第 4 秒背面、第 7 秒正面，合为一款，分视图保留证据 |

## 第二阶段 · 整理全部服装和姿势

直接复核全部 29 条服装记录。将通过项整理成图文卡，字段含 ID、款式组、视角、主色、领口、肩背、袖型、裙摆、袜鞋、可见材质、遮挡、关联图、原帖和时间码。不适用与不可见分开标注。其余 25 条按练功服、演出服、鞋袜配件分批复核。优先查重同款不同视角。输出工作区 costume-reviewed.json 和本地图册，原件不变。

逐图复核全部 34 条姿势，先处理单人，再单独处理双人。把机位、支撑点、遮挡、可见人数、模板和是否可加工写入工作区 pose-reviewed.json。为通过项分组完成离线预检，检查提示词和附件顺序。以下命令只做离线预检，已执行过。换帧后先同步新版本的 src 和来源字段。若某项暂缓，从命令中移除对应 ID。

```powershell
$ws = 'data/20261225/pose-from-image/renqifu'
$tool = 'skills/pose-from-image/scripts/pose_from_image.py'
python -X utf8 $tool generate --workspace $ws --only RQ_P002,RQ_P010,RQ_P017 --no-fallback --dry-run
python -X utf8 $tool generate --workspace $ws --only RQ_P030 --prompt-file skills/pose-from-image/references/sheet_prompt_duo.md --no-fallback --dry-run
```

## 第三阶段 · 正式生成与验收

核对用户本次授权的服务、参考图、任务范围和预算。若缺少上传或付费授权，先交付全部本地成果，再直接向用户列出待确认项。建议先用 Nano Banana 3 做 P010 一张。仅对获准 ID 去掉 dry-run，保留 no-fallback。超时先查已有产物。禁止无筛选运行 generate，双人必须独立使用双人模板。P023、P025、P030–032 为双人候选，另查镜中人物和背景人物。

生成后按实际成功 ID 做切分与复核。以下以首张为例。

```powershell
python -X utf8 $tool split --workspace $ws --only RQ_P010
python -X utf8 $tool qa --workspace $ws
```

逐项核对 qa.json 中存在目标 ID、两张文件齐全且均为 900×1200。白模与深度图的取景、关节和接触点应一致，近亮远暗，边缘无白框，手脚不被新增裁切。检查原图与双栏对照，空检查不能判通过。首张通过后再安排扶把、跳跃、托举。其余获准动作每批建议 5 项，逐批验收后继续。

## 交付与入库

在工作区写入 summary.md，按 ID 列出结果、依据、输出路径、原帖、秒数、问题、实际调用次数和下一步。保留失败项及原因。工作区中的 ballet_pose 只是暂定分类，现有姿势总索引没有独立芭蕾类。正式入库前确定分类和索引方案，服装核对服饰库现有芭蕾条目。未确认前不运行 install、不改共享索引、不提交明文照片。
