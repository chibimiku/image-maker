# 编辑与数据集筛选

## 工作目录和审批

默认使用 `data/<YYYYMMDD>/moss-character-lora/<slug>/`。保留 `source/`、`anchors/`、`candidates/`、`export/train/`、`holdout/` 和一份运行清单。保留用户原文件。候选在审查后复制到导出目录。

- `character-card.md` 记版本、主锚、各辅锚用途、画法描述、按角色自身计的左右和每套服装的规则。状态用已确认、用户委托补全、待确认。画法至少写清线条、上色、阴影与比例，举出相对主锚应拦截的变化。
- `run.json` 记当前阶段、角色卡版本、审批对象的路径与哈希、用户决定、通道及请求上限、各服装和景别的目标、账本与缺口。修订保留旧文件。只重新审查变更影响到的资产，过期资产退出候选和导出，保留历史记录。
- 单张图未露出鞋、背面、另一侧发饰时，将缺失部分当作设计决策。对角色左侧花饰，正面通常在画面右，背面通常在画面左，侧面是否可见取决于镜头看的是哪一侧。逐图记录「可见且正确」「按角度被遮挡」「按服装设定不适用」「错侧或缺失」。

## 编辑调用和成本

从仓库根核对 `modules/others/api_backend.py` 的实际签名和当前站点配置。复用项目入口，用真实锚图作附件，出图前检查附件顺序、画幅、提示词和预计调用数。预算以当前渠道实际计费为准。Gemini 单次报价较低时也要看通过率。

| 通道 | 执行起点 |
| --- | --- |
| Gemini | `generate_image_aigc2d(prompt=..., image_paths=[...], api_type="aigc2d", model=..., aspect_ratio=..., resolution="2K", face_quality_boost=False, retry_limit=0, request_timeout=360, return_metadata=True, save_sub_dir=..., file_prefix=...)`。模型用站点当前可用的已配置编辑模型，历史示例为 `gemini-3-pro-image-preview`。带附件走编辑。 |
| GPT Image | `generate_image_aigc2d_gpt(prompt=..., image_paths=[...], api_type="aigc-2d-gpt", mode="edit", size=..., quality=..., n=1, return_metadata=True, save_sub_dir=..., file_prefix=...)`。重试上限通过进程环境 `IMAGE_MAKER_IMAGE_MAX_RETRIES=0` 设置。也可用 `tools/gpt_image2_gen.py --mode edit`，先看 `--help` 和 `--dry-run`。 |

三视图先尝试宽画幅同板。仓库 AIGC2D GPT 通道的横向档为 `1536x1024`，若单格可读性不足，保留设定板并另生成所需单视图。生成训练图时使用原图和最相关的获批单视图，按需要加一张局部，明确各附件分工。先写身份和画法锁定项，再写本次新增姿势、镜头和背景，最后写花饰的角色侧和本角度的可见性。整板作为参考时明确要求输出一人一图，通常优先用单视图附件。

三视图可从以下指令改写。把侧面替换为角色卡指定的一侧，并补上该角度可见的特征。

> Use the attached image as the source for the character's face, proportions, palette, linework and shading. Follow the approved character details below. Show three full-body views in one wide image, ordered front, the character's left side, and back. Use the same neutral stance, scale and eye-level orthographic camera in every view. Keep all feet visible against a plain background. Separate the views clearly and omit text.

单图任务按「附件用途 → 角色卡锁定项 → 服装 → 镜头和动作 → 本角度的配件可见性」写。比如用主锚锁脸和画法、用获批日常服锚锁衣装，要求出一张她转身走下车站台阶的全身图。明确角色左侧花饰随头转动，只在该镜头能看见时出现。

每个任务先用一次 Gemini。明显的提示问题可修订一次再试。对仍不合格的关键角度，可在获准的 GPT 预算内用同一锚图、同一任务单独比较一次，普通样本优先换成等效构图。失败也记请求数。超时先核查产物、远端状态及可能账单，重发计作新请求。出现权限或服务拒绝时记录具体原因并停止对应路径。按通道报告总成本除以入选独立图数，若缺价格则报告请求数、通过率和价格未知项。

## 覆盖和验收

- 第一轮可规划 28 张，例如战服 14、日常服 14。每套约 6 张全身、5 张中景、3 张近景，跨组覆盖正面、两侧三分之二视角、侧面、背面，以及走、转身、坐、奔跑或施法。将背景、光线和镜头变化分散到两套服装，避免某一服装绑定某一背景或姿势。装备开关只用于用户允许独立控制的道具。若目标是多套日常服，分散样本并分别标注。
- 联系表用于整体检查，入选图逐张看原尺寸和关键裁切。拦截脸或体型漂移、镜像、配件结构漂移、画法变质、畸形、服装串版、多人、拼图、文字、水印和主体分辨率不足。大部分图要让至少一个核心识别特征清晰可见。允许符合视角的遮挡和合理裁切。
- 先按 SHA-256 去除完全重复，再人工核查姿势、构图与源图谱系的近重复。可用感知哈希筛查，但相似度不能取代目检。裁切、缩放和同姿势换背景属于同一近重复组，默认只收一个。角色左右不对称时关闭水平翻转。仅从原图或当前获批锚图起草新任务，局部修订成功后仍与主锚比较。
- 原图符合训练要求可纳入一次。留出 3–6 张独立任务的合格图作为可选视觉验证参照，隔离近重复和直接衍生版本。单一源图任务无法做到原始来源独立，报告这一限制，并用未参与扩图的姿势、场景和叙事构图验证。
- 清单逐张记录样本 ID、相对路径、哈希、宽高、原图与附件顺序、角色卡版本、提示词、模型和尺寸、实际用时、请求状态与成本、服装、角度、景别、近重复组、身份与画法检查结果、拒收理由和 split。重启前先清点现有文件。结算时只统计已经审查、caption 配对且训练读取检查通过的图。
