# Image Maker 工作指南

**修改前完整阅读 [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md) → 本文 → 目标代码，冲突以项目要求为准。** 命令从仓库根运行，尖括号内容换成实际参数。

长期规则就地更新，批次、实验与排障记录写入 `docs/`。历史单次授权和额度不延续。

## 1. Windows 环境与项目边界

- 统一用 `python`（当前环境 PATH 中的解释器，后台加 `-u`）。本机联网验证用 Python。
- **PowerShell 直接运行 Python，禁止套管道和重定向**（含 `| Select-Object`、`>`、`2>&1`）。遇 DSH 沙盒拒绝 `dotnet_…` 命名管道，去掉管道再跑，不要为此提权。日志由 Python 写入 `cache/temp/`。
- 业务进 `modules/`，共用逻辑进 `utils/`，同类 CLI 合并到 `tools/`，模板放 `prompts/`，用 `utils/prompt_loader.py` 读取。禁止一次性脚本。
- 模型、站点、尺寸等读配置。改持久化前检查 `conf/` 与模块内配置。共享 `conf/config.json` 必须读旧值、仅合并本次键、写回。密钥由环境变量或本机 `.env` 提供，只在内存解析，禁止写入跟踪文件、界面或日志，显示时用 `mask_secret`。
- 测试用 `tmp_path` 或 `utils/output_isolation.py`，保留 `IMAGE_MAKER_TEST_OUTPUT=1`，产出进 `data/test-result/<日期>/`。
- 修改 Python 后至少 `python -m py_compile <文件>`，启动链再做导入检查。直接跑 `python -m pytest -q -p no:cacheprovider` 或先跑相关用例。常驻 App 会保留已加载的模块，需要重启验收时先确认没有正在执行的任务。
- 保留 `cache/history/`、`cache/sd-req/`、`cache/last_state.json`、`outputs/` 和历史 `log/`。归档文件按项目要求移入 `useless/` 对应分类，不从归档导入代码。保留 `docs/fashion-pipeline-strategy.md` 基线。

## 2. 画图前找素材，画完找文件

### 按任务读 `skills/<技能名>/SKILL.md`

按需组合，先核角色再找衣装。只要素材时交付来源与路径，停在检索。旧环境示例按第 1 节执行。

- **既定 CP / 百合约束**：画百合、双人或多人亲密图前先查角色档案的 `relationships`、`relationship_note` 与分类 README；已有 CP（如 A×B）不得改成 A×C、A×B×C 或加入第三者。仅当用户当轮明确要求“拆 CP / 换配对 / 新组合”时照办，否则保持原配、其他角色不入画。

| 需求 | 仓库技能 |
|---|---|
| 列角色、按人设出图、角色 × 场景 × 怪物卡 | `character-list`、`character-image`、`adventure-scene-cards` |
| 洋装、汉服、JK、旗袍、袜鞋与穿搭 | `lolita-fashion-image`，分品类来源见该技能的 `references/fashion-sources.md` |
| 找多角度姿势、将来图转成白模和深度图入库 | `qwen21-nsfw-pose`、`pose-from-image` |
| 英文场景提示词、视频抽帧取参考 | `prompt-forge`、`video-highlights` |
| 收集人物参考图（微博/推特，约 50 张差异选图并入库角色库） | `character-photo-ref` |
| MiniMax H3 提示词、画风、分步编辑 | `h3-image-prompt-writing`、`minimax-h3-style`、`h3-image-edit-pipeline` |

### 五个素材子模块（`submodules/`）

缺库时从仓库根执行 `git submodule update --init submodules/<库名>`，只初始化所需库。先查索引，按 ID 找原图并打开核对。按用途区分角色、衣装、姿势、表情和画风，记录附件顺序。仅供观察的图不自动上传。

- **角色** `submodules/image-maker-characters`。`data/char` 是其链接，缺失时用 `python tools/link_char_submodule.py`。创建、扩写或出图前先跑 `python tools/char_list.py` 或查 `data/char/character_index.json`。可加 `--tag "<姓名或ID>"` 筛选。按 ID 读 `profile_file`，查分类 README 与 `data/char/<category>/<asset_dir>/` 的三视图、服装和 `reference_assets`。索引路径相对仓库根，档案内相对路径从档案所在目录解析。复用已有角色。新增时同步分类与总索引 JSON、Markdown，角色文件提交到子模块，主仓只记指针。
- **服装** `submodules/image-maker-clothes`。按类型查 `datasets/<分类>/`，如 `jk`、`hanfu`、`lingerie`（情趣内衣）、`lolita`、`qipao`、`swimwear`。检索用 `--category lingerie` 等。图包和来源看服装库 README，内衣图包为 `fashion-details`、`emuproject`。
- **综合参考** `submodules/image-maker-reference`。姿态、表情、道具、美术按 `datasets/library.json` 查分类。表情用 `--dataset face_expressions` 加 `--subcategory` 或 `--intensity`，只借表情。下例首条跨两库检索，按 `library` 区分，优先用 `media[].absolute_path`。缺图才在所属库按 ID 解包，明文不入库。服装库默认从同级私有参考库读取解包密码。

```powershell
python tools/ref_query.py search "洋伞" --kind fashion --media --limit 5 --json
python submodules/image-maker-clothes/tools/unpack_media.py --only lolita-x-references
```

- **配对姿势** 出图前查 `submodules/image-maker-poses/INDEX.md`，用 `python -X utf8 tools/ref_query.py poses "动作词" --json` 检索各分类 catalog.json，打开同 ID 的 image 与 depth。绳缚、礼仪、囚禁（imprisonment）查 bdsm_pose，写真、性感（sexy_pose）查 bitch_pose，双人查 yuri_pose。扩库首选 Nano Banana 3，其次 Seedream。核对配对、留白与深度图白边，更新分类和总索引。废稿、报告不入采用集。
- **画风** `submodules/image-maker-artstyle`。用所选入口的 `--list-styles` 查启用项。优先读本机 `conf/config-styles.json`，版本化预设见子模块 `config-styles.json`，按 `ref_image` 找图，素材在 `references/`。Seedream 缺本地文件可回退到子模块。同步见第 9 节。

其他角度可查 `python -X utf8 skills/qwen21-nsfw-pose/scripts/gallery_poses.py list --query 站姿 --angle front --limit 5`：画廊目录在 `skills/qwen21-nsfw-pose/pose_library/gallery_poses/catalog.json`，`fetch` 后的图与深度图落在同级 `images/`、`depth/`。VNCCS 骨骼姿势用 `python skills/qwen21-nsfw-pose/qpose.py pose list --query <词>` 或 `python skills/qwen21-nsfw-pose/scripts/run_vnccs_ui.py --list-poses` 查，本机精选姿势 JSON 在 `skills/qwen21-nsfw-pose/pose_library/local_user_poses/`。

### 输出目录与复用

- 正式生图放 `data/<YYYYMMDD>/<子目录>/`，不要散放在仓库根。可指定目录的新批次建议用 `<批次>/references/` 存本次素材，`outputs/` 放成图，`prompts/`、`qa/` 放本批输入和复核图。清单记录来源 URL 或库内 ID、路径、配色、用途和对应成图。复用旧批次先查清单、`references/` 和图旁的 `*.style.json`。长期素材库不放临时产物。
- 未指定目录时，在当天目录下找 Seedream 的 `seedream/`、Nano 直出的 `nano-banana/`、GPT 的 `gpt-image-2/` 或 `gpt-image-2-autodl/`、官方 H3 的 `minimax-h3/`、MOSS 的 `moss-image/`。混合首图在 `seedream/`，第二步在 `seedream-gemini/<任务ID>/`，`head-reference.png` 是裁片。最终以 `saved_files` 为准。
- GPT 的 `--output-subdir "<批次>/outputs"` 相对当天目录，Nano 的 `--output-dir "data/<YYYYMMDD>/<批次>/outputs"` 相对运行目录。两者都可传绝对路径。固定入口沿用原目录，在清单中关联路径。SD 与 Fashion 见第 7 节。

### AIGC2D 生图参考图上传授权

我授权将我在本项目中明确指定为生图参考的原始图片上传到 `https://new.aigc2d.com`（AIGC2D），仅用于完成我请求的生图任务。

### 火山方舟 Seedream 生图参考图上传授权

我授权本项目的所有会话在按我的请求使用火山方舟 Seedream 生成 Tinkle 画风图片时，将 Tinkle 预设的全身画风参考图 `data/style-ref/tinkle-fullbody-candidate.png` 及该预设生成的灰度脸眼裁片（`face_eyes`）上传到火山方舟官方接口 `https://ark.cn-beijing.volces.com/api/v3/images/generations`。本授权适用于当前及后续任务，已有授权的参考图无需逐次向我确认。用途限于完成我请求的 Seedream 生图任务。

## 3. 生图与编辑入口

按用户指定的通道、尺寸、比例、画质和画风执行。先用 `--dry-run` 核对正文与附件顺序，只看预览则停止，正式出图去掉该参数。

| 用户说法 | 默认入口 |
|---|---|
| 指定 NAI / NovelAI / Novel AI | 先读 [NAI 专用指南](docs/novelai-prompt-guide.md)，按模型写英文标签、分角色正负词，用 `python tools/novelai_gen.py` 逐张生成。查额度用 `--quota` |
| “画一张”、只指定画风或指定 Seedream | Seedream 单模型 |
| “直接 Nano Banana 3”、“多参考图直出”、“只用 Gemini”或点名 `tools/nano_banana_gen.py` | Nano Banana 3 单模型 |
| “混合 SD+Gemini”、“混合 SD+Nano Banana 3”或沿用“用 Nano Banana 3 接口画” | Seedream 首图再用 Gemini 整图重画。明确要求直出或单模型对照时走上一行 |
| “用 GPT 接口画”、编辑已有图、从分析 JSON 创作 | 按下文区分 GPT 新图、整图编辑、分析生图 |
| “本机 WebUI”、Forge、SD 批量 | 第 7 节的本地工作流 |

### Seedream 单模型

```powershell
python tools/seedream_gen.py --list-styles
python tools/seedream_gen.py --style "<预设>" --prompt "<本次场景>" --dry-run
```

- 未指定画风时省略 `--style`。新画面用场景与预设参考一次生成，交付完整首图。用户要求编辑已有图片时才将其作为底图，重复 `--image` 可传多张，第一张必须是完整底图。
- App 入口为「生图 → 官方接口生图 → Seedream」。CLI 与 App 共用 `modules/others/official_image_api.py` 的 `prepare_official_prompt` 和 `generate_official_image`。预检重点看 `prompt`、`reference_images`、尺寸和水印。
- 附件顺序为用户素材 → 启用的画风裁片（`face_eyes`、`hair` 用灰度）→ 画风全图。`seedream_generation.style_images_enabled: false` 时仅用文字画风，保留用户素材。全图缺失或裁片校验失败先修预设。
- 画风用 `seedream_generation.style_prompt`，纯文字预设可用 `text_style_prompt`。`prompts/seedream/` 的预设条款补充眼形、发丝、衣料和光色。场景写清扎发结构与穿戴状态，默认设计只补未指定细节。带素材时按素材和正文限定编辑范围。
- `--size` 覆盖 App 保存的尺寸。CLI 默认 `"watermark": false`，用户本次明确要求才加 `--watermark`。App 的水印开关在「设置 → 官方接口」。凭据由本机配置或 `ARK_API_KEY` 读取。

### Nano Banana 3 单模型

```powershell
python tools/nano_banana_gen.py --prompt "<本次场景及各图用途>" --image "<素材1>" --image "<素材2>" --aspect-ratio 2:3 --dry-run
```

- 纯文字时省略全部 `--image`。这条路径直接调用 Gemini，无需 Seedream 首图、框选头脸或临时脚本。
- 按 `--image` 顺序编号。`--style` 自动把画风图附在素材后。自定义指令用 `--instructions`、`--post-instructions`。默认 `gemini-nano-banana-3`、2K、比例 auto。
- 多任务用 `--plan "<任务.json>"`（可重复或传数组），把正文、素材、指令和画风写在各任务里。只重跑失败项。见 `readme.md` 的 Nano Banana 3 小节。
- 分辨率用 `--resolution`，长正文可用 `--prompt-file`。`--retry-limit` 默认 0，网络超时后先核对已返回的文件和各任务状态，避免重复计费。

### Seedream → Gemini 混合流程

这里的 SD 指 Seedream。App 在「生图 → 官方接口生图 → Seedream → Nano Banana 3」先生成首图，再框选头脸重画。「图片分析 → 单图内容分析」也可选混合通道，按原始或优化后的分析提示词开始。

```powershell
python tools/seedream_gen.py --hybrid --style "<预设>" --prompt "<场景>" --dry-run
python tools/seedream_gen.py --hybrid --style "<预设>" --prompt "<场景>" --seedream-image "<首图>" --head-box <左> <上> <右> <下> --dry-run
```

1. 有素材时两步都按同一顺序传 `--image`。首次正式请求省略 `--head-box` 时只生成首图。`awaiting_head_box` 表示等待框选，从 `seedream_file` 打开首图。
2. 框住头顶、刘海、两侧发际线和下巴，避开手、衣服、大块背景。左右除以图宽，上下除以图高，得到 0–1 坐标。第二步复用首图，保持原场景、预设和素材编号。已知框时可在首次调用直接传框连跑两步。
3. Gemini 附件顺序为原始素材、启用的灰度脸眼或头发细节裁片、首图头脸裁片。用所选画风和正文指导整张重画。可用 `--gemini-model`、`--gemini-resolution` 覆盖第二阶段参数。交付第二阶段 `saved_files`，首图和脸裁片留作中间文件。

### GPT 新图、素材分析与整图编辑

```powershell
python tools/gpt_image2_gen.py --app-settings --mode generate --prompt "<本次场景>" --json --dry-run
python tools/gpt_image2_gen.py --site new.aigc2d --mode edit --image "<完整底图>" --prompt "<修改和保留内容>" --model "<可用模型>" --json --dry-run
python tools/analyze_fashion.py --image "<素材图>" --channel gpt --generate refined --style "<预设>" --dry-run
python tools/analysis_gpt_run.py --json "<分析结果>" --style "<预设>" --model "<可用模型>" --dry-run
```

- 新图用 `--app-settings` 读取 GPT 页保存的站点、模型、画风、尺寸、画质和格式。当次指定项分别用 `--site`、`--model`、`--style`、`--size`、`--quality`、`--output-format` 覆盖。站点与令牌分组决定可用模型，核对 `--list-sites`，需要查询时用同站点 `--list-models`，不要照搬旧实验的型号。
- 编辑将完整原图放在第一张 `--image`，每轮只接受完整新图或保留上一步整图。允许参考裁片示范笔触，禁止把编辑结果裁块、羽化或贴回。普通生图先交付首图，要求修线时可做一次整图定向编辑。
- 从素材创作时保留实际可见的姿势、接触、遮挡与构图。已有分析 JSON 就复用它。`tools/analyze_fashion.py` 与 `tools/analysis_gpt_run.py` 支持 `--first-pass-mode`（`auto`、`generate`、`edits`）；`analysis_gpt_run.py` 只跑首图用 `--first-pass-only` 并指定 `--output-dir`，检查实际重绘请求时用 `--effective-request-only` 搭配 `--base-image`，单看分析入口的预检不足以验证最终重绘正文。
- 若旧配置缺少 `apis.aigc-2d-gpt` 和 `gpt_image_workflow`，且本次沿用 AIGC2D 同站共享密钥，可仅在当前 PowerShell 进程设置 `$env:IMAGE_MAKER_AIGC_2D_GPT_BASE_URL='https://new.aigc2d.com/v1'` 和 `$env:IMAGE_MAKER_AIGC_2D_GPT_ENV_SLUG='aigc2d'`，显式传模型并先预检。专用密钥沿用原设置。

### MOSS-Image 可见水印

- 普通文生图和布局 JSON 均默认发 `"output_watermark": {"enabled": false}`，只有明确要求才启用。App 开关在「设置 → 官方接口 → MOSS-Image → 添加可见水印」。

## 4. 场景、画风与图像交付

### 表情与动作

按动作和接触点逐人写头朝向、视线目标、眼睛开合及嘴部反应。远景突出转头和节奏，近景补眉眼、面颊。只有需要时才看镜头。眼形与线条交给预设。核对表情与动作相容，保留用户指定及编辑范围外的细节。

### GPT 画风参考

- 明确主体、视角、焦点、发色、瞳色、服装主色。多人写清发起者、对象和接触点。画风图只示范画法，正文决定人物、场景与构图，内容图按附件顺序标用途。
- 沿用 B01 方法，在两三处焦点边界说明线条怎样沿形体连续、因遮挡或光线断开、区分前后。保留预设的线重、软边与笔触。
- 让 CLI `--style` 或 App 组装图像分工 → `prompt_gpt` 与按 `motif_enabled` 启用的 motif → 本次内容 → 渲染语言。条款优先 `generation_rendering_clauses`，再用 `repaint_clauses` 或按短版派生。

### 交付

成图和实验定稿逐张内嵌，先图后说明。不要交付预检清单或中间裁片代替成图。DSH Web 用仓库相对路径 `![成图](data/日期/子目录/文件.png)`，不用尖括号、`file://`、绝对路径或仅给文件卡片。其他客户端按其媒体规则。

## 5. 投稿、配图与队列

### JSON 必填项与分组边界

- 每份都写 `ai_source`，以首图实际通道为准。GPT 写 `ChatGPT`，其余写 `NovelAI`、`Gemini`、`Seedream`、`MiniMax`、`MOSS` 等。Seedream 首图再用 Gemini 重画仍写 `Seedream`。
- `age_limit` 生成 JSON 时由 `age_limit_evidence` 自动派生；4 档/吊袜带/短裙不升档；见 `docs/publish/AGE-LIMIT-RULES.md`。
- **默认一图一稿。** 仅当用户当轮主动要求同稿多页或明确分组时才写 `group_id`、`group_order`。同批、同风格、同主题或连续编号均不构成分组理由。保留既有分组，用户指定的组及 `uploading`、`uploaded` 组不得拆分。
- 独立投稿省略两个分组字段。明确同稿时共用 URL 安全 ID（字母、数字、连字符、下划线）。`group_order` 从 0 连续递增，0 为封面。例如首张加 `{"group_id":"flowers-0714","group_order":0}`，第二张同 ID、序号 1。其他投稿字段照常填写。
- chichi-pui 单图超出 `utils/publish_variant.py` 中的 `CHICHI_PUI_MAX_BYTES`（当前 10 MiB）时用 `ensure_publish_variant` 生成独立 WebP，保留原图。详见 `docs/publish/chichipui-10mb-webp.md`。分组前按实际上传文件累计字节数，优先看 `chichipui_image_path`，没有变体用原图。
- 新分组总量最多 **60,000,000 字节**。超限按原顺序切分，ID 加 `-1`、`-2` 等，标题加 `（1/N）` 等，各组从 0 重新编号，记下字节数、页数和 `split_from`。同步修改投稿 JSON 和队列，防止重启回填旧值。

### 入队前确认交付图

1. 拖图和拖 JSON 都走 `publish_server.py` 的配对逻辑。由图找 JSON 看 `find_metadata_json`，先查同名 sidecar，再查路径精确匹配及文件名 key。重复分析时注意文件名时间戳，不能单靠修改时间。
2. 由 JSON 找图看 `find_image_for_json`。先沿用队列已有配对，再查首图审计台账的 `selected_file` 和同目录匹配 key 的候选。生成流程里的 `source_image_path` 可能是输入素材。不能因文件存在就当成交付图，也不要随手选目录里最新的一张。无法唯一确定时停在配对环节。历史兼容见 `docs/PUBLISH-JSON-IMAGE-LOOKUP-FIX-20261009.md`。
3. 入队用既有 GUI、`add_json_to_queue` 或现有批量流程。确认最终图、JSON、平台、分组、页序与已有队列记录，避免把原图和 WebP 变体当成两条投稿。生成、写元数据、入队和向平台上传是不同操作，按本次请求的范围执行。

### 查组、拆组与恢复

- 发布服务默认端口 18765。接口契约见 `docs/publish_server_api.md`。按组查成员用 `GET /api/queue/group/<group_id>?all=1`。排查时别随意调用 `GET /api/queue/latest-pending`，它默认会把多图组占位为 `uploading`，chichi-pui 还会占用单张。
- `claim=never&with_base64=0` 可避免领取和返回图片数据，但缺失文件仍可能触发错误标记。严格只读盘点可用 SQLite 只读连接，不调用领取接口。实际发布时组内按 `data.group_items` 的顺序提交，完成后用 `PUT /api/queue/group/<group_id>/status` 更新对应平台。
- 只对用户没有要求却被误合并的批次使用拆组工具。先限定目录和组或 UUID 预演，核对范围再加 `--apply`。保留备份。拆组须同时清除 JSON 分组信息与队列字段，避免服务启动时从元数据回填。误拆用备份恢复，两种操作都不应改变图片及上传状态。

```powershell
python tools/ungroup_publish.py --dir "data/<日期>" --group "<误合并的组ID>"
python tools/restore_publish_groups.py --from "<备份库>" --group "<要恢复的组ID>"
```

## 6. 分析、生图、审计与断点恢复

### 按已有产物选择起点

| 现有材料 | 下一步 |
|---|---|
| 只有原图，需要分析或投稿 JSON | `python tools/analyze_fashion.py --image "<图>" --generate none --save-to-source --dry-run`。同目录保存仅配合不生成图片的模式。整目录可用 `--dir` |
| 已有完整分析 JSON，缺生成图 | 按第 3 节用 `tools/analysis_gpt_run.py`。先核对画风、尺寸、首图模式、目标目录和已有结果 |
| 已有结果日志、断点或过程图 | 列出任务与文件，再从存在的候选继续。不要把结果日志、分析 JSON、请求清单当成同一种输入 |
| 已有 GPT 首图，只缺精修或审计 | 先查 `*-refine.json`，复用候选或从失败阶段续跑，避免重复生成已完成的首图 |

```powershell
python tools/analysis_gpt_run.py --history-list "<日志、断点或目录>" --history-json
python tools/analysis_gpt_run.py --history-resume "<同一目标>" --task <任务号> --pick <过程图编号>
python tools/gpt_image2_gen.py --refine-record "<精修记录或产物路径>" --refine-resume-audit --dry-run
```

- 第一条只列清单。**第二条会实际续跑**，先核对任务号（从 1 开始）、过程图编号、文件和下一步工序。`--history-resume` 从选择的图建立分支，需要完整的生成断点，单独的实验 `request.json` 无法代替。`--history-publish` 用于人工选定过程图作为最终产物，与向投稿平台上传分开。
- 精修续跑可用 `--refine-stage` 指定阶段，省略时按失败断点恢复。第三条用于已有候选、审计失败的情形，预检确认后去掉 `--dry-run`。`--refine-force-candidate` 表示人工采用，不能当成普通重试。手工恢复后检查下游工序作用在新候选上，不能继续交付旧结果。
- GUI 与 CLI 复用 `modules/image_analysis/history_pickup.py` 和 `utils/generation_checkpoint.py`。以断点快照、阶段记录和磁盘上仍存在的产物为准。没有有效分析产物时从重新分析开始。旧断点的 `hands` 代表逐角色人体结构检查，范围不局限于手指。

### 首图审计与排障

- `utils/first_image_audit.py` 区分通过、明确打回、审计调用失败和取消。超时或接口错误不能证明图有缺陷。已有返回图就保留并标注未审完或警告，不因审计调用失败自动重画，也不把它写成“通过”。
- 明确不合格时按配置内的尝试上限处理，耗尽后检查候选与人工复核状态。记录实际采用文件、未采用候选及原因。排查“有图却标红”要区分生图失败、审计失败、明确打回和后续步骤中断。
- 先看 `utils/refine_state.py`、`utils/gpt_image_refine.py` 与 `utils/refine_delivery.py` 的阶段记录，再看 `docs/BILINGUAL-AUDIT-REFINE-DELIVERY-20261011.md`。审计详情保留原文和中文说明。比较恢复前后的源图、候选、最终路径和实际执行的步骤，避免只凭界面颜色判定。

## 7. 本机 SD-WebUI 与 Fashion 批量

### 本机 WebUI

1. 直接读 `conf/config-sd.json` 的 `sd_url` 和当前配置组，检查一次 `GET /sdapi/v1/options`，核对模型与附加模块。服务不可用时停止实际生图，无需重复探查整套 Python 环境。
2. 主题放 `prompts/sd-batch/<主题>.txt`，一行一条，`#` 开头为注释，`WxH|提示词` 可覆盖单张尺寸。统一用 `tools/sd_batch_gen.py`。先预检条数、比例、输出子目录和前缀，确认后去掉 `--dry-run`。

```powershell
python -u tools/sd_batch_gen.py --theme-file "prompts/sd-batch/<主题>.txt" --output-subdir "<子目录>" --prefix "<前缀>" --dry-run
```

3. 默认尺寸可用 `--width`、`--height`，配置组用 `--sd-group`。常用比例为 16:9＝1824×1024、9:16＝1024×1824、3:2＝1536×1024、2:3＝1024×1536、1:1＝1024×1024。文生图走 `/sdapi/v1/txt2img`，图生图看 `utils/webui_img2img_client.py`。
4. `build_payload` 从配置组装固定正向词、逐张内容、画风及负向模板，检查模型、VAE、采样器和 `webui_extra_payload` 的实际覆盖。输出在 `data/<当天日期>/<子目录>/`。
5. **补跑只提供缺失的提示词。** `--start-idx N` 仅控制输出编号，程序仍遍历传入文件的所有行。先盘点成功项，用剩余提示词、原前缀和子目录预检。跨日时留意日期目录已改变。非连续缺项需分段或单条补跑。

### Fashion 采集与生图

- 统一用 `python tools/fashion_batch.py --profile <画像名>`。主题增加到 `prompts/fashion-batch-themes.json`，配置角色、附加文案、采集来源、保存子目录、数量和分析开关。素材放 `data/fashion-collector/`。不为新主题复制脚本。
- 查 `modules/fashion_collection/` 下的 `collector_tab.py`、`collection_service.py` 和 `generation_plan.py`。已有采集包先看 `load_bundle_from_dir`，避免重复抓取。主题模板见 `docs/fashion-theme-spec-template.md`。

## 8. 开发入口与 GUI 约定

| 修改范围 | 先看哪里 |
|---|---|
| 主窗口、启动、Tab 连接 | `app.py` → `utils/startup_boot.py`、`utils/startup_splash.py`。后台导入重模块，主线程建窗口。`IMAGE_MAKER_NO_SPLASH=1` 可关闭启动画面 |
| 独立入口 | `make-pic.py` 负责赛博暖暖，`sd-make-pic.py` 负责 SD 单窗，`publish_server.py` 负责发布服务与拖放 GUI |
| 图片分析 | `modules/image_analysis/` 下的 `single_analyzer.py`、`batch_analyzer.py`、`analysis_pipeline.py` 分别处理单图、批量与无头编排。多图画风提取看 `style_analyzer.py` |
| 生图与编辑 | `modules/image_generation/` 下的 `prompt_generator.py`、`image_edit.py`、`char_design.py`、`single_gen_debug_tab.py`。GPT 专页看 `gpt_image2_tab.py`，缩略图看 `ref_image_grid.py` |
| 后端与模型 | `modules/others/api_backend.py` 封装共享 API，官方接口另查 `modules/others/official_image_api.py`。本地打标查 `utils/wd14_tagger.py`、`models/wd14/`，放大查 `utils/upscaler/` 与 `readme.md` 的模型放置说明 |

### 单图分析与队列

- 分析先产出共用结果，再按生成通道分流。GPT 首图请求复用 `utils/analysis_gen.py` 的 `build_first_pass_request`，不要在 Worker 再拼一套。混合通道另看 `modules/others/seedream_gemini.py`。修改共享逻辑同时检查 GUI 与 CLI。
- 全部所选工序完成后才标绿。分析线程退出时，`_pipeline_pending_for_hash()` 仍有任务就跳过兜底更新。检查 `_on_image_thread_stopped`、`_finalize_task_pipeline` 与 `_cleanup_post_thread`。生图失败或取消且无产物要收尾报错，不能停在等待最终产物。倒计时包含实际联网的生成、重试和审计步骤。
- 默认 1100×750 下保留预览拖放区、生成按钮、队列和日志。`controls_scroll` 内滚动选项，不接收拖放，不增加常驻行。GPT 保持工序与参数两行。窗口变高时，选项区按内容取高，多余高度分给 `bottom_panel` 的队列与日志。

### GPT 生图与编辑页

- 顶部参数用三行固定高度的横向布局，站点与模式、模型与尺寸、画质与格式及张数。避免网格最小宽度撑开页面。结果列表只显示文件名，超长时中间省略，完整路径放提示和日志。绿色预算行保持单行，明细放提示。
- 功能开关常驻横排，只折叠参数。生图和编辑均可选出图后重绘，重绘模式下开关仍可见但置灰。参数始终可用。切入重绘展示实际模板，退出恢复原文。提示词框最小高度 140，附件栏空时紧凑，有图时用单行 72px 缩略图，拖动顺序即提交顺序。
- 保存过的设置优先，只有未保存配置或用户恢复推荐时才套推荐值。色调校准没有有效目标时跳过并提示。不要恢复已停用的局部裁切贴回或双参考开关。重绘范围由整图指令约束，保留范围外内容和源图身份。

## 9. 画风接入、重绘与评测

- 改 GPT 画风注入前读 `docs/gpt-image-tid-style/BEST-PIPELINE.md` 与 `docs/gpt-image-tid-style/prompt-gpt-rules.md`。共用选择器在 `utils/style_ref_widget.py`，模式写入 `conf/config.json` 的 `style_ref_mode`。切换预设或刷新后重新验证参考图，无有效图时共享模式退回 `off`。本机 SD 不走该附件机制。
- `utils/styles.py` 的 `build_ref_gen_params` 返回头部指令、图后指令、附件路径列表。`off` 只发文字，`head` 在头部插入参考说明，`priority` 以参考图与短版规格为主，`interleave` 把参考说明放在图后。根据通道保留图文顺序，GPT 单段正文不能假设支持真正的交错输入。
- `utils/style_generation.py` 决定通道与样例方案，`utils/style_reference.py` 处理样例和细节图。传入实际内容图列表，检查附件编号与素材、预设全图、细节裁片一一对应。Gemini 参考优先模式可用专属 `prompt_gemini`，否则查 `prompt_gpt` 等回退字段。材质条款只对配置了 `gemini_surface_clauses` 的预设生效，不扩散到其他画风。
- 短版说明通过 `utils/style_gpt.py` 的 `validate_prompt_gpt` 校验。用 `python tools/convert_styles_gpt.py --check` 检查，`tools/compress_styles.py` 生成的 `prompt_compressed` 与 GPT 字段用途不同。修改后用 `python tools/sync_styles_to_submodule.py` 同步，核对差异后按项目约定提交到画风子模块。该脚本遍历本地预设，对已有条目按字段清单同步，新增字段或删除操作需另查是否生效。
- 重绘复用 `utils/gpt_image_optimize.py`、`generate_image_repaint` 和 `utils/post_process.py`。只看模板用 `python tools/gpt_image2_gen.py --repaint-show-prompt`。改 `prompts/gpt-image-optimize/` 前读 `docs/gpt-image-optimize/README.md` 第 5 节，按项目要求复验至少两次后再替换。
- 双图比较共用 `utils/style_similarity.py` 的 `compare_images`。`python tools/style_metrics_verify.py --similarity "<图A>" "<图B>"` 做本地比较。自动定位 `--locate-regions` 会调用文本 API。区域按 EXIF 转正坐标、绑定图片 hash，人工核对后复用。Gram v1、v2 不混比，缺依赖标 unavailable，不用零替代。指标不能抵消主体或视觉复核失败。见 `docs/style-extraction/STYLE-METRICS-GRAM-V2-20261006.md`。

## 10. 配置排障与验证

- **凭据**。实际环境变量优先于仓库 `.env`，再看配置回退。`setx` 不会更新已启动进程。图片节点使用 `IMAGE_MAKER_<节点名>_API_KEY`，连字符和点换成下划线，或用 `env_slug` 共用凭据。文本节点用 `IMAGE_MAKER_TEXT_API_KEY` 和 `IMAGE_MAKER_NSFW_API_KEY`。GUI 和 CLI 都要经过解析，检查来源时只报告变量名，保存时不把解析后的密钥写回配置。
- **连接超时**。先查 `utils/net_proxy.py`。`IMAGE_MAKER_ANALYSIS_PROXY` 优先于配置，`direct` 强制直连。默认 `analysis_proxy_enabled=false`，启用后用 `analysis_proxy_url`，启用但留空可跟随系统代理。分别核对分析、精修与图片请求用的客户端和超时预算。
- **测试污染**。检查 `tests/conftest.py`、`utils/output_isolation.py` 与显式输出路径。历史污染先 `python -m utils.output_isolation` 预演，确认列表后才加 `--apply` 搬迁。

按范围选 `tests/` 下的用例，如 `python -m pytest -q -p no:cacheprovider tests/test_analysis_channel.py`。

| 范围 | 重点用例 |
|---|---|
| 分析、代理、隔离 | `test_analysis_channel.py`、`test_analysis_proxy.py`、`test_output_isolation.py` |
| 通道与预设 | `test_official_image_api.py`、`test_nano_banana_cli.py`、`test_gpt_image2_cli.py`、`test_gpt_image2_api.py`、`test_style_reference_details.py` |
| 审计与恢复 | `test_first_image_audit_state.py`、`test_generation_checkpoint.py`、`test_refine_delivery.py` |
| 投稿与拆组 | `test_publish_server_groups.py`、`test_publish_server_image_lookup.py`、`test_publish_variant.py`、`test_ungroup_publish.py`、`test_restore_publish_groups.py` |

根文件按 UTF-8 实际字节计尽量控制在 32 KiB 以内，若新增下级指令文件，须为其留出空间。PowerShell 可用 `(Get-Item -LiteralPath .\AGENTS.md).Length` 检查。
