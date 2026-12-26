# i2yqni-style：ɪɴᴏʀɪ 🍒（@I2yqnI）画风预设入库（2026-12-26）

## 来源与素材

- 素材归档：`data/20261226/i2yqni-x/`（236 张本人推文原图、逐图 manifest、联系表、`index.html`、note 三篇提示词文章）。
- 精选画风参考：`data/style-ref/i2yqni/`（18 张原图 + `STYLE.md` + `manifest.json`）。
- 账号状态：2026-12-25 公告从 zeta 及 AI 插画圈卒业，账号删除预定；本预设备份画风供后续调用。

## 预设条目 `i2yqni-style`

- 写入 `conf/config-styles.json`（42 → 43 条，仅新增该键，其余条目逐字段断言不变）。
- 同步到 `submodules/image-maker-artstyle/config-styles.json`（42 → 43 条，仅新增该条；未带入同步脚本对其它 35 处 `ref_image` 的偏差改动）。
- 参考图：`submodules/image-maker-artstyle/references/i2yqni-2127663055320514932.jpg`（原推 https://x.com/I2yqnI/status/2127663055320514932 ，原图 832×1216，sha256 `96839b45372d6067417a08525f1c1910ee4ad57c2a3de20bf1161f9a83519edd`）。
- 参考内容排除：该图的浅米色双马尾角色、鹿角状冰头饰、白色毛领披风、浅蓝百褶裙、冰湖雪山夜景、水晶簇、雪花/铃铛、行走姿势与手部星芒。
- 局部参考（`reference_details_enabled: true`）：
  - `face_eyes`：`[0.345, 0.215, 0.565, 0.305]`
  - `hair`：`[0.27, 0.14, 0.74, 0.3]`
  - 两个裁片 `source_sha256` 均绑定上述原图哈希；运行时生成在 `cache/style-reference-details/`。
- 字段：`prompt`（2393 字符，完整说明）、`prompt_compressed`（1031）、`prompt_gemini`（1053）、`prompt_gpt`（8 字段短版 659 字符）、`generation_rendering_clauses`（7 条）、`repaint_clauses`（7 条）、`seedream_generation`（各渲染子提示词 + tonal_rendering）、`source`。
- 条目源文件另存：`data/style-ref/i2yqni/style-entry.json`。

## 提取方式与边界

- 本次为**人工提炼预设**，不是 App「多图画风提取」的多轮迭代运行，也不是模型权重训练或自动评分入库：
  - 依据 18 张精选参考的直接观察、236 张全量联系表、公开 note 提示词与配布帖信息人工归纳画法；
  - 未进行多轮候选生图、视觉评分、GPT/Gemini 对比或线上成图测试，不能宣称跨场景稳定复现；
  - 参考图原帖注明「お借りしました」（衣装提示词借用），预设仅以它作渲染语言参考，并在 `reference_content_exclusions` 明确排除其角色与服装等具体内容。
- 未改写其它条目、未改动全局配置/重绘配置；未 commit、未 push。运行中的 App 需重启后才能在下拉里看到新画风。

## 本地验证（离线）

| 检查 | 结果 |
|---|---|
| `python -X utf8 tools/check_style_profiles.py --style i2yqni-style --all-samples --output data/20261226/i2yqni-x/style-preset-check.json` | `styles=1, records=16, errors=[], warnings={}` |
| `python -X utf8 tools/convert_styles_gpt.py --check` | `i2yqni-style 659 字符 [OK]`（另有 2 个既有不合规条目 `iris-mix-style`、`inf-nikki-v1`，与本次无关） |
| `git -C submodules/image-maker-artstyle diff --stat` | `config-styles.json | 102 +++`（仅新增一条） |
| 运行时 `load_styles_file` / `build_ref_gen_params` | 条目存在且启用；参考图 1 张 + face_eyes/hair 2 张裁片，共 3 个附件 |

## 待办（如需继续）

- 用 `tools/seedream_gen.py --style i2yqni-style`、GPT/Gemini 入口做实际迁移测试，验证跨场景泛化后再决定是否调参（当前未运行付费生成）。
- 如要更强的风格还原，可跑 `tools/style_extract.py` 多轮提取并以结果替换本手写提示词。
