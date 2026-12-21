# 动作与姿势素材库（lolita-fashion-image）

用于在用户没有指定动作时，先让用户从现成姿势素材里挑，而不是默认画站直看镜头。姿势库给身体结构，女性人像摄影资料给景别、留白、引导线和镜头角度；两者一起决定最终构图。

用户口语里说的「sex pose 参考图」「dsh-spicy 下面的性感姿势图」，在本机对应下面这个 `qwen21-nsfw-pose` 图谱；DSH-Spicy 的安装目录和远程部署目录本身没有单独存放这套图。

## 1. qwen21-nsfw-pose 姿势图谱

- 技能目录：`C:\Users\1\.dsh\skills\qwen21-nsfw-pose`
- 总目录：`pose_library/gallery_poses/catalog.json`（1,439 条多角度白模线稿，288 组）
- 四大体系：
  - `上半身单人`（400 条）
  - `全身单人・性感系`（399 条）
  - `全身单人・标准系`（365 条）
  - `双人缠绵`（275 条）
- 常用检索词：`站姿`、`坐姿`、`跪立`、`趴卧`、`侧卧`、`抬腿`、`后仰`、`扭身`、`性感`、`骑乘`、`后入`。
- 技能目录下运行：

```powershell
python qpose.py gallery list --query "侧卧" --json
python qpose.py gallery fetch --id "full_sexy_P046_side" --json
```

下载的图在 `pose_library/gallery_poses/images/<id>.png`，缩略图在 `thumbs/`。可把选中的图复制到本次批次的 `pose_refs/`，并把姿势 id、中文姿势名和角度写进 `manifest.json`。

常用示例（完整列表以 catalog 为准）：

| 用途 | 参考 id | 姿势名 |
|---|---|---|
| 侧身 S 曲线站姿 | `full_sexy_P001_side` | S形站姿・胯部侧顶 |
| 单膝跪 | `full_sexy_P035_front` | 单膝跪・手放大腿 |
| 侧坐、单手后撑 | `full_sexy_P016_side` | 侧坐・单手支撑・身体柔弯 |
| 双臂上举、扭腰 | `full_sexy_P011_front` | 双臂上举伸展・扭转腰身 |
| 侧卧、单腿弯曲 | `full_sexy_P046_side` | 侧卧・强调腰线・单腿弯曲 |
| 双人一组 | `pair60_P017_*` 等 | 双人缠绵体系，按 `pair60_` 前缀检索 |

如果后续使用 Qwen 的姿势控制，按 `qwen21-nsfw-pose` 自己的路线执行：照片或人物插画不适合当精确姿势参考，优先用白模线稿或 VNCCS 3D 人偶；不要让参考图把服装脱掉。

## 2. image-maker-reference 和 image-maker-clothes

项目内的统一参考资料库，包含 pose / act / fashion / wlw / lesbian / bdsm / prop / taboo 等 kinds。先查本地索引，需要图时再解包。

```powershell
# 姿势/动作
python tools/ref_query.py search "跪坐 回眸" --kind pose --media --json

# 服饰搭配
python tools/ref_query.py search "洋伞" --kind fashion --media --json

# 看某条的完整标签
python tools/ref_query.py prompt <id...> --json

# 查看图
python tools/ref_query.py show <id> --json
```

图片按 `library` 分库，优先读 `media[].absolute_path`，缺失时解包：

```powershell
python submodules/image-maker-reference/tools/unpack_media.py
python submodules/image-maker-clothes/tools/unpack_media.py
```

使用原则：

- 姿势库图片只用于**观察和文字描述**（头朝哪、手在哪、哪条腿弯、肩胯如何错开、镜头角度和留白）。
- Seedream / GPT 等文生图只把商品衣装图和画风参考发给模型；除非所选通道明确支持姿势控制（如 Qwen 的 VNCCS、ControlNet/pose transfer），不要把真人照片或裸露白模直接当人物参考上传，以免模型把参考人物的脸、身体或裸体带进成图。
- 命中条目后把原页面/来源与本地路径记录到本次批次的 `references/` 或 `pose_refs/`，不要把整段标签原样堆进提示词；转成画面可见的动作和遮挡描述。

## 3. 主动询问模板

同批只问一次，可与尺度/画幅/张数合并；写最终提示词前完成：

> 这轮要指定动作/构图吗？可以从这些素材库里挑：
> 1. `qwen21-nsfw-pose` 姿势图谱（全身单人・性感系 / 双人缠绵 / 站姿 / 坐姿 / 跪立 / 趴卧等，可按关键词或编号选）；
> 2. `submodules/image-maker-reference` 与 `submodules/image-maker-clothes`（pose / act / fashion / wlw / bdsm 等，可检索）；
> 3. 你直接给动作、构图或本地参考文件夹；
> 4. 不指定，由我按场景设计，会避开默认站桩，并把动作和取景写清楚。

用户说「你定」「随便」「不用问」或已给出动作时不再追问。由你定时，主动选择与衣装、画风、画幅相配的明确动作（坐、跪、侧卧、回身、抬手、持道具等）；只有用户点名站姿或场景确实需要时才用简单站直，并在提示词和记录里写明理由。

## 4. 融入最终提示词

- 逐肢写清：头朝哪、眼睛看哪里、左右肩和胯如何错开、双手在做什么、哪条腿弯哪条腿伸、脚尖朝哪、镜头机位与画面留白。
- 站姿用 S 曲线、单腿重心、前膝微曲和不对称手位；坐/跪/卧要让身体形成斜线，给横向或竖向留白。
- 横构图优先考虑躺、卧、坐姿或侧身展开的站姿，把魔法阵、飘带、道具或景深留给另一侧；不切手腕、膝盖、脚踝。
- 不要写「性感姿势」「漂亮构图」这种空词；用可见的几何关系和遮挡替代。
