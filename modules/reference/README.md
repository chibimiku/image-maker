# 图像参考资料入口

这里是应用的资料页代码。数据由 [image-maker-reference 子模块](../../submodules/image-maker-reference/README.md) 和 [服装库](../../submodules/image-maker-clothes/README.md) 维护。

## 按用途查找

在应用的「资料 → tag速查」选择数据源，或在项目根运行下方命令。成人资料与日常服饰分开检索。使用成人条目时仅涉及明确成年、知情自愿的角色。

### 成人主题与双人场景

| 想找什么 | 入口 | 检索条件 |
|---|---|---|
| 龟甲与菱纹、捆绑姿态、尾巴塞、入体跳蛋 | [图解与产品图](../../submodules/image-maker-reference/sources/rope-props/README.md) · [15 条图鉴](../../submodules/image-maker-reference/datasets/bondage/rope_props.json) | `--dataset rope_props --media` |
| 主导与回应、调教礼仪、沟通、服装 | [场景速查](../../submodules/image-maker-reference/sources/bdsm-scenes/README.md) · [36 条场景](../../submodules/image-maker-reference/datasets/themes/bdsm_scenes.json) | `--kind bdsm --dataset bdsm_scenes` |
| 模拟拷问、K9、郊狼与排泄控制拟演 | [四组分镜](../../submodules/image-maker-reference/sources/bdsm-scenes/staging.html) · [表演说明](../../submodules/image-maker-reference/sources/bdsm-scenes/staging.md) | `--dataset bdsm_scenes` |
| 束缚形式、道具、家具、角色术语 | [81 条 BDSM 术语](../../submodules/image-maker-reference/datasets/bondage/bdsm_reference.json) | `--kind bdsm --dataset bdsm_reference` |
| 道具外形与分类 | [成人道具](../../submodules/image-maker-reference/datasets/props/sex_toys_props.json) | `--kind prop` |
| 成人动作与姿态 | [姿态](../../submodules/image-maker-reference/datasets/intimacy/sexual_positions.json) · [行为](../../submodules/image-maker-reference/datasets/intimacy/sex_acts.json) | `--kind pose,act` |
| 双人关系与互动 | [生活构图](../../submodules/image-maker-reference/datasets/people/wlw_life_refs.json) · [成人主题](../../submodules/image-maker-reference/datasets/intimacy/lesbian_positions.json) | 分别使用 `--kind wlw` 和 `--kind lesbian` |
| 成人题材分类 | [主题词表](../../submodules/image-maker-reference/datasets/themes/taboo_themes.json) | `--kind taboo` |

```powershell
python tools/ref_query.py search "调教" --kind bdsm --json
python tools/ref_query.py search "礼仪" --dataset bdsm_scenes --json
python tools/ref_query.py show bdsm:collaring_ceremony --json
python tools/ref_query.py prompt bdsm:service_protocol bdsm:positive_feedback --json
```

### 服装、绘画与配色

- [洋装书目与找图站点](../../submodules/image-maker-clothes/sources/lolita-x-references/research.md) · [真人搭配图册](../../submodules/image-maker-clothes/sources/lolita-x-references/index.html)
- [衣装研究](../../submodules/image-maker-clothes/sources/wardrobe-research/WARDROBE-README.md) · [各风格提取笔记](../../submodules/image-maker-clothes/sources/wardrobe-study/)
- [Krita 绘画手册](../../submodules/image-maker-reference/sources/krita-anime-painting/HANDBOOK.md)
- [配色知识和色卡](../../submodules/image-maker-reference/sources/color-knowledge/) · [配色研究](../../submodules/image-maker-reference/sources/color-study/)

## 安装、解包与检索

从项目根运行 `git submodule update --init submodules/image-maker-reference submodules/image-maker-clothes`。图片缺失时运行 `python submodules/image-maker-reference/tools/unpack_media.py`。洋装图册用 `python submodules/image-maker-clothes/tools/unpack_media.py --only lolita-x-references`。

检索示例为 `python tools/ref_query.py search "洋伞" --kind fashion --media --json`。迁移对照表见 [migration.json](../../submodules/image-maker-reference/sources/migration.json)，路径相对 Image Maker 项目根。模型实验报告、应用截图、运行提示词、测试夹具和独立画风子模块保持原职责。

服装按类型检索，如 `python tools/ref_query.py search "情趣内衣" --category lingerie --media --json`。JK 制服用 `--category jk`，汉服用 `--category hanfu`。[各类对应图包](../../submodules/image-maker-clothes/README.md)。
