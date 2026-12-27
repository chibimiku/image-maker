---
name: character-image
description: 从 data/char（submodule submodules/image-maker-characters 的本地链接）读取角色设定与三视图，按用户场景生成符合既有人设的图；可与 Lolita、画风及其他生图技能组合使用。
---

# 按既定角色设定生图

当用户点名 `data/char` 中的角色、要求使用项目角色，或要求按角色设定出图时使用本技能。从 Image Maker 仓库根目录工作。该目录按 `data/char/<category>/<asset_dir>/` 存放角色资产，角色列表以 `data/char/character_index.json` 为准；每条记录的 `profile_file` 指向完整档案（如 `data/char/characters.json` 或 `data/char/girls-guro/characters.json`），不要把当前角色写成目录唯一允许的角色。

角色库位于 git submodule `submodules/image-maker-characters`，本地 `data/char` 是指向它的目录链接（新检出先 `git submodule update --init submodules/image-maker-characters`，再 `python tools/link_char_submodule.py`）。创建新角色或使用角色前先查上述索引与已有档案；已有角色直接复用其 `id` 与素材，不要重复创建同名角色；新增角色按现有结构写入子模块并更新索引。

## 读取角色资料

1. 读取 `data/char/README.md`、`data/char/character_index.json` 与目标分类的 `README.md`；按角色的 `id`、中文名、罗马字或触发词确定人物，再读取该索引条目的 `profile_file`（例如 `data/char/characters.json` 或 `data/char/girls-guro/characters.json`）。需要保持关系、性格或场景连续性时，再读对应档案里的 `setting`、`relationship`、`personality`、`habit`、`secret` 等字段。
2. 按角色记录里的 `category` 与 `asset_dir`，逐位检查 `data/char/<category>/<asset_dir>/`。角色目录里的三视图是身体比例、脸型、发型、发色、瞳色与整体身份的视觉锚点；不要只看 JSON 摘要而遗漏图中可见特征。需要时打开全身三视图核对正侧背面。
3. 依据场景和用户指定的穿着，从目标角色档案的服装字段及对应提示词中选一套，再使用该角色对应的服装设定图。不要把三视图里的默认服装误当作所有场景都必须穿的衣服。
4. 双人或多人场景分别读取每个角色的资料和素材。共享服装或成对场景可以检查 `shared/`，并结合 `shared_jk`、`relationship` 里的配色和关系锚点；不需要的角色不要加入画面。

角色资产按二级分类组织：`data/char/<分类>/<角色目录>/`。当前分类为 `girls-daily`（花与宵）、`girls-guro`（R-18 故事设计角色）与 `girls-game-crossgate`（魔力宝贝 / Cross Gate）。`girls-daily` 的档案在根目录：`data/char/characters.json` 与 `data/char/README.md`；`girls-guro` 的档案在 `data/char/girls-guro/characters.json` 与 `data/char/girls-guro/README.md`；`girls-game-crossgate` 的档案在 `data/char/girls-game-crossgate/characters.json` 与 `data/char/girls-game-crossgate/README.md`。档案内相对路径以该档案文件所在目录为基准（索引里的路径为仓库根相对路径）。`girls-daily` 已知结构包括：`wen-wantang/`、`shen-qingqian/` 各自的三视图及 Lolita、日常、居家设定图，`lu-zhiwei/`、`tenkouin-shiki/` 的头像与 lookbook，`data/char/shared/` 的双人封面与夏冬制服图，`data/char/prompts/` 下各图对应的提示词，以及 `data/char/generation-manifest.json` 的素材文件、来源和画面参数记录；各分类的锚图结构见该分类的 `README.md`。以当前文件实际存在内容为准；新增角色优先使用索引/档案中的 `category`、`asset_dir`、`profile_file` 与 `reference_assets`，不要硬编码只支持固定目录。

## 组合人设与本次输入

- **角色身份稳定。** 将年龄与成年状态、身高差、脸型、发色与发型结构、瞳色、体态、代表色和能辨认身份的配饰作为角色锚点。提示词中写出本次画面实际看得见的锚点；多人时逐人绑定，避免发色、服装和动作串到另一人身上。
- **既定 CP 不可拆。** 画百合、双人或多人亲密图前，先读相关角色的 `relationships`、`relationship_note` 与分类 README。若角色已有既定 CP（如 A×B），默认禁止改为 A×C、A×B×C 或让第三者介入；只有用户本轮明确要求“拆 CP / 换配对 / 指定新组合”时才可按指定执行。未指定时保持原配，其他角色不入画。
- **性格要变成画面。** 从角色的 `personality`、`habit`、`relationship` 选与本次情境相符的动作、距离、表情和视线，不要把整段背景资料塞进提示词。由一个具体瞬间解释表情：谁先行动、另一人如何回应、接触点在哪里。遵循项目的场景表情规则。
- **本次要求决定变化项。** 用户输入决定场景、构图、动作、关系阶段、服装变化和其他新内容；角色资料用于让这些内容仍然像该角色。用户明确要求改发型、换装或 AU 时照要求执行，同时保留未要求改变的身份锚点。不要用“符合人设”为由擅自否定用户指定的场景或变化。
- **素材只承担它的职责。** 角色三视图和角色设定图提供角色身份、外观与对应服装结构；用户提供的内容图只按用户指定用途提供构图、动作或其他内容；画风预设参考图只提供笔触、线条、色彩、光影等画法，不能把画风图中的人物身份、发色、衣服、姿势或构图带进角色设定。

## 与其他技能协作

本技能负责角色身份和性格一致性；协作技能各自负责其领域，两边要求都要落实到最终提示词与成图。

- 与 `lolita-fashion-image` 合用时，角色技能确定“谁穿、谁是谁、性格怎样”，Lolita 技能确定本次 Lolita 衣装、搭配、服装参考、所选尺度及其流程。为角色选对应商品或设定图，并明确附件只控制衣服的结构、颜色、印花和材质；不能用商品模特替换项目角色。继续遵守 Lolita 技能的提问、档位和验收要求。
- 与画风预设或画风技能合用时，角色素材与画风素材要在提示词里**分别编号并明确用途**。例如：“图 1 是温晚棠三视图，只用于身份、脸型、蜂蜜金半扎侧辫和翠绿瞳；图 2 是她本次的服装设定，只用于衣服；画风预设参考只用于线条、上色与光影。人物身份、动作和构图按正文。”实际有几张附件就准确编号，不照抄示例编号。
- 与其他任务技能合用时，保留该技能的领域规则（媒介、服装、道具、镜头、输出格式等），再叠加本技能的人设锚点。发生冲突时，先遵守用户本轮明确指定的内容；不要默默舍弃任一技能的非冲突要求。

## 组装与检查

提示词按“附件角色与职责 → 每个角色的可见人设锚点 → 本次场景、动作、视线和构图 → 画风预设负责的渲染方式”组织。调用项目生图入口时遵守仓库 `AGENTS.md` 对应通道的流程；可用 `--dry-run` 时先检查提示词、角色附件、服装附件、画风参考的顺序与说明，再正式生成。

出图后打开实际成图，逐人核对：角色外观是否能辨认、两人设定是否串位、年龄与身高差是否合理、服装是否属于对应角色、动作和表情是否符合本次情境、画风参考有没有覆盖角色身份。若不符，针对具体错位修订提示词或按用户授权重画。交付时遵守仓库规则内嵌最终成图，并说明使用的角色和画风。
