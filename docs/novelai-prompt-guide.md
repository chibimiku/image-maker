# NovelAI（NAI）生图和提示词指南

仓库根目录收到「让 NAI 画」「用 Novel AI 生成」「NovelAI 参考这个角色」时，使用 `tools/novelai_gen.py`。模型、尺寸、采样器和默认负向词与 App 共用。下文质量词和[八张同种子实测](novelai-mantis-comparison.md)对应 V4.5 Full。

## 从中文需求到一次生成

1. **确认任务范围**　只查余额用 `--quota`。只写词或看效果参数时停在 `--dry-run`。明确要求生成时，先用 `--check-config` 读取当前模型和密钥来源，再写词、预检、逐张提交。离线检查不验证令牌有效性。密钥在系统环境或仓库根目录的 `.env`，变量名 `NAI_KEY`。
2. **核对素材**　指定库内人物时按仓库 `character-image` 技能查索引、档案和原图。选一张能认清脸和衣装的图传给 `--image`。仅借画风时用 `--reference-mode style`，同图兼顾人设与画风用 `--reference-mode "character&style"`。另有独立画风时先用 `--list-styles` 查启用名并核对主图，用 `--reference-mode character --style <预设名>`。只要求文字风格时不加图。正式提交会上传所选图片。项目中的精准参考需要 V4.5。
3. **翻译成画面信息**　保留用户指定的构图、人物数量、服饰、动作和画风。把中文要求改写成英文标签，空间关系用一两句短英文补足。不要把“请你画”“参考附件二”、GPT 渲染条款、SD 的 `(word:1.2)`、采样参数或负向词贴到正向框。用户要求原样提交时保留原词。
4. **按模型写正负词**　单人可以只写一段。多人共用人数、机位、光色和环境，个人特征分段，负向段与正向段一一对应。确定画质后缀、负向词来源及是否画字。V4.5 Full 无特殊要求时可从 Light 起步。其他模型查下文官方表，避免照搬 Full 后缀。写实测比较时固定种子，每轮只改一个因素。
5. **核对实际请求**　检查 `model`、`input`、`v4_prompt`、`v4_negative_prompt`、`director_reference_descriptions`、附件顺序和尺寸。宽高均为 64 的倍数，最多 3,145,728 像素。常用竖图 832×1216、横图 1216×832、方图 1024×1024。未指定时沿用已保存设置。
6. **交付**　预检无误且本次要求生图时，用相同参数去掉 `--dry-run` 提交一次。按 `saved_files` 打开原图，检查人物、动作、视线、画风和文字，逐张展示。默认目录为 `data/<日期>/novelai/`。失败时保留请求信息，先查文件和余额，避免重复扣费。不要自动批量循环、重试或投稿。

## 两个写词示例

**单人**　“让 NAI 画一位穿黄色雨衣的短发女画家，在雨后的码头写生。”让姿势、眼神和手里的物体能对上。下面两行分别填入正向和负向框。

```text
1girl, solo, adult painter, short black hair, yellow raincoat, sitting, three-quarter view, sketchbook, pencil. She looks down at the page with a slight smile, drawing the boats with her right hand. Wet wooden pier, harbor, morning mist, watercolor, location, very aesthetic, masterpiece, no text
lowres, blurry, watermark, signature, extra hands, extra fingers, looking at viewer, multiple views
```

**多主体**　“让 NAI 画一位水手在灯塔旁举灯照向白海豹。”公共段写 `1girl, 1other` 和灯光落点，`girl` 段写水手服装与视线，`other` 段写海豹的形态和抬头动作。衣服只放在海豹的负向段。见[正负词成对示例](../prompts/novelai-example.json)第 2 条。

```powershell
python -X utf8 tools/novelai_gen.py --check-config
python -X utf8 tools/novelai_gen.py --list-models
python -X utf8 tools/novelai_gen.py --prompt-file novelai-example.json --index 2 --size 1216x832 --dry-run
python -X utf8 tools/novelai_gen.py --prompt-file novelai-example.json --index 1 --negative-prompt-file novelai-v45-full-uc-light.txt --dry-run
```

多条文件用 `--index` 从 1 开始选一条。负向词按命令行、JSON 条目的 `negative_prompt`、已保存默认值的顺序取值。留空的角色负向段可用连续两个竖线保留位置。需要复用时，把正负词放进同一个 JSON 对象。

## 战斗插画的三组起点

| 目标 | 正向提示词 | 负向提示词 | 参考图 |
| --- | --- | --- | --- |
| 角色识别与服装检查 | [V2](../prompts/novelai-mslavcrest12-mantis-v2.txt) | [V2](../prompts/novelai-mslavcrest12-mantis-v2-negative.txt) | 角色 0.85 / 0.50 |
| 强调 Puracotte 的眼睛、发丝和通透逆光 | [V3](../prompts/novelai-mslavcrest12-mantis-v3.txt) | [V2](../prompts/novelai-mslavcrest12-mantis-v2-negative.txt) | 角色 0.85 / 0.50，画风 1.00 / 0.85 |
| 法杖完整、战斗双方占比清楚 | [V5](../prompts/novelai-mslavcrest12-mantis-v5.txt) | [V5](../prompts/novelai-mslavcrest12-mantis-v5-negative.txt) | 角色 0.85 / 0.50，画风 1.00 / 0.85 |

V2 至 V5 是本次提示词版本号，模型始终为 V4.5 Full。表中数值依次为强度、还原度。这些是同一颗种子上的观察，换画风或场景要重新比较。

## 官方规则与本项目实现

1. **画质后缀**　[官方 Quality Tags](https://docs.novelai.net/en/image/qualitytags/) 给 V4.5 Full 的后缀为 `location, very aesthetic, masterpiece, no text`。放在场景段最后、第一个竖线之前，一次即可。需要画字时调整最后一项。项目直接提交正文，`qualityToggle=false`，不会补上网页开关的内容。勾选「NAI 标签格式」后，[文本生成模板](../prompts/prompt-generator-nai.md)会要求模型写入该后缀，仍应检查预览。
2. **负向词**　[官方 Undesired Content](https://docs.novelai.net/en/image/undesiredcontent/) 的 V4.5 Full Light 已保存为[可直接读取的原文](../prompts/novelai-v45-full-uc-light.txt)。Heavy 侧重进一步压制颗粒、色差、网点和标志。Human Focus 还关注瞳孔、异常发光和人体结构。Furry Focus 面向兽系图。项目按 `ucPreset=3` 提交自写负向词，须在预览中看到实际内容。上述实测使用自定义 V2 或 V5 负向词，未做 Light、Heavy、Human Focus 三者的对照。负向文件会覆盖默认负向词。
3. **分角色**　[官方 Multi-Character Prompting](https://docs.novelai.net/en/image/multiplecharacters/) 将人数、场景、构图、画风放在公共段。人物、怪物分别用 `girl` 和 `other` 起头，按画面从左到右排列。正负两栏都用 `|`，顺序完全一致。分段减少特征串位，无法保证武器接触。项目转换为 `v4_prompt` 和 `v4_negative_prompt` 的 `char_captions`，默认自动定位。
4. **强调**　[官方权重语法](https://docs.novelai.net/en/image/strengthening-weakening/) 用 `数字::词组::` 包围强调范围。超过 1 加强，介于 0 和 1 之间减弱。只强调最关键的动作，避免同时给怪物前肢和人物武器加全局权重。例子见下文。
5. **采样**　[官方 Steps & Guidance](https://docs.novelai.net/en/image/stepsguidance/) 提议从 5–6 附近探索引导值。此批固定 5、28 步、Euler Ancestral、Karras、1216×832、种子 82461722。比较写法先锁定这些参数，再比较不同种子。增加步数无法直接修正指向错误。
6. **分离参考**　[官方 Precise Reference](https://docs.novelai.net/en/image/precisereference/) 明确每张参考图每次另收 5 Anlas。角色图用干净的全身图或多角度设定图，画风图选择能清楚看到线条和材质的成图。V4.5 提高强度可能连姿势也一起带入。独立画风模式不能与 [Vibe Transfer](https://docs.novelai.net/en/image/vibetransfer/) 同时使用。界面、CLI 使用直观还原度，程序按[社区实测](https://www.reddit.com/r/NovelAi/comments/1o0gy7x/character_reference_via_api/)转换为 `1 - fidelity`，例如 0.85 在 PNG 中记为 0.15。

## 怎么写一场对战

先写「镜头能看到什么」，再写对应角色的动作。以下为可替换骨架。

```text
1girl, 1other, fantasy battle, side view, medium shot, 1.3::blocking, impact sparks::. [左方发起的动作和方向]. [兵器具体部位与敌方具体部位的交点]. [碰撞带来的反光或碎屑]. [环境、用光、笔触], location, very aesthetic, masterpiece, no text
| girl, [身份和少数辨识特征], [视线、眉眼、嘴部], [着装], holding staff. [两手间距与杆身倾角]. [杖头的结构、材质与朝向].
| other, [物种、尺寸、轮廓], [头和前肢的朝向]. [哪一处迎击或受击].
```

负向也要分工。公共段压制多视图、拼图、水印和画面劣化。人物段排除错误武器、背身和手部问题。怪物段排除人形、衣服和持械。若想要镰状前肢，只在人物负向排除镰刀。检查画面时逐条看手指是否绕杆、杆身能否连成直线、击中点是否有两件物体、眼睛是否看向对方。

## Puracotte 的取舍

- 本机启用名为 `puracotte-style-v2`，附件按战服三视图、画风全图排列。画风全图展示偏紫的有色轮廓线、大片柔和发束与局部亮斑、下虹膜反光、柔亮的玫瑰色肤影。不要把参考图的伞和服装写进角色段。
- V3 的强画风版最适合看面部。V5 把武器分成银色杆身、金属环和紫晶杖头，能保留典型法杖的形状。V4 的连续光束会遮住杖头与握持关系。画面需要读出武器时，先尝试小范围飞溅火星。
- 若画风开始改变角色发色或动作，先只调画风强度。若画面仍像设定图，检查首图是否误选「角色＋画风」。更多讨论见 [Reddit 精准参考参数经验](https://www.reddit.com/r/NovelAi/comments/1rcoauy/)。

## 项目操作

在「官方接口生图 → NovelAI」单独添加角色图，类型选「角色」，第二行选画风预设。看预览中的 `director_reference_descriptions` 是否按顺序为 `character` 和 `style`。本项目仅提交启用预设的主参考图，不拼接 GPT 长文和局部裁片。

```powershell
python tools/novelai_gen.py --list-styles
python -X utf8 tools/novelai_gen.py --prompt-file prompts/novelai-mslavcrest12-mantis-v5.txt --image "submodules/image-maker-characters/girls-guro/mslavcrest12/anchors/battle-turnaround-v1.png" --reference-mode "character" --reference-strength 0.85 --reference-fidelity 0.5 --size 1216x832 --steps 28 --scale 5 --seed 82461722 --negative-prompt-file prompts/novelai-mslavcrest12-mantis-v5-negative.txt --style puracotte-style-v2 --style-strength 1 --style-fidelity 0.85 --dry-run
```

只看原始角色时移除三个 `--style` 系列参数。实测命令默认带 `--dry-run`，未授权生成时保持离线。按 [官方 API 文档](https://image.novelai.net/docs/) 逐张手动发起。若遇到 HTTP 500，先查实际文件和余额，再查参数，避免重复计费。
