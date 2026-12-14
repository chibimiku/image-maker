# Tinkle 下一轮测试计划

本轮优先看换人物、发型和视角后，眼睑、虹膜、鼻口和发束的画法能否保留。用户明确写红瞳时，能看出是红眼即可。没有指定的色调和饰品不扣分。最终使用方式仍是选画风、写场景、直接出一张。

## 第一批，8 张新图

以下编号沿用[卷发实验](tinkle-curls-20261212.md)。已离线核对 6 张旧图和对应参考附件，GPT 同题提示一致。复用旧图只做初筛，跨批次的差异也可能来自随机性和服务端变化。

### GPT Image 2.6 Sunburst C，4 张

检验单眼去色能否保留彩色参考中宽而透的虹膜，同时允许用户换瞳色。粉发全图始终彩色，后接蓝发作品的单眼和发束。同题保持文本、顺序、裁片坐标、模型和画质不变。竖图 1248 × 1664，横图 1664 × 1248，xhigh。

| 单眼 | 发束 | 温室仰视红瞳 | 列车横图琥珀瞳 |
| --- | --- | --- | --- |
| 彩色 | 彩色 | 复用 GER | 复用 GEW |
| 灰度 | 彩色 | 新图 1 | 新图 2 |
| 彩色 | 灰度 | 新图 3 | 新图 4 |
| 灰度 | 灰度 | 复用 GBR | 复用 GBW |

先在发束相同的条件下比较眼睛，再在单眼相同的条件下比较发束。特别检查红瞳下能否维持上睑收尖、虹膜下部连续亮面、极轻的下眼线和小嘴。只灰头发的一组用来判断眼睛变窄是否也与发束参考有关。若只能改善颜色却损失眼脸特征，不将其定为通用方案。

### Nano Banana 3，4 张

固定上轮 D 的粉发全图、同图彩色脸眼和蓝发全图，沿用 R7 改写版、2K、2∶3、关闭额外脸部增强。一次只替换一个画法段，保留脸型、光色、场景和附件分工。

| 画法段 | 温室仰视红瞳 | 图书馆俯视绿瞳 |
| --- | --- | --- |
| 原版 D | 复用 NDR | 复用 NDV |
| 只换眼睛段 | 新图 5 | 新图 6 |
| 只换头发段 | 新图 7 | 新图 8 |

**眼睛段**拟用以下英文替换原第 2 段。原段强调眼睛始终大而竖直张开，可能和俯视题的垂睑要求冲突。看上睑是否自然遮住部分虹膜，目光能否随信封向下，同时保留明暗结构。

> Follow the expression and gaze in the scene. Let the upper lid overlap the iris naturally for that angle. Draw a fine tapered upper arc ending in a few separate lashes, with a barely marked lower edge. In the requested eye colour, merge the pupil softly into a deep translucent upper band. Open the lower iris into a broad, nearly clear luminous facet with a fine tinted rim and two unequal reflections.

**头发段**拟用以下英文替换原第 3 段。让同一种笔触分别沿卷发和低发髻走向延伸，观察高光内部是否还能看见细线。

> Follow the hairstyle and exposed hairline in the scene. Build each lock from fine parallel tinted strokes curving with its volume. Carry individual lines through a narrow broken ribbon of light across the crown. Stagger the glints between neighbouring locks, leave slim dark gaps and let a few translucent strands separate at the edges and tips.

## 第二批，最多 4 张新图

每个模型最多选一个有希望的方案，和其基准分别在下列同一新场景重跑一次。两张都用当次的项目单图生产入口组装，先离线核对附件和提示，确保只有计划中的变量不同。GPT 基准为彩色 E，Nano 基准为原版 D。若某模型没有候选，省下该模型的两张。两个局部修改尚未一起测试，不直接合并。

> 横幅近景。成年女装订师穿墨绿色围裙，黑发松松编成一条侧辫。她在画面右侧俯身，从严格朝左的侧面看向左侧书脊上刚刚断开的金线。只见一只眼睛，眉尾轻抬，嘴唇微张，手里的针停在线头旁。

这题不指定瞳色、眼位坐标或倾头角。验收单眼轮廓、视线、辫子细线和鼻口简化。上一轮 Nano 严格侧脸请求超时，记为缺图。此次用新场景做配对比较。单眼侧面无法验证正面双眼关系，不据此推断所有视角。

## 判断与停止条件

1. 隐藏方案名，随机排列同题首图。先看原图，再看等比例眼脸和头发局部，不旋正或镜像。分开记录眼睑与虹膜、鼻口与脸型、发束与高光三项的优劣或平局。
2. 单独记录明确要求是否满足。若复刻参考头姿使正文动作不成立，即使局部很像也不作为泛化成功。若缺图，标为未验证。饰品和环境色只有与正文冲突时才记录。
3. 候选在两道初筛题中至少一题画法更近、另一题没有明显退步，且没有新增正文冲突，才进复测。GPT 若画法打平、红瞳明显改善，也可作为指定瞳色时的候选复测。
4. 复测未过就保留现状。复测通过只记为 Tinkle 候选，单条件一张不能估计稳定胜率。评估重复性、其他画风以及实际 App 默认首图仍需另做测试。

第一批计划 8 次提交，第二批最多 4 次。关闭自动重试，不因不满意重抽。超时或断线单独记录，未收到图也可能计费，计划内不追加提交。测试不改保存的设置或默认预设。

[上轮接口组装脚本](../data/test-result/20261212/tinkle-curls/run.py) · [上轮原图及局部](../data/test-result/20261212/tinkle-curls/compare.html) · [最初的侧脸对照](tinkle-transfer-20261212.md)
