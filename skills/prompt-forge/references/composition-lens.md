# 构图 / 视角 / 焦段 可选清单

Prompt 第 6 段必须从这里取：**视角 + 焦段 + 景别 + 构图法**，前四项至少给前三项。

## 1. 视角 (camera angle)

| 英文 | 效果 |
|---|---|
| eye-level | 平视，中性、亲密 |
| low-angle | 仰拍，主体强势、压迫感 |
| high-angle | 俯拍，主体脆弱、被审视 |
| overhead / top-down | 正俯视，平面化、图形感 |
| dutch tilt | 斜角，不安、动感 |
| over-the-shoulder | 越过肩膀，代入感、指向性 |
| three-quarter view | 四分之三侧，立体感最好 |
| from behind | 背身，悬念、留白 |
| worm's eye | 极低仰角，奇观感 |

## 2. 焦段 (focal length)

| 英文 | 效果 |
|---|---|
| 14–18mm | 强透视畸变，空间夸张，边缘拉伸 |
| 24mm | 环境感强，人物 + 场景并重 |
| 35mm | 纪实视角，接近人眼环境感知 |
| 50mm | 自然视角，最中性 |
| 85mm | 半身肖像，背景柔化 |
| 135mm | 空间压缩，背景压扁，主体突出 |
| 200mm | 偷拍感，极浅景深 |

## 3. 景别 (shot size)

extreme close-up · close-up · medium close-up · waist-up · full-body · wide establishing · extreme wide（人物极小，环境为主）

## 4. 构图法 (composition)

| 英文 | 用途 |
|---|---|
| rule of thirds | 通用，主体压在三分线交点 |
| centered symmetry | 庄重、仪式感、对峙 |
| leading lines | 画面有引导通道（路、栏杆、光影） |
| frame within a frame | 用门框/窗/树枝框住主体 |
| negative space on the left / right | 留白给文字或视线方向 |
| foreground occlusion | 前景虚化物遮挡，纵深强 |
| diagonal arrangement | 多人排布成对角线，动感 |
| S-curve / zigzag line | 风景、队伍、路径 |
| triangle grouping | 三人稳定构图 |
| shoulder-to-shoulder line-up | 群像、对比展示 |

## 5. 常用搭配（省事直接用）

| 目的 | 组合 |
|---|---|
| 单人英雄感 | low-angle + 35mm + full-body + centered symmetry |
| 单人肖像 | eye-level + 85mm + medium close-up + rule of thirds |
| 双人对峙 | eye-level + 50mm + waist-up + centered symmetry |
| 双人亲密 | over-the-shoulder + 85mm + close-up + negative space |
| 群像对比 | eye-level + 50mm + full-body + shoulder-to-shoulder line-up |
| 环境叙事 | high-angle + 24mm + wide establishing + leading lines |
| 悬疑开场 | from behind + 135mm + medium shot + foreground occlusion |
| 力量压迫 | worm's eye + 14mm + full-body + diagonal arrangement |
| 安静日常 | eye-level + 50mm + waist-up + negative space on the right |

## 6. 收尾固定项：主体位置（不是画幅）

**不要写纵横比、不要写画幅、不要写横竖朝向。** 收尾改成描述主体在画面内的位置和空间关系：

- `subject occupies the left third, empty space on the right`
- `the pair fills the center, cropped at mid-thigh`
- `a blurred foreground railing sits in front of the subject`
- `subject placed low in the frame, sky above`

这样模型知道怎么取景，画幅交给调用方（工具参数或用户）决定。

## 7. 注意

- 视角、焦段、景别三者**不要互相矛盾**：`worm's eye + 200mm + extreme close-up` 自相冲突（极低仰角拍特写会糊成一堆下巴）。
- `wide establishing` 就别写 `shallow depth of field`。
- 焦段和景深要一致：`135mm` 才配 `shallow depth of field`；`24mm` 应写 `deep focus`。
