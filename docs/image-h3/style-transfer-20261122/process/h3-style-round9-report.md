# H3 画风迁移 · 第九轮（眼型：竖眼＋几乎没有眼白）

反馈：原作眼睛是竖着的，样本偏横向，且原作几乎没有眼白（只有眼角一点点）。

## 一、加的条款

```text
Eye shape follows <Picture 2> exactly: the eye opening is a tall vertical oval, clearly taller than wide (height about 1.3x its width), with a high convex upper lid; the iris is round (width/height about 1.1) and fills the opening from lid to lid so only a hairline of white remains at the inner corner; do not widen the eye horizontally, no white triangle beside the iris, no long horizontal almond outline.
```

## 二、测量与结果

| 组 | 虹膜宽高比 | 虹膜方块填充 | 虹膜旁近白占比 | 头部 CLIP |
|---|---|---|---|---|
| tinkle_reference | 1.14 | 0.35 | 0.1279 | — |
| base | 1.19 | 0.51 | 0.0057 | — |
| h93-soft-blush-hard-shadow | 1.37 | 0.41 | 0.0000 | 0.7349 |
| h94-vertical-eye | 2.04 | 0.71 | 0.0150 | 0.7548 |

虹膜宽高比用暗色连块测，上睫线会粘连（h94 反而 2.04），只能横向比较；竖/横以目检为准。

## 三、目检

- **h93**：眼睛比原图大一圈，但仍偏横，虹膜外还有明显白色区域。
- **h94**：眼睛明显变高变圆，虹膜几乎填满眼裂，只剩内眼角一线白；比 h93 更接近 tinkle 的眼型。

## 四、结论

- 眼型条款生效：h94 的眼睛明显变高变圆，虹膜几乎填满眼裂，只剩内眼角一线白；头部 CLIP 相似度 0.7548，是全部 82 组里最高（h93 0.7349、上一轮最好 h81 0.7508）。
- 自动判「竖/横」不可靠：虹膜暗块会和上睫线粘成一块，测出来的宽高比反而变大（h94 2.04、h93 1.37、tinkle 参考 1.14）。这个数字只能横向比较、且需要人工复核，最终以目检为准。
- 「眼角一点点白」可以用虹膜两侧近白像素占比来量（white-beside）：tinkle 参考 0.128、底图 0.006、h81 0.208（白太多）、h93 与 h94 分别 0.000 与 0.015——都比参考更干净，没有出现大片眼白三角。
- 仍然是同一套配方的延长线：固有特征 + 人脸维度（腮红改淡）+ 头发维度 + 硬边两值阴影 + 竖眼型条款，不写参考图配色；2× 画布 + 掩膜 + denoise 1.0 一次成图。
- 未解决：tinkle 的虹膜是「竖长的宝石」，h94 的虹膜偏圆；要再进一步得写「虹膜本身竖向拉长（高≈宽×1.15）」，但那会与「虹膜填满眼裂」抢注意力，需要单独试。
