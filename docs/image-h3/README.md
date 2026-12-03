# MiniMax H3 Image · 画风迁移实验

本目录收 H3-Image（MiniMax 的开源权重，跑在 ComfyUI 里）的画风参考实验记录。

| 子目录 | 内容 |
| --- | --- |
| [`style-transfer-20261122/`](style-transfer-20261122/) | 2026-11-22 这一整场：105 个生成配置、三条技术路线的对照、画风相似度评估方法、眼型/眼白/高光的逐项修订 |
| [`editing-20261122/`](editing-20261122/) | H3-Image 的编辑能力测试：改表情、跑步、侧面、单膝持剑、攀爬、走远、冰傀儡袭击/打倒、换装（9+2 项） |

## 一句话结论（2026-11-22 场）

**H3 的参考图机制只能把整张图往目标画风推约三成；路线选择（原生双参考 / 画风图只进 Qwen / RefMod）在像素级等效，真正起作用的是提示词维度与画布分辨率。** 单张参考下头部相似度上限约 0.755（底图 0.701），再往上需要 LoRA 或整图重绘。

## 怎么读

1. 先开 [`style-transfer-20261122/report.html`](style-transfer-20261122/report.html)——汇总页，含路线对比、ownership 实测、提示词演进画廊、指标口径。
2. 要看结论细节：[`process/h3-route-summary.docx`](style-transfer-20261122/process/h3-route-summary.docx)（路线归纳）与各轮报告。
3. 要复现：`scripts/` 里的打分与跑批脚本，配合 `data/` 里的指标快照。

原始大图（266 个 PNG，约 15 GB）不随文档归档，留在 `data/test-result/20261122/h3-image-4080/`，汇总页里给了路径。
