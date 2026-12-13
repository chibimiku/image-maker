# 二次元成图画风迁移的研究先例与开源实现

[任务说明](README.md) · [实验协议](protocol.md) · [验收与交付](evaluation.md)

2026-12-13 调研。现有研究分别覆盖了画师风格转换、脸部局部匹配和低显存全图处理。暂未找到同时验证过多画师免训练迁移、指定区域外像素不变、2K 整图以及 8 GB 显存的完整工具。以下是论文和作者项目的证据，尚未在目标笔记本上复现。

## 第一批要试的四个实现

| 优先范围 | 实现和资料 | 已有能力 | 在本项目中验证什么 |
|---|---|---|---|
| 局部 L2 / E | [Spatial NST 第三方 PyTorch 实现](https://github.com/GatinM/neural_style) · [Gatys 等，CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Gatys_Controlling_Perceptual_Factors_CVPR_2017_paper.pdf) | 通过空间引导限制风格统计的匹配范围 | 虹膜、眼睑、皮肤能否分开处理，避免纹理污染。另行验证可写范围外像素完全不变 |
| 局部 L3 / N | [NNST-Opt 作者代码](https://github.com/nkolkin13/NeuralNeighborStyleTransfer) · [论文](https://arxiv.org/abs/2203.13215) | 匹配局部神经特征并优化图像 | 发束细节能否改善。作者估计 512 方图约 6 GB、1024 方图约 12 GB，从单块开始，避免直接跑整张 2K |
| 全图 F1 / F3 | [MicroAST 作者代码](https://github.com/EndyWon/MicroAST) · [AAAI 2023](https://arxiv.org/abs/2211.15313) | 预训练的轻量级任意风格迁移网络 | 用作快速整图基线，检查是否把细线抹平、改变发瞳色或引入油画纹理 |
| 全图 F2 | [URST 作者代码](https://github.com/czczup/URST) · [AAAI 2022](https://cdn.aaai.org/ojs/19916/19916-13-23929-1-2-20220628.pdf) | 在适配的网络中使用缩略图统计引导原尺寸分块，仓库提供多种算法的测试入口 | 先试 Huang2017AdaIN，检查共享统计对接缝、局部色偏和全图一致性的作用。不能假设任意网络均可直接套用 |

按[协议](protocol.md)先测局部，再测全图。已有实现可作为基线。先检查许可证、权重来源和环境兼容性，第三方项目放独立实验目录，避免改变 App 环境。记录版本或提交号、权重校验值、运行参数和必要的兼容性修改。若某实现缺权重、依赖不兼容或超显存，记录原始错误与已尝试的调整，继续其余独立实验。区分作者实现、第三方复现和自研近似方法。

## 为什么把造型和表面画法拆开

- [东京大学与 BOOK WALKER，SailormoonRedraw，2022](https://ken.ieice.org/ken/paper/20220221QCIL/eng/) 利用多位作者重绘同一角色的数据，以监督学习验证保留角色身份时同时改变脸部结构和纹理的可行性。题材和训练条件有限。借鉴其同内容对照思路，让 A、B、C、D 共用一张底图，观察几何调整是否有独立收益。
- [Disentangling Style and Content in Anime Illustrations，2019](https://arxiv.org/abs/1905.10742) 用统一的生成网络分离二次元内容和画师风格，作者报告涵盖千余位画师。[论文图 4](https://vgl.ict.usc.edu/Publications/2019/Disentangling%20Style%20and%20Content.pdf#page=8) 可看转换示例。未据此推断能直接泛化到任意新画师。通用网络训练留作后续研究。
- [AnchorHandoff，2026](https://www.mdpi.com/2076-3417/16/13/6703) 将动漫图像的局部拖动与参考画风注入分阶段执行。方法涉及扩散模型和针对内容图的 LoRA 拟合，[项目页](https://github.com/KERUkun-kun/anime-drag-style-editing) 调研时仍有发布准备说明。首轮只借鉴处理顺序与关键点保护。

## 多张原作与局部迁移

- [Stylizing Face Images via Multiple Exemplars，2017](https://faculty.ucmerced.edu/mhyang/papers/cviu17_style.pdf) 在多张参考中寻找局部对应，再进行多尺度对比度迁移。原研究处理摄影人像。它启发了 R1–R3 检索对照，当前方案不要求复现论文的完整优化过程。
- [FaceBlit，2021](https://dcgi.fel.cvut.cz/en/publications/2021/texler-cgit-faceblit/) 有[作者代码](https://github.com/AnetaTexler/FaceBlit)。通过关键点等引导局部笔触对应，原场景为真人脸部视频。先验证手标动漫眼角与发际线对齐是否可信。若出现参考刘海、固定高光或视线被复制，记录为内容泄漏。
- [Graphinica，SIGGRAPH Asia 2024](https://dev.graphinica.com/en/projects/style-transfer/) 用传统纹理合成把绘画表现应用到三维动画，页面提供实验短片《Forest Tale》。它说明传统方法有制作实践，三维流程中的辅助信息在单张插画上未必可得。可作为非神经纹理处理的参考。

## 什么时候再考虑训练

先用独立留出的原作和未参与调参的成图评估可复用性。如果跨上游仍有稳定且相似的缺陷，整理失败类型、所需数据与计算成本，再讨论通用画风编码器或局部校正网络。本轮不启动训练。
