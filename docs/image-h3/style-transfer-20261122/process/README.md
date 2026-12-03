# H3 Image 画风迁移实验 · 目录说明（第五轮接手后）

一句话结论：**H3 的参考图机制最多只能把整张图往 tinkle 推约三成（DINOv2 风格 Δ 余弦 0.305，tinkle 自身 = 1）；「只把头改像」不等于「整张是这种画风」，要做整张画风必须整图重绘到 denoise 0.6–1.0，或者改用 LoRA 学画风。**

## 规矩（用户定）

- 评分**可以**裁 ROI（眼部带、刘海带、虹膜局部）。
- 生图必须**一次成图**，不许「生成后按掩膜填入/贴回」；掩膜只能出现在采样阶段。
- 提示词**不要**专门指挥刘海/眼睛怎么画，目标是整张图就是这种画风。

## 进度

| 阶段 | 组数 | 内容 |
| --- | --- | --- |
| 第一轮（ChatGPT） | 7（a-native … g-vyrekai） | 路由对照，全成功 |
| 第二轮（接手） | 16（h1…h16） | 可复现、RefMod 证伪、denoise/掩膜开关、第二种子 |
| 第三轮（接手） | 10（h20…h34） | 画风卡扫描、机制边界、裁块重绘（后被禁用） |
| 第四轮（接手） | 6（h40…h45） | 1.5×/2× 画布一次成图（禁止贴回后） |
| 第五轮（接手） | 7（h50…h53、h60…h62） | LoRA 式评估口径 + 不点名部位的提示词 + 整图 denoise 前沿 |
| 第六轮（接手） | 4（h70…h73） | 只写固有特征 vs 从参考图量出规则：参考图能带动调性，数值规则最有效 |
| 第十一轮（接手） | 6（h100…h105） | 眼白量/位置与高光结构细化：眼白可调、主反射需给数字、碎点压不下来 |
| 第十轮（接手） | 6（h94…h99） | 眼型改成「与参考一致」的相对表述，并用 fuzichoco / sheya 两图验证泛化 |
| 第九轮（接手） | 2（h93/h94 对比） | 竖眼型条款：虹膜填满眼裂、只留内眼角一线白，头部 CLIP 0.7548 创新高 |
| 第八轮（接手） | 4（h90…h93） | 删掉参考图配色条款、补「发下阴影层」；紫调消失、发缘出现暗带 |
| 第七轮（接手） | 5（h80…h84） | 拆 image-maker 的 tinkle 画风配置维度：只人脸维度把头部相似度推到 0.7508（历史最高） |

## 汇总页（先看这个）

双击 `h3-style-report.html`：路线对比、reference ownership 实测、提示词演进、指标口径与原始材料入口；预览图 `html-preview.png`。

## 路线归纳（最新）

`h3-route-summary.docx` / `.md`：105 个配置按五条路线归类。结论——路线①②③ 在像素级等效，路线④（两图都不进 VAE）才是唯一改变结果的路线差异；最近的 prompt 改动全在路线①上，并固定 2× 画布 + 头肩掩膜 + denoise 1.0。

## 画风维度（第七轮新增）

从 submodules/image-maker-artstyle/config-styles.json 的 	inkle-style（enabled）拆出 9 个维度，在 style-routing-run2.py 的 CONFIG_FACE / CONFIG_HAIR / CONFIG_RENDER / CONFIG_DENSITY / CONFIG_LOCK 里可复用：
只用人脸维度 → 头部 CLIP 0.7508；只用渲染维度 → Gram 0.057 但会染紫；全维度 + 配色锁（h84）视觉最平衡。

## 画法规格提取（第六轮新增）

style-extract.py 从参考图量出可直接写进提示词的规格：style-spec.json / style-spec.prompt.txt
（虹膜 42×37.5 px / aspect 1.12 / 脸宽 20%、眼距 2.7 虹膜宽、线宽 0.16% 画布宽、8 层平涂、高光 890 点覆盖 5.8%、发丝相干 0.70、4.96 头身）。

## 评估口径（LoRA 画风模型常用做法）

`style-eval-lora.py` → `lora-style-score.json`

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| CLIP-I | CLIP ViT-L/14 与 tinkle 原画的余弦 | 内容占比大，仅参考 |
| CLIP-L 风格 Δ 余弦 | cos(emb(候选)−emb(底图), emb(tinkle)−emb(底图)) | 往 tinkle 方向移动了多少（CSD 的廉价近似） |
| DINOv2 风格 Δ 余弦 | 同一 Δ 口径，换 DINOv2 ViT-S/14 | 偏纹理，对整幅画风更敏感 |
| Gram 距离 | ResNet50 layer2/3/4 归一化 Gram 的 Frobenius 距离（NST / ArtFID 口径） | 经典风格统计量 |
| Lab 卡方 | Lab 3D 直方图距离 | 是否被染成紫粉调 |
| LPIPS / SSIM | 对底图的感知与结构距离 | 保真代价 |

`make-lora-board.py` → `lora-scoreboard.md`、`lora-style-pareto.png`（榜面排序 + 保真×画风帕累托图）。
旧的分部位指标仍在：`style-score.py` / `scoreboard.md` / `style-pareto.png`（只代表局部画法，不代表整张画风）。

## 关键数字

- 全局画风上限：`a-native` / `h3-denoise-080`（整图 denoise 1.0）DINOv2 Δ 0.305、CLIP-L Δ 0.35、Gram 向 tinkle 0.065；底图自身 0，tinkle 自身 1。
- 整图前沿：denoise 0.50 / 0.60 / 0.70 → DINOv2 Δ 0.179 / 0.231 / 0.297，LPIPS 0.127 / 0.152 / 0.204。
- 局部 vs 全局：`h44`/`h45`（2× 掩膜）头部 CLIP 0.727 / 0.729（底图 0.701）最高，但 DINOv2 全局 Δ 为 −0.041 / +0.025 —— 只改了头。
- 不点名部位的提示词只有「整体画法清单」有效：h51 CLIP-L Δ 0.208 / 头部 0.7245；「用图2的画法重绘」0.073、「像同一位画师」0.078、「用图2的画法渲染」0.086。

## 读什么

- `h3-style-round5-report.docx` / `.md` —— 本轮：评估方法（含文献）、四组提示词、整图前沿、榜面、结论
- `h3-style-round4-report.docx` / `.md` —— 禁止贴回后的 1.5×/2× 画布实验
- `h3-style-round3-report.docx` / `.md` —— 画风卡扫描与机制边界（含被禁用的裁块方案）
- `h3-style-round2-report.docx` / `.md` —— 可复现、RefMod 证伪、上游工作流审计
- `style-routing-results.json` —— 唯一权威结果（`tests` / `round2` … `round5`）
- `lora-scoreboard.md`、`lora-style-pareto.png`、`lora-style-score.json`、`scoreboard.md`、`style-pareto.png`
- 图：`sheet-whole-frame.jpg`、`sheet-total-style-head.jpg`、`sheet-final-eyes.jpg`、`sheet-highres-*.jpg`、`sheet-fringe-*.jpg`、`sheet-style-cards.jpg`

## 远端

机器 `SSH_HOST:PORT`（AutoDL RTX 4080 SUPER）。常驻主服务 8188（禁用全部自定义节点）；插件/掩膜实验用 8191 隔离副本：

```bash
cd /root/autodl-tmp/h3-image/style-routing-runtime
nohup /root/h3-image-venv/bin/python -u comfy/main.py --listen 127.0.0.1 --port 8191 \
  --reserve-vram 1.5 --input-directory $PWD/input --output-directory $PWD/output \
  --user-directory $PWD/user --extra-model-paths-config $PWD/comfy/extra_model_paths.yaml &
cd /root/autodl-tmp/h3-image
/root/h3-image-venv/bin/python -u style-routing-run2.py h51-total-style h61-whole-d060
```

跑完 `POST 127.0.0.1:8191/free` 或 kill（否则占约 28.8 GB 显存）。

## 本地脚本

`rsh.py` 远端执行 · `pull.py` 拉产物 · `style-eval-lora.py` 四族画风指标 · `make-lora-board.py` 榜面/帕累托 ·
`style-score.py` + `plot-pareto.py` 旧的分部位指标 · `make-mask*.py` 掩膜 · `make-cards.py` 画风卡 ·
`make-sheet*.py` 对照图 · `upstream-audit.py` 上游审计 · `build-round4.py` / `build-round5.py` 结果与报告

## 未解项

1. 引入 CSD（专门训过的风格描述子）做正式评估，本轮的 Δ 口径是它的近似。
2. 要做「整张都是这种画风」，要么整图 denoise 0.6–1.0（背景被重写），要么走 LoRA 学画风；两条都还没跑。
3. 脸型始终被推向更幼，2× 画布也压不住。
4. 只验了一张底图、一张画风卡、一个种子；跨主题稳定性未验。
