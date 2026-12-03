# H3 Image 画风迁移实验 · 2026-11-22

一句话结论：**参考图接法（原生双参考 / 画风图只进 Qwen / RefMod）在像素级等效，真正把结果推上去的是提示词维度 + 画布分辨率；单张参考下头部相似度上限约 0.755（底图 0.701），整张图的画风也只能推到 tinkle 的三成。**

- 汇总页（先看这个）：[`report.html`](report.html)
- 路线归纳：[`process/h3-route-summary.docx`](process/h3-route-summary.docx) / [`md`](process/h3-route-summary.md)
- 实验规模：105 个生成配置（第一轮 7 组 + h1–h113 分段），99 组进入评分
- 固定条件：底图 `data/style-ref/…viewer-facing-source`（1664×2496）、画风参考 `data/style-ref/tinkle-fullbody-candidate.png`、种子 48126541

---

## 一、结论

1. **路线不构成变量**。①原生双参考、②画风图只进 Qwen、③RefMod 在同一提示词/种子/画布下像素级等效：③ 与 ① 的 RGB sha256 完全相同，② 只差 0.89–1.72/255。只有 ④（两图都不进 VAE）看得出差别——画面明显变软、水纹变平、睫毛变弱，头部 CLIP 掉回 0.7046（底图 0.7009）。
2. **画风图的 VAE latent 只贡献约 7%**。① 与 ② 的差是 1.72，而"有没有底图 latent 锚定"是 24.68（平均绝对差）。RefMod 只是把这个 latent 存成文件再注入，机制同源。
3. **提示词维度是最大杠杆**。同一路线①内部：只写人物固有特征头部 0.722 / CLIP-L Δ 0.148；加 image-maker 配置里的人脸维度（脸型/眼型/睫毛/眉/腮红/虹膜反射）到 0.7508 / +0.317；再加 2× 画布与竖眼条款到 0.7548 / +0.315。
4. **分辨率有硬门槛**。掩膜内重绘在 1× 画布上无论 denoise 0.8 还是 1.0、无论提示词怎么写，刘海缝隙都停在 0.151（底图 0.117）；把画布放到 2×（3328×4992）后同一段提示词立刻生效（0.007）。原因：全图潜变量里头部占的格子数决定能不能画出细密发丝。
5. **数字 > 形容词**。高光只写"少而硬"完全不生效；给到"每眼约 30 个、硬边界"后主反射从 0.2% 跳到 8.6% 虹膜面积、边界锐度 0.26→0.68。眼白同理：写"与参考同量同位置"能把 0.320 压到 0.163。
6. **reference ownership 没有增益**。按 H3 Studio 的角色词表（identity/style/…）与保留级别（fully_preserved / attribute_transfer / reference_only）改写后，头部 0.740–0.741；把它叠加在既有条款上反而掉到 0.7282——标记越细，注意力越从"怎么画"转到"保留什么"。
7. **整张图的画风上限约三成**。全局指标（DINOv2 风格 Δ / Gram / CLIP-L Δ）里最好的是整图 denoise 1.0 的重绘（Δ 0.305 / Gram 0.065 / CLIP-L 0.35），而 tinkle 自身是 1；掩膜类结果在全局指标上接近 0。要"整张都是这种画风"就得接受整图重写。

## 二、过程（按轮次）

| 轮次 | 组数 | 做了什么 | 关键数字 |
| --- | --- | --- | --- |
| 一（前手） | 7 | 路线对照：A 原生双参考 / B 底图进 VAE 画风只进 Qwen / C 两图都不进 VAE / D RefMod / E RefMod 0.4 / F ZETALVX / G vyrekai | A=B=D=F 同图；C 差 24.68 |
| 二 | 16 | 可复现对照、RefMod 换内容证伪、denoise 与掩膜开关、第二种子、上游工作流审计 | h1/h2 与 A/C 逐像素相同；换种子位移 31.87 |
| 三 | 10 | 画风卡扫描（眼/脸/发丝/蕾丝/整图）、提示词与 denoise 的机制边界、裁块重绘 | 单卡只能带一个部位；裁块贴回后缝隙 0.012（后被禁用） |
| 四 | 6 | 禁止贴回后改用放大画布 | 2× 画布缝隙 0.007，一次成图 |
| 五 | 7 | LoRA 式评估口径（CLIP-L Δ / DINOv2 Δ / Gram / Lab）+ 整图 denoise 前沿 | 全局上限 0.305；整图 0.5/0.6/0.7 呈单调前沿 |
| 六 | 4 | 只写固有特征 vs 从参考图量出的数值规则 | 数值规则 CLIP-L Δ 0.209，是四种写法里唯一生效的 |
| 七 | 5 | 拆 image-maker `tinkle-style` 配置的维度（人脸/头发/渲染/装饰） | 只用人脸维度头部 0.7508（当时最高） |
| 八 | 4 | 删掉参考图配色条款 + 补发下阴影层 | 紫调消失（a\* 偏移 +5.92→+0.24）、发缘出现暗带 |
| 九 | 2 | 竖眼型条款 | 头部 0.7548 |
| 十 | 6 | 眼型改成"与参考一致"的相对表述 + 换参考泛化（fuzichoco / sheya） | 换参考眼型跟着换（sheya 版 32°/1.37 对 tinkle 版 110°/0.89） |
| 十一 | 6 | 眼白量/位置与高光结构细化 | 眼白可调（0.32→0.16）；主反射需给数字才动，碎点数压不下来 |
| 十二 | 3 | 三条路线在当前最优配置下复核 + reference ownership 实测 | ③ 逐像素同 ①；② 差 0.89/255；ownership 掉到 0.740 / 0.728 |

## 三、当前最佳配方（h94）

一次成图，不贴回：

```text
画布        3328×4992（2×，16.6M px，H3 上限 20M 内）
latent      VAEEncode(放大后的底图)
约束        SetLatentNoiseMask(头肩掩膜 v2 同比例放大，105px 过渡) —— 只在采样阶段生效
采样        euler / simple，6 步，CFG 1.0，denoise 1.0，seed 48126541
参考        图1 = 底图，图2 = tinkle 裁片（两图都进 Qwen3-VL 与 VAE）
耗时        单张 63–90 s（1× 约 30 s）
```

提示词（2011 字符，节选结构）：

```text
Edit <Picture 1>. The woman has chestnut-brown eyes, long black-brown hair in a single braid with straight
bangs, and a layered lace dress. Keep her seated pose and the riverside setting.
Portrait grammar follows <Picture 2>: …（脸型/鼻/嘴/腮红/虹膜反射/睫毛/眉）
Hair follows <Picture 2>: …（发束/发丝/刘海/冠部高光）
Shadow structure follows <Picture 2>: …（发下两值平涂投影 + 硬边）
Eye shape follows <Picture 2> exactly: …（竖长眼裂、虹膜填满、只留内眼角一线白）
```

改动提示：把"竖/横"这类**绝对值**換成"与图2 一致"的**相对表述**可以泛化到别的画风参考；但眼型、眼白、高光各自要单独写，混在一起会互相抢注意力。

## 四、目录

```text
style-transfer-20261122/
├── report.html                 汇总页（图片与文档均为相对路径，整目录可拷走）
├── assets/                     report.html 用的缩略图
├── figures/                    对比图（路线四联、ownership、眼型、眼白高光、泛化、帕累托）
├── process/                    过程文档：各轮 md + 关键轮次 docx + 路线归纳
├── data/                       指标快照与大结果档（json）
└── scripts/                    打分、眼型测量、路线统计、跑批、出图脚本
```

关键图说明：

| 文件 | 内容 |
| --- | --- |
| `figures/sheet-routes.jpg` | 第一轮 A/B/D/C 四联 + 当前配置 h94/h106/h107 三联与 ×8 差异图 |
| `figures/sheet-ownership-eyes.jpg` | reference ownership 四版与 h94 的眼部对比 |
| `figures/sheet-config-eyes.jpg` | 拆 image-maker 配置维度（人脸/渲染/全维度/加锁）的眼部对比 |
| `figures/sheet-shadow-eyes.jpg` | 删配色 + 发下阴影 + 淡腮红三版对比（含"被染紫"反例） |
| `figures/sheet-eye-detail.jpg` | 眼白量与高光结构的六版对比 |
| `figures/sheet-eye-generalization.jpg` | 同一条款换 fuzichoco / sheya 参考后的眼型漂移 |
| `figures/sheet-fringe-mechanism.jpg` | 刘海缝隙（皮肤通道）在各机制下的覆盖情况 |
| `figures/route-summary.png` | 五条路线头部 CLIP 分布与四项指标均值 |
| `figures/lora-style-pareto.png` | 保真 × 画风（LoRA 口径）帕累托分布 |

## 五、指标口径

| 指标 | 定义 | 读法 |
| --- | --- | --- |
| 头部 CLIP | 头部裁剪 (330,0)-(1620,1520) 与 tinkle 原画头部的 CLIP ViT-L/14 余弦 | 底图 0.7009；本场峰值 0.7598（h106，噪声级）与 0.7548（h94） |
| CLIP-L 风格 Δ | `cos(emb(候选)−emb(底图), emb(tinkle)−emb(底图))` | 内容归一的"往 tinkle 移动量"，0 = 底图 |
| DINOv2 Δ | 同一 Δ 口径，换 DINOv2 ViT-S/14 CLS 特征 | 偏纹理，对整幅画风更敏感 |
| Gram↑ | ResNet50 layer2/3/4 归一化 Gram 距离相对底图的收敛量 | 经典 NST / ArtFID 口径 |
| Lab 漂移 / a\* 偏移 | 头部掩膜内的 Lab 差 | 量"有没有被染色" |
| LPIPS | 与底图的感知距离 | 1× 全重绘约 0.21，掩膜版约 0.04 |
| 刘海缝隙 | 刘海带内肤色像素占比 | 底图 0.117、tinkle 0.000、h41 0.007 |
| 眼型 | 虹膜二阶矩椭圆（长宽比 + 长轴方向）、眼裂宽高比、眼白占比 | tinkle 虹膜 2.27@132°、眼裂 1.03、眼白 0.234 |

**口径坑**：CLIP-L / DINOv2 的"全局"分只对整图重绘敏感，掩膜类结果在它上面接近 0；只看它会把"局部改得像"误判成"没效果"。反之只看头部相似度会忽略整张画的风格量。两者必须并列看。

## 六、复现

远端（AutoDL RTX 4080 SUPER，隔离实例只用自定义节点，不碰常驻的 8188）：

```bash
cd /root/autodl-tmp/h3-image/style-routing-runtime
nohup /root/h3-image-venv/bin/python -u comfy/main.py --listen 127.0.0.1 --port 8191 \
  --reserve-vram 1.5 --input-directory $PWD/input --output-directory $PWD/output \
  --user-directory $PWD/user --extra-model-paths-config $PWD/comfy/extra_model_paths.yaml &
cd /root/autodl-tmp/h3-image
/root/h3-image-venv/bin/python -u style-routing-run2.py h94-vertical-eye
```

跑完 `POST 127.0.0.1:8191/free` 或 kill（否则占约 28.8 GB 显存）。

本地打分与出图：

```bash
python scripts/style-eval-lora.py      # 四族指标 → lora-style-score.json
python scripts/eye-shape-v3.py         # 眼型指标
python scripts/style-score.py          # 旧的分部位指标
python scripts/route-summary.py        # 路线统计
python scripts/make-sheet-routes.py    # 路线对比图
python scripts/make-html-docs.py       # 本目录的 report.html
```

## 七、未解项

1. 虹膜的"碎点数量"压不下来（170–180 个 vs 参考 32 个），是模型渲染习惯，条款只能改主反射的大小与硬度。
2. 脸型始终被推向更幼，2× 画布也压不住。
3. 只验了一张底图、一张主画风参考（另加两张用于泛化）、一个种子；跨主题稳定性未验。
4. 真要做"整张都是这种画风"，剩三条现实路径：风格 LoRA（需 300–500 张素材）、整图 denoise 0.6–1.0（接受背景重写）、best-of-N + 现有指标筛选（零训练）。
5. 服务器凭据不入库；本轮用的是临时实例，脚本里的远端助手已改为从环境变量取密码。
