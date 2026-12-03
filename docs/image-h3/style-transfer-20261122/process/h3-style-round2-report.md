# H3 Image 画风迁移实验 · 第二轮交接报告

交接时间：2026-11-22 13:2x（Asia/Shanghai）　机器：SSH_HOST:PORT，隔离 ComfyUI 0.45.0 监听 127.0.0.1:8191

本轮由接手方在原有 AutoDL RTX 4080 SUPER 实例上继续：读交接文档与 style-routing-results.json，逐项核查第一轮 7 组成果，再补上第一轮没做的可复现对照、RefMod 机制证伪、denoise 与掩膜的保真开关、第二种子稳健性，以及两份第三方工作流的接线审计。全部 16 组新实验用同一张底图、同一张画风裁片、同一段提示词、1664×2496、6 步 Euler/simple、CFG 1。

## 一、接手核查

| 完成判据 | 接手时状态 | 本轮处置 |
|---|---|---|
| A/B/C 同条件证据 | 已完成 | 三组均有工作流 JSON、PNG、prompt_id 与耗时；本轮 h1/h2 原样重发，与 A/C 逐像素相同，可复现性成立。 |
| RefMod 实测或兼容性阻碍 | 已完成并深化 | D(retention 1.0) 与 A 逐像素相同；本轮补 h8/h9/h10 换内容与换 retention，证明 Apply 节点真的注入 latent。 |
| 第三方工作流审阅结论 | 第一轮只有文字结论 | 本轮补：快照落盘、sha256 与记录一致、按 UI JSON 解析出条件线路与采样器参数。 |
| 新成图与旧成图并排检查 | 已完成 | 原 comparison/detail 两张仍在；本轮重做 10 张对照图，含局部回贴与第二种子。 |
| 画布尺寸 / 参考顺序 / VAE 注入数 | 第一轮未落盘 | 本轮写进 style-routing-audit.json：7 组尺寸均为 1664×2496，参考顺序均为 底图→画风裁片，VAE 注入数 A/B/F/G=1、C=0、D/E=2。 |
| 单种子局限 | 第一轮自认 | 本轮加第二种子 77114419 跑 A 与最优掩膜配方，量化了种子噪声比所有路由差异都大。 |

第一轮 7 组产物逐项复查（style-routing-audit.json）：尺寸全部 1664×2496，PNG 的 RGB sha256 与 style-routing-results.json 记录一一吻合，像素相同组复算后仍是 A = D = F。

## 二、结论摘要

- 可复现：固定种子下隔离 ComfyUI 的图是确定性的（h1 与 A、h2 与 C、D 与 A、F 与 A 逐像素相同），因此后面所有差异都是真实图差，不是采样抖动。
- 画风参考图只以 VAE latent 的形式进场。它对成图的总影响是 1.72（A 与 B 之差），而“有没有底图 latent 锚定”是 24.68，前者约为后者的 7%；两种情况下文本编码器都已经看到两张图。这就是 A、B、D、F 看起来是同一张图的原因。
- RefMod 不是新线路，是同一个锚定的另一种搬运方式：包里存的就是画风裁片的 VAE latent（单个 F32 张量 [1,24,1,64,76]，concept_type=identity）。retention 1.0 时输出与 A 逐像素相同，0.7/0.4 单调减弱；换一张图做包、1.0 也只动 1.57。
- 两份第三方工作流都没有新的条件线路：ZETALVX 还是同一个条件节点，只是槽位改成 image_0 起、换了 int8 权重和分辨率选择器；vyrekai 多出来的是 LCM 采样器和文本侧提示词扩写分支（G 已关掉扩写）。所以 F 与 A 逐像素相同是必然结果，G 的差异来自采样器而不是路由。
- 单靠路由达不到目标：denoise 1.0 的全局重绘都会重写河面，而且改写量随种子从 13.07 跳到 25.70，所以“保留构图 + 借画法”不是 A 到 G 任何一组的性质。
- 真正管保真的是两个旋钮：用底图 VAE 编码当采样起点（而不是空 latent）＋ 降低 denoise，改写量单调下降（0.80/0.60/0.40/0.30 对应 25.53/16.13/10.72/8.64）；再加上 latent 掩膜与图层面板合成，就能把掩膜外的像素锁死。
- 本轮最好的同条件配方：VAEEncode(底图) → SetLatentNoiseMask(头肩掩膜 v2，105 px 过渡) → 6 步 Euler/simple、denoise 0.80 → 解码后按同一掩膜做面板合成。区外与底图的最大差是 1/255（四舍五入），发丝与眼睛的画法同时到手。
- 掩膜几何比 denoise 更关键：v1 的紧椭圆裁到头发轮廓，会出一条硬接缝；v2 把边界推进水和草里，同等强度下接缝消失。
- 仍未解决：任何设置都不能把脸的骨骼比例拉回 tinkle（重绘都会把脸推向更幼），换底图要重画掩膜并逐张确认肩颈过渡。

## 三、本轮 16 组实验

| 对照组 | 耗时 s | 与底图差 | 与 A 差 | 区外最大差 | 控制项 |
|---|---|---|---|---|---|
| h1-a-repeat | 40.18 | 25.702 | 0.000 | - | 可复现对照：A 的图原样重发，只换文件名前缀。 |
| h2-c-repeat | 18.81 | 21.334 | 24.677 | - | 可复现对照：C 的图原样重发。 |
| h3-denoise-080 | 29.74 | 25.532 | 2.734 | - | 原生双参考，采样起点改为底图的 VAE 编码，denoise 0.80。 |
| h4-denoise-060 | 17.43 | 16.134 | 12.478 | - | 同 h3，denoise 0.60。 |
| h5-denoise-040 | 17.61 | 10.715 | 17.825 | - | 同 h3，denoise 0.40。 |
| h11-denoise-030 | 17.60 | 8.635 | 20.030 | - | 同 h3，denoise 0.30。 |
| h6-mask-060 | 17.88 | 4.705 | 23.028 | 1 | 掩膜 v1（紧椭圆，48 px 过渡）限定头颈，denoise 0.60。 |
| h12-mask-080 | 17.72 | 6.031 | 21.394 | 1 | 掩膜 v1，denoise 0.80。 |
| h7-mask-100 | 17.61 | 6.172 | 21.257 | 1 | 掩膜 v1，denoise 1.00（只在掩膜内完全重绘）。 |
| h13-maskv2-080 | 29.95 | 6.345 | 20.902 | 1 | 掩膜 v2（宽椭圆，105 px 过渡），denoise 0.80，画风参考＝刘海裁片。 |
| h14-maskv2-eye-080 | 27.32 | 6.250 | 20.951 | 1 | 掩膜 v2，denoise 0.80，画风参考换成眼部裁片。 |
| h8-refmod-other-100 | 40.32 | 25.669 | 1.569 | - | 用另一张图（tinkle 全身图）生成的 RefMod，retention 1.00。 |
| h9-refmod-other-070 | 19.68 | 25.828 | 1.597 | - | 同一个全身图 RefMod，retention 0.70。 |
| h10-refmod-bangs-070 | 17.71 | 25.733 | 1.026 | - | 原来的刘海 RefMod，retention 0.70（D 是 1.00）。 |
| h15-a-seed2 | 28.79 | 13.069 | 31.869 | - | A 的图换第二种子 77114419。 |
| h16-maskv2-seed2 | 19.04 | 3.624 | 25.831 | 1 | 掩膜 v2 换第二种子 77114419。 |

## 四、效应量

| 比较 | 数值 |
|---|---|
| 画风参考 latent 的去留 | A vs B = 1.72 |
| 底图 latent 锚定的去留 | A vs C = 24.68 |
| RefMod 换一张图做包（retention 1.0） | A vs h8 = 1.57 |
| RefMod retention 0.7 对 1.0 | A vs h10 = 1.03 |
| 换种子（全局重绘） | A vs h15 = 31.87 |
| 换采样器（LCM） | A vs G = 26.44 |

## 五、RefMod 机制实证

| 项 | 值 |
|---|---|
| pack | models/refmods/tinkle-style-routing-test.safetensors |
| bytes | 467544 |
| tensor | ref_0 F32 [1,24,1,64,76] |
| metadata | kind=bundle, member kind=image, mode=encode, concept_type=identity, latent 64x76, pool 4x4x1 |
| second_pack | tinkle-fullbody-ref.safetensors (899152 bytes) |
| conclusion | RefMod stores exactly the style image's VAE latent; Apply re-injects it into the conditioning. At retention 1.0 this equals the native dual-reference anchor (D == A bit-exactly). |

## 六、第三方工作流审计

- **ZETALVX**（ZETALVX_workflow.json，sha256 与记录一致：True）：条件节点 8 有 16 个参考槽、VAE 已接；采样 KSampler=[77, 'fixed', 6, 1, 'euler', 'simple', 1]；载入权重 loaders in graph: ['minimax_h3_image_pruned_int8_convrot.safetensors', 'default']; ['qwen3vl_32b_minimax_h3_int8_convrot.safetensors', 'minimax', 'default']; ['minimax_h3_image_vae_fp16.safetensors']
- **vyrekai**（vyrekai_16gb_vram.json，sha256 与记录一致：True）：条件节点 30 有 10 个参考槽、VAE 已接；采样 RandomNoise=[42, 'randomize']; CFGGuider=[1.0]; BasicScheduler=['simple', 6, 1.0]; SamplerLCM=1.1; SamplerCustomAdvanced=None；载入权重 loaders in graph: ['minimax_h3_image_pruned_int8_convrot.safetensors', 'default']; ['qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'minimax', 'default']; ['minimax_h3_image_vae_fp16.safetensors']; ['qwen3.5_9b_w4a8_gptq.safetensors', 'minimax', 'default']

两份都没有新的条件线路：ZETALVX 只是把槽位改成 image_0 起、换了 int8 权重与分辨率选择器；vyrekai 的差异全在 LCM 采样器与文本侧扩写分支（本次关闭扩写）。

## 七、局部回贴配方（本轮最好的一组）

1. VAEEncode 把底图编码成 latent，作为采样起点（不是空的 latent）。
2. SetLatentNoiseMask 用头肩掩膜限制重绘范围：mask 为 1664×2496 灰度图，宽椭圆 (330,0)-(1610,1500)，105 px 高斯过渡。
3. KSampler：seed 48126541，6 步，euler/simple，CFG 1，denoise 0.80，positive 仍用原生双参考条件（图1 底图 + 图2 画风裁片，两图都进 VAE）。
4. 解码后按同一掩膜做图层面板合成：区外取底图原像素，区内在 105 px 过渡带里线性混合。
5. 结果：区外 2,531,678 像素与底图的最大差 1/255（四舍五入），区内发丝成连续栗色帘幕＋细平分丝、眼睑上缘抬高、虹膜分层带高光。

## 八、复现命令

```bash
cd /root/autodl-tmp/h3-image/style-routing-runtime
nohup /root/h3-image-venv/bin/python -u comfy/main.py --listen 127.0.0.1 --port 8191 \
  --reserve-vram 1.5 --input-directory $PWD/input --output-directory $PWD/output \
  --user-directory $PWD/user --extra-model-paths-config $PWD/comfy/extra_model_paths.yaml &
cd /root/autodl-tmp/h3-image
/root/h3-image-venv/bin/python -u style-routing-run2.py h13-maskv2-080 h14-maskv2-eye-080
```

本地侧脚本（都在本目录）：pull.py 拉产物、stats.py 算差值、composite.py 做面板合成、make-mask-v2.py 生成掩膜、make-sheet*.py 出对照图、upstream-audit.py 审计上游、build-results.py 合并结果。

## 九、未解项

- 没有任何一组能同时把脸的骨骼比例也拉回 tinkle：重绘都会把脸推向更幼的方向。
- 掩膜边界仍要逐图人工确认：h13 已把接缝推进水和草里，换底图需要重画掩膜。
- 画风裁片只用了一张刘海裁片与一张眼部裁片；更系统的做法是扫 3 到 5 张裁片，确认哪种裁片带得动眼睛。
- 第二轮全部单张 1664×2496，没有验证 4K 或 20M 像素下的同一配方。
