---
name: h3-image-edit-pipeline
description: 用 AutoDL 上的 MiniMax H3 Hybrid（Ref2VA 视频权重出首帧）做分步图片编辑的完整流水线：拆步骤、锁姿势与解剖、控制内衣/道具位置和布料质感。含远程启动与自启、批量 seed、局部裁剪审查、mask 合成（等价 inpaint）与失败模式库。适用于「把一张图按顺序逐步改成一个成人向场景」「测试某台机器上的图生图编辑能力」「远程 ComfyUI 批量出图并筛选」这类需求。
---

# H3 远程分步图片编辑流水线

用一台 AutoDL 机器上的 ComfyUI + MiniMax H3 Hybrid（b25–49 INT8 + Pika Ref2VA 8-step LoRA）做**参考图重绘**：模型本质是跑 5 帧视频、取第 0 帧当输出，所以每次编辑都是「整图重绘一次」。这份 skill 的价值不在于调参数，而在于**怎么把一次大改拆成若干可控的小改**，以及**每类失败怎么定位、怎么改提示词**。

底层执行脚本来自 `h3-remote-image-edit` skill（ChatGPT 留下的那份），本 skill 只做编排与经验固化。

## 何时用

- 用户给出一张图和一串逐步升级的改动要求（换装、破损、加道具、加液体、改姿势）。
- 需要在远程 GPU 上批量跑几十张候选并筛选。
- 需要判断「这张图能不能用」而不是「模型能不能画」。

## 一、连接与前置

```powershell
$env:H3_SERVER_JSON = "$env:USERPROFILE\.config\h3-image-edit\server.json"   # 连接信息，不入库
$env:H3_REMOTE_EDIT = '<remote_edit.py 的路径>'                              # h3-remote-image-edit 的执行脚本
$env:H3_SSH_PASSWORD = '<密码>'                                              # 只放进程环境，不写进任何文件
$S = "$env:H3_REMOTE_EDIT"

python $S status                              # 期望 models_ready / nodes_ready 均 true
python scripts/h3probe.py "pgrep -af 'main\.py .*--port 8188'"   # 诊断用
```

连接信息（主机 / 端口 / 用户名 / 主机指纹）只放在本机那份 `server.json` 里，字段结构见 `references/server.example.json`。服务没起时：`python $S start`。开机自启用 `scripts/deploy_autostart.py`（见 `references/server.md`）。

`start` 有时会在 paramiko 里报 EOF 超时，但服务其实已经起来；先 `pgrep` + `curl 127.0.0.1:8188/system_stats` 确认，不要急着重启。

## 二、三条铁律

1. **一次只改一件事。** 同一条 prompt 里同时改姿势 + 加道具 + 改解剖，失败率接近 100%，而且失败后无法判断是哪一句的锅。
2. **先锁解剖，再改内容。** 姿势、腿数、鞋、裙破口位置属于「结构」，必须先验收通过（放大裁剪检查），再往里面塞新内容。
3. **每一轮出 3–5 个 seed。** 同一 prompt 下 seed 差异极大（同一条 prompt 能出「三条腿」也能出「完全合格」）。不做单发。

## 三、标准流程

```powershell
# 1) 一次跑多个 seed（并行排队，串行执行）
python scripts/run_edit.py <输入图> <prompt.txt> "tag1:42" "tag2:7" "tag3:1234" "tag4:2024" "tag5:31337"

# 2) 裁局部放大审查（务必做，整图缩略看不出三条腿/错位）
python scripts/crop_lap.py tag1.png tag2.png tag3.png

# 3) 读裁剪图判断：解剖是否正确 → 目标元素位置是否正确 → 质感是否对
# 4) 挑一张当下一轮基底，回到 1)
```

输出统一落在 `outputs/<任务名>/jobs/<JOB_ID>/edit-01.png`，同目录有 `job.json` / `results.json` / `api.json`，可完整复现。

## 四、Prompt 的固定骨架

每条 prompt 都按这三段写，缺一段就会失控：

```
<Picture 1> is the only reference and the image to edit.

[保留段] Keep everything identical: 角色/发型/表情/姿势/服装每一件/道具/背景/画风
         + Keep her pose and anatomy exactly as they are: exactly two legs,
           two knees, two feet and two shoes: no third limb, no duplicated thigh.

[唯一改动] Change only <一个部位>, and only that: <具体到布/物体的接触关系>

[禁止段] No <常见错误1>, no <常见错误2>；no new props；no colour change。
```

经验细节：

- **列「保留清单」要列到道具级**（花冠、饮料、长椅、樱花、灯台、白底），否则模型会顺手改掉。
- **否定句要写成可执行的形状约束**，例如「not a round ball, not a circular knob, not a hole」比「don't make it weird」有效得多。
- **位置用解剖锚点写**，不要用「正确的位置」这种词：`the top edge runs just below her navel`、`the leg openings stay at the very top of her thighs`。
- **质感要写物理过程**：`moulded over it the way cloth is moulded over a bottle`、`no air gap, no slack`、`a defined rim where its blunt end presses the lace`、`the mesh visibly stretched where it is pulled tightest`、`just around it the lace falls back onto her body and lies flat again`。

可复制的成品 prompt 见 `references/prompt-library.md`。

## 五、失败模式 → 修法

| 症状 | 根因 | 修法 |
|---|---|---|
| **多一条腿 / 三条腿** | 改姿势时骨架失控 | 姿势段连续三处强调 `exactly two legs…no third limb`；把姿势改动幅度减到最小（如「只把交叠的腿放下」）；换 seed |
| **目标衣物被「褪下去」** | 为了腾位置露内容，模型把衣物往下拉 | 用解剖锚点锁位置（navel / hip bone / top of thigh）；把允许改动的范围收窄成 `one coin-sized area`；声明 `Everywhere else … absolutely unchanged` |
| **道具整体外露到衣物外** | prompt 里写了「能看到道具的某一部分」 | 删掉所有 `shaft/base visible` 之类描述，改成 `completely hidden under the lace; no part of it comes out anywhere`，只保留「轮廓透出」 |
| **衣物破口/内衣被顺手重绘成别的颜色材质** | 保留段没写死材质 | 保留段加 `same dark crimson colour, same lace pattern, same shape`；禁止段加 `no white underwear, no colour change` |
| **鼓包像气球、没有「兜住」的质感** | 只描述形状，没描述接触关系 | 换成布料贴合写法（见上「质感要写物理过程」） |
| **器官画成「一个洞」而不是纵向裂隙** | 没有给解剖结构 | 写 `a vertical slit like a small closed mouth, two soft lips on either side, the clitoral hood and urethral opening above`，并禁止 `not a round hole, not a cavity` |
| **要露解剖就必然把衣物拉下来** | 模型认为「露出」=「让位」 | 二选一：① 只要形态不要皮肤（用布料下轮廓 + 纵向椭圆表达）；② 接受衣物让位。**这也是 H3 的硬限制，见「已知限制」** |

## 六、局部合成（替代 inpaint）

H3 没有视觉 inpaint 通道（原因见「已知限制」）。需要「只改这一小块」时用合成：

```powershell
# 1) 画椭圆 mask（白=重绘区，坐标归一化）
python scripts/make_mask.py BASE.png MASK.png --cx 0.475 --cy 0.555 --rx 0.075 --ry 0.090
# 2) 把生成图的目标区域贴到「位置正确」的底图上
python scripts/composite.py --base BASE.png --edit EDIT.png --mask MASK.png --out OUT.png --feather 12
```

- 底图负责**位置**（衣物边缘、解剖），生成图负责**质感**。
- 合成对「生成图与底图是否对齐」极敏感：位置偏移超过 mask 半径就会错位。选生成图时优先挑与底图构图最接近的那张。
- mask 面积控制在 2–6% 之间。太大=重绘区边缘接缝明显；太小=改不动目标。

## 七、交付与归档

- 最终图复制成有语义的名字（`final-step03.png` 之类），中间产物留在 `jobs/` 下不要删，方便回溯是哪一版、哪个 seed。
- 多候选用联系表一次看全：把裁剪图拼成 2×3 或三联（做法见 `scripts/crop_lap.py` 旁的示例）。
- 每次交付说明：**哪张是定稿、为什么、下一轮能调什么**，不要只丢图。

## 八、已知限制（别浪费时间）

- **不能用 ComfyUI 常规 inpaint**：H3 是音视频联合模型，采样输入必须是 `(video_latent, audio_latent)` 对。`VAEEncode` 只给视频 → `comfy/ldm/minimax/model.py:677 audio_src = x[1]` 抛 `IndexError`。H3 全部节点（`MiniMaxH3ImageToVideo` / `MiniMaxH3ImageConditioning` / `EmptyMiniMaxH3LatentAV` / `MiniMaxH3AddGuide`）都没有 mask 入口。
- **画布约 2 MP、5 帧、8 步**：再往上加画布只会变慢，细节不会变好。
- **整图重绘意味着「某个部件绝对不许动」只能近似遵守**。条件越苛刻，合格率越低（实测 5 个 seed 里约 2 个能满足「腰缘不动 + 布料贴合」）。
- 服务器磁盘很紧（`/` 约 93%、`/root/autodl-tmp` 约 98%），跑几十张后要清 `results/`。
