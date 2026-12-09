---
name: video-highlights
description: 从视频里挑出「标志性动作、特写、高光镜头」并导出干净的全分辨率 PNG 截图。用 ffmpeg/ffprobe 和 OpenCV 先全片扫一遍，算出运动量曲线、清晰度、人脸占比、音频包络、镜头切换，生成带编号的候选帧接触表；然后由 agent 用 read_image 看接触表挑帧（或调用本地 Ollama 视觉模型自动判图），最后按帧号精确取原图导出 PNG。适用于舞蹈、表演、舞台、运动、口播、Vlog 等任何需要「从视频里截图 / 抽帧 / 提取高光 / 找最美的几帧 / 做封面候选」的场景。
---

# 视频高光抽帧 (video-highlights)

从一段视频里自动找出**标志性动作**、**特写**、**高光时刻**，导出全分辨率 PNG。

核心思路：**不要均匀抽帧**。先全片扫一遍，用能算出来的物理量给每帧打分，得到一份几十帧的候选清单；再从候选里挑出真正好看的；最后按帧号精确取原图。这样 77 秒的视频只要处理 36 个候选，而不是丢给模型几百张图。

## 0. 环境

| 依赖 | 说明 |
|---|---|
| `ffmpeg` / `ffprobe` | 本机在 `D:\tools\ffmpeg\ffmpeg-7.1.1-full_build\bin\` |
| Python 3.10 + `opencv-python` `numpy` `pillow` | `C:\Program Files\Python310\python.exe`，三者已装 |
| Ollama（可选） | `http://127.0.0.1:11434`，已有 `qwen2.5vl:7b` / `qwen3-vl:8b` / `minicpm-v:8b` |

脚本在 `scripts/vidpick.py`，无第三方 ffmpeg 依赖时也能跑（`shutil.which` + 常见路径自动搜索）。

**沙箱铁律**：本机沙箱禁止子进程匿名管道。脚本内部所有外部程序调用都把 stdout
重定向到真实文件再读回来，**不要改成 `subprocess.PIPE`**。
同理，在 PowerShell 里**不要把 `python ...` 的输出接 `| Out-Null` 之类的管道**，
会报成 `拒绝访问`——看着像权限问题，其实是管道被拒。要静默就重定向到文件，
或者干脆让它直接打印。

## 1. 先看一眼素材

```powershell
python .dsh\skills\video-highlights\scripts\vidpick.py info "data\video\xxx.mp4"
```

记下分辨率、帧率、时长。帧率决定 `--min-gap` 的合理量级（30fps 下 0.6s 间隔已经有 18 帧可选）。

## 2. scan：全片分析，产出候选 + 接触表

```powershell
python .dsh\skills\video-highlights\scripts\vidpick.py scan "data\video\xxx.mp4" --out "video_out\xxx"
```

输出目录（默认是 `<视频同目录>\<文件名>_highlights`）里会有：

```
candidates.json     候选帧清单：编号/时间/帧号/类别/分数/各项指标（pick 不会覆盖它）
sheets/sheet_01.jpg 接触表，每张 4x3 格，左上角标了 #编号 时间 类别
thumbs/c001.jpg     每个候选的单张缩略图
index.html          浏览器里平铺看全部候选
picks.json          pick 之后才出现，记录这次导出了哪些
report.md           pick / auto 之后才出现，导出清单
final_sheet.jpg     pick / auto 之后才出现，成品的总览图——**先看它做质检**
frames/             全分辨率 PNG 落在这里
```

> 候选编号只在 `scan` 的产物里有意义。**不要手动改 `candidates.json`**，
> 也不要指望 `pick` 会更新它——改了编号就对不上了，只能重新 `scan`。

## 3. 看图挑帧（这一步是质量的关键）

**用 `read_image` 逐张打开 `sheets/sheet_*.jpg`**，按下面标准挑编号：

优先要：

- 动作舒展、四肢线条清楚的定格或峰值瞬间（跳跃滞空、下腰、甩袖、旋转到位的瞬间）
- 有眼神、表情到位的半身或特写
- 构图干净、主体占画面比例合适、背景不乱
- 光打在脸上的时刻

直接扔掉：

- 运动模糊糊成一团的（快速甩头、快速横移的中间帧）
- 主体被切掉半个身子且不是故意的
- 黑场、过曝、淡入淡出中、空景、转场
- 同一个姿势的**重复帧**——相邻编号如果是同一造型，只留最好那张

挑完拿到编号列表，比如 `1,4,9,13,22`。

> 接触表是 4x3 的缩略拼接，缩略图 ≠ 最终画质。缩略图上轻微的柔化在 1280x720 原图里通常是好的，但**明显拖影和重影**在缩略图上也能看出来，按那个判断。

## 4. pick：导出全分辨率 PNG

```powershell
python .dsh\skills\video-highlights\scripts\vidpick.py pick "data\video\xxx.mp4" --out "video_out\xxx" --ids 1,4,9,13,22
```

也可以直接给时间点（秒），不依赖 scan 结果：

```powershell
python .dsh\skills\video-highlights\scripts\vidpick.py pick "data\video\xxx.mp4" --out "video_out\xxx" --times 12.5,40.2 --renumber
```

导出前默认会在 ±2 帧范围内做一次**清晰度微调**，自动躲开运动模糊最重的那一帧。
不想要就用 `--no-refine`。

导出文件名形如 `003_00-12_767_peak.png`（编号_时间_类别）。

**导出后必须自己看一眼**：`read_image` 打开 `frames/final_sheet.jpg`（脚本自动拼的成品总览图），
一次就能看清全部导出帧的质量。发现糊的、切头的、重复的，回第 3 步换编号重导。

## 5. 一次性跑完（auto）

不想手动看图时：

```powershell
# 按分数自动取前 12 张
python .dsh\skills\video-highlights\scripts\vidpick.py auto "data\video\xxx.mp4" --out "video_out\xxx" --count 12

# 交给本地视觉模型判图（需要 ollama 在跑）
python .dsh\skills\video-highlights\scripts\vidpick.py auto "data\video\xxx.mp4" --out "video_out\xxx" --count 8 --judge vlm --model qwen2.5vl:7b --brief "只要全身造型和手部动作清楚的照片"
```

`auto` 结束时写一份 `report.md`，列清每张的来源帧号和理由。
**auto 是省事选项，不是最优选项**：VLM 判图对「哪一帧更像封面」的判断不如你自己看接触表。要求高时走 scan + 挑帧 + pick。

## 参数速查

| 参数 | 默认 | 什么时候改 |
|---|---|---|
| `--max-candidates` | 36 | 长视频（>3 分钟）调到 60–80；短片调 24 |
| `--min-gap` | 0.6 | 想要更多连续动作分解就调到 0.3；只想每个片段一张就调到 1.5 |
| `--analysis-fps` | 10 | 极快的动作（武术、街舞）调到 15–20；纯口播 5 就够 |
| `--analysis-width` | 320 | 人脸很小的远景舞蹈调到 480，人脸检测命中率会高 |
| `--sheet-cols/rows` | 4x3 | 候选多的时候用 5x4，少用 read_image 次数 |
| `--no-face` | 关 | 没有人、或者人脸检测一直误报时关掉 |
| `--no-audio` | 关 | 没有人声/音乐、或者音频和画面高潮不同步时关掉 |
| `--count` | 12 | auto 导出张数 |

## 打分信号（脚本在算什么）

| 类别 | 信号 | 想抓的东西 |
|---|---|---|
| `peak` | 相邻帧灰度差（运动量）曲线的局部极大 | 跳跃、旋转、大甩袖这类动作峰值 |
| `hold` | 运动量长时间低平段，取段内最清晰帧 | 造型定格、亮相 |
| `closeup` | Haar 人脸框面积 / 画面面积 | 特写、半身 |
| `cut` | 运动量相对邻域中位数的尖峰 | 镜头切换、转场后的第一个有效画面 |
| `audio` | ffmpeg 解音轨 → RMS 包络峰值 | 副歌、鼓点、爆点、欢呼 |
| `grid` | 全片均匀取样，邻域内取最清晰帧 | 兜底覆盖，防止漏掉整段 |

所有候选还要过一遍**可用性闸门**：过暗（均值 <10）、过曝（>246）、低对比（<6）、
明显失焦（清晰度 < 中位数的 22%）的帧直接淘汰。
每个类别有配额（peak 35%、closeup 20%、hold 15%、audio 15%、cut 10%、grid 25%），
某一类没货就把份额让出去，最后按时间排序统一编号。

## 常见问题

**一个特写都没挑到。** 远景舞蹈里人脸只有几十像素，Haar 抓不到。
把 `--analysis-width` 提到 480 或 640 再扫一遍；还是不行就认了——**特写靠眼睛从接触表里挑**，人脸检测只是辅助。

**挑出来的全是同一段。** 音乐副歌重复会制造一堆 `audio` 候选，`--min-gap` 加大到 1.2–2.0，
或者干脆 `--no-audio`。

**全是运动模糊。** 舞蹈越激烈越糊。`--no-refine` 关掉锐度微调会更糊；
`--min-gap` 调小让候选更密，能提高撞到清晰帧的概率；实在不行对某几个时间点用 `--times` 手工试。

**cv2 打不开视频。** 少见编码（HEVC 10bit、AV1）可能解不开。先用
`ffmpeg -i in.mp4 -an -f rawvideo -pix_fmt bgr24 out.raw` 转一遍，再对 raw 跑，
或者直接 `ffmpeg -ss T -i in.mp4 -frames:v 1 out.png` 手工取帧。

**视频很长（>5 分钟）。** `--analysis-fps 5 --analysis-width 240 --max-candidates 60`，
分析时间大致和视频时长成正比（本机 77s/720p 约 5.5 秒）。

## 扩展方向

更细的调参、信号原理、失败模式、以及接姿态估计（mediapipe / YOLO-pose）和
ffmpeg `scdet` 滤镜做真镜头分割的做法，见 `references/pipeline.md`。
