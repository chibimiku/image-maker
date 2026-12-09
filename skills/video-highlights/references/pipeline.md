# vidpick 流水线设计说明

这份文档解释 `scripts/vidpick.py` 每个环节在做什么、参数为什么是这个值、坏了怎么修。
日常使用看 `SKILL.md` 就够了，要改脚本或者效果不满意时再看这里。

---

## 1. 为什么不用均匀抽帧

均匀抽帧（`ffmpeg -vf fps=1/2`）是抽帧最省事的做法，但对「挑好看的画面」几乎没用：
它不知道哪一帧是滞空顶点，也不知道哪一帧正好在甩头导致糊成一团。
一段 77 秒的舞蹈，每 2 秒一帧只能拿到 39 张，其中能用的可能不到 5 张。

vidpick 换了个顺序：

```
全片廉价分析  →  几十个候选（带理由）  →  人/VLM 挑  →  精确取原图
   ~5 秒            36 张                  看 3 张图      12 张 PNG
```

关键在于**第一步用不花钱的物理量把 99% 的帧扔掉**。
分析一遍 2323 帧只要 5.5 秒，比让视觉模型看 2323 张图便宜六个数量级。

---

## 2. 一遍解码，六路信号

`analyze()` 只解码一次视频（`cv2.VideoCapture`），每 `stride` 帧取一帧 `320x180` 灰度图算指标。
默认分析帧率 10fps，`stride = round(fps/10)`，30fps 的片子每 3 帧取 1。

| 指标 | 算法 | 量纲/典型值 |
|---|---|---|
| `motion` | `mean(abs(gray[i] - gray[i-1]))` | 0–255，本片中位数 8.4，峰值 68.8 |
| `sharp` | `cv2.Laplacian(gray, CV_64F).var()` | 与缩放尺度绑定，只做**相对**比较 |
| `bright` | `gray.mean()` | 0–255 |
| `contrast` | `gray.std()` | 低对比 = 淡入淡出或空镜 |
| `face` | Haar `frontalface_default` 最大框面积 / 画面面积 | 0–1，远景舞蹈常在 0.03 附近 |
| `audio` | ffmpeg 解 `s16le` 单声道 → 每 20ms 一格 RMS | 相对能量 |

`sharp` 是**唯一一个不能跨视频比较**的指标，因为它是方差，缩放后数值会变。
脚本里所有用到它的地方都是「除以本片中位数」做相对判断。

音频单独走一趟 ffmpeg：

```
ffmpeg -v error -y -i in.mp4 -vn -ac 1 -ar 16000 -f s16le audio.pcm
```

写真实文件再 `np.fromfile`，不用管道（见第 6 节）。

---

## 3. 六类候选怎么来的

### `peak` 动作峰值
`motion` 先做 0.25s 滑动平均（否则噪声太碎），再找局部极大。
过了两道门槛才收：超过全片中位数的 1.25 倍，且超过 `median + 1.5 * 1.4826 * MAD`。
后者是稳健阈值——用均值和标准差会被少数巨大尖峰带偏，MAD 不会。

想抓的是跳跃滞空、大甩袖、快速旋转这类**动作本身的顶点**。

### `hold` 造型定格
`motion < 0.45 * 中位数` 的连续段，段长 ≥ 0.4s 才算。
每段取**段内 `sharp` 最高的那一帧**——定格段里姿势基本不变，选最清晰的那张即可。
分数 = `0.5 * min(段长, 2s) + 相对清晰度`，长度封顶 2 秒是防止一个 20 秒的静止镜头霸榜。

### `closeup` 特写
`face` 曲线做 0.3s 平滑后找局部极大，阈值取 `max(0.030, 0.55 * 本片最大值)`。
那个 `0.55 * max` 很关键：远景舞蹈人脸只占 1%，全身近景占 8%，
固定阈值 3% 会在一部片子里要么全收要么全丢。

Haar 检测每 2 个分析帧跑一次（`face_every=2`），中间帧沿用上次结果，省一半时间。
**Haar 只认正面、清晰的侧脸**，舞蹈转头的瞬间会漏。它给出的特写候选是「宁缺毋滥」的。

### `cut` 镜头切换
`motion / (0.6s 滑动平均 + eps)` 的比值，找极大值。
用比值而不是绝对值，是因为缓慢横摇和硬切在绝对运动量上可能一样大，
但硬切相对它前后的基线是**突兀的**。
阈值 `max(3.0, median + 2.5 * 1.4826 * MAD)`。

单镜头一镜到底的舞蹈片这一路基本不出货，正常。

### `audio` 音频高光
RMS 包络平滑 0.45s，地板取 40 百分位，只有超过 `地板 + 0.45 * (峰值 - 地板)` 的极大值才算。
内部最小间隔强制 ≥ `max(min_gap, 1.2s)`——副歌里每 0.3 秒一个鼓点，
不拉开间隔会产出一堆几乎同一时刻的候选。

**这是六路里最容易跑偏的一路**：音乐高潮不等于画面高潮。
如果成品里 `audio` 帧明显不如 `peak` 帧，直接 `--no-audio`。

### `grid` 兜底覆盖
按 `--max-candidates * 0.25` 等分全片取点，每个点在其 ±`min_gap/2` 邻域里取最清晰的一帧。
作用只有一个：**保证片子的每一段都有人看**，不至于因为某 20 秒运动量特别低就一个候选都没有。

---

## 4. 可用性闸门与配额

候选进池前先过闸门，四类直接淘汰：

```python
bright > 10        # 排除黑场、淡入
bright < 246       # 排除过曝
contrast > 6       # 排除纯色空镜
sharp > 0.22 * median(sharp)   # 排除明显失焦
```

0.22 这个系数调低会放进糊帧，调高会把整个「运动模糊但姿势极好」的帧也扔掉。
舞蹈片整体偏软，0.22 是实测能保住的边界。

合并阶段用**轮转 + 配额**：

```python
share = {"peak": 0.35, "closeup": 0.20, "hold": 0.15,
         "audio": 0.15, "cut": 0.10, "grid": 0.25}
```

每一轮从六个池子里各取一个，取之前检查 `abs(时间差) >= min_gap`，并检查该类配额。
某一类池子空了就把配额设 0，份额自然让给别的类。
最后统一按时间排序编号——**编号顺序是时间顺序，不是好坏顺序**。

配额的意义：没有配额时 `audio` 会吃掉一半以上（副歌重复太多），
`closeup` 和 `hold` 会被挤没。比例基于舞蹈片调过，动作类内容用着合适。

---

## 5. 从候选到成片

### 锐度微调（`refine_frame`）
舞蹈片最痛的坑是「姿势最好的那一帧正好在运动模糊的中间」。
导出前在目标帧 ±2 帧里挑 `sharp` 最高的一帧，几乎总能白捡一点清晰度。
代价是画面可能偏移 0.067 秒——对静态截图无感，对严格对齐帧号的用途要 `--no-refine`。

### 接触表
`thumbs/` 里每候选一张 480px JPEG，`sheets/` 里拼成 4x3，格子顶部画深色条写 `#编号 时间 类别`。
`index.html` 是同样的东西在浏览器里平铺，适合人肉快速过一遍。

接触表的宽度是权衡：480px 的格子能看出「糊没糊」和「姿势好不好」，
但看不出毛孔级细节——那本来也不需要在这一步判断。

### 导出
`cap.set(CAP_PROP_POS_FRAMES, n)` 精确到帧，`cv2.imwrite` 写 PNG（compression 3）。
文件名 `003_00-12_767_peak.png`，冒号和点替换成 `-` `_` 保证 Windows 合法。

---

## 6. 本机沙箱约束（改脚本前必读）

**约束一：子进程不能有匿名管道。** 以下写法会直接崩：

```python
subprocess.run(cmd, stdout=subprocess.PIPE)      # PermissionError WinError 5
subprocess.Popen(cmd, stdout=subprocess.PIPE)    # 同上
subprocess.check_output(cmd)                     # 同上
```

`os.pipe()` 也一样。可用的替代是**把 stdout 绑到真实文件句柄**：

```python
with open(dest, "wb") as fo, open(dest + ".err", "w") as fe:
    subprocess.run(cmd, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL)
```

`vidpick.py` 里的 `_run_to_file()` 就是这个模式，ffprobe 的 JSON 和 ffmpeg 的 PCM 都走它。
**不要为了「看起来更干净」把它改回 PIPE。**

**约束二：别在 PowerShell 里把原生程序的输出管道给 cmdlet。**
同样因为管道，下面这些会报 `ResourceUnavailable: 程序'python.exe'运行失败： 拒绝访问`——
长得像权限错误，其实是沙箱拒绝建管道：

```powershell
python vidpick.py scan v.mp4 | Out-Null          # 挂
python vidpick.py scan v.mp4 | Select-Object -First 5   # 挂
ffmpeg -version 2>&1 | Select-Object -First 3    # 挂
```

让输出直接继承（不接管道）就正常：

```powershell
python vidpick.py scan v.mp4                     # 好
python vidpick.py scan v.mp4 > log.txt           # 好（重定向到文件不是管道）
cmd /c "python vidpick.py scan v.mp4 2>&1"       # 好
```

这个错误**看起来像随机的**（同一个命令有时成功有时失败），实际是看有没有管道。
遇到时不要怀疑 python 或 ffmpeg 装坏了，先检查命令里有没有 `|`。

**约束三：外部程序偶尔第一次启动会被拦一下（杀软扫描 148MB 的 ffmpeg.exe），重试即可。**

**约束四：`cv2.VideoCapture` 在进程内直接调 ffmpeg 库，不创建子进程**，
所以全片分析这一路完全不受管道限制，这也是解码首选 cv2 的原因。

控制台编码方面，脚本 `main()` 开头对 `sys.stdout/stderr` 调了
`reconfigure(encoding="utf-8")`；如果输出仍乱码，说明外层是 `cmd /c` 配 GBK 代码页，
改成直接从 PowerShell 调 `python`，或者先 `chcp 65001`。

---

## 7. 实测基线

| 项目 | 数值 |
|---|---|
| 测试片 | `data/video/38141822893-1-192.mp4`，1280x720 @ 30fps，77.44s，2323 帧 |
| 分析耗时 | 5.5s（10fps 采样，含 Haar 人脸） |
| 候选数 | 36（默认） |
| auto 导出 12 张 PNG | 约 6s，全分辨率 1280x720，每张 0.7–0.95 MB |
| VLM 判图 | `qwen2.5vl:7b`，3 张接触表约 40s |

时长线性外推：5 分钟的片子分析约 20–25 秒。

---

## 8. 已经想过但没做的

按价值排序，想继续提升效果从这里挑。

### mediapipe 姿态 → 真正的「姿势好看」
现在的 `peak` 只看像素差分，分不清「甩袖」和「糊成一片」。
接 mediapipe Pose 拿到 33 个关键点之后可以算：
四肢舒展度（关键点包围盒面积 / 画面面积）、对称性、是否在滞空（脚踝高度）。
这是把「动作峰值」升级成「动作造型质量」最直接的一步。
代价是 mediapipe 只支持到 Python 3.12，本机 3.10 可用。

### CLIP / 美学打分
候选缩略图过一遍 CLIP，跟 `"a beautiful dance pose, clean composition"` 之类的文本比相似度，
或者直接用一个美学回归模型打 1–10 分。这能替掉 `auto` 里的手工排序规则。
本机没有装 CLIP，`vvision` 目录里有现成的 transformers 使用范例可以参考。

### ffmpeg `scdet` 做真镜头分割
现在 `cut` 是运动量尖峰的近似。`scdet=threshold=10` 会给出真正的场景切换分数
（`lavfi.scd.score` / `lavfi.scd.time`），对多镜头剪辑的片子更准。
对一镜到底的舞蹈片没区别。

### 光流做运动方向
`cv2.calcOpticalFlowFarneback` 能给出运动是「旋转」还是「平移」，
可以专门挑旋转峰值（舞蹈最好看的往往是转圈的那一刻）。现在算力预算都花在解码上了，没加。

### 更好的去重
现在去重只看时间间隔。同一套动作重复三遍会产出三组几乎一样的帧
（本片 5.533s / 9.833s 那两帧就很像）。
换成感知哈希（dHash / pHash）在候选池里做视觉去重，能省下不少让人白看的位置。
`cv2.img_hash` 在官方 wheel 里没有，要自己写 8 行 dHash。

### 音画同步加权
现在 `audio` 和 `peak` 是独立的两路。
把音频包络的导数（onset，起音点）和运动量曲线对上，
「音乐砸下来的同时动作到位」的那一帧才是真正的高光。
实现只要把两条时间序列插值到同一栅格再相乘。
