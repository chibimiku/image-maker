# 马赛克打码工具（Windows 桌面小工具）

一个本地运行的 PyQt6 图片打码程序：手动拖框打马赛克、自动识别性器官、Ctrl+Z 多步撤销，保存时自动备份原文件并原子写入。

![界面预览](images/mosaic-studio.png)

## 启动

在项目根目录双击 **`打开马赛克工具.bat`**。它会用项目虚拟环境里的 `pythonw.exe` 启动，不弹黑框。

命令行启动（也可以把图片路径作为参数传入）：

```powershell
.\.venv\Scripts\pythonw.exe tools\mosaic_studio.py
.\.venv\Scripts\pythonw.exe tools\mosaic_studio.py "D:\pics\sample.png"

# 或者
.\.venv\Scripts\python.exe -m mosaic_studio
```

依赖为项目 `requirements.txt` 里已有的 PyQt6 / numpy / opencv / Pillow / onnxruntime，不需要额外 pip 安装。

## 使用流程

1. **打开图片**：点工具栏「打开图片」（Ctrl+O），或者把图片直接拖进窗口。支持 PNG、JPG/JPEG/JFIF、WebP、BMP、TIFF。
2. **手动打码**：在画布上按住左键拖出矩形，松开后立即对该区域打马赛克。可连续画多个矩形。
3. **调整强度**：工具栏「马赛克块大小」默认 24 px，范围 4–128 px，对所有区域实时生效；块越大遮挡越强。
4. **选中/删除**：单击画布中的区域，或点击右侧「打码区域」列表项选中；按 Delete 或「删除所选」移除。黄色实线是当前选中框，粉红虚线是其它区域。
5. **自动识别**：右侧「自动识别性器官」选择识别范围、置信度阈值和外扩比例，点击「自动识别性器官并打码」。一次自动识别新增的所有区域会作为**一步**加入撤销栈。
6. **保存**：Ctrl+S 覆盖保存当前文件；Ctrl+Shift+S 另存为新文件。覆盖前会自动备份。

### 画布操作

| 操作 | 效果 |
|---|---|
| 左键拖拽 | 新建矩形打码区域 |
| 左键单击区域 | 选中该区域（配合 Delete 删除） |
| 滚轮 | 以鼠标位置为中心缩放 |
| 中键拖拽 / 空格 + 左键拖拽 | 平移画面 |
| Ctrl+0 | 适应窗口 |
| Ctrl+= / Ctrl+- | 放大 / 缩小 |
| 工具栏「原图对比」 | 切换查看未打码原图，仅影响预览，不影响保存结果 |

## 快捷键

| 快捷键 | 功能 |
|---|---|
| Ctrl+O | 打开图片 |
| Ctrl+S | 保存（覆盖前自动备份） |
| Ctrl+Shift+S | 另存为 |
| Ctrl+Z | 撤销上一步区域操作 |
| Ctrl+Y / Ctrl+Shift+Z | 重做 |
| Delete | 删除所选区域 |
| Ctrl+Q | 退出 |

撤销/重做在焦点位于右侧数字输入框时同样有效：窗口级事件过滤器会拦截快捷键并让它们作用于区域撤销栈，而不是输入框自身的文字撤销。

## 保存与自动备份

`Ctrl+S` 覆盖已有文件时，在**目标文件同目录**创建 `mosaic_backups` 文件夹，并按 `原文件名.backup-YYYYMMDD-HHMMSS.扩展名` 复制当前目标文件；同一秒内重复保存会自动加 `-2`、`-3` 后缀，不会互相覆盖。

保存顺序：

1. 从内存中的**原始像素**重新渲染所有马赛克区域；
2. 写入同目录临时文件；
3. 重新打开临时文件校验能否正常解码、尺寸是否一致，并 `fsync`；
4. 若目标已存在：复制一份备份，并用 SHA-256 比较备份与目标一致；
5. 用 `os.replace` 原子替换目标文件。

任何一步失败（比如磁盘满、备份目录不可写、图片编码失败）都会删除临时文件并保持目标文件原样；界面会显示「保存失败，原文件未被修改」。每次覆盖保存都会保留一份新的时间戳备份，程序不会自动删除旧备份。

补充说明：

* **另存为**到一个不存在的新文件时不会产生备份（旧文件本来就没被覆盖）；另存为到已存在文件时同样会先备份。
* 已打开图片的原始像素始终留在内存中，多次保存/撤销都从原图重算，不会在已压缩的 JPEG 上反复叠加马赛克。
* 为了让带 EXIF 旋转的手机照片方向正确，同时避免把 GPS 等隐私信息带进打码后的图片，保存文件会按像素重写并**不复制 EXIF**（Orientation 已应用到像素中），但保留 ICC 色彩配置。
* 保存格式由目标后缀决定：`.png` / `.jpg` / `.jpeg` / `.jfif` / `.webp` / `.bmp` / `.tif` / `.tiff`。含透明通道的图保存为 PNG/WebP/TIFF 时保留 alpha；保存为 JPEG/BMP 时透明区域会铺白底。
* WebP 按有损 quality=95 保存；JPEG 按 quality=95、4:4:4 保存。原图的完整字节始终可从首次备份中找回。

## 自动识别说明

* 使用 **NudeNet 320n**（v3.4.2，YOLOv8n 架构的 ONNX 模型，约 12 MB），纯本地 ONNX Runtime CPU 推理，不上传图片。
* 模型文件：`models/nudenet/320n.onnx`；也可用环境变量 `MOSAIC_NUDENET_MODEL` 指向另一份模型文件。
* 识别范围（下拉框）：
  * **性器官 + 肛门（含遮挡，推荐）**：`FEMALE_GENITALIA_COVERED / EXPOSED`、`MALE_GENITALIA_EXPOSED`、`ANUS_EXPOSED / COVERED`。
  * **仅暴露的性器官 + 肛门**：只保留 `*_EXPOSED` 的上述类别。
  * **所有敏感部位**：额外包含胸部、臀部（暴露/遮挡）。
* 置信度阈值默认 `0.35`，可调 `0.05–0.95`；动漫图或小目标可适当降到 `0.20–0.30`，误检多时提高。
* 检测框四周再外扩默认 `8%`（可调 0–30%），并保证最小区域 16 px（大图小框会被扩大）。与已有区域重叠 ≥70% 的检测框会跳过，避免重复叠加。
* 自动识别是辅助手段：动漫图、遮挡严重的图可能漏检/误检；保存前建议打开「原图对比」复核一遍，再用手动框补足或删除误检区域。

模型来源与许可见 `models/nudenet/NOTICE.md`、`models/nudenet/LICENSE`。

## 文件结构

| 路径 | 说明 |
|---|---|
| `打开马赛克工具.bat` | Windows 双击启动器（pythonw，无控制台窗口） |
| `tools/mosaic_studio.py` | 启动入口（先预加载 onnxruntime 再加载 Qt） |
| `mosaic_studio/core.py` | 图片加载/像素化/撤销栈/备份/原子保存 |
| `mosaic_studio/detector.py` | NudeNet 预处理、解码、NMS 与区域换算 |
| `mosaic_studio/ui.py` | PyQt6 窗口、画布、事件与快捷键 |
| `models/nudenet/320n.onnx` | 本地自动识别模型 |
| `tests/test_mosaic_studio.py` | 核心、检测、界面测试（17 条） |

## 测试

```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m pytest -q tests\test_mosaic_studio.py
```

测试覆盖：区域渲染只改框内、块大小实时生效、撤销/重做/快照脏标记、批次操作、保存前备份校验与失败保护、另存为不改原图、EXIF 方向处理、alpha 保留、检测输出解码与 NMS/裁剪、识别范围过滤、重复区域跳过、本地模型推理、界面拖框、Ctrl+Z（数字框焦点）、自动识别结果单步撤销等。

## 研发备注

* 本机环境中如果先 `import PyQt6` 再 `import onnxruntime`，可能出现 `DLL load failed while importing onnxruntime_pybind11_state`。入口脚本和 `mosaic_studio/ui.py` 都保证 **onnxruntime 先于 PyQt6 加载**；修改启动顺序时请保留这一点。
* 自动识别在后台 `QThread` 中执行；推理期间按钮变灰，窗口保持可操作。切换图片后，旧识别结果会因 token 不匹配而丢弃。
* 界面没有使用额外的 `nudenet` pip 包，而是复用项目已有的 onnxruntime/OpenCV/numpy 直接推理，模型与依赖均离线可用。
