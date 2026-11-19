# chichi-pui 10MB 上限：WebP 变体机制

## 为什么要有这个东西

- chichi-pui 投稿**单张图片上限 10 MB**。
- MiniMax H3 的 20M 像素成品（5960×3352 PNG）常态 **24 ~ 27 MB**，直接投必然失败。
- 用户要求：**原 PNG 必须保留**（不删、不改名、不覆盖），只额外准备一个「10MB 以内、尽量保质量」的 WebP 版本，投稿用 WebP。

## 落地方式

### 1. 压缩模块 `utils/publish_variant.py`（不依赖 PyQt）

```python
from utils.publish_variant import ensure_publish_variant
info = ensure_publish_variant("data/20261113/xxx.png")
info["publish_path"]   # 该上传哪个文件：<=10MB 就是原图本身
info["quality"]        # 100 / 95 / ...；无损命中时 lossless=True
info["scale"]          # 1.0 = 未缩边
```

- 变体路径固定：`<原名去扩展>.chichipui.webp`，与原图**同目录并存**；原图一个字节都不动。
- 保真顺序：**无损 WebP → q100 → 在 [55,100] 二分**；只有 q=55 仍超限才按 0.92 逐级缩边（下限 0.7）。
  原图已超上限 2 倍时跳过无损尝试（无损不可能装进 10MB，省一半编码时间）。
- 透明图会叠白底，避免 chichi-pui 侧变黑。
- 幂等：变体比原图新且 ≤10MB 就直接复用，不重复编码。
- 实测（本仓 3 张 20M 像素成品）：

| 原 PNG | 变体 | 命中档 | 分辨率 |
| :- | :- | :- | :- |
| 24.19 MB | 3.00 MB | q100 有损 | 5960×3352（未缩边） |
| 26.79 MB | 4.26 MB | q100 有损 | 5960×3352 |
| 24.66 MB | 3.36 MB | q100 有损 | 5960×3352 |

q100 有损就能把 24~27 MB 压到 3~4 MB，说明**质量上限不是体积**，所以一律走 q100（比二分档更保真）。

### 2. 服务端 `publish_server.py`

- 表新增列 `chichipui_image_path`（启动时 `init_db()` 自动 `ALTER TABLE`，老库无需手工迁移）。
- `add_to_queue()`：入队时若原图 >10MB，**立即生成变体**并写进 `chichipui_image_path`（油猴拉任务时不用等编码；失败不阻断入队）。
- `/api/queue/latest-pending?platform=chichipui`：返回 `image_base64` 取自**变体**，并新增
  - `publish_image_path`：本次实际该上传的文件
  - `publish_image_is_variant`：是否用了 WebP 变体
  - `image_path` 仍是**原始 PNG**（pixiv 端继续用它）
- `/api/queue/<uuid>/image?platform=chichipui`：返回变体（`Content-Type: image/webp`）；不加 `platform` 或 `platform=pixiv` 返回原图。
- 变体按需兜底：`chichipui_image_path` 为空或文件丢失时，服务端重新生成并回填。
- `_guess_mime()` 显式认 `.webp`（Windows 注册表常缺这条，否则返回 octet-stream）。

### 3. 存量回填

`data/test-result/20261113/chichipui-webp/backfill_chichipui_variants.py`

```powershell
python data\test-result\20261113\chichipui-webp\backfill_chichipui_variants.py --dry-run
python data\test-result\20261113\chichipui-webp\backfill_chichipui_variants.py --apply
```

扫全库：原图 >10MB 且 `chichipui_image_path` 为空 → 生成变体 + 回填路径。**不碰原图、不改状态。**

## 前端（油猴脚本）要注意

只要按下面任一方式取图，就会自动拿到 WebP：

1. 用 `/api/queue/latest-pending?platform=chichipui` 返回的 `image_base64`（已替换为变体）；
2. 或 `GET /api/queue/<uuid>/image?platform=chichipui` 拿二进制。

如果脚本是直接从 `image_path` 读本地文件，那仍然会塞 24MB 原图进去 —— 那种情况必须改成本地取
`publish_image_path`（或同目录的 `*.chichipui.webp`）。

## 测试

`tests/test_publish_variant.py`（8 条）：

- 不超限 → 返回原图、不产生文件
- 超限 → 生成 ≤ 上限的 webp、**原图字节与路径不变**
- 幂等复用 / `force=True` 重建
- 透明图叠白底
- 预算更大时质量档不降低
- `pixiv` 用原图、`chichipui` 用变体；`chichipui_image_path` 回填
- `_guess_mime` 认 webp

## 边界

- 变体是**有损**的（q100 仍然是 lossy 编码）；不接受有损就把上限提高或改用别的投稿通道。
- 变体不改分辨率（只有 q=55 仍超限才缩边，实测 20M 像素作品不会走到这一步）。
- 删除队列条目时**不会**顺带删变体文件；清理请人工确认后再删 `*.chichipui.webp`。
