"""投稿用图片变体：chichi-pui 单张上限 10 MB，超限的成品另存一份 WebP。

设计约束（用户明确要求）：
1. **原图绝不动、绝不删、绝不覆盖**：变体一律写成同目录的独立文件
   `<原名去扩展>.chichipui.webp`，原 PNG/JPG 原样保留，任何流程只读原图。
2. 变体只用 WebP（有损）：先保分辨率、从 q=95 往下二分找到「不超过 10 MB 的最高 quality」；
   只有 q 已经降到下限还超限，才按 0.92 逐级缩边重试。
3. 幂等：变体已存在、比原图新、且不超限时直接复用，不重复编码。
4. 不依赖 PyQt（publish_server / CLI / 脚本都能直接 import）。

对外的唯一入口：`ensure_publish_variant(image_path, max_bytes=CHICHI_PUI_MAX_BYTES)`。
返回 dict：
    publish_path  该平台应上传的文件路径（<= 上限时就是原图本身）
    created       本次是否新写了 webp
    reused        本次是否复用了已有 webp
    under_limit   原图是否本来就在上限内
    quality / scale / width / height / size_bytes / original_size_bytes / original_path
"""
from __future__ import annotations

import io
import os

CHICHI_PUI_MAX_BYTES = 10 * 1024 * 1024          # chichi-pui 单张 10 MB
VARIANT_SUFFIX = ".chichipui.webp"
QUALITY_HIGH = 95
QUALITY_FLOOR = 55
MIN_SCALE = 0.7
SCALE_STEP = 0.92


def default_variant_path(image_path: str, suffix: str = VARIANT_SUFFIX) -> str:
    stem, _ext = os.path.splitext(str(image_path))
    return f"{stem}{suffix}"


def _encode(img, quality: int, lossless: bool = False) -> bytes:
    buffer = io.BytesIO()
    if lossless:
        img.save(buffer, format="WEBP", lossless=True, quality=100, method=6)
    else:
        img.save(buffer, format="WEBP", quality=int(quality), method=6)
    return buffer.getvalue()


def _search_quality(img, max_bytes: int, try_lossless: bool = True) -> tuple[bytes | None, int, bool]:
    """按「无损 → q100 → 二分」的顺序找不超限的最高保真档。

    返回 (数据, quality, lossless)；连 q=QUALITY_FLOOR 都超限时返回 (None, 0, False)。
    """
    if try_lossless:
        lossless = _encode(img, 100, lossless=True)
        if len(lossless) <= max_bytes:
            return lossless, 100, True
    high = 100
    data = _encode(img, high)
    if len(data) <= max_bytes:
        return data, high, False
    low = QUALITY_FLOOR
    best: tuple[bytes | None, int, bool] = (None, 0, False)
    for _ in range(6):
        mid = (low + high) // 2
        if mid <= low:
            break
        candidate = _encode(img, mid)
        if len(candidate) <= max_bytes:
            best = (candidate, mid, False)
            low = mid
        else:
            high = mid
    return best


def ensure_publish_variant(image_path: str, max_bytes: int = CHICHI_PUI_MAX_BYTES,
                           suffix: str = VARIANT_SUFFIX, force: bool = False) -> dict:
    from PIL import Image

    original = os.path.abspath(str(image_path))
    if not os.path.isfile(original):
        raise FileNotFoundError(original)
    original_size = os.path.getsize(original)
    base = {
        "original_path": original,
        "original_size_bytes": original_size,
        "max_bytes": int(max_bytes),
        "publish_path": original,
        "created": False,
        "reused": False,
        "under_limit": original_size <= max_bytes,
        "quality": None,
        "lossless": False,
        "scale": 1.0,
        "width": None,
        "height": None,
        "size_bytes": original_size,
    }
    if base["under_limit"] and not force:
        return base

    variant = default_variant_path(original, suffix)
    if not force and os.path.isfile(variant) and os.path.getsize(variant) <= max_bytes \
            and os.path.getmtime(variant) >= os.path.getmtime(original):
        base.update(publish_path=variant, reused=True, created=False,
                    size_bytes=os.path.getsize(variant), under_limit=False)
        return base

    with Image.open(original) as opened:
        img = opened.convert("RGBA") if opened.mode == "P" or "transparency" in opened.info else opened
        if img.mode == "RGBA":
            # 透明区域叠白底，避免 chichi-pui 侧变黑
            from PIL import Image as _Image
            canvas = _Image.new("RGB", img.size, (255, 255, 255))
            canvas.paste(img, mask=img.split()[-1])
            img = canvas
        elif img.mode != "RGB":
            img = img.convert("RGB")

        # 原图已经超过上限 2 倍时，无损 WebP 不可能装进 10MB，直接跳过（省一半编码时间）
        try_lossless = original_size <= max_bytes * 2
        data, quality, lossless = _search_quality(img, max_bytes, try_lossless=try_lossless)
        scale = 1.0
        width, height = img.size
        while data is None and scale > MIN_SCALE + 1e-6:
            scale = round(scale * SCALE_STEP, 4)
            new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
            shrunk = img.resize(new_size, Image.LANCZOS)
            data, quality, lossless = _search_quality(shrunk, max_bytes, try_lossless=try_lossless)
            width, height = new_size
        if data is None:
            raise RuntimeError(f"无法把 {os.path.basename(original)} 压到 {max_bytes} 字节以内")

    tmp = f"{variant}.tmp-{os.getpid()}"
    with open(tmp, "wb") as handle:
        handle.write(data)
    os.replace(tmp, variant)
    base.update(publish_path=variant, created=True, reused=False, under_limit=False,
                quality=quality, lossless=bool(lossless), scale=scale, width=width, height=height,
                size_bytes=os.path.getsize(variant))
    return base
