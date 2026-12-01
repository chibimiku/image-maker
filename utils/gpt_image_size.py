"""Resolution presets and size limits for GPT Image models with custom sizes."""

import math
import re


GPT_IMAGE_PIXEL_TARGET = 1920 * 1080
GPT_IMAGE_ASPECT_RATIOS = ("16:9", "3:2", "4:3", "1:1", "3:4", "2:3", "9:16")
_MIN_PIXELS = 655_360
_MAX_PIXELS = 8_294_400
_MAX_EDGE = 3840
_EDGE_STEP = 16


def parse_gpt_image_size(value: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"\s*(\d+)\s*[x×]\s*(\d+)\s*", str(value or "").lower())
    return (int(match[1]), int(match[2])) if match else None


def gpt_image_aspect_value(value) -> float | None:
    dimensions = parse_gpt_image_size(value)
    text = str(value or "").strip()
    try:
        if dimensions or ":" in text:
            width, height = dimensions or map(float, text.split(":"))
            if width <= 0 or height <= 0:
                return None
            ratio = width / height
        else:
            ratio = float(text)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return ratio if math.isfinite(ratio) and ratio > 0 else None


def nearest_gpt_image_aspect(value) -> str:
    ratio = gpt_image_aspect_value(value)
    if ratio is None:
        return ""
    log_ratio = math.log(ratio)
    return min(GPT_IMAGE_ASPECT_RATIOS,
               key=lambda preset: abs(log_ratio - math.log(gpt_image_aspect_value(preset))))


def gpt_image_size_for_aspect(ratio: float) -> str:
    """Solve width × height ≈ 1080p and round both edges to the nearest 16 pixels."""
    if not 1 / 3 <= ratio <= 3:
        raise ValueError("GPT Image 宽高比必须在 1:3 到 3:1 之间。")
    # Round the landscape once so portrait presets are exact transposes.
    landscape_ratio = max(ratio, 1 / ratio)
    width = _EDGE_STEP * math.floor(math.sqrt(GPT_IMAGE_PIXEL_TARGET * landscape_ratio) / _EDGE_STEP + 0.5)
    height = _EDGE_STEP * math.floor(math.sqrt(GPT_IMAGE_PIXEL_TARGET / landscape_ratio) / _EDGE_STEP + 0.5)
    # At the 3:1 limit, independent rounding can push the ratio over the limit.
    width = min(width, 3 * height)
    return f"{width}x{height}" if ratio >= 1 else f"{height}x{width}"


def validate_gpt_image_size(width: int, height: int) -> str:
    if (not _MIN_PIXELS <= width * height <= _MAX_PIXELS or max(width, height) > _MAX_EDGE
            or width % _EDGE_STEP or height % _EDGE_STEP or max(width, height) > 3 * min(width, height)):
        raise ValueError(f"GPT Image 尺寸 {width}x{height} 无效。两边须为 16 的倍数，最长边不超过 3840 px，"
                         "宽高比介于 1:3 和 3:1，总像素须为 655,360–8,294,400。")
    return f"{width}x{height}"
