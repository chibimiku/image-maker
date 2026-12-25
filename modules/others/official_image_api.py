"""Direct image generation on supported official APIs."""

import base64
from datetime import datetime
import io
import json
from math import ceil, floor
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image

from modules.others import api_backend as api
from modules.others import novelai_api as nai
from utils.seedream_style import build_seedream_style_request
from utils.style_gpt import gpt_generation_style_blocks, style_prompt_gpt
from utils.style_reference import append_gpt_style_details
from utils.styles import compose_style_prompt, normalize_style_entry


MINIMAX = "minimax-h3"
MOSS = "moss-image"
SEEDREAM = "seedream"
NOVELAI = nai.PROVIDER
MOSS_MODELS = ("moss-image-sft-1.0", "moss-image-base-1.0")
ARK_MODEL = "doubao-seedream-5-5-261028"

LABELS = {MINIMAX: "MiniMax H3-Image", MOSS: "MOSS-Image", SEEDREAM: "Seedream 5.5（火山方舟）",
          NOVELAI: "NovelAI（NAI）"}
KEY_NAMES = {MINIMAX: "HAILUO_API_KEY", MOSS: "MOSS_API_KEY", SEEDREAM: "ARK_API_KEY", NOVELAI: "NAI_KEY"}
REFERENCE_LIMITS = {MINIMAX: 16, MOSS: 0, SEEDREAM: 10, NOVELAI: 2}
CONFIG_NODE = "official_image_apis"
DEFAULTS = {
    NOVELAI: nai.DEFAULTS,
    MINIMAX: dict(base_url="https://api.minimax.cn", env_slug="hailuo", model=api.MINIMAX_H3_MODEL,
                  timeout=600, size="auto", area="4K", aspect_ratio="auto", n=1,
                  output_format="png", response_format="url", disable_prompt_enhanced=False,
                  aigc_watermark=False, output_compression=""),
    MOSS: dict(base_url="https://api.mosi.cn/v1", env_slug="moss", model=MOSS_MODELS[0],
               timeout=900, size="1024x1024", negative_prompt="", seed="", num_inference_steps="",
               guidance_scale="", prompt_enhance=False, watermark=False),
    SEEDREAM: dict(base_url="https://ark.cn-beijing.volces.com/api/v3", env_slug="ark", model=ARK_MODEL,
                   timeout=600, size="2K", output_format="png", response_format="url",
                   background="auto", watermark=False),
}

OFFICIAL_BASES = {
    NOVELAI: (nai.BASE_URL,),
    MINIMAX: ("https://api.minimax.cn", "https://api.minimax.io"),
    MOSS: ("https://api.mosi.cn/v1",),
    SEEDREAM: ("https://ark.cn-beijing.volces.com/api/v3",),
}


def load_official_settings(provider, config_path, *, resolve_key=False):
    config = _read_local_config(config_path)
    if resolve_key:
        config = api.apply_env_nodes(config)
    return official_settings_from_config(provider, config, resolve_key=resolve_key)


def official_settings_from_config(provider, config, *, resolve_key=False):
    legacy = (config.get("apis") or {}).get(provider) or {}
    official = (config.get(CONFIG_NODE) or {}).get(provider) or {}
    node = {**legacy, **official}
    settings = {**DEFAULTS[provider], **node}
    if provider == MINIMAX and "area" not in node:
        settings["area"] = api.normalize_minimax_h3_area(resolution=settings.get("resolution"))
    if resolve_key:
        settings["api_key"] = api.resolve_api_key(settings, provider) or os.environ.get(KEY_NAMES[provider], "").strip()
    return settings


def _read_local_config(config_path):
    path = Path(config_path)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def save_official_settings(provider, config_path, changes):
    path = Path(config_path)
    config = _read_local_config(path)
    apis = config.setdefault(CONFIG_NODE, {})
    settings = apis.setdefault(provider, {})
    if provider == NOVELAI:
        changes = {name: value for name, value in changes.items() if name in nai.DEFAULTS}
    settings.update(changes)
    settings["env_slug"] = DEFAULTS[provider]["env_slug"]
    write_local_config(path, config)


def write_local_config(path, config):
    """Atomically replace a merged local config. Never pass resolved credentials."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(config, temporary, ensure_ascii=False, indent=4)
            temporary.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare_official_prompt(provider, prompt, image_paths, styles, style_name, *, style_sample="auto",
                            hybrid_base=False):
    prompt = str(prompt or "").strip()
    if not prompt:
        raise ValueError("请输入提示词。")
    images = list(image_paths or [])
    limit = REFERENCE_LIMITS[provider]
    if images and not limit:
        raise ValueError(f"{LABELS[provider]} 只接收文字。请移除素材图或切换引擎。")
    if provider == NOVELAI and style_name:
        raise ValueError("NovelAI 请使用画风参考图或在正文中填写画风标签。")
    if style_name and provider == SEEDREAM:
        prompt, images = build_seedream_style_request(styles, style_name, prompt, images,
                                                     style_sample=style_sample, hybrid_base=hybrid_base)
    elif style_name:
        raw_style = styles.get(style_name)
        entry = normalize_style_entry(raw_style)
        style_text = style_prompt_gpt(styles, style_name) or entry["prompt_compressed"] or entry["prompt"]
        style_text, rendering = gpt_generation_style_blocks(styles, style_name, style_text)
        reference = entry["ref_image"] if limit else ""
        prompt = compose_style_prompt(style_text, prompt, bool(reference), len(images))
        prompt += "\n\n" + rendering
        if reference:
            content_count = len(images)
            prompt, images = append_gpt_style_details(prompt, [*images, reference], raw_style, reference, content_count)
    if len(images) > limit:
        raise ValueError(f"此引擎最多接收 {limit} 张图（含画风全图与特写）。")
    for index, path in enumerate(images, 1):
        if not Path(path).is_file():
            raise ValueError(f"第 {index} 张参考图不存在：{path}")
    return prompt, images


def _dimensions(size):
    if not re.fullmatch(r"[1-9]\d{0,4}x[1-9]\d{0,4}", size):
        raise ValueError("尺寸请填写宽x高，例如 1248x1664。")
    return tuple(map(int, size.split("x")))


def moss_dimensions(size):
    width, height = _dimensions(size.strip().lower())
    if any(not 256 <= side <= 2048 or side % 16 for side in (width, height)) or width * height > 2_097_152:
        raise ValueError("MOSS 尺寸每边须为 256–2048 内的 16 倍数，总像素最多 2,097,152。")
    return width, height


def prepare_moss_layout(source, width, height):
    """Validate MOSS layout JSON and convert the official pixel draft if supplied."""
    if not source.strip():
        raise ValueError("请粘贴布局 JSON 或导入 .json 文件。")
    try:
        layout = json.loads(source)
    except json.JSONDecodeError as exc:
        raise ValueError(f"布局 JSON 格式错误（第 {exc.lineno} 行，第 {exc.colno} 列）。") from exc
    if not isinstance(layout, dict):
        raise ValueError("布局 JSON 顶层须为对象。")

    coordinates = (layout.get("bbox_coord_space"), layout.get("bbox_format"))
    draft = coordinates == ("abs", "xyxy")
    if not draft and coordinates != ("abs_centralized", "yxyx"):
        raise ValueError("布局坐标须使用 abs_centralized / yxyx 或像素草稿的 abs / xyxy。")
    if draft and (layout.get("width"), layout.get("height")) != (width, height):
        raise ValueError(f"像素草稿的 width、height 须与当前生图尺寸 {width}x{height} 一致。")

    summary = layout.get("summary")
    if not isinstance(summary, dict) or not _moss_layout_text(summary.get("caption")):
        raise ValueError("请在 summary.caption 填写整体画面描述。")
    items = layout.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("items 至少须包含一个布局元素。")

    half_width, half_height = width // 2, height // 2
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict) or not all(_moss_layout_text(item.get(field)) for field in ("label", "caption")):
            raise ValueError(f"第 {index} 个元素须填写 label 和 caption。")
        if item["label"] == "text" and not _moss_layout_text(item.get("text")):
            raise ValueError(f"第 {index} 个元素的 text 须为要渲染的文字。")
        if "text" in item and not isinstance(item["text"], str):
            raise ValueError(f"第 {index} 个元素的 text 须为字符串。")
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or any(type(value) not in (int, float) for value in bbox):
            raise ValueError(f"第 {index} 个元素的 bbox 须包含 4 个数字。")
        if draft:
            left, top, right, bottom = bbox
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError(f"第 {index} 个元素的 bbox 顺序无效或超出 {width}x{height} 画布。")
            item["bbox"] = [floor(top) - half_height, floor(left) - half_width,
                            ceil(bottom) - half_height, ceil(right) - half_width]
        else:
            top, left, bottom, right = bbox
            if not (-half_width <= left < right <= half_width and -half_height <= top < bottom <= half_height):
                raise ValueError(f"第 {index} 个元素的 bbox 顺序无效或超出 {width}x{height} 画布。")
    if draft:
        del layout["width"], layout["height"]
        layout.update(bbox_coord_space="abs_centralized", bbox_format="yxyx")
    try:
        prompt = json.dumps(layout, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        prompt.encode("utf-8")
    except ValueError as exc:
        raise ValueError("布局 JSON 包含无效的数字或字符。") from exc
    if len(prompt) > 4000:
        raise ValueError(f"MOSS 布局 JSON 压缩后为 {len(prompt)} 字符，上限为 4000 字符。")
    return layout, prompt


def _moss_layout_text(value):
    return isinstance(value, str) and bool(value.strip())


def _moss_payload(settings, prompt, *, layout=False):
    width, height = moss_dimensions(settings["size"])
    if layout:
        _, prompt = prepare_moss_layout(prompt, width, height)
    negative = settings["negative_prompt"].strip()
    if len(prompt) > 4000 or len(negative) > 4000:
        raise ValueError("MOSS 正向词（含画风说明）及负向词各最多 4000 字符。")
    payload = dict(model=settings["model"], prompt=prompt, size=f"{width}x{height}", n=1, response_format="url",
                   prompt_enhance=False if layout else settings["prompt_enhance"],
                   output_watermark={"enabled": settings["watermark"]})
    if negative:
        payload["negative_prompt"] = negative
    for field, convert, minimum, maximum in (
        ("seed", int, 0, 2**53 - 1), ("num_inference_steps", int, 1, 100), ("guidance_scale", float, 0, 10),
    ):
        value = settings[field]
        if value is not None and str(value).strip():
            try:
                number = convert(value)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"MOSS {field} 数值无效。") from exc
            if not minimum <= number <= maximum:
                raise ValueError(f"MOSS {field} 取值范围为 {minimum}–{maximum}。")
            payload[field] = number
    return payload


def _seedream_reference(path, index):
    try:
        path = Path(path)
        if path.stat().st_size > 30_000_000:
            raise ValueError("单张图片上限为 30 MB")
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            mime = Image.MIME.get(image.format)
            if (min(width, height) <= 14 or max(width, height) > 16 * min(width, height)
                    or width * height > 36_000_000):
                raise ValueError("输入宽高、比例或总像素超出方舟限制")
            if mime not in {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff",
                            "image/gif", "image/heic", "image/heif"}:
                raise ValueError("图片格式不受 Seedream 支持")
            image.verify()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Seedream 第 {index} 张参考图无法使用：{path}（{exc}）") from exc
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _seedream_payload(settings, prompt, images):
    size = settings["size"].strip().upper()
    if size not in {"1K", "1.5K", "2K"}:
        size = size.lower()
        width, height = _dimensions(size)
        if not 921_600 <= width * height <= 8_294_400 or max(width, height) > 16 * min(width, height):
            raise ValueError("Seedream 显式尺寸须为 921,600–8,294,400 像素，宽高比为 1:16–16:1。")
    if settings["background"] == "transparent" and settings["output_format"] != "png":
        raise ValueError("Seedream 的透明背景需要 PNG。")
    payload = {field: settings[field] for field in ("model", "output_format", "response_format", "background", "watermark")}
    payload.update(prompt=prompt, size=size)
    if images:
        references = [_seedream_reference(path, index) for index, path in enumerate(images, 1)]
        payload["image"] = references[0] if len(references) == 1 else references
    return payload


def generate_official_image(provider, settings, prompt, images, *, log, moss_layout=False):
    base = settings["base_url"].strip().rstrip("/")
    if provider == MINIMAX:
        base = base.removesuffix("/v1/images/generations").removesuffix("/v1/images/edits").removesuffix("/v1")
    if base not in OFFICIAL_BASES[provider]:
        raise ValueError("请选择此厂商的官方接口地址。")
    if not settings.get("api_key") and provider != NOVELAI:
        raise ValueError(f"请在「设置 → 官方接口」填写 {LABELS[provider]} 的 Key，或配置 {KEY_NAMES[provider]}。")
    if not str(settings["model"]).strip():
        raise ValueError("请选择模型或填写接入点 ID。")
    limit = REFERENCE_LIMITS[provider]
    if images and not limit:
        raise ValueError(f"{LABELS[provider]} 官方接口只接收文字。")
    if len(images) > limit:
        raise ValueError(f"此引擎最多接收 {limit} 张参考图。")
    if provider == NOVELAI:
        return _save_image(provider, nai.generate(settings, prompt, log, images))
    timeout = int(settings["timeout"])
    if provider == MINIMAX:
        result = api.generate_image_minimax_h3(
            prompt=prompt, image_paths=images, model=settings["model"], size=settings["size"],
            aspect_ratio=settings["aspect_ratio"], area=settings["area"], output_format=settings["output_format"],
            response_format=settings["response_format"], n=int(settings["n"]),
            disable_prompt_enhanced=settings["disable_prompt_enhanced"], aigc_watermark=settings["aigc_watermark"],
            output_compression=settings["output_compression"] if str(settings["output_compression"]).strip() else None,
            save_sub_dir=provider, config_snapshot={**settings, "base_url": base, "debug_dump_full_http": False},
            request_timeout=timeout, retry_limit=0, log_callback=log, return_metadata=True,
        )
        if not result["saved_files"]:
            raise ValueError(result.get("raw_text", "")[:500] or "MiniMax 未返回可用图片，详见日志。")
        return result["saved_files"]

    payload = (_moss_payload(settings, prompt, layout=moss_layout) if provider == MOSS
               else _seedream_payload(settings, prompt, images))
    return _post_official_image(provider, base + "/images/generations", settings["api_key"], payload, timeout, log)


def _post_official_image(provider, url, key, payload, timeout, log):
    log(f"POST {url} · {payload['model']} · {payload['size']}")
    response = api.http_post(url, json=payload, headers={"Authorization": f"Bearer {key}"},
                             timeout=timeout, allow_redirects=False)
    try:
        body = response.json()
    except ValueError:
        raise ValueError(f"官方接口返回非 JSON 响应（HTTP {response.status_code}）。") from None
    if not isinstance(body, dict):
        raise ValueError(f"官方接口响应格式无效（HTTP {response.status_code}）。")
    if response.status_code != 200 or body.get("error"):
        error = body.get("error") or {}
        code = str(error.get("code", "")) if isinstance(error, dict) else ""
        message = str(error.get("message", "")) if isinstance(error, dict) else str(error)
        raise ValueError(f"官方接口 HTTP {response.status_code} {code}：{message[:450]}")
    items = body.get("data") or []
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        raise ValueError("官方接口未返回图片。")
    item = items[0]
    if item.get("error"):
        error = item["error"]
        message = error.get("message", "") if isinstance(error, dict) else str(error)
        raise ValueError(f"图片生成失败：{message[:450]}")
    if item.get("b64_json"):
        data = base64.b64decode(item["b64_json"], validate=True)
    elif urlsplit(item.get("url") or "").scheme == "https":
        data = api._download_image_with_referer_retry(item["url"], timeout_s=min(timeout, 120))
    else:
        raise ValueError("官方接口未返回可下载的 HTTPS 图片或 Base64 数据。")
    return _save_image(provider, data)


def _save_image(provider, data):
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
        extension = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(image.format)
    if not extension:
        raise ValueError("官方接口返回了未知图片格式。")
    directory = Path(api.resolve_save_dir(provider, datetime.now().strftime("%Y%m%d")))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{datetime.now():%H%M%S}-{uuid4().hex[:8]}{extension}"
    path.write_bytes(data)
    return [str(path)]
