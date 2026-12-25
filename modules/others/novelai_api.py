"""NovelAI image API. One explicit generation per request, no automatic retries."""
import base64
import io
import json
from pathlib import Path
import re
import secrets
import zipfile
import zlib

import requests
from PIL import Image, ImageOps

from utils.net_proxy import build_requests_session

PROVIDER = "novelai"
GUIDE = Path(__file__).resolve().parents[2] / "docs/novelai-prompt-guide.md"
UC_LIGHT = "novelai-v45-full-uc-light.txt"
_OPTIONS = json.loads((Path(__file__).resolve().parents[2] / "conf/novelai-defaults.json").read_text(encoding="utf-8"))
MODELS = tuple(_OPTIONS["models"])
SAMPLERS = tuple(_OPTIONS["samplers"])
SCHEDULES = tuple(_OPTIONS["schedules"])
REFERENCE_MODES = {"character": "角色", "style": "画风", "character&style": "角色＋画风"}
REFERENCE_SIZES = [tuple(size) for size in _OPTIONS["reference_sizes"]]
DEFAULTS = dict(_OPTIONS["settings"], model=MODELS[0], sampler=SAMPLERS[0], noise_schedule=SCHEDULES[0])
BASE_URL = DEFAULTS["base_url"]
MAX_IMAGE_BYTES = 32 * 1024 * 1024


def _number(settings, name, kind, low, high):
    try:
        value = kind(str(settings[name]).strip())
    except (TypeError, ValueError):
        raise ValueError(f"NovelAI {name} 数值无效。") from None
    if not low <= value <= high:
        raise ValueError(f"NovelAI {name} 须在 {low}–{high} 之间。")
    return value


def validate_settings(settings):
    """Validate saved and per-request options and return the sampler parameters."""
    if settings["base_url"].strip().rstrip("/") != BASE_URL:
        raise ValueError("请选择 NovelAI 官方接口地址。")
    for field, choices in (("model", MODELS), ("sampler", SAMPLERS), ("noise_schedule", SCHEDULES)):
        if settings[field] not in choices:
            raise ValueError(f"不支持的 NovelAI {field}，请检查接口设置。")
    size = str(settings["size"]).strip().lower().replace("×", "x")
    if not re.fullmatch(r"\d{1,4}x\d{1,4}", size):
        raise ValueError("NovelAI 尺寸请填写宽x高。")
    width, height = map(int, size.split("x"))
    if any(side < 64 or side % 64 for side in (width, height)) or width * height > 3_145_728:
        raise ValueError("NovelAI 宽高须为正的 64 倍数，最多 3,145,728 像素。")
    params = dict(
        params_version=3, width=width, height=height, n_samples=1,
        steps=_number(settings, "steps", int, 1, 50),
        scale=_number(settings, "scale", float, 0.1, 10),
        sampler=settings["sampler"], noise_schedule=settings["noise_schedule"],
        qualityToggle=False, ucPreset=3,
    )
    # Omit a random seed in the preview. Choose it only on actual submission.
    if settings.get("seed") is not None and str(settings["seed"]).strip():
        params["seed"] = _number(settings, "seed", int, 0, 2**32 - 1)
    return params


def _reference_bytes(path):
    """Pack an RGB PNG on a supported canvas, preserving the entire reference."""
    path = Path(path)
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("NovelAI 参考图超过 32 MiB。")
    with Image.open(path) as source:
        if source.width * source.height > 36_000_000:
            raise ValueError("参考图过大，请使用不超过 3600 万像素的图片。")
        if source.format == "PNG" and source.mode == "RGB" and source.size in REFERENCE_SIZES:
            source.verify()
            return path.read_bytes()
        image = ImageOps.exif_transpose(source).convert("RGBA")
    ratio = image.width / image.height
    size = min(REFERENCE_SIZES, key=lambda s: max(ratio * s[1] / s[0], s[0] / (s[1] * ratio)))
    packed = ImageOps.pad(image, size, method=Image.Resampling.LANCZOS, color=(0, 0, 0, 255))
    canvas = Image.new("RGB", size, "black")
    canvas.paste(packed, mask=packed.getchannel("A"))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _captions(prompt, negative):
    """Expand NovelAI's base | character | character shorthand in matching order."""
    base, *subjects = (part.strip() for part in prompt.split("|"))
    uc, *exclusions = (part.strip() for part in negative.split("|"))
    if not base or not all(subjects) or len(subjects) > 6:
        raise ValueError("请填写场景和每个角色的正向提示词，V4 系列最多 6 个角色。")
    if len(exclusions) > len(subjects):
        raise ValueError("负向角色段数不能多于正向角色段数，请核对 | 的顺序。")
    exclusions.extend([""] * (len(subjects) - len(exclusions)))

    def caption(text, parts):
        return {"base_caption": text, "char_captions": [
            {"char_caption": part, "centers": [{"x": 0.5, "y": 0.5}]} for part in parts
        ]}

    return caption(base, subjects), caption(uc, exclusions)


def prepare_references(settings, paths, styles, style_name):
    """Return per-request settings and ordered attachments without mixing in GPT text."""
    from utils.styles import enabled_style_names, style_ref_image
    paths = list(paths)
    if not style_name:
        return settings, paths
    if style_name not in enabled_style_names(styles):
        raise ValueError(f"画风未启用或不存在：{style_name}")
    reference = style_ref_image(styles, style_name)
    if not reference or not Path(reference).is_file():
        raise ValueError(f"缺少画风参考图：{style_name}")
    if paths and (len(paths) != 1 or settings["reference_mode"] != "character"):
        raise ValueError("使用独立画风预设时，请将首图模式设为「角色」。")
    if paths and Path(paths[0]).samefile(reference):
        raise ValueError("两张参考图相同，请改用单张「角色＋画风」。")
    return dict(settings, _style_reference=reference), [*paths, reference]


def build_payload(settings, prompt, images=(), *, preview=False):
    prompt = str(prompt or "").strip()
    if not prompt:
        raise ValueError("请输入 NovelAI 提示词。")
    params = validate_settings(settings)
    negative = str(settings.get("negative_prompt") or "").strip()
    positive_caption, negative_caption = _captions(prompt, negative)
    params.update(
        negative_prompt=negative_caption["base_caption"],
        v4_prompt={"caption": positive_caption, "use_coords": False, "use_order": True},
        v4_negative_prompt={"caption": negative_caption, "legacy_uc": False},
    )
    if images:
        style = settings.get("_style_reference")
        if not settings["model"].startswith("nai-diffusion-4-5-"):
            raise ValueError("精准参考需要 NovelAI V4.5。")
        if len(images) > (2 if style else 1) or (style and images[-1] != style):
            raise ValueError("请按角色图、画风预设图的顺序提供精准参考。")
        mode = settings["reference_mode"]
        if mode not in REFERENCE_MODES:
            raise ValueError("无效的 NovelAI 精准参考类型。")
        params.update(director_reference_images=[], director_reference_descriptions=[],
                      director_reference_information_extracted=[1.0] * len(images),
                      director_reference_strength_values=[], director_reference_secondary_strength_values=[])
        for path in images:
            prefix = "style" if path == style else "reference"
            role = "style" if path == style else mode
            strength = _number(settings, prefix + "_strength", float, 0, 1)
            fidelity = _number(settings, prefix + "_fidelity", float, 0, 1)
            data = _reference_bytes(path)
            params["director_reference_images"].append(str(path) if preview else base64.b64encode(data).decode("ascii"))
            params["director_reference_descriptions"].append({
                "caption": {"base_caption": role, "char_captions": []}, "use_coords": False, "use_order": False})
            params["director_reference_strength_values"].append(strength)
            # The V4.5 web slider and secondary strength run in opposite directions.
            params["director_reference_secondary_strength_values"].append(round(1 - fidelity, 6))
    return {"action": "generate", "input": positive_caption["base_caption"],
            "model": settings["model"], "parameters": params}


def _request(settings, payload=None):
    if settings["base_url"].strip().rstrip("/") != BASE_URL:
        raise ValueError("请选择 NovelAI 官方接口地址。")
    key = str(settings.get("api_key") or "").strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("请在环境变量或 .env 中设置 NAI_KEY（NovelAI Persistent API Token）。")
    headers = {"Authorization": f"Bearer {key}"}
    timeout = _number(settings, "timeout", int, 1, 3600)
    proxy = {"analysis_proxy_enabled": True, "analysis_proxy_url": ""} if settings["system_proxy"] else None
    try:
        with build_requests_session(config=proxy) as session:
            if payload is None:
                response = session.get(BASE_URL + "/user/subscription", headers=headers,
                                       timeout=min(30, timeout), allow_redirects=False)
            else:
                headers["Accept"] = "application/zip"
                response = session.post(BASE_URL + "/ai/generate-image", headers=headers, json=payload,
                                        timeout=timeout, allow_redirects=False)
    except requests.RequestException:
        raise ValueError("NovelAI 连接失败或超时，请检查网络与代理。未自动重试。") from None
    if response.status_code not in (200, 201):
        reason = {400: "请检查生图参数", 401: "请检查 NAI_KEY 是否有效", 402: "Anlas 不足",
                  403: "当前账号无权访问", 429: "请求过于频繁"}.get(response.status_code, "请求失败")
        raise ValueError(f"NovelAI HTTP {response.status_code} · {reason}")
    return response


def get_quota(settings):
    response = _request(settings)
    try:
        data = response.json()
        balance = data["trainingStepsLeft"]
        fixed, purchased = balance["fixedTrainingStepsLeft"], balance["purchasedTrainingSteps"]
        if type(fixed) is not int or type(purchased) is not int:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("NovelAI 未返回有效的 Anlas 额度数据。") from None
    return {"anlas": fixed + purchased, "fixed": fixed, "purchased": purchased,
            "active": data.get("active"), "tier": data.get("tier"), "expires_at": data.get("expiresAt")}


def generate(settings, prompt, log, images=()):
    payload = build_payload(settings, prompt, images)
    seed = payload["parameters"].setdefault("seed", secrets.randbits(32))
    log(f"NovelAI · {payload['model']} · {settings['size']} · seed {seed}")
    response = _request(settings, payload)
    # Never extract archive filenames to disk. Only accept one bounded image.
    try:
        if response.content.startswith(b"PK"):
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                files = [f for f in archive.infolist() if f.filename.lower().endswith((".png", ".webp"))]
                if len(files) != 1 or files[0].file_size > MAX_IMAGE_BYTES:
                    raise ValueError
                return archive.read(files[0])
        images = response.json()["images"]
        if len(images) != 1:
            raise ValueError
        data = base64.b64decode(images[0]["image"], validate=True)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError
        return data
    except (ValueError, KeyError, TypeError, zipfile.BadZipFile, RuntimeError, OSError, zlib.error):
        raise ValueError("NovelAI 返回的图片包无效或超出大小限制。") from None
