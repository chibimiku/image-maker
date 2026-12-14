"""Two-stage generation. Pass a head study, never the Seedream canvas, to Gemini."""

from datetime import datetime
from math import ceil, floor, log as logarithm
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image, ImageOps

from modules.others import official_image_api as official
from utils.gpt_image_optimize import ASPECT_RATIO_OPTIONS
from utils.image_identity import unique_path
from utils.prompt_loader import render_prompt_file
from utils.seedream_style import seedream_head_redraw_style
from utils.style_generation import plan_style, save_style_records, seedream_record, style_record
from utils.style_reference import sample_roles


MODE = "seedream-gemini"
LABEL = "Seedream → Nano Banana 3"
DEFAULT_MODEL = "gemini-nano-banana-3"
DEFAULT_RESOLUTION = "2K"
RESOLUTIONS = ("1K", "2K", "4K")
PROMPT_FILE = "seedream/gemini-head-redraw.md"


def prepare(config_path, scene, references, styles, style, *, seedream_size=None,
            watermark=None, gemini_model=None, gemini_resolution=None, skip_seedream=False, dry_run=False,
            style_sample="auto"):
    scene = str(scene or "").strip()
    if not scene:
        raise ValueError("请输入本次场景。")
    references = [str(Path(path).resolve()) for path in references]
    for path in references:
        with Image.open(path) as image:
            image.verify()

    api = official.api
    gemini = api.get_api_config(config_path=str(config_path), api_type="aigc2d")
    model = str(gemini_model or gemini.get("hybrid_model") or DEFAULT_MODEL).strip()
    resolution = str(gemini_resolution or gemini.get("hybrid_resolution") or DEFAULT_RESOLUTION).strip().upper()
    if resolution not in RESOLUTIONS:
        raise ValueError("Gemini 分辨率请选择 1K、2K 或 4K。")
    if not model or any(char.isspace() or char in "/:?#" for char in model):
        raise ValueError("请输入有效的 Gemini 图像模型 ID。")
    endpoint = urlsplit(api._build_aigc2d_generate_content_url(gemini.get("base_url"), model))
    if endpoint.scheme != "https" or endpoint.netloc != "new.aigc2d.com":
        raise ValueError("混合生图使用 AIGC2D 的 https://new.aigc2d.com 接口，请检查图像 API 配置。")
    if not dry_run and not gemini.get("api_key"):
        raise ValueError("请在图像 API 设置中配置 AIGC2D 的密钥。")
    gemini["debug_dump_full_http"] = False

    seedream = None
    if not skip_seedream:
        settings = official.load_official_settings(official.SEEDREAM, config_path, resolve_key=not dry_run)
        if seedream_size is not None:
            settings["size"] = seedream_size
        if watermark is not None:
            settings["watermark"] = watermark
        if not dry_run and not settings.get("api_key"):
            raise ValueError("请在官方接口设置中配置 Seedream 的密钥。")
        prompt, images = official.prepare_official_prompt(official.SEEDREAM, scene, references, styles, style,
                                                         hybrid_base=True)
        seedream = {"settings": settings, "prompt": prompt, "images": images,
                    "style_record": seedream_record(styles, style, "auto", images, len(references), prompt, settings)}
    content_count = len(references)
    style_text, style_crops, full = seedream_head_redraw_style(styles, style, style_sample=style_sample)
    roles = []
    if len(references) > 1:
        roles.append(f"Images 1–{len(references)} retain their roles from the scene brief. Use each only for the details it depicts.")
    elif references:
        roles.append("Image 1 is the original content reference. Use it in the role given in the scene brief.")
    template = PROMPT_FILE
    if full:
        template = "seedream/gemini-style-redraw.md"
        references.append(full)
        roles.append(sample_roles(len(references), style_crops, len(references) + 1))
        references.extend(crop["path"] for crop in style_crops)
    else:
        for crop in style_crops:
            references.append(str(Path(crop["path"]).resolve()))
            detail = "eye, skin and fringe drawing" if crop["role"] == "face_eyes" else "hair strand and highlight drawing"
            roles.append(f"Image {len(references)} is a grayscale art-style study for {detail} only.")
    style_direction = ""
    if style_text:
        style_direction = f"Selected art style: {style}. Apply this drawing treatment across the new illustration.\n\n{style_text}"
    prompt = render_prompt_file(template, {
        "head_number": len(references) + 1, "reference_roles": "\n".join(roles),
        "style_direction": style_direction, "scene": scene,
    }).strip()
    resolved, strategy = plan_style(styles, style, "hybrid", style_sample, "material")
    record = style_record(strategy, (resolved or {}).get(style), references, content_count, prompt=prompt, model=model)
    return {"seedream": seedream, "gemini": gemini, "model": model, "resolution": resolution,
            "style_record": record,
            "references": references, "prompt": prompt, "style_sample": style_sample}


def describe(plan):
    """Credential-free preview of the prompts and attachment order."""
    seedream = plan["seedream"]
    first = None
    if seedream:
        payload = official._seedream_payload(seedream["settings"], seedream["prompt"], seedream["images"])
        first = {key: payload[key] for key in ("model", "size", "watermark", "prompt")}
        first["reference_images"] = seedream["images"]
    return {
        "workflow": MODE, "seedream": first,
        "gemini": {"model": plan["model"], "resolution": plan["resolution"], "prompt": plan["prompt"],
                   "reference_images": [*plan["references"], "<Seedream 头脸裁片>"]},
    }


def generate_seedream(plan, *, log):
    first = plan["seedream"]
    log("第 1 步 · Seedream 绘制人物参考")
    saved = official.generate_official_image(
        official.SEEDREAM, first["settings"], first["prompt"], first["images"], log=log)
    save_style_records(saved, first.get("style_record"))
    return str(Path(saved[0]).resolve())


def crop_rectangle(size, box):
    box = tuple(box)
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("请用 0 到 1 之间的左、上、右、下四个坐标框选头脸。")
    if box == (0, 0, 1, 1):
        raise ValueError("请只框选头脸，选区覆盖了整张首图。")
    width, height = size
    rectangle = floor(x0 * width), floor(y0 * height), ceil(x1 * width), ceil(y1 * height)
    if rectangle[2] - rectangle[0] < 16 or rectangle[3] - rectangle[1] < 16:
        raise ValueError("头脸裁片太小，请扩大选区。")
    return rectangle


def inspect_head_box(seedream_image, box):
    with Image.open(seedream_image) as source:
        return crop_rectangle(ImageOps.exif_transpose(source).size, box)


def _closest_aspect(size):
    ratio = size[0] / size[1]

    def distance(option):
        width, height = map(int, option.split(":"))
        return abs(logarithm(ratio * height / width))

    return min((option for option in ASPECT_RATIO_OPTIONS if ":" in option), key=distance)


def _verified_files(paths):
    files = []
    for value in paths:
        path = Path(value).resolve()
        with Image.open(path) as image:
            extension = official.api.gpt_image2_output_extension(image.format)
            image.verify()
        if path.suffix.lower() != extension:
            path = path.rename(unique_path(str(path.with_suffix(extension))))
        files.append(str(path))
    return files


def generate_gemini(plan, seedream_image, box, *, log, cancel_check=None):
    api = official.api
    for path in plan["references"]:
        if not Path(path).is_file():
            raise ValueError(f"参考图已移动或丢失：{path}")
    root = Path(api.resolve_save_dir(MODE, datetime.now().strftime("%Y%m%d"))).resolve()
    with Image.open(seedream_image) as source:
        image = ImageOps.exif_transpose(source)
        rectangle = crop_rectangle(image.size, box)
        output = root / uuid4().hex[:12]
        output.mkdir(parents=True)
        head = output / "head-reference.png"
        image.crop(rectangle).convert("RGB").save(head)
        aspect_ratio = _closest_aspect(image.size)
    log(f"第 2 步 · {plan['model']} 按场景重新出图")
    saved = api.generate_image_aigc2d(
        prompt=plan["prompt"], image_paths=[*plan["references"], str(head)], model=plan["model"],
        aspect_ratio=aspect_ratio, resolution=plan["resolution"], save_sub_dir=str(output),
        file_prefix=MODE, face_quality_boost=False, retry_limit=0, config_snapshot=plan["gemini"],
        cancel_check=cancel_check,
        log_callback=lambda message: log(f"第 2 步 · {message}"),
    )
    if not saved:
        raise ValueError(f"Gemini 没有返回成图。可使用原首图继续第 2 步：{seedream_image}")
    saved = _verified_files(saved)
    if plan.get("style_record"):
        from utils.style_reference import file_hash
        info = {"index": len(plan["references"]) + 1, "role": "seedream_head",
                "path": str(head.resolve()), "sha256": file_hash(head), "box": list(box)}
        record = dict(plan["style_record"])
        record["references"] = [*record["references"], info]
        record["seedream_file"] = str(Path(seedream_image).resolve())
        plan["output_style_record"] = record
        save_style_records(saved, record)
    return {"seedream_file": str(Path(seedream_image).resolve()), "head_reference": str(head),
            "aspect_ratio": aspect_ratio, "saved_files": saved}
