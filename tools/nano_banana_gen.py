"""Direct AIGC2D Gemini generation with ordered references or saved request plans."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.others import api_backend as api
from utils.analysis_gen import build_gemini_content_postamble
from utils.gpt_image_optimize import ASPECT_RATIO_OPTIONS
from utils.style_generation import save_style_records, style_record
from utils.style_reference import STYLE_SAMPLES
from utils.styles import MODE_PRIORITY, build_ref_gen_params, enabled_style_names, load_styles_file


MODEL = "gemini-nano-banana-3"
RESOLUTIONS = ("1K", "2K", "4K")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="直接调用 Nano Banana 3，按顺序发送参考图，标准输出为 JSON")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="场景或编辑要求")
    source.add_argument("--prompt-file", type=Path, help="完整的多行 UTF-8 提示词")
    source.add_argument("--plan", action="append", type=Path, help="任务 JSON 对象或数组，可重复，按顺序执行")
    source.add_argument("--list-styles", action="store_true", help="列出已启用的画风")
    parser.add_argument("--image", action="append", help="素材图，可重复，编辑时第一张为完整底图")
    parser.add_argument("--instructions", help="正文之前的画风或其它指令")
    parser.add_argument("--post-instructions", help="所有图片之后的指令")
    parser.add_argument("--style", help="Gemini 画风预设名")
    parser.add_argument("--style-sample", choices=STYLE_SAMPLES)
    parser.add_argument("--model", help=f"默认 {MODEL}")
    parser.add_argument("--resolution", type=str.upper, choices=RESOLUTIONS, help="默认 2K")
    parser.add_argument("--aspect-ratio", choices=ASPECT_RATIO_OPTIONS, help="默认 auto，不指定比例")
    parser.add_argument("--output-dir", help="指定实际保存目录，默认 data/<日期>/nano-banana")
    parser.add_argument("--prefix", help="文件名前缀，默认取任务 id")
    parser.add_argument("--config", default=str(ROOT / "conf/config.json"))
    parser.add_argument("--timeout", type=int, help="请求超时秒数，默认沿用 aigc2d 配置")
    parser.add_argument("--retry-limit", type=int, default=0, help="失败重试次数，默认 0，重试可能重复计费")
    parser.add_argument("--dry-run", action="store_true", help="只校验并显示请求，不联网")
    parser.add_argument("--json", action="store_true", help="兼容 GPT CLI，默认已输出 JSON")
    args = parser.parse_args(argv)
    if args.plan and any((args.image, args.instructions, args.post_instructions, args.style, args.style_sample)):
        parser.error("使用 --plan 时请把素材、指令和画风写进各任务")
    if args.retry_limit < 0 or (args.timeout is not None and args.timeout <= 0):
        parser.error("--retry-limit 须非负，--timeout 须为正数")
    return args


def load_jobs(args):
    if not args.plan:
        prompt = args.prompt_file.read_text(encoding="utf-8-sig") if args.prompt_file else args.prompt
        return [dict(prompt=prompt, images=args.image or [], instructions=args.instructions or "",
                     post_instructions=args.post_instructions or "", style=args.style or "",
                     style_sample=args.style_sample or "auto")]

    jobs = []
    for path in args.plan:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = data if isinstance(data, list) else [data]
        if not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"{path} 应为任务对象或非空任务数组")
        jobs.extend(rows)
    return jobs


def prepare(job, args, config, styles):
    # Only allow request fields from a plan. Credentials and endpoint always come from config.
    for field in ("id", "prompt", "instructions", "post_instructions", "style", "style_sample",
                  "model", "resolution", "aspect_ratio", "output_dir", "prefix"):
        if field in job and not isinstance(job[field], str):
            raise ValueError(f"{field} 必须是字符串")
    prompt = job.get("prompt", "").strip()
    if not prompt:
        raise ValueError("提示词不能为空")
    model = args.model or job.get("model", MODEL)
    resolution = args.resolution or job.get("resolution", "2K").upper()
    aspect = args.aspect_ratio or job.get("aspect_ratio", "auto")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", model):
        raise ValueError("无效的模型 ID")
    if resolution not in RESOLUTIONS or aspect not in ASPECT_RATIO_OPTIONS:
        raise ValueError(f"无效的分辨率或比例 {resolution} / {aspect}")
    endpoint = urlsplit(api._build_aigc2d_generate_content_url(config.get("base_url"), model))
    if endpoint.scheme != "https" or endpoint.netloc != "new.aigc2d.com" or endpoint.query or endpoint.fragment:
        raise ValueError("请将 apis.aigc2d.base_url 配置为 https://new.aigc2d.com 的图像接口")

    if any(key in job for key in ("image", "image_paths", "reference_images")):
        raise ValueError("请用 images 数组指定任务的全部参考图")
    images = job.get("images", [])
    if not isinstance(images, list) or not all(isinstance(p, str) and p.strip() for p in images):
        raise ValueError("images 必须是图片路径数组")
    images = list(images)
    content_count = len(images)
    head = job.get("instructions", "")
    post = job.get("post_instructions", "")
    style = job.get("style", "")
    context = {}
    if style:
        if style not in enabled_style_names(styles):
            raise ValueError(f"画风未启用或不存在 {style}")
        before, after, refs = build_ref_gen_params(
            styles, style, MODE_PRIORITY, api_type="aigc2d", content_paths=images,
            style_sample=job.get("style_sample", "auto"), style_context=context)
        images.extend(refs)
        head = "\n\n".join(filter(None, (before, head)))
        post = "\n\n".join(filter(None, (build_gemini_content_postamble(prompt, after), post)))
    elif job.get("style_sample", "auto") != "auto":
        raise ValueError("指定画风取样时需要提供画风名")
    if "{content}" in post:
        post = build_gemini_content_postamble(prompt, post)
    for path in images:
        with Image.open(path) as image:
            image.verify()

    prefix = args.prefix or job.get("prefix") or job.get("id") or "nano"
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', prefix):
        raise ValueError("文件名前缀不能含路径或非法字符")
    directory = args.output_dir or job.get("output_dir")
    target = (Path(directory).resolve() if directory else
              Path(api.resolve_save_dir("nano-banana", datetime.now().strftime("%Y%m%d"))))
    if target.exists() and not target.is_dir():
        raise ValueError(f"输出路径不是目录 {target}")
    timeout = int(args.timeout or config.get("timeout") or 180)
    if timeout <= 0:
        raise ValueError("请求超时须为正数")
    record = style_record(context["plan"], context["entry"], images, content_count,
                          prompt=prompt, model=model) if context else {}
    return dict(prompt=prompt, instructions=head, post_instructions=post, image_paths=images,
                model=model, aspect_ratio=aspect, resolution=resolution, face_quality_boost=False,
                save_sub_dir=str(target.resolve()), file_prefix=prefix, request_timeout=timeout,
                retry_limit=args.retry_limit), record


def run(args):
    jobs = load_jobs(args)
    config = api.get_api_config(config_path=args.config, api_type="aigc2d")
    if not args.dry_run and not config.get("api_key"):
        raise ValueError("缺少 apis.aigc2d 的 API Key")
    config["debug_dump_full_http"] = False
    styles = load_styles_file(ROOT / "conf/config-styles.json") if any(j.get("style") for j in jobs) else {}
    # Validate the entire batch before the first billable request.
    plans = []
    for index, job in enumerate(jobs, 1):
        try:
            request, record = prepare(job, args, config, styles)
            plans.append((job.get("id") or str(index), request, record))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"第 {index} 项预检失败，{exc}") from exc
    if not args.dry_run:
        for _, request, _ in plans:
            Path(request["save_sub_dir"]).mkdir(parents=True, exist_ok=True)
    report = dict(dry_run=args.dry_run, ai_source="Gemini", results=[], saved_files=[], failures=0)
    for index, (job_id, request, record) in enumerate(plans, 1):
        row = dict(id=job_id, model=request["model"], saved_files=[])
        report["results"].append(row)
        if args.dry_run:
            row.update(request, style_record=record)
            row["reference_images"] = row.pop("image_paths")
            continue
        try:
            print(f"[{index}/{len(plans)}] {row['id']}", file=sys.stderr)
            saved = api.generate_image_aigc2d(**request, config_snapshot=config,
                                              log_callback=lambda msg: print(msg, file=sys.stderr))
            if not saved:
                raise RuntimeError("未返回成图，请查看 stderr 日志")
            row["saved_files"] = saved
            report["saved_files"].extend(saved)
            save_style_records(saved, record)
        except Exception as exc:
            row["error"] = str(exc).replace(config["api_key"], "***")
            report["failures"] += 1
    return report


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.list_styles:
            print(json.dumps(enabled_style_names(load_styles_file(ROOT / "conf/config-styles.json")), ensure_ascii=False))
            return 0
        report = run(args)
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(error=str(exc), saved_files=[]), ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
