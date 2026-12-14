"""Use the same Seedream request assembly as the App's official image tab."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.others import official_image_api as official
from modules.others import seedream_gemini as hybrid
from utils.styles import enabled_style_names, load_styles_file
from utils.style_reference import STYLE_SAMPLES


def _log(message):
    print(message, file=sys.stderr)


def _hybrid_result(args, styles):
    plan = hybrid.prepare(
        ROOT / "conf/config.json", args.prompt, args.image, styles, args.style,
        seedream_size=args.size, watermark=args.watermark, gemini_model=args.gemini_model,
        gemini_resolution=args.gemini_resolution, skip_seedream=bool(args.seedream_image), dry_run=args.dry_run,
        style_sample=args.style_sample,
    )
    if args.seedream_image:
        hybrid.inspect_head_box(args.seedream_image, args.head_box)
    elif args.head_box:
        hybrid.crop_rectangle((1000, 1000), tuple(args.head_box))
    if args.dry_run:
        return {**hybrid.describe(plan), "head_box": args.head_box, "seedream_file": args.seedream_image}
    seedream_file = args.seedream_image or hybrid.generate_seedream(plan, log=_log)
    if not args.head_box:
        return {"workflow": hybrid.MODE, "status": "awaiting_head_box", "seedream_file": seedream_file,
                "saved_files": []}
    return {"workflow": hybrid.MODE, **hybrid.generate_gemini(plan, seedream_file, args.head_box, log=_log)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Seedream 官方接口生图与整图编辑")
    parser.add_argument("--style", default="", help="已启用的画风预设名")
    parser.add_argument("--style-sample", choices=STYLE_SAMPLES, default="auto",
                        help="默认自动推荐，可指定取样。Seedream 眼发局部用灰度，混合模式只调整 Gemini 阶段")
    parser.add_argument("--list-styles", action="store_true", help="列出 App 中已启用的画风")
    parser.add_argument("--prompt", help="本次场景或整图编辑要求")
    parser.add_argument("--image", action="append", default=[], help="素材图，可重复；编辑时第一张是完整底图")
    parser.add_argument("--size", help="覆盖 App 的 Seedream 尺寸设置")
    parser.add_argument("--watermark", action="store_true", help="本次添加可见水印")
    parser.add_argument("--dry-run", action="store_true", help="校验并显示提示词及附件，不发请求")
    parser.add_argument("--hybrid", action="store_true", help="Seedream 头脸参考 → Gemini 重新生图")
    parser.add_argument("--seedream-image", help="混合模式复用已有 Seedream 首图，须同时提供 --head-box")
    parser.add_argument("--head-box", nargs=4, type=float, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="混合模式头脸框的四个归一化坐标；省略时只生成 Seedream 首图")
    parser.add_argument("--gemini-model", help="覆盖混合模式的 Gemini 图像模型")
    parser.add_argument("--gemini-resolution", choices=hybrid.RESOLUTIONS, help="覆盖混合模式的 Gemini 分辨率")
    args = parser.parse_args(argv)
    if not args.list_styles and not args.prompt:
        parser.error("需要 --prompt 或 --list-styles")
    if not args.hybrid and any((args.seedream_image, args.head_box, args.gemini_model, args.gemini_resolution)):
        parser.error("混合模式的参数需要 --hybrid")
    if args.seedream_image and not args.head_box:
        parser.error("--seedream-image 需要 --head-box LEFT TOP RIGHT BOTTOM")

    provider = official.SEEDREAM
    try:
        styles = load_styles_file(ROOT / "conf/config-styles.json")
        if args.list_styles:
            print(json.dumps(enabled_style_names(styles), indent=2))
            return 0
        if args.hybrid:
            print(json.dumps(_hybrid_result(args, styles), indent=2))
            return 0

        settings = official.load_official_settings(provider, ROOT / "conf/config.json",
                                                   resolve_key=not args.dry_run)
        if args.size:
            settings["size"] = args.size
        settings["watermark"] = args.watermark
        prompt, images = official.prepare_official_prompt(provider, args.prompt, args.image, styles, args.style,
                                                         style_sample=args.style_sample)
        from utils.style_generation import save_style_records, seedream_record
        record = seedream_record(styles, args.style, args.style_sample, images, len(args.image), prompt, settings)
        if args.dry_run:
            payload = official._seedream_payload(settings, prompt, images)
            result = {name: payload[name] for name in ("model", "size", "watermark", "prompt")}
            result.update(style=args.style, reference_images=images)
            if record:
                result["style_record"] = record
        else:
            saved = official.generate_official_image(provider, settings, prompt, images, log=_log)
            save_style_records(saved, record)
            result = {"style": args.style, "reference_images": images,
                      "saved_files": [str(Path(path).resolve()) for path in saved]}
    except (OSError, ValueError) as exc:
        print(f"Seedream: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
