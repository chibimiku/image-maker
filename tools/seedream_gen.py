"""Use the same Seedream request assembly as the App's official image tab."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.others import official_image_api as official
from utils.styles import enabled_style_names


def main(argv=None):
    parser = argparse.ArgumentParser(description="Seedream 官方接口生图与整图编辑")
    parser.add_argument("--style", default="", help="已启用的画风预设名")
    parser.add_argument("--list-styles", action="store_true", help="列出 App 中已启用的画风")
    parser.add_argument("--prompt", help="本次场景或整图编辑要求")
    parser.add_argument("--image", action="append", default=[], help="素材图，可重复；编辑时第一张是完整底图")
    parser.add_argument("--size", help="覆盖 App 的 Seedream 尺寸设置")
    parser.add_argument("--watermark", action="store_true", help="本次添加可见水印")
    parser.add_argument("--dry-run", action="store_true", help="校验并显示提示词及附件，不发请求")
    args = parser.parse_args(argv)
    if not args.list_styles and not args.prompt:
        parser.error("需要 --prompt 或 --list-styles")

    provider = official.SEEDREAM
    try:
        styles = json.loads((ROOT / "conf/config-styles.json").read_text(encoding="utf-8"))
        if args.list_styles:
            print(json.dumps(enabled_style_names(styles), indent=2))
            return 0

        settings = official.load_official_settings(provider, ROOT / "conf/config.json",
                                                   resolve_key=not args.dry_run)
        if args.size:
            settings["size"] = args.size
        settings["watermark"] = args.watermark
        prompt, images = official.prepare_official_prompt(provider, args.prompt, args.image, styles, args.style)
        if args.dry_run:
            payload = official._seedream_payload(settings, prompt, images)
            result = {name: payload[name] for name in ("model", "size", "watermark", "prompt")}
            result.update(style=args.style, reference_images=images)
        else:
            saved = official.generate_official_image(provider, settings, prompt, images,
                                                     log=lambda message: print(message, file=sys.stderr))
            result = {"style": args.style, "reference_images": images,
                      "saved_files": [str(Path(path).resolve()) for path in saved]}
    except (OSError, ValueError) as exc:
        print(f"Seedream: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
