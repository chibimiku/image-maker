"""NovelAI: preview or submit a single prompt, or check Anlas."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.others import novelai_api as nai
from modules.others import official_image_api as official
from utils.prompt_loader import read_prompt_file


def read_prompt_pair(path, index=None):
    """Read one item. A missing negative inherits the saved setting, an empty string clears it."""
    path = Path(path)
    source = read_prompt_file(str(path.resolve() if path.is_file() else path)).lstrip("\ufeff")
    if path.suffix.lower() == ".json":
        items = json.loads(source)
        if isinstance(items, dict):
            items = items.get("prompts", items.get("jobs", [items]))
        if not isinstance(items, list):
            raise ValueError("JSON 应为数组、prompts 数组或 jobs 数组。")
    elif index is not None:
        items = [line.strip() for line in source.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    else:
        return source.strip(), None
    if index is None:
        if len(items) != 1:
            raise ValueError("请用 --index 从多条提示词中选择一条（从 1 开始）。")
        index = 1
    if not 1 <= index <= len(items):
        raise ValueError(f"提示词序号超出范围，共 {len(items)} 条。")
    item = items[index - 1]
    negative = None
    if isinstance(item, dict):
        negative = item.get("negative_prompt")
        if negative is not None and not isinstance(negative, str):
            raise ValueError("negative_prompt 需要是文本。")
        item = item.get("prompt") or item.get("scene") or item.get("content")
    if not isinstance(item, str):
        raise ValueError("所选条目需要包含 prompt、scene 或 content 文本。")
    return item.strip(), negative


def read_prompt(path, index=None):
    return read_prompt_pair(path, index)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="NovelAI（NAI）单图生成与 Anlas 查询。密钥从环境变量或仓库 .env 的 NAI_KEY 读取。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""从仓库根目录开始
  python tools/novelai_gen.py --check-config
  python -X utf8 tools/novelai_gen.py --guide
  python tools/novelai_gen.py --prompt-file novelai-example.json --index 1 --dry-run

正向用英文标签和简短动作句。多人按「公共场景 | 角色一 | 角色二」分段，
负向按相同角色顺序。质量词写在公共段末尾，权重用 1.2::词组::。
V4.5 可用 --image 指定角色图、--style 指定独立画风。每张参考图额外计费。
核对预览后去掉 --dry-run 手动提交一张。生成会使用 Anlas，不自动重试。""")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--guide", action="store_true", help="离线查看写法、质量词、负向词与角色参考示例")
    action.add_argument("--check-config", action="store_true", help="离线检查配置和密钥来源，不验证余额")
    action.add_argument("--list-models", action="store_true", help="列出本项目支持的 NAI 模型")
    action.add_argument("--quota", "--balance", action="store_true", help="只读查询订阅和剩余 Anlas")
    action.add_argument("--prompt", help="英文正向词，分角色时用引号包住含 | 的整段")
    action.add_argument("--prompt-file", help="读取 UTF-8 文本或 JSON，支持 prompts 目录下的相对路径")
    parser.add_argument("--index", type=int, help="从 1 开始选择单条 JSON 提示词或非空非注释文本行")
    negative = parser.add_mutually_exclusive_group()
    negative.add_argument("--negative-prompt", help="可用 | 分隔全局和各角色的负向词")
    negative.add_argument("--negative-prompt-file", help="从 UTF-8 文件读取负向词")
    parser.add_argument("--image", "--reference", help="V4.5 精准参考图，单张")
    parser.add_argument("--reference-mode", choices=nai.REFERENCE_MODES, help="角色、画风或两者兼用")
    parser.add_argument("--reference-strength", type=float, help="参考强度 0–1")
    parser.add_argument("--reference-fidelity", type=float, help="还原度 0–1，与网页滑块方向一致")
    parser.add_argument("--style", help="独立画风预设名，只附加该预设的画风图")
    parser.add_argument("--style-strength", type=float, help="独立画风图强度 0–1")
    parser.add_argument("--style-fidelity", type=float, help="独立画风图还原度 0–1")
    action.add_argument("--list-styles", action="store_true", help="列出已启用且有参考图的画风")
    parser.add_argument("--model", choices=nai.MODELS)
    parser.add_argument("--size", help="宽x高，均为 64 的倍数，最多 3,145,728 像素")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--scale", type=float)
    parser.add_argument("--sampler", choices=nai.SAMPLERS)
    parser.add_argument("--noise-schedule", choices=nai.SCHEDULES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dry-run", action="store_true", help="离线预览请求，不发送")
    args = parser.parse_args(argv)
    if args.index is not None and not args.prompt_file:
        parser.error("--index 只能配合 --prompt-file 使用")
    if args.quota and args.dry_run:
        parser.error("额度查询需要联网，请单独使用 --quota")
    if args.quota and (args.image or args.style):
        parser.error("查询额度不需要参考图")
    if not args.style and (args.style_strength is not None or args.style_fidelity is not None):
        parser.error("请用 --style 指定画风预设")
    if not args.image and any(v is not None for v in
                              (args.reference_mode, args.reference_strength, args.reference_fidelity)):
        parser.error("请使用 --image 指定精准参考图")
    try:
        if args.guide:
            print(nai.GUIDE.read_text(encoding="utf-8"))
            return 0
        if args.list_models:
            print(json.dumps(nai.MODELS, indent=2))
            return 0
        styles = {}
        if args.style or args.list_styles:
            from utils.styles import enabled_style_names, load_styles_file, ref_image_valid, style_ref_image
            styles = load_styles_file(ROOT / "conf/config-styles.json")
            if args.list_styles:
                print(json.dumps([name for name in enabled_style_names(styles)
                                  if ref_image_valid(style_ref_image(styles, name))], ensure_ascii=False))
                return 0
        settings = official.load_official_settings(nai.PROVIDER, ROOT / "conf/config.json",
                                                   resolve_key=not args.dry_run)
        if args.check_config:
            params = nai.validate_settings(settings)
            result = {"model": settings["model"], "size": settings["size"],
                      "key_source": official.api.api_key_source(nai.PROVIDER, settings),
                      "has_default_negative": bool(str(settings.get("negative_prompt") or "").strip()),
                      **{k: params[k] for k in ("steps", "scale", "sampler", "noise_schedule", "seed") if k in params}}
        elif args.quota:
            result = nai.get_quota(settings)
        else:
            source, negative = read_prompt_pair(args.prompt_file, args.index) if args.prompt_file else (args.prompt, None)
            if negative is not None:
                settings["negative_prompt"] = negative
            settings.update({k: v for k, v in vars(args).items() if k in nai.DEFAULTS and v is not None})
            if args.negative_prompt_file:
                settings["negative_prompt"] = read_prompt(args.negative_prompt_file)
            settings, paths = nai.prepare_references(settings, [args.image] if args.image else [], styles, args.style)
            prompt, images = official.prepare_official_prompt(nai.PROVIDER, source, paths, {}, "")
            if args.dry_run:
                result = nai.build_payload(settings, prompt, images, preview=True)
            else:
                files = official.generate_official_image(nai.PROVIDER, settings, prompt, images,
                                                         log=lambda msg: print(msg, file=sys.stderr))
                result = {"saved_files": [str(Path(path).resolve()) for path in files]}
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
