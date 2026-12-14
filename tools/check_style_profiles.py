"""Offline checks only. No credentials, API clients or uploads."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.analysis_gen import build_first_pass_request
from utils.seedream_style import build_seedream_style_request, seedream_head_redraw_style
from utils.style_generation import seedream_record, style_record, supports_eye_hair, plan_style
from utils.style_reference import STYLE_SAMPLES
from utils.styles import load_styles_file, build_ref_gen_params, enabled_style_names


def inspect(styles, name, sample):
    scene = "A watchmaker with red eyes, a side part and a single green braid."
    ctx = {}
    head, post, images = build_ref_gen_params(styles, name, "priority", "aigc2d",
                                              style_sample=sample, style_context=ctx)
    gemini = style_record(ctx["plan"], ctx["entry"], images, prompt=[head, scene, post])
    gpt = build_first_pass_request(styles, name, {}, content_text=scene, style_sample=sample)
    text, paths = build_seedream_style_request(styles, name, scene, [], style_sample=sample)
    seed = seedream_record(styles, name, sample, paths, 0, text, {})
    redraw, crops, full = seedream_head_redraw_style(styles, name, style_sample=sample)
    actual, plan = plan_style(styles, name, "hybrid", sample, "material")
    paths = ([full] if full else []) + [s["path"] for s in crops]
    hybrid = style_record(plan, actual[name], paths, prompt=redraw)
    records = [gpt["style_record"], gemini, seed, hybrid]
    for record in records:
        refs = record["references"]
        for item in refs:
            if not item.get("sha256"):
                raise ValueError(f"missing {item['path']}")
        if refs and record["sample"] in ("eye_hair", "gray_eye_hair"):
            expected = ["face_eyes", "hair"]
            if [row["detail"] for row in refs if row["role"] == "style_detail"] != expected:
                raise ValueError(f"{name} {record['channel']} 的局部参考与选区不符")
    return records


def main():
    parser = argparse.ArgumentParser(description="离线检查画风预设。只组装提示词与参考图，不发网络请求。")
    parser.add_argument("--style", action="append", help="可多次指定，默认检查全部启用预设")
    parser.add_argument("--all-samples", action="store_true", help="检查该画风所有可用取样模式")
    parser.add_argument("--output", type=Path, help="另存 JSON 明细，包含本地图片路径和哈希")
    args = parser.parse_args()
    if args.output:
        args.output = args.output.resolve()
    os.chdir(ROOT)
    styles = load_styles_file(ROOT / "conf/config-styles.json")
    names = args.style or [n for n in enabled_style_names(styles) if n not in
                           ("默认(无附加)", "")]
    records, errors = [], []
    for name in names:
        samples = list(STYLE_SAMPLES) if args.all_samples else ["auto"]
        for sample in samples:
            if sample in ("eye_hair", "gray_eye_hair") and not supports_eye_hair(name, styles.get(name)):
                continue
            try:
                records.extend(inspect(styles, name, sample))
            except (KeyError, OSError, ValueError) as exc:
                errors.append([name, sample, str(exc)])
    if args.output:
        args.output.write_text(json.dumps(dict(records=records, errors=errors), ensure_ascii=False,
                                          indent=2), encoding="utf8")
    print(json.dumps(dict(styles=len(names), records=len(records), errors=errors), ensure_ascii=False))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
