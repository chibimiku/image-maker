"""Offline checks only. No credentials, API clients or uploads."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from utils.analysis_gen import build_first_pass_request
from utils.seedream_style import build_seedream_style_request, seedream_head_redraw_style
from utils.style_generation import seedream_record, style_record, supports_eye_hair, plan_style, reference_candidates
from utils.style_reference import STYLE_SAMPLES, detail_reference_paths
from utils.style_gpt import prompt_gpt_length_notes, validate_prompt_gpt
from utils.styles import load_styles_file, build_ref_gen_params, enabled_style_names, normalize_style_entry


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
    for record, body in zip(records, (gpt["prompt"], head + "\n" + post, text, redraw)):
        refs = record["references"]
        if [r["index"] for r in refs] != list(range(1, len(refs) + 1)):
            raise ValueError(f"{record['channel']} 参考图编号不连续")
        if record["channel"] != "hybrid" and len(refs) > 1:
            numbers = {int(i) for i in re.findall(r"\bImage (\d+)\b", body)}
            if numbers != set(range(1, len(refs) + 1)):
                raise ValueError(f"{record['channel']} 提示词图号 {sorted(numbers)} 与 {len(refs)} 张附件不一致")
        for item in refs:
            if not item.get("sha256"):
                raise ValueError(f"missing {item['path']}")
        if refs and record["sample"] in ("eye_hair", "gray_eye_hair"):
            expected = ["face_eyes", "hair"]
            if [row["detail"] for row in refs if row["role"] == "style_detail"] != expected:
                raise ValueError(f"{name} {record['channel']} 的局部参考与选区不符")
    return records


def check_preset(styles, name, all_samples=True):
    """Validate one in-memory preset and report advisory findings separately."""
    records, errors, notes = [], [], []
    def error(stage, exc):
        errors.append([name, stage, str(exc)])

    try:
        raw = styles[name]
        entry = normalize_style_entry(raw)
        ref = entry["ref_image"]
        if ref:
            from PIL import Image
            with Image.open(ref) as image:
                image.verify()
        if not ref and entry.get("reference_details_enabled"):
            raise ValueError("已启用局部选区但没有画风全图")
        if not any(entry.get(k) for k in ("prompt", "prompt_gpt", "prompt_gemini", "prompt_compressed")) and not ref:
            raise ValueError("缺少画风文字和全图")
        short = entry["prompt_gpt"]
        if short:
            notes.extend(prompt_gpt_length_notes(short))
            for message in validate_prompt_gpt(short)[1]:
                if "过长" in message or "太长" in message:
                    error("prompt_gpt", message)
                else:
                    notes.append(message)
        else:
            notes.append("GPT 无专用短版，使用回退说明")
        if not entry.get("prompt_gemini"):
            notes.append("Gemini 无专用说明，使用通用策略")
        for key, spec in reference_candidates(name, raw).items():
            try:
                detail_reference_paths(dict(reference_details_enabled=True, reference_detail_crops=[spec]), ref)
            except (OSError, ValueError, TypeError) as exc:
                error("候选 " + key, exc)
        split = supports_eye_hair(name, raw)
    except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
        error("预设", exc)
        return records, errors, notes
    for sample in (STYLE_SAMPLES if all_samples else ["auto"]):
        if sample in ("eye_hair", "gray_eye_hair") and not split:
            continue
        try:
            records.extend(inspect(styles, name, sample))
        except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
            error(sample, exc)
    return records, errors, notes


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
    records, errors, warnings = [], [], {}
    for name in names:
        rows, issues, notes = check_preset(styles, name, args.all_samples)
        records.extend(rows)
        errors.extend(issues)
        if notes:
            warnings[name] = notes
    if args.output:
        args.output.write_text(json.dumps(dict(records=records, errors=errors, warnings=warnings), ensure_ascii=False,
                                          indent=2), encoding="utf8")
    print(json.dumps(dict(styles=len(names), records=len(records), errors=errors, warnings=warnings), ensure_ascii=False))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
