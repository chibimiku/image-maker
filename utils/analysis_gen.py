# -*- coding: utf-8 -*-
"""「分析图片并生图」在 gpt-image 通道上的请求组装（与单图分析 Tab 共用，便于脱离 Qt 测试）。

和 Gemini 通道的关系：
- GUI 首图优先用分析产物的 `gpt_image_prompt`（约 1400 字符的身份完整锚）。2026-09-25 实测：
  4400+ 字符全文会压弱画风参考图，500 字符短锚又可能漏发色/瞳色；完整锚兼顾身份和画风；
- **画风 `prompt_gpt` 拼在最前面**，后面接内容描述；
- 挂画风参考图时追加「只借渲染语法、不得搬参考图角色/发色/瞳色/服装/姿势/构图」的排除句；
- **不挂分析素材图**（素材图只用来做分析、产出文字）。
"""
import os

from utils.analysis_gpt_prompt import (FIELD_KEY, FIELD_MAX_CHARS, SHORT_FIELD_KEY,
                                       SHORT_FIELD_MAX_CHARS, STYLE_REF_EXCLUSION)
from utils.aspect_wording import align_aspect_wording


def save_generation_manifest(first_image, request, *, model, size, quality, mode, steps,
                             firmware, outputs=None):
    """为 GUI 产物留可复核的提示词/工序快照；不序列化 API 配置或密钥。"""
    import hashlib
    import json
    from utils.post_process import resolve_firmware_text
    references = []
    for path in request.get("image_paths") or []:
        if os.path.isfile(path):
            with open(path, "rb") as f:
                references.append({"path": os.path.abspath(path), "sha256": hashlib.sha256(f.read()).hexdigest()})
    snapshot = {"first_image": first_image, "prompt": request.get("prompt", ""),
                "style_name": request.get("style_name", ""), "references": references,
                "wardrobe": request.get("wardrobe") or {},
                "requested_mode": mode, "model": model, "size": size, "quality": quality,
                "steps": steps, "firmware_text": resolve_firmware_text(firmware),
                "outputs": list(outputs or [])}
    from utils.style_reference import reference_input_manifest
    snapshot["reference_inputs"] = reference_input_manifest(
        [p for p in request.get("image_paths") or [] if os.path.isfile(p)],
        content_count=int(bool(request.get("has_content_ref"))))
    snapshot["style_record"] = request.get("style_record") or {}
    snapshot["reference_detail_crops"] = request.get("reference_detail_crops") or []
    target = str(first_image) + ".request.json"
    with open(target, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)
    return target

def first_pass_sub_dir(steps: dict, run_key: str = "") -> str:
    """gpt-image 首图的落盘子目录。

    没有后续工序 → 首图就是最终产物 → 返回 ""（直接落 `data/<日期>/`，方便发布）；
    有工序 → 首图是中间产物 → 落 `analysis-gpt-image/<单次任务>/`。
    `run_key` 留空时保留旧返回值，供旧调用方与测试兼容。
    """
    enabled = [k for k, v in (steps or {}).items() if isinstance(v, dict) and v.get("enabled")]
    if not enabled:
        return ""
    if not str(run_key or "").strip():
        return "analysis-gpt-image"
    import re
    import time
    import uuid
    safe = re.sub(r'[^0-9A-Za-z._-]+', '-', str(run_key)).strip('-_.') or "run"
    return os.path.join("analysis-gpt-image", f"{safe[:80]}-{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}")


def publish_final_output(source_path: str, *, style_name: str = "", process_dir: str = "",
                         final_dir: str = "", task_hash: str = "", prefer_symlink: bool = False) -> str:
    """把工作目录里选中的最终图只发布一份到 `data/<YYYYMMDD>/`。

    首图、首次重绘、质量/身份修订和审计 JSON 均保留在 `process_dir`；
    发布目录不再暴露中间版本。
    """
    import json
    import re
    import shutil
    from utils import output_isolation
    from utils.post_process import date_output_dir

    source = os.path.abspath(str(source_path or ""))
    if not os.path.isfile(source):
        raise FileNotFoundError(source)
    raw_final_dir = final_dir or date_output_dir()
    style = re.sub(r'[\\/*?:"<>|]+', "-", str(style_name or "")).strip(" .-")
    source_name = os.path.basename(source)
    stem, ext = os.path.splitext(source_name)
    if "final" not in stem.lower():
        stem += "-final"
    # publish_server 以分析任务的 8 位 hash 关联同目录 JSON。过程图通常以该 hash
    # 开头；发布时必须继续把它保留在第一个下划线字段，不能让画风名挡在前面。
    supplied_hash = str(task_hash or "").strip()
    task_hash = supplied_hash.lower() if re.fullmatch(r"[0-9a-fA-F]{8}", supplied_hash) else ""
    hash_match = re.match(r"^([0-9a-fA-F]{8})(?=[^0-9a-fA-F]|$)", stem)
    if hash_match or task_hash:
        task_hash = task_hash or hash_match.group(1).lower()
        remainder = stem[len(hash_match.group(1)):].lstrip("-_") if hash_match else stem
        stem = task_hash + "_" + (f"{style}-" if style else "") + remainder
    elif style and not stem.lower().startswith(style.lower() + "-"):
        stem = f"{style}-{stem}"
    target_dir, filename = output_isolation.resolve_output_target(raw_final_dir, stem + ext)
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.abspath(os.path.join(target_dir, filename))
    if os.path.normcase(target) != os.path.normcase(source):
        base, suffix = os.path.splitext(target)
        idx = 1
        while os.path.exists(target):
            target = f"{base}_{idx}{suffix}"
            idx += 1
        if prefer_symlink and os.name in ("nt", "posix"):
            # Windows may require Developer Mode or symlink privilege. Keep manual
            # publication usable there by copying when link creation is denied.
            try:
                os.symlink(source, target, target_is_directory=False)
            except (OSError, NotImplementedError):
                shutil.copy2(source, target)
        else:
            shutil.copy2(source, target)
    trace_dir = os.path.abspath(process_dir or os.path.dirname(source))
    os.makedirs(trace_dir, exist_ok=True)
    with open(os.path.join(trace_dir, "published-final.json"), "w", encoding="utf-8") as f:
        json.dump({"selected_process_output": source, "published_final": target,
                   "style_name": str(style_name or "")}, f, ensure_ascii=False, indent=2)
    return target


def run_face_hair_style_refine(image_path: str, style_ref_path: str, *, style_clauses=None,
                               output_dir: str = "", file_prefix: str = "face-hair-style") -> list[str]:
    """用完整画风图只修订五官/头发的抽象画法；具体身份、颜色与设计仍以当前图为准。"""
    if not image_path or not os.path.isfile(image_path):
        return []
    if not style_ref_path or not os.path.isfile(style_ref_path):
        return []
    from modules.others.api_backend import generate_image_repaint
    from utils.post_process import snapped_aspect_ratio
    from utils.prompt_loader import read_prompt_file

    prompt = read_prompt_file("gpt-image-optimize/refine-face-hair-style.md").strip()
    clauses = [str(c).strip() for c in (style_clauses or []) if str(c).strip()]
    if clauses:
        prompt += "\n\nSTYLE-SPECIFIC FACE AND HAIR TARGETS:\n- " + "\n- ".join(clauses)
    return generate_image_repaint(
        [image_path], resolution="2K", aspect_ratio=snapped_aspect_ratio(image_path),
        prompt=prompt, use_detail_suffix=False,
        extra_reference_paths=[style_ref_path],
        save_sub_dir=output_dir or os.path.dirname(os.path.abspath(image_path)),
        file_prefix=file_prefix,
    ) or []


def apply_style_post_adjustment(image_path: str, settings: dict, *, output_dir: str = "",
                                file_prefix: str = "style-adjusted") -> str:
    """画风专用的确定性收尾：色偏/曝光校正、长结构线加粗与加墨，不再调用模型。"""
    if not image_path or not os.path.isfile(image_path) or not isinstance(settings, dict):
        return ""
    import numpy as np
    from utils import post_process as pp

    image = pp.imread(image_path)
    if image is None:
        return ""
    gains = settings.get("channel_gains") or {}
    if isinstance(gains, dict) and gains:
        factors = np.array([float(gains.get("blue", 1.0)), float(gains.get("green", 1.0)),
                            float(gains.get("red", 1.0))], np.float32)
        image = np.clip(image.astype(np.float32) * factors.reshape(1, 1, 3), 0, 255).astype(np.uint8)
    contrast = float(settings.get("contrast", 1.0) or 1.0)
    brightness = float(settings.get("brightness_scale", 1.0) or 1.0)
    if abs(contrast - 1.0) > 1e-3 or abs(brightness - 1.0) > 1e-3:
        image = np.clip(((image.astype(np.float32) - 127.5) * contrast + 127.5) * brightness,
                        0, 255).astype(np.uint8)
    structure = settings.get("structure") or {}
    if isinstance(structure, dict) and structure.get("enabled"):
        image, _ = pp.overlay_structure_lines(
            image, image, strength=float(structure.get("strength", 0.8)),
            min_len=int(structure.get("min_len", 90)), darken=float(structure.get("darken", 0.55)),
            thin=bool(structure.get("thin", False)),
            detail_dampen=float(structure.get("detail_dampen", 0.3)),
            dilate=int(structure.get("dilate", 0)))
    ink = settings.get("ink") or {}
    if isinstance(ink, dict) and ink.get("enabled"):
        image = pp.ink_lines(
            image, target_sep=float(ink.get("target_sep", 18.0)),
            amount=float(ink.get("amount", 1.1)), min_len=int(ink.get("min_len", 80)),
            close_iter=int(ink.get("close_iter", 3)), max_darken=float(ink.get("max_darken", 50.0)))
    out_dir = output_dir or os.path.dirname(os.path.abspath(image_path))
    os.makedirs(out_dir, exist_ok=True)
    ext = os.path.splitext(image_path)[1].lower() or ".png"
    out_path = os.path.join(out_dir, f"{file_prefix}{ext}")
    pp.imwrite(out_path, image)
    return out_path


def resolve_content_text(analysis_result: dict, tier: str = "short") -> str:
    """老路径兜底：按档位取 gpt 专用字段（prompt_gpt 时代留下的兼容路径）。

    GUI 会显式传身份完整锚；这个函数供 CLI 选档和老调用方兜底。
    """
    data = analysis_result or {}
    short = str(tier).lower() == "short"
    limit = SHORT_FIELD_MAX_CHARS if short else FIELD_MAX_CHARS
    primary, secondary = (SHORT_FIELD_KEY, FIELD_KEY) if short else (FIELD_KEY, SHORT_FIELD_KEY)
    text = str(data.get(primary) or "").strip()
    if not text:
        text = str(data.get(secondary) or "").strip()
    if not text:  # 两档都缺（老产物）：退回 refined 描述并按档位上限裁剪
        text = str(data.get("english_description") or data.get("original_english_description") or "").strip()
    if len(text) > limit:
        cut = text[:limit]
        for sep in (". ", "; ", ", "):
            if sep in cut:
                cut = cut[: cut.rfind(sep)]
                break
        text = cut.strip().rstrip(",;.")
    return text


def build_gpt_image_request(analysis_result: dict, style_text: str = "", style_ref_path: str = "",
                           user_hint: str = "", tier: str = "short",
                           extra_clauses=None, content_image_path: str = "",
                           content_text: str = "") -> dict:
    """组装 gpt-image 通道的 (prompt, image_paths)。

    - `style_text` 传 prompt_gpt（取自 utils.style_gpt.resolve_style_prompt / utils.styles.style_prompt_gpt），
      **排在提示词最前面**
    - `content_text`：**和 Gemini 通道同源**的分析描述（素材特征 / 构图 / 服装 / 道具）。显式给了就用它、
      不再按档位截断；没给才退回 `resolve_content_text`（老调用方兼容）。
    - `style_ref_path` 传画风的参考图；路径不存在则不挂
    - `content_image_path`：分析原图。**默认不传**（GUI 的 gpt 通道从不挂素材图）；只有明确要"描图"时才用
    - `user_hint` 是可选的人工补充（放在内容描述之后）
    - `extra_clauses`：画风条目的"渲染语言条款"（如 repaint_clauses），追加到提示词末尾，
      让**眼睛/睫毛/头发/蕾丝**这类作画方法在**首图生成阶段**就正确（不然重绘阶段只能修线条，
      修不回五官画法）。
    """
    content = str(content_text or "").strip() or resolve_content_text(analysis_result, tier=tier)
    content_ref = str(content_image_path or "").strip()
    has_content_ref = bool(content_ref) and os.path.isfile(content_ref)
    parts = []
    if has_content_ref and (style_ref_path and os.path.isfile(str(style_ref_path))):
        # 两类图同时存在 → 必须先讲清角色分工（内容图在前、画风图最后）
        from utils.styles import build_content_style_image_roles
        parts.append(build_content_style_image_roles(1))
    if style_text:                       # 画风说明放最前面
        parts.append(str(style_text).strip())
    if content:
        parts.append(content)
    if user_hint:
        parts.append(str(user_hint).strip())
    images = []
    if has_content_ref:
        images.append(content_ref)
    if style_ref_path and os.path.isfile(style_ref_path):
        images.append(str(style_ref_path))
        # 挂了画风参考图 → 必须写清"只借渲染、别搬角色"
        parts.append(STYLE_REF_EXCLUSION)
    clauses = [str(c).strip() for c in (extra_clauses or []) if str(c).strip()]
    if clauses:
        parts.append("RENDERING LANGUAGE (follow exactly):\n- " + "\n- ".join(clauses))
    prompt = "\n\n".join(p for p in parts if p)
    return {"prompt": prompt, "image_paths": images, "content_chars": len(content),
            "style_chars": len(str(style_text or "")), "has_content_ref": has_content_ref}


def build_first_pass_request(styles_data, style_name, analysis_result, content_text: str = "",
                             user_hint: str = "", tier: str = "short",
                             content_image_path: str = "", api_type: str = "",
                             prompt_recipe: str = "legacy", size: str = "",
                             wardrobe: dict = None, style_sample="auto") -> dict:
    """**首图请求的唯一组装点**（GUI 的 gpt 通道与 `tools/analysis_gpt_run.py` 共用）。

    以前 GUI 自己拼这一段，漏了渲染语言条款（`extra_clauses` 没传），于是 GUI 出的首图永远比 CLI
    少一截"线条怎么画 / 颜色锚点在哪 / 别画成什么"的约束 —— 实测这正是首图偏白偏灰、线条碎的主因。
    现在两处都从这里走，缺参数这类偏差不会再出现。

    组装顺序：画风 `prompt_gpt` → 内容锚 → 参考图排除句 → `RENDERING LANGUAGE` 条款。
    条款来源：画风条目手写的 `repaint_clauses` 优先，缺失时按 `prompt_gpt` 字段确定性派生。

    `size` 传**本次实际生效的首图尺寸**：内容锚开头可能写着分析阶段误判出来的画幅
    （"Vertical 2:3 illustration" 之类），实测它能压过请求里的 size —— 所以这里按 size 改写。
    手动选定的尺寸同样按原样传进来，画风参考图的朝向永远不参与。
    """
    from utils.style_gpt import first_pass_rendering_clauses, resolve_style_clauses, style_prompt_gpt
    from utils.styles import style_ref_image, ref_image_valid, style_motif_prompt

    name = str(style_name or "")
    from utils.wardrobe import validate_wardrobe_style
    validate_wardrobe_style(styles_data, name, wardrobe)
    from utils.style_generation import content_rule, plan_style, style_record
    original = (styles_data or {}).get(name)
    styles_data, plan = plan_style(styles_data, name, "gpt", style_sample,
                                   "material" if content_image_path else "text")
    entry = (styles_data or {}).get(name) if name else None
    style_text = style_prompt_gpt(styles_data or {}, name).strip()
    if not style_text and isinstance(entry, str):
        style_text = entry
    elif not style_text and isinstance(entry, dict):
        style_text = str(entry.get("prompt") or "").strip()
    ref = style_ref_image(styles_data or {}, name) if name else ""
    ref = str(ref or "") if ref_image_valid(ref) else ""
    clauses, clauses_source = resolve_style_clauses(original)
    aspect_changes = []
    if str(size or "").strip():
        content_text = str(content_text or "").strip() or resolve_content_text(analysis_result, tier)
        content_text, aspect_changes = align_aspect_wording(content_text, size=size)
    generation_clauses = ([str(c).strip() for c in (entry.get("generation_clauses") or [])
                           if str(c).strip()] if isinstance(entry, dict) else [])
    # 体型/头身比既影响 GPT 首图，也必须在 Gemini 画风重绘和质量门禁中继续有效。
    # 单独字段避免把“正常比例”全局套到 iris-mix 等 Q 版画风上。
    proportion_clauses = ([str(c).strip() for c in (entry.get("proportion_clauses") or [])
                           if str(c).strip()] if isinstance(entry, dict) else [])
    motif_prompt = style_motif_prompt(styles_data or {}, name)
    motif_clauses = [motif_prompt] if motif_prompt else []
    first_clauses = first_pass_rendering_clauses(entry) + generation_clauses + proportion_clauses + motif_clauses
    rule = content_rule(plan)
    if rule and plan["task"] == "text":
        first_clauses = [rule, *first_clauses]
    payload = build_gpt_image_request(analysis_result, style_text=style_text, style_ref_path=ref,
                                      user_hint=user_hint, tier=tier,
                                      extra_clauses=first_clauses,
                                      content_image_path=content_image_path, content_text=content_text)
    payload["reference_detail_crops"] = (entry.get("reference_detail_crops") or []
        if isinstance(entry, dict) and entry.get("reference_details_enabled") is True else [])
    skip_quality_refine = bool(entry.get("skip_quality_refine", False)) if isinstance(entry, dict) else False
    skip_identity_refine = bool(entry.get("skip_identity_refine", False)) if isinstance(entry, dict) else False
    skip_repaint = bool(entry.get("skip_repaint", False)) if isinstance(entry, dict) else False
    face_hair_refine = bool(entry.get("face_hair_refine", False)) if isinstance(entry, dict) else False
    repaint_reference_mode = (str(entry.get("repaint_reference_mode") or "style").strip().lower()
                              if isinstance(entry, dict) else "style")
    if repaint_reference_mode not in {"style", "none"}:
        repaint_reference_mode = "style"
    identity_correction_clauses = ([str(c).strip() for c in
                                    (entry.get("identity_correction_clauses") or [])
                                    if str(c).strip()] if isinstance(entry, dict) else [])
    post_adjustment = dict(entry.get("post_adjustment") or {}) if isinstance(entry, dict) else {}
    payload.update({"style_name": name, "style_ref_path": ref, "style_text": style_text, "clauses": clauses,
                    "motif_prompt": motif_prompt,
                    "clauses_source": clauses_source, "skip_quality_refine": skip_quality_refine,
                    "skip_identity_refine": skip_identity_refine,
                    "skip_repaint": skip_repaint,
                    "face_hair_refine": face_hair_refine,
                    "repaint_reference_mode": repaint_reference_mode,
                    "generation_clauses": generation_clauses,
                    "proportion_clauses": proportion_clauses,
                    "identity_correction_clauses": identity_correction_clauses,
                    "post_adjustment": post_adjustment,
                    "requested_size": str(size or ""),
                    "aspect_alignment": list(aspect_changes),
                    "api_type": str(api_type or "")})
    if prompt_recipe == "reference" and ref and not content_image_path:
        from utils.prompt_loader import render_prompt_file
        content = str(content_text or "").strip() or resolve_content_text(analysis_result, tier)
        payload["prompt"] = render_prompt_file("analysis-style-reference.md", {
            "style_text": style_text, "content_text": content, "user_hint": user_hint or "None."})
        if first_clauses:
            payload["prompt"] += "\n\nRENDERING LANGUAGE:\n- " + "\n- ".join(first_clauses)
    from utils.style_reference import append_gpt_style_details
    payload["prompt"], payload["image_paths"] = append_gpt_style_details(
        payload["prompt"], payload["image_paths"], entry, ref, int(payload["has_content_ref"]), sample=plan["sample"])
    payload["style_sample"] = style_sample
    if plan["sample"] == "full" or not ref:
        payload["reference_detail_crops"] = []
    payload["prompt_recipe"] = prompt_recipe
    if wardrobe:
        from utils.wardrobe import apply_wardrobe, wardrobe_prompt, wardrobe_continuity
        block = wardrobe_prompt(wardrobe)
        payload["prompt"] = apply_wardrobe(payload["prompt"], wardrobe)
        payload["wardrobe"] = dict(wardrobe)
        # Clothing authority is scoped; never inherit a blanket identity exemption.
        payload["skip_identity_refine"] = False
        payload["generation_clauses"] = list(payload["generation_clauses"]) + [block]
        payload["identity_correction_clauses"] = list(payload["identity_correction_clauses"]) + [wardrobe_continuity(wardrobe)]
    if rule and plan["task"] != "text":
        payload["prompt"] += "\n\n" + rule
    payload["style_record"] = style_record(plan, entry, payload["image_paths"],
                                           int(payload["has_content_ref"]), prompt=payload["prompt"])
    return payload


def resolve_gemini_reference_content(style_entry, prompt_context, fallback: str,
                                     active_mode: str = "") -> tuple[str, str]:
    """参考优先 Gemini 可改用分析产物里的纯内容锚，避免长描述中的渲染词压过画风图。

    这是画风条目显式开启的能力；普通画风与非参考优先模式继续使用用户所选的原始/优化描述。
    返回 ``(content, field)``，未替换时 field 为空。
    """
    if str(active_mode or "") != "priority" or not isinstance(style_entry, dict):
        return str(fallback or ""), ""
    field = str(style_entry.get("gemini_content_field") or "").strip()
    allowed = {"gpt_image_prompt", "gpt_image_prompt_short", "short_description", "english_description"}
    if field not in allowed:
        return str(fallback or ""), ""
    json_path = str((prompt_context or {}).get("analysis_json_path") or "").strip()
    if not json_path or not os.path.isfile(json_path):
        return str(fallback or ""), ""
    try:
        import json
        with open(json_path, encoding="utf-8") as f:
            result = json.load(f) or {}
        content = str(result.get(field) or "").strip()
    except Exception:  # noqa: BLE001 - GUI 生成路径需安全回退到原提示词
        content = ""
    return (content, field) if content else (str(fallback or ""), "")


def build_gemini_content_postamble(content: str, post_instructions: str = "") -> str:
    """在画风图之后重申本次内容，避免末尾图片变成待编辑原图。"""
    from utils.prompt_loader import render_prompt_file
    if not str(content or "").strip():
        return str(post_instructions or "")
    # An opt-in style template already supplies the complete content contract.
    if "{content}" in str(post_instructions or ""):
        return str(post_instructions).replace("{content}", str(content).strip())
    lock = render_prompt_file("gemini-analysis-content-lock.md", {"content": str(content).strip()})
    return "\n\n".join(v for v in (str(post_instructions or "").strip(), lock.strip()) if v)


SURFACE_AUTHORITY_FILE = "gemini-style-surface-authority.md"


def build_surface_authority(clauses) -> str:
    """画风自带的**材质/表面**条款 → 图后的「材质权威」块（`gemini_surface_clauses`）。

    实际拼装点在 `utils.styles.build_ref_gen_params`（那里才知道 `post` 长什么样），
    这里保留同名入口给测试与将来的 GUI 预览用。
    """
    from utils.styles import surface_block_from_clauses
    return surface_block_from_clauses(clauses)


def pipeline_steps_from_flags(repaint: bool = False, structure: bool = False, local: bool = False,
                              structure_strength: float = 0.5, local_region: str = "hair",
                              local_feather: int = 48, resolution: str = "2K",
                              detail_boost: bool = False, repaint_ref_mode: str = "style",
                              local_regions=None, tone: bool = False, tone_target: str = "style",
                              ink: bool = False, ink_target: float = 8.0,
                              repaint_scope: str = "full", wardrobe: bool = False, content_guard: bool = True) -> dict:
    """把界面上的勾选翻译成 utils.post_process 的流水线步骤（repaint 由调用方单独处理）。

    - `repaint_scope`：**「重绘编辑范围」** —— 不裁切、不贴回，只在重绘提示词里要求模型保留不该动的部分：
      `full` / `person_only` / `person_noface` / `details` / `lines_only`（文本见
      `post_process.REPAINT_SCOPE_CLAUSES`）。默认 `full`，让 v5 固件保守修复整图。
    - `wardrobe=True`：**「衣装重绘」**，在本地「色调校准/加墨」之前整图调用 Gemini，用专用固件
      `prompts/gpt-image-optimize/wardrobe-repair-system.md` 只重画角色全部衣装、解决细节散乱，
      保持设定逻辑（件数/配色/材质族/装饰位置/遮挡）不变。它不套用 v5 的保守口径。
    - `local` / `local_regions`：**已停用（2026-10-07 用户要求）**。裁切→重绘→贴回式的局部重绘
      废品率奇高（模型在裁切里重新构图，贴回原坐标就是错位内容，§三十：5 画风里报废 2 张）。
      参数保留只为兼容老配置/老断点：这里**恒定返回 `enabled=False`**，`run_pipeline` 也已把它从
      调度顺序里摘掉。手动实验用 `tools/local_repaint_composite.py`（显式 CLI，不进流水线）。
      修细节请用整图的 `wardrobe` 或 `repaint_scope`。
    - `detail_boost=False`（默认）：局部重绘统一用 2K（该工序已停用，参数仅为兼容）。
    - `content_guard=True`（默认）：仅源图保真重绘，360秒、无重试；双图内容审计失败回退输入原图，
      明确局部新增最多清除一次并复核。`content_guard=False` 保留原参考模式供显式实验。
    - `tone` / `ink`：**本地工序**（不调 API）—— 色调校准（目标默认取画风参考图）+ 线条加墨。
      实测（§二十八）：当前首图那条链 163.9/68.5/+0.18 → **138.6/93.8/+2.54**；
      A 基底上 136.9/113.2/+1.78 → **131.7/117.8/+3.21**（参考图 135.6/114.3/+2.55）。
    """
    regions = [str(r).strip() for r in (local_regions or []) if str(r).strip()]
    if not regions:
        regions = [str(local_region or "hair")]
    from utils.post_process import WARDROBE_REPAIR_FIRMWARE
    # 固件给**绝对路径**：`resolve_firmware_text` 找不到文件时会把文件名当成提示词发出去
    # （那就是"裸重绘"，衣装口径全丢）。
    wardrobe_firmware = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "prompts", "gpt-image-optimize", WARDROBE_REPAIR_FIRMWARE)
    from utils.gpt_image_optimize import load_config
    refine_enabled = bool(content_guard and load_config().get("refine_enabled", True))
    return {
        "repaint": {"enabled": bool(repaint), "resolution": resolution,
                    "reference_mode": "none" if content_guard else str(repaint_ref_mode or "style"),
                    "scope": str(repaint_scope or "full"), "content_guard": bool(content_guard),
                    "refine": refine_enabled},
        "structure": {"enabled": bool(structure), "strength": float(structure_strength)},
        "local": {"enabled": False,      # 已停用（用户 2026-10-07）：裁切贴回废品率高，见函数 docstring
                  "region": regions[0], "regions": regions,
                  "feather": int(local_feather), "resolution": resolution,
                  "detail_boost": bool(detail_boost)},
        "wardrobe": {"enabled": bool(wardrobe), "resolution": resolution,
                     "reference_mode": str(repaint_ref_mode or "style"),
                     "firmware": wardrobe_firmware},
        "tone": {"enabled": bool(tone), "tone_target": str(tone_target or "style"),
                 "reference_path": "", "contrast": 1.00, "chroma": 1.10,
                 "highlight_strength": 0.85, "skin_warm": 0.0, "sat_target_scale": 1.0},
        "ink": {"enabled": bool(ink), "target_sep": float(ink_target), "max_darken": 40.0},
    }


def run_gpt_image_pipeline(paths, steps, firmware: str = "", log_callback=None,
                           final_dir: str = None, work_dir: str = None,
                           style_ref_path: str = "", style_clauses=None, strict=False) -> list:
    """按勾选对 gpt-image 产物跑「整图重绘 → 结构线叠加 → 整图衣装重绘 → 色调校准 → 加墨」。

    统一委托给 `utils.post_process.run_pipeline`：最后一道工序的产物落 `data/<日期>/`（发布目录），
    中间产物落 `<产物目录>/pipeline-steps/`，并支持断点重试（resume）。

    `style_ref_path` / `style_clauses` 传给重绘：`reference_mode="style"` 时第二张参考就是这张画风图
    （GUI 以前没传 → 走默认的线锚图，会把线网印刷到画面上）。
    色调校准（`tone`）的目标参考图也取 `style_ref_path`：目标=画风参考图时才能把画面压到参考图的亮度/饱和度。
    """
    from utils import post_process as pp
    log = log_callback or (lambda m: None)
    steps = steps or {}
    # `local` 已停用（2026-10-07）：不再参与"有没有活要干"的判据，也不进 run_pipeline 的调度顺序
    if not any((steps.get(k) or {}).get("enabled")
               for k in ("repaint", "structure", "wardrobe", "tone", "ink")):
        return [p for p in (paths or []) if p and os.path.isfile(p)]
    if (steps.get("local") or {}).get("enabled"):
        log("[工序] 局部重绘+羽化贴回已停用（裁切贴回废品率高），本次跳过该步骤")
    tone_cfg = dict(steps.get("tone") or {"enabled": False})
    if tone_cfg.get("enabled") and str(tone_cfg.get("tone_target") or "style") == "style" \
            and style_ref_path and os.path.isfile(str(style_ref_path)):
        tone_cfg["reference_path"] = str(style_ref_path)      # 目标 = 画风参考图
    outputs = pp.run_pipeline(paths, {"structure": steps.get("structure") or {"enabled": False},
                                   "wardrobe": steps.get("wardrobe") or {"enabled": False},
                                   "tone": tone_cfg,
                                   "ink": steps.get("ink") or {"enabled": False},
                                   "repaint": steps.get("repaint") or {"enabled": False}},
                           firmware=firmware, log_callback=log,
                           final_dir=final_dir, work_dir=work_dir,
                           style_ref_path=style_ref_path, style_clauses=style_clauses)
    if strict and work_dir:
        failures = pp.pipeline_failures(work_dir)
        if failures:
            raise RuntimeError("; ".join(f"{f['step']}: {f['error']}" for f in failures))
    return outputs
