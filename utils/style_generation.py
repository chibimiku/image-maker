"""Resolve one request without modifying shared presets, then record only style provenance."""
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile

from utils.style_reference import STYLE_SAMPLES, file_hash

_PROFILES = Path(__file__).resolve().parents[1] / "prompts" / "style-generation-profiles.json"
CHANNELS = ("gpt", "gemini", "seedream", "hybrid")
TASKS = ("text", "material", "edit")
_SPLIT = ("eye_hair", "gray_eye_hair")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf8")).hexdigest()


def prompt_digest(prompt):
    if isinstance(prompt, str):
        return hashlib.sha256(prompt.encode("utf8")).hexdigest()
    return _digest(prompt)


def _brief_identity(entry, channel):
    # Restrict replacements to known preset fields, never the assembled user prompt.
    if channel == "gemini":
        text = entry.get("prompt_gemini")
        if text:
            entry["prompt_gemini"] = text.replace(
                "Preserve source hair/eye colours and identity.",
                "Follow the user's text for hair and eye colours and identity.")
    if channel == "gpt":
        for key in ("generation_rendering_clauses", "repaint_clauses"):
            if isinstance(entry.get(key), list):
                entry[key] = [str(line).replace("source identity and expression",
                                                "the requested identity and expression")
                              .replace("the source iris colour", "the requested iris colour")
                              .replace("preserve source length, bangs and colour",
                                       "follow the requested length, forehead coverage and colour")
                              for line in entry[key]]


def _catalog():
    return json.loads(_PROFILES.read_text(encoding="utf8"))


def reference_candidates(name, entry):
    """Named, inactive alternatives. Selecting one must never change the shared preset."""
    bundled = _catalog()["styles"].get(name, {})
    local = entry.get("reference_candidates", {}) if isinstance(entry, dict) else {}
    if not isinstance(local, dict):
        raise ValueError(f"{name} 的候选选区必须是对象")
    return {**bundled.get("reference_candidates", {}), **local}


def supports_eye_hair(name, entry):
    if not isinstance(entry, dict) or not entry.get("reference_details_enabled"):
        return False
    spec = entry.get("eye_hair", _catalog()["styles"].get(name, {}).get("eye_hair"))
    return bool(isinstance(spec, dict) and spec.get("source_sha256") and spec["source_sha256"] in {
        crop.get("source_sha256") for crop in entry.get("reference_detail_crops", []) if isinstance(crop, dict)})


def plan_style(styles, name, channel, requested="auto", task="text"):
    """Per-preset overrides live under generation_profiles.<channel>. Manual modes bypass pilots."""
    if channel not in CHANNELS or task not in TASKS or requested not in STYLE_SAMPLES:
        raise ValueError(f"无效的画风请求：{channel} / {task} / {requested}")
    raw = (styles or {}).get(name)
    entry = dict(raw) if isinstance(raw, dict) else {}
    catalog = _catalog()
    bundled = catalog["styles"].get(name, {})
    profile = dict(catalog.get("defaults", {}).get(channel, {}))
    profile.update(bundled.get("generation_profiles", {}).get(channel, {}))
    local = entry.get("generation_profiles") or {}
    if not isinstance(local, dict) or not isinstance(local.get(channel, {}), dict):
        raise ValueError(f"{name} 的模型画风策略应为对象")
    profile.update(local.get(channel, {}))
    auto = requested == "auto"
    sample = profile.get("sample", "preset") if auto else requested
    if not isinstance(sample, str) or sample not in STYLE_SAMPLES or sample == "auto":
        raise ValueError(f"{name} 的 {channel} 取样配置无效：{sample}")
    use_brief = auto and task == "text" and profile.get("text_identity") == "brief"
    if use_brief:
        _brief_identity(entry, channel)
    # A style with image sampling explicitly disabled must never acquire new attachments.
    seed = entry.get("seedream_generation") or {}
    enabled = bool(entry.get("ref_image") or entry.get("ref_image_path") or entry.get("image")) and (
        channel not in ("seedream", "hybrid") or seed.get("style_images_enabled") is not False)
    if not enabled:
        sample = "preset"
    candidate = profile.get("candidate") if auto and enabled else None
    if candidate:
        if not isinstance(candidate, str) or sample not in ("preset", "gray"):
            raise ValueError(f"{name} 候选选区仅用于预设或灰度局部取样")
        spec = reference_candidates(name, entry).get(candidate)
        if not isinstance(spec, dict) or not entry.get("reference_details_enabled"):
            raise ValueError(f"{name} 候选选区不可用：{candidate}")

        def replace_detail(items):
            if not isinstance(items, (list, type(None))) or any(not isinstance(x, dict) for x in items or []):
                raise ValueError(f"{name} 的局部选区配置无效")
            crops = [x for x in items or [] if x.get("role") != spec.get("role")]
            if len(crops) >= 2:
                raise ValueError(f"{name} 加入候选后超过两个局部选区")
            return crops + [spec]

        entry["reference_detail_crops"] = replace_detail(entry.get("reference_detail_crops"))
        if channel in ("seedream", "hybrid") and "reference_detail_crops" in seed:
            entry["seedream_generation"] = dict(seed, reference_detail_crops=replace_detail(seed["reference_detail_crops"]))
    if sample in _SPLIT:
        spec = entry.get("eye_hair", bundled.get("eye_hair"))
        if not isinstance(spec, dict) or not entry.get("reference_details_enabled"):
            raise ValueError(f"{name} 未配置单眼和发束选区，请选择自动推荐或沿用预设")
        crops = [{"role": k, "box": spec.get(k), "source_sha256": spec.get("source_sha256")}
                 for k in ("face_eyes", "hair")]
        entry["reference_detail_crops"] = crops
        if channel in ("seedream", "hybrid"):
            entry["seedream_generation"] = dict(seed, reference_detail_crops=crops)
    resolved = {**styles, name: entry} if isinstance(raw, dict) else styles
    plan = dict(style_name=name or "", channel=channel, task=task, requested=requested,
                sample=sample, identity_source={"text": "brief", "material": "assigned_content",
                                                "edit": "base_image"}[task],
                brief_override=use_brief, candidate=candidate,
                brief_priority=bool(raw and auto and task == "text" and profile.get("brief_priority")),
                version=catalog["version"],
                preset_sha256=_digest(raw), strategy_sha256=_digest([profile, entry, sample, task]))
    return resolved, plan


def content_rule(plan):
    """Scope style defaults without rewriting user content."""
    if plan["style_name"] in ("", "默认(无附加)") or plan["requested"] != "auto":
        return ""
    if plan.get("brief_priority") and plan["task"] == "text":
        return ("The brief decides composition, pose, expression, hairstyle, hair and eye colours and clothing. "
                "Use style examples for drawing technique. Add optional motifs only where compatible.")
    return {
        "material": ("Use the supplied content images only for the subjects, poses or details assigned "
                     "in the brief. Follow explicit changes in the brief. Style images supply technique only."),
        "edit": ("Image 1 is the complete base image. Apply only requested edits. Preserve unedited "
                 "identity, pose and framing. Additional style studies supply technique only."),
    }.get(plan["task"], "")


def style_record(plan, entry, paths, content_count=0, *, prompt="", model=""):
    """Capture original input hashes and actual transmitted order, before dispatch."""
    if not plan["style_name"] or plan["style_name"] == "默认(无附加)":
        return {}
    entry = entry if isinstance(entry, dict) else {}
    channel = plan["channel"]
    specs = entry.get("reference_detail_crops") or []
    if channel in ("seedream", "hybrid") and (not content_count or channel == "hybrid"):
        specs = (entry.get("seedream_generation") or {}).get("reference_detail_crops", specs)
    if channel == "hybrid":
        specs = [s for s in specs if s.get("role") in ("face_eyes", "hair")]
    refs = []
    full = entry.get("ref_image") or entry.get("ref_image_path") or entry.get("image")
    detail_index = 0
    for i, path in enumerate(paths, 1):
        p = Path(path)
        if i <= content_count:
            role = "base_image" if plan["task"] == "edit" and i == 1 else "content"
        elif full and p.resolve() in (Path(full).resolve(), (Path(__file__).resolve().parents[1] / full).resolve()):
            role = "style_full"
        elif (channel == "seedream" and not content_count and plan["requested"] == "auto"
              and len(specs) < i < len(paths)):
            role = "style_supplement"
        else:
            role = "style_detail"
        row = dict(index=i, path=str(p.resolve()), role=role)
        if p.is_file():
            row["sha256"] = file_hash(p)
        if role == "style_detail" and detail_index < len(specs):
            spec = specs[detail_index]
            detail_index += 1
            row.update(detail=spec["role"], box=spec["box"], source_sha256=spec["source_sha256"],
                       grayscale=spec["role"] in ("face_eyes", "hair") and (
                           channel in ("seedream", "hybrid") or plan["sample"] in ("gray", "gray_eye_hair")))
        refs.append(row)
    return dict(plan, references=refs, prompt_sha256=prompt_digest(prompt), model=model)


def record_retry(record, review):
    """Use the same reference policy as generate_first_image when logging a reviewed return."""
    updated = dict(record, prompt_sha256=prompt_digest(review["prompt"].strip()))
    if review.get("reference_policy", "none") == "none":
        updated.update(references=[], original_references=record.get("original_references", record["references"]),
                       text_only_retry=True)
    return updated


def seedream_record(styles, name, sample, paths, content_count, prompt, settings):
    styles, plan = plan_style(styles, name, "seedream", sample, "edit" if content_count else "text")
    return style_record(plan, (styles or {}).get(name), paths, content_count,
                        prompt=prompt, model=settings.get("model", ""))


def save_style_records(files, record):
    """Write beside actual returns. A logging failure must not turn an image into a failed job."""
    if not record:
        return
    for output in files or ():
        if not Path(output).is_file():
            continue
        target = Path(str(output) + ".style.json")
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=target.parent,
                                             delete=False) as f:
                temp = f.name
                json.dump(record, f, indent=2, ensure_ascii=False)
            os.replace(temp, target)
        except (OSError, TypeError, ValueError):
            logging.getLogger(__name__).warning("无法保存画风记录 %s", target, exc_info=True)
        finally:
            if temp and os.path.exists(temp):
                try:
                    os.unlink(temp)
                except OSError:
                    pass
