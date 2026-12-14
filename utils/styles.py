# -*- coding: utf-8 -*-
"""画风预设（config-styles.json）统一样式解析与「艺术风格参考图」模式组装。

config-styles.json 条目兼容两种格式：
- 旧格式：{"style_name": "指令文本字符串"}
- 新格式：{"style_name": {"prompt": "指令文本", "ref_image": "参考图路径(可选)"}}

风格参考图模式：
- MODE_OFF:        关闭（不使用参考图）
- MODE_HEAD:       头部插入（样式指令 + 风格参考指令块，参考图作为附件）
- MODE_PRIORITY:   参考优先（样式指令压缩为精简版，参考图主导画风）
- MODE_INTERLEAVE: 图文交错（风格参考指令紧跟参考图之后）
"""
import json
import os
from pathlib import Path

from utils.prompt_loader import render_prompt_file

_BUNDLED_STYLES_FILE = (
    Path(__file__).resolve().parents[1] / "submodules" / "image-maker-artstyle" / "config-styles.json"
)
STYLE_REF_PROMPT_FILE = "style-ref-image.md"
STYLE_REF_FALLBACK_PROMPT = (
    "You are now in Art Style Reference Mode. The attached image(s) are STYLE REFERENCES ONLY: "
    "extract only the artistic painting style (line art, coloring and shading technique, lighting, "
    "color palette, rendering conventions, detail/finish level). NEVER copy the subject, character, "
    "identity, hairstyle, outfit, pose, scene, composition or any text from the reference image. "
    "The subject and composition must come entirely from the text prompt, rendered in the extracted style."
)

# 参考优先模式的头部声明（参考图为主，文字为辅）
REF_PRIORITY_PREAMBLE = (
    "## REFERENCE-PRIORITY MODE (参考优先模式)\n"
    "The attached reference image is the PRIMARY and authoritative source of the art style. "
    "Replicate its rendering, coloring, lighting, line work and finish as closely as possible.\n"
    "The condensed style spec below is SECONDARY and lists only essential structural constraints. "
    "Where the spec and the reference image disagree, ALWAYS follow the reference image."
)

# 参考优先不能只在图片之前声明“图片优先”。Gemini 的多模态 parts 是有顺序的；把一段
# 简短、可执行的提醒放在画风图之后，才能让最后看到的约束仍指回刚才那张图。这里刻意
# 不复读完整 style-ref-image.md，避免通用说明 + 压缩画风 + 正文三段长文本再次淹没图片。
REF_PRIORITY_POSTAMBLE = (
    "The image immediately above is the authoritative STYLE reference. Now render the requested text content "
    "with that image's actual line character, face-and-hair abstraction, colour application, shading, edge "
    "hierarchy, texture and finish. Do not fall back to generic anime rendering. Transfer style only; keep all "
    "subject identity, clothing, pose, props, setting and composition from the text. Output exactly the number "
    "of subjects and exactly one coherent scene requested by the text. Never copy a reference's character-sheet "
    "layout, multi-panel design, inset portrait, duplicated full-body view, split screen, border or watermark."
)

MODE_OFF = "off"
MODE_HEAD = "head"
MODE_PRIORITY = "priority"
MODE_INTERLEAVE = "interleave"

STYLE_REF_MODES = [
    (MODE_OFF, "关闭"),
    (MODE_HEAD, "头部插入"),
    (MODE_PRIORITY, "参考优先"),
    (MODE_INTERLEAVE, "图文交错"),
]


def normalize_style_entry(entry):
    """把任意样式条目归一化为
    {"prompt": str, "ref_image": str, "prompt_compressed": str, "prompt_gpt": str,
     "prompt_gemini": str, "gemini_content_field": str, "enabled": bool,
     "motif_clauses": list[str], "motif_enabled": bool}，兼容新旧格式。
    旧条目缺少 `enabled` 时视为启用；装饰母题缺省为关闭。

    `prompt_gpt` 是给 gpt-image 通道用的「短版字段式画风说明」（见 utils/style_gpt.py 与
    docs/gpt-image-tid-style/）：gpt-image 会把画风说明与主体拼成一条 prompt，长说明书会
    抢走参考图的话语权，所以该通道优先用这一份。

    `gemini_content_field` 是「Gemini 参考优先模式改用分析产物里的纯内容锚」的字段名
    （见 utils/analysis_gen.resolve_gemini_reference_content）；**必须在这里保留**，
    否则调用方（如无头对照脚本）放进去的条目对象会被归一化吃掉，内容锚静默失效。
    """
    if isinstance(entry, str):
        return {"prompt": entry, "ref_image": "", "prompt_compressed": "", "prompt_gpt": "",
                "prompt_gemini": "", "gemini_content_field": "",
                "enabled": True, "motif_clauses": [], "motif_enabled": False,
                "reference_content_exclusions": [], "gemini_surface_clauses": [],
                "proportion_clauses": []}
    if isinstance(entry, dict):
        prompt = entry.get("prompt") or entry.get("text") or entry.get("instructions") or ""
        ref = entry.get("ref_image") or entry.get("ref_image_path") or entry.get("image") or ""
        compressed = entry.get("prompt_compressed") or entry.get("compressed") or ""
        gpt_prompt = entry.get("prompt_gpt") or entry.get("prompt_short") or entry.get("gpt_prompt") or ""
        gemini_prompt = entry.get("prompt_gemini") or ""
        return {
            "prompt": str(prompt),
            "ref_image": str(ref or ""),
            "prompt_compressed": str(compressed or ""),
            "prompt_gpt": str(gpt_prompt or ""),
            "prompt_gemini": str(gemini_prompt or ""),
            "gemini_priority_profile": dict(entry.get("gemini_priority_profile") or {}),
            "gemini_content_field": str(entry.get("gemini_content_field") or ""),
            "reference_details_enabled": entry.get("reference_details_enabled") is True,
            "reference_detail_crops": list(entry.get("reference_detail_crops") or []),
            "enabled": entry.get("enabled", True) is not False,
            "motif_clauses": [str(v).strip() for v in (entry.get("motif_clauses") or [])
                              if str(v).strip()][:4],
            "motif_enabled": entry.get("motif_enabled", False) is True,
            "proportion_clauses": [str(v).strip() for v in (entry.get("proportion_clauses") or [])
                                   if str(v).strip()][:4],
            "reference_content_exclusions": [str(v).strip()
                                             for v in (entry.get("reference_content_exclusions") or [])
                                             if str(v).strip()][:12],
            "gemini_surface_clauses": [str(v).strip()
                                       for v in (entry.get("gemini_surface_clauses") or [])
                                       if str(v).strip()][:6],
        }
    return {"prompt": "", "ref_image": "", "prompt_compressed": "", "prompt_gpt": "",
            "prompt_gemini": "", "gemini_content_field": "",
            "enabled": True, "motif_clauses": [], "motif_enabled": False,
            "reference_content_exclusions": [], "gemini_surface_clauses": [],
            "proportion_clauses": []}


def reference_content_items(styles, name, limit: int = 12) -> list:
    """画风参考图里**属于内容、绝不能被搬到新图**的具名元素（可空）。

    供「审计 + 重试」的重画指令使用：抽象禁令（"不要复制参考图"）实测太弱，
    具名清单（鹿角、玫瑰框…）才是可执行约束。清单由画风条目的
    `reference_content_exclusions` 提供（可手写或离线生成后写回）。
    """
    entry = normalize_style_entry((styles or {}).get(name))
    return [str(v).strip() for v in entry.get("reference_content_exclusions") or [] if str(v).strip()][:max(1, int(limit or 12))]


def surface_clauses_for(styles, name, limit: int = 6) -> list:
    """画风自带的**材质/表面条款**（`gemini_surface_clauses`），空列表表示该画风没配。

    这是「只有某些画风默认就带某材质」的落点：例如 `satou_kuuki-style-v2` 默认要有亮面
    皮革光泽，别的画风一个字都不加。条款由 `build_ref_gen_params` 拼进图后的 `post`。
    """
    entry = normalize_style_entry((styles or {}).get(name))
    return [str(v).strip() for v in entry.get("gemini_surface_clauses") or [] if str(v).strip()][:max(1, int(limit or 6))]


def surface_block_from_clauses(clauses) -> str:
    """把材质条款包装成「材质权威」块（读 `prompts/gemini-style-surface-authority.md`）。

    延迟 import `utils.analysis_gen`：两个模块互相引用会成环，而这里只需要一个纯文本模板。
    """
    clean = [str(v).strip() for v in (clauses or []) if str(v).strip()]
    if not clean:
        return ""
    from utils.prompt_loader import render_prompt_file
    return render_prompt_file("gemini-style-surface-authority.md", {
        "clauses": "\n".join(f"- {c}" for c in clean),
    }).strip()



def proportion_prompt_from_clauses(clauses) -> str:
    """把画风专属体型约束加入直接 Gemini 文本；没有配置时不产生任何全局偏好。"""
    clean = [str(v).strip() for v in (clauses or []) if str(v).strip()][:4]
    if not clean:
        return ""
    return "BODY PROPORTIONS (style-specific; follow exactly):\n- " + "\n- ".join(clean)


def style_motif_prompt(styles, name) -> str:
    """返回只用于首次生成的低权重装饰母题；重绘链路不应使用。"""
    entry = normalize_style_entry((styles or {}).get(name))
    if not entry["motif_enabled"] or not entry["motif_clauses"]:
        return ""
    return motif_prompt_from_clauses(entry["motif_clauses"])


def motif_prompt_from_clauses(clauses) -> str:
    """把母题词汇包装成低权重、可省略且不得改写内容的生成条款。"""
    clean = [str(v).strip() for v in (clauses or []) if str(v).strip()][:4]
    if not clean:
        return ""
    motifs = "; ".join(clean)
    return (
        "OPTIONAL STYLE MOTIFS: When compatible with the requested scene, add only a few small, "
        "subordinate background or edge accents from this vocabulary: " + motifs + ". "
        "Omit them when they compete with the subject; never alter identity, outfit, pose, props, "
        "setting or composition to accommodate them."
    )


def style_enabled(styles, name) -> bool:
    """画风是否对生成/测试列表可见；缺字段兼容为启用。"""
    return bool(normalize_style_entry((styles or {}).get(name))["enabled"])


def enabled_style_names(styles) -> list[str]:
    """按配置原顺序返回启用的画风名。管理界面仍应展示全部条目。"""
    return [str(name) for name in (styles or {}) if style_enabled(styles, name)
            and not is_wardrobe_style(name, styles[name])]


def is_wardrobe_style(name, entry=None) -> bool:
    return (name == "cute-lingerie-wardrobe"
            or isinstance(entry, dict) and entry.get("kind") == "wardrobe")


def style_prompt(styles, name):
    """取样式指令文本（兼容新旧格式）。"""
    base = normalize_style_entry((styles or {}).get(name))["prompt"]
    motif = style_motif_prompt(styles, name)
    proportion = proportion_prompt_from_clauses(
        normalize_style_entry((styles or {}).get(name))["proportion_clauses"])
    return "\n\n".join(v for v in (base, motif, proportion) if v)


def style_prompt_compressed(styles, name):
    """取样式压缩版指令（参考优先模式用；可能为空）。"""
    base = normalize_style_entry((styles or {}).get(name))["prompt_compressed"]
    motif = style_motif_prompt(styles, name)
    proportion = proportion_prompt_from_clauses(
        normalize_style_entry((styles or {}).get(name))["proportion_clauses"])
    return "\n\n".join(v for v in (base, motif, proportion) if v)


def style_prompt_gpt(styles, name):
    """取 gpt-image 通道用的短版字段式说明（可能为空）。"""
    return normalize_style_entry((styles or {}).get(name))["prompt_gpt"]


def style_ref_image(styles, name):
    """取样式参考图路径（兼容新旧格式）。"""
    return normalize_style_entry((styles or {}).get(name))["ref_image"]


def build_style_entry(prompt, ref_image="", prompt_compressed="", prompt_gpt="", enabled=True,
                      motif_clauses=None, motif_enabled=False):
    """构造新格式样式条目（空字段省略）。"""
    entry = {"prompt": str(prompt or ""), "enabled": bool(enabled)}
    if ref_image:
        entry["ref_image"] = str(ref_image)
    if prompt_compressed:
        entry["prompt_compressed"] = str(prompt_compressed)
    if prompt_gpt:
        entry["prompt_gpt"] = str(prompt_gpt)
    motifs = [str(v).strip() for v in (motif_clauses or []) if str(v).strip()][:4]
    if motifs:
        entry["motif_clauses"] = motifs
        entry["motif_enabled"] = bool(motif_enabled)
    return entry


def ref_image_valid(path):
    """参考图是否可用：路径非空且文件存在。"""
    return bool(path) and os.path.isfile(str(path))


def compress_style_text(text, head_chars=900, tail_chars=800):
    """把长样式指令压缩为精简版（保留头部总纲 + 尾部约束/结构规则），用于参考优先模式。"""
    text = str(text or "")
    if len(text) <= head_chars + tail_chars:
        return text
    head = text[:head_chars].rsplit("\n", 1)[0]
    tail = text[-tail_chars:].lstrip("\n")
    return head + "\n...(其余样式细则省略，以参考图为准)...\n" + tail


def build_style_ref_instruction(image_count=1):
    """读取「艺术风格参考图」指令模板；模板缺失时使用内置兜底指令。"""
    try:
        return render_prompt_file(STYLE_REF_PROMPT_FILE, {"image_count": str(int(image_count))}).strip()
    except Exception:
        return STYLE_REF_FALLBACK_PROMPT


# 「画风参考图 + 用户内容图」同时存在时的角色分工说明（gpt-image 通道会把所有图当"要编辑的原图"，
# 不写清楚它会把画风参考图的角色/服装/构图一起搬进来——见 docs/gpt-image-tid-style/README.md §4.18/§4.19）
STYLE_REF_ROLE_INSTRUCTION = render_prompt_file("gpt-content-style-image-roles.md", {}).strip()


STYLE_REF_AUTHORITY = render_prompt_file("gpt-style-authority.md", {}).strip()


def build_content_style_image_roles(content_count):
    """图片按提交顺序从 1 编号；用户图先提交，画风图占 N+1。"""
    count = int(content_count)
    return STYLE_REF_ROLE_INSTRUCTION.replace("{content_count}", str(count)).replace("{style_index}", str(count + 1))


def compose_style_prompt(style_text, user_prompt, style_ref_attached=False, content_image_count=0):
    """把画风、内容与参考图角色组装，附件存在时先声明画风权威。

    - 只挂画风参考图（没有内容图）：参考图画法权威 + 画风指令 + 用户提示词 + "场景/构图只能来自文字"
      （否则强画风参考图会把它的场景/道具一起带进来——实测 waterink-style 的参考图是室内、
       文本写的是海边，产物被拉进室内）。
    - 同时挂内容图 + 画风参考图：补 STYLE_REF_ROLE_INSTRUCTION，明确"前 N 张是内容、最后一张是画风"。
    """
    style = str(style_text or "").strip()
    user = str(user_prompt or "").strip()
    parts = []
    if style_ref_attached:
        parts.append(STYLE_REF_AUTHORITY)
    if style_ref_attached and int(content_image_count) > 0:
        parts.append(build_content_style_image_roles(content_image_count))
    if style:
        parts.append(style)
    if user:
        parts.append(user)
    if style_ref_attached and int(content_image_count) <= 0 and user:
        parts.append(STYLE_REF_SCENE_FROM_TEXT)
    return "\n\n".join(parts)


# 「只挂画风参考图」时必须声明场景来自文字（否则参考图的场景/道具会被带进来）
STYLE_REF_SCENE_FROM_TEXT = (
    "The scene, setting, props, character design and composition must come ENTIRELY from the text above. "
    "The reference image is a style sample only: do not copy its room, furniture, props, background layout, "
    "camera angle or subject; borrow only its palette, lighting, brushwork and rendering grammar."
)


def ordered_reference_images(user_images, style_ref_path="", style_ref_attached=False):
    """参考图提交顺序：内容图在前，画风参考图**放最后**（与 STYLE_REF_ROLE_INSTRUCTION 的措辞一致）。"""
    images = [str(p) for p in (user_images or []) if p]
    if style_ref_attached and style_ref_path:
        images.append(str(style_ref_path))
    return images


# 「服饰部件参考图 + 画风参考图」同时存在时的角色分工（服饰素材采集 → 穿着这套衣服的角色）
GARMENT_REF_ROLE_INSTRUCTION = (
    "IMAGE ROLES (read carefully):\n"
    "- The FIRST {part_count} image(s) are GARMENT REFERENCES: product shots of clothing pieces. Render EXACTLY "
    "these designs on the character - the same garment type, silhouette, colour, print/pattern, lace, ribbon, "
    "trim and hardware. Do not invent a different outfit, do not swap colours, and do not drop a piece.\n"
    "- The LAST image is the ART-STYLE REFERENCE ONLY: use its palette, colour temperature, lighting, "
    "brushwork, edge treatment, line character, texture and overall rendering grammar.\n"
    "Do NOT copy the style reference's character, face, hairstyle, hair colour, eye colour, outfit, pose, props, "
    "background or composition. Do not render the garment references as flat product photos or as a collage; "
    "put the pieces ON the character as worn clothing."
)


def compose_garment_prompt(part_paths, style_text, character_hint="", style_ref_path="", extra=""):
    """服饰部件 + 画风参考图的提示词组装（供服饰素材采集/服装生图使用）。

    返回 (prompt, image_paths)：内容部件在前、画风参考图最后。
    """
    parts = [str(p) for p in (part_paths or []) if p]
    style = str(style_text or "").strip()
    hint = str(character_hint or "").strip()
    blocks = []
    if parts:
        blocks.append(GARMENT_REF_ROLE_INSTRUCTION.replace("{part_count}", str(len(parts))))
    if style:
        blocks.append(style)
    subject = ("Design one character wearing exactly these collected garments: "
               + (hint or "a full-body standing pose, three-quarter view, clean readable silhouette, "
                          "the outfit fully visible"))
    blocks.append(subject)
    if extra:
        blocks.append(str(extra).strip())
    prompt = "\n\n".join(b for b in blocks if b)
    return prompt, ordered_reference_images(parts, style_ref_path, style_ref_attached=bool(style_ref_path))


def assemble_style_instructions(mode, style_text, has_ref_image, prompt_compressed="", prompt_gpt=""):
    """根据模式组装头部指令与图后指令。

    返回 (head_instructions, post_instructions)：
    - head_instructions: 放到请求文本头部
    - post_instructions: 放到所有参考图之后（图文交错用）
    参考图无效或模式为关闭时，只返回样式指令原文（gpt-image 通道优先用 prompt_gpt 短版）。
    参考优先模式优先使用配置里已固化的 prompt_compressed，缺失时回退到本地启发式压缩。
    """
    style_text = str(style_text or "")
    gpt_text = str(prompt_gpt or "").strip()
    if mode == MODE_OFF or not has_ref_image:
        return (gpt_text or style_text), ""
    ref_block = build_style_ref_instruction()
    if mode == MODE_HEAD:
        head = f"{ref_block}\n\n{style_text}" if style_text else ref_block
        return head, ""
    if mode == MODE_PRIORITY:
        compressed = gpt_text or str(prompt_compressed or "").strip() or compress_style_text(style_text)
        # priority 使用专用短声明，不再叠加约 1.7k 字符的通用参考图说明；并在图片后
        # 追加强化句，使请求成为「主次声明 + 精简规格 → 图片 → 就图执行」。
        head = f"{REF_PRIORITY_PREAMBLE}\n\n{compressed}" if compressed else REF_PRIORITY_PREAMBLE
        return head, REF_PRIORITY_POSTAMBLE
    if mode == MODE_INTERLEAVE:
        return (gpt_text or style_text), ref_block
    return (gpt_text or style_text), ""


def build_ref_gen_params(styles, style_name, mode, api_type="", *, style_sample="auto",
                         task="text", style_context=None, content_paths=()):
    """统一组装「风格参考图」生图参数。

    返回 (head_instructions, post_instructions, ref_image_paths)：
    - head_instructions: 放请求文本头部（样式指令 + 参考指令块 / 参考优先压缩版）
    - post_instructions: 放所有参考图之后（图文交错用）
    - ref_image_paths:   需要作为内联附件传入的参考图路径列表
    参考图无效（未配置或文件不存在）或模式为关闭时，返回 (样式原文, "", [])。
    `api_type` 是 gpt-image 通道时优先使用入口里的 `prompt_gpt` 短版（见 utils/style_gpt.py）。
    """
    from utils.style_generation import content_rule, plan_style
    if content_paths and task == "text":
        task = "material"
    channel = "gpt" if _is_gpt_image_api(api_type) else "gemini"
    styles, plan = plan_style(styles, style_name, channel,
                              "preset" if mode == MODE_OFF else style_sample, task)
    style_sample = plan["sample"]
    entry = normalize_style_entry((styles or {}).get(style_name))
    motif = style_motif_prompt(styles or {}, style_name)
    proportion = proportion_prompt_from_clauses(entry["proportion_clauses"])
    # `prompt_gpt` 是默认的短字段规格。个别画风若验证出它会丢失作者辨识度，可配置
    # `prompt_gemini` 补回脸、眼睛、头发与线条语法；未配置的画风保持既有行为，避免
    # 一次实验把全部 style 切回历史长说明。
    use_structured = _is_gpt_image_api(api_type) or mode == MODE_PRIORITY
    structured_base = (entry["prompt_gpt"] if _is_gpt_image_api(api_type)
                       else (entry["prompt_gemini"] or entry["prompt_gpt"]))
    prompt_gpt = ("\n\n".join(v for v in (structured_base, proportion) if v)
                  if use_structured else "")
    style_text = "\n\n".join(v for v in (entry["prompt"], motif, proportion) if v)
    compressed = "\n\n".join(v for v in (entry["prompt_compressed"], motif, proportion) if v)
    has_ref = ref_image_valid(entry["ref_image"])
    if not has_ref:
        mode = MODE_OFF
    if style_context is not None:
        style_context.update(plan=dict(plan, reference_mode=mode), entry=(styles or {}).get(style_name))
    head, post = assemble_style_instructions(
        mode, style_text, has_ref, compressed, prompt_gpt
    )
    profile = gemini_priority_profile_for(styles, style_name, mode, api_type)
    if profile:
        head = render_prompt_file(profile["head_file"]).strip()
        post = render_prompt_file(profile["post_file"]).strip()
    ref_paths = [entry["ref_image"]] if (has_ref and mode != MODE_OFF) else []
    if ref_paths:
        from utils.style_reference import sampled_details, reference_role_prompt, sample_roles
        primary = len(content_paths) + 1
        details = sampled_details(entry, entry["ref_image"], style_sample)
        ref_paths.extend(d["path"] for d in details)
        if style_sample not in ("preset", "eye_hair"):
            roles = sample_roles(primary, details, primary + 1)
            if mode == MODE_PRIORITY and not profile:
                from utils.seedream_style import style_tonal_guide
                notes = prompt_gpt or compressed or style_text
                head = "\n\n".join(filter(None, (roles, notes, style_tonal_guide(styles, style_name),
                                                "Requested scene:")))
                post = ("Paint the scene described above as one illustration. Preserve its framing, "
                        f"physical contacts and gaze. Carry Image {primary}'s brushwork into the background.")
            else:
                head = roles + "\n\n" + head
        elif details or content_paths:
            # The legacy postamble says 'image immediately above'. With multiple
            # references use an explicit map instead of accidentally promoting a crop.
            role_map = reference_role_prompt([*content_paths, *ref_paths], len(content_paths), primary, details)
            post = (role_map if post == REF_PRIORITY_POSTAMBLE else
                    "\n\n".join(v for v in (post, role_map) if v))
    # 画风自带的**材质/表面条款**（`gemini_surface_clauses`，目前只有 satou_kuuki-style-v2 配了皮革光泽）
    # 在这里就拼进 `post`：它必须落在**参考图之后**（图前会去和图争权威），而这个函数的
    # `post` 正是"所有参考图之后的执行要求"那一段。放在这里而不是新加返回值，是因为
    # `build_ref_gen_params` 有 20 多处调用方按 3 个值解包，加返回值会全线炸。
    # The single-image priority postamble already assigns all identity to the brief.
    if (content_paths or (ref_paths and post != REF_PRIORITY_POSTAMBLE)) and content_rule(plan):
        post = "\n\n".join(filter(None, (post, content_rule(plan))))
    surface = surface_block_from_clauses(entry.get("gemini_surface_clauses"))
    if surface:
        post = "\n\n".join(v for v in (str(post or "").strip(), surface) if v)
    return head, post, ref_paths


def gemini_priority_profile_for(styles, style_name, mode, api_type=""):
    """Opt-in painting template; other modes, missing refs and GPT retain their defaults."""
    entry = normalize_style_entry((styles or {}).get(style_name))
    profile = entry.get("gemini_priority_profile") or {}
    if (mode != MODE_PRIORITY or _is_gpt_image_api(api_type)
            or not ref_image_valid(entry["ref_image"])
            or not profile.get("head_file") or not profile.get("post_file")):
        return {}
    return profile


def _is_gpt_image_api(api_type) -> bool:
    """api_type / 站点名是否属于 gpt-image 通道（避免 utils 层互相 import）。"""
    text = str(api_type or "").strip().lower().replace("-", "_").replace(".", "_")
    return "gpt" in text


def load_styles_file(path):
    """Read local presets when present, otherwise use the versioned submodule presets."""
    try:
        content = Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        content = _BUNDLED_STYLES_FILE.read_text(encoding="utf-8-sig")
    return json.loads(content)


def save_styles_file(path, styles):
    """写回 config-styles.json（读旧 → 只改需要的键由调用方负责）。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(styles, f, ensure_ascii=False, indent=4)
