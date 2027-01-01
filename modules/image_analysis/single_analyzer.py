import os
import json
import datetime
import re
import random
import hashlib
import logging
import tempfile
from openai import OpenAI
from PIL import Image, ImageGrab

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QCheckBox,
                             QLabel, QPushButton, QTextEdit, QComboBox, QMessageBox, QDoubleSpinBox, QCompleter,
                             QListWidget, QListWidgetItem, QDialog, QMenu, QApplication, QScrollArea, QFrame, QInputDialog, QFileDialog)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot, QStringListModel
from PyQt6.QtGui import QPixmap, QColor, QDesktopServices
from PyQt6.QtCore import QUrl

from modules.others.api_backend import (generate_image_whatai, generate_image_aigc2d,
                                        generate_image_minimax_h3, is_minimax_h3_api,
                                        GPT_IMAGE2_MODEL_DEFAULT)
from utils.gpt_image_size import GPT_IMAGE_ASPECT_RATIOS, nearest_gpt_image_aspect
from utils.booru_tags import normalize_booru_tags, filter_facial_degrading_tags, filter_facial_degrading_from_text
from utils.wd14_tagger import predict_local_booru_tags, merge_prompt_with_local_booru_tags, merge_prompt_with_pixiv_tag_hints
from utils.styles import (style_prompt, style_ref_image, ref_image_valid, build_ref_gen_params,
                          surface_clauses_for)
from utils.style_ref_widget import StyleRefModeCombo, StyleSampleCombo
from utils.pixiv_tag_matcher import get_local_pixiv_tag_candidates
from utils.task_runtime import SystemNotifier, TaskCountdown
from utils.image_encoding import compress_and_encode_image as _base_compress_and_encode_image
from utils.image_upscale_runtime import JpgAutoUpscaleThread, list_esrgan_models, normalize_upscale_options
from utils.prompt_loader import read_prompt_file, render_prompt_file, find_missing_prompt_files
from utils.llm_retry import call_with_retry, load_retry_settings, format_wait
from utils.analysis_fallback import (
    call_with_refusal_fallback,
    is_refusal_error,
    is_refusal_text,
    load_fallback_config,
)
from utils.output_isolation import resolve_output_target
from utils.age_limit import (AGE_LIMIT_DEFAULT, AGE_LIMIT_EVIDENCE_FIELD, AGE_LIMIT_FIELD,
                             derive_age_limit, ensure_age_limit, normalize_age_evidence,
                             normalize_age_limit)
from utils.ai_source import ai_source_for_channel
from modules.image_analysis.dir_batch_selector import DirectoryBatchSelectorDialog
from modules.image_analysis.official_generation import (
    AnalysisOfficialImageWorker, LABELS as ANALYSIS_OFFICIAL_CHANNELS, prepare_analysis_generation,
)
from modules.others import seedream_gemini

logger = logging.getLogger("whatai_logger")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYSTEM_PROMPT_FILE = "single-analyzer-system.md"
STYLE_ANALY_PROMPT_FILE = "style-analy.md"
REFINE_DESC_PROMPT_FILE = "refine-desc.md"
REFINE_DESC_SYSTEM_PROMPT_FILE = "refine-desc-system.md"
OUTFIT_CHECK_PROMPT_FILE = "single-analyzer-outfit-check.md"
REMOVE_PHOTO_STYLE_PROMPT_FILE = "remove-photo-style.md"
RECOMPUTE_PIXIV_TAGS_PROMPT_FILE = "recompute-pixiv-tags.md"
# 剪贴板图片没有磁盘路径，提交分析时在这里落一份快照，右键「重跑」才有源可用。
# 目录位于可清空的 cache/temp 下：清掉后旧记录会退化成「源图不可用」。
CLIPBOARD_SNAPSHOT_DIR = os.path.join("cache", "temp", "single-analyzer-clipboard")


ANALYSIS_GPT_UI_NODE = "analysis_gpt_pipeline"
RANDOM_STYLE_LABEL = "随机"
# 默认链：GPT 首图 → Gemini（源图 + 完整画风图）→ 一次 source-only 质量修订 → 身份定点修订。
# recipe_version 只迁移配方键一次；用户之后的自定义选择继续保留。
GPT_RECIPE_VERSION = 7
STABLE_LOCAL_REGIONS = ("subject_no_face", "shoes", "waist", "thigh")
# 注意：`dual_reference` 键**已废弃**（旧配置里可能还留着，读到会忽略）。
# 重绘的第二张参考由 `analysis_gen.pipeline_steps_from_flags(repaint_ref_mode=...)` 决定，
# 分析 Tab 默认为 "style"（源图 + 完整画风图）；其它参考组合留给无头 CLI 对照实验。
# —— §三十一 实测线锚图会把画面塌成白底线稿 / 铺满「碎玻璃」纹理。
ANALYSIS_GPT_UI_DEFAULTS = {"channel": "gpt-image", "repaint": True, "structure": False,
                            "gemini_audit_retry": False, "gemini_audit_attempts": 2,
                            "auto_gen_original": False, "auto_gen_refined": False,
                            "style_selection": "",
                            "wardrobe_selection": {"name": "", "policy": "replace"},
                            "atmosphere_selection": {"mood": "", "season": ""},
                            "local": False,          # 已停用（用户 2026-10-07）：裁切贴回废品率高，恒定关
            "region": STABLE_LOCAL_REGIONS[0],
                            "regions": list(STABLE_LOCAL_REGIONS),
                            "quality": "max",
                            "size_follow_input": True,
                            "first_pass_size": "2:3",   # 取消「跟随输入图」后用的手动比例
                            "tone": False, "tone_target": "style", "ink": False,
                            # 「衣装重绘」：gpt 链最后一道 Gemini 重绘（专用固件），
                            # 只重画角色全部衣装、解决细节散乱（用户 2026-10-07 要求，默认开）
                            "wardrobe": True,
                            "repaint_scope": "full", "first_pass_mode": "auto",
                            "recipe_version": GPT_RECIPE_VERSION}
GPT_RECIPE_KEYS = ("channel", "repaint", "structure", "local", "region", "regions", "quality",
                   "size_follow_input", "tone", "tone_target", "ink", "wardrobe",
                   "repaint_scope", "first_pass_mode")


def analysis_gpt_ui_path() -> str:
    """UI 记忆写进统一配置 conf/config.json（与 gpt-image-2 Tab 同一个文件）。"""
    return os.path.join(BASE_DIR, "conf", "config.json")


def load_analysis_gpt_ui(path: str = None) -> dict:
    """读取上次的「生图通道 / gpt 工序」选择（缺字段用默认值）。

    配方升级：老配置里没有 `recipe_version`（或版本落后）时，**配方相关的键一次性回到新默认**
            （= gpt-image 通道 + 完整画风图重绘 + 质量/身份闭环，额外本地工序关闭），
            之后保留用户的自定义开关。
    """
    state = dict(ANALYSIS_GPT_UI_DEFAULTS)
    try:
        with open(path or analysis_gpt_ui_path(), encoding="utf-8") as f:
            node = (json.load(f) or {}).get(ANALYSIS_GPT_UI_NODE)
        if isinstance(node, dict):
            state.update({k: node[k] for k in ANALYSIS_GPT_UI_DEFAULTS if k in node})
            if int(node.get("recipe_version") or 0) < GPT_RECIPE_VERSION:
                for key in GPT_RECIPE_KEYS:
                    state[key] = ANALYSIS_GPT_UI_DEFAULTS[key]
    except Exception:  # noqa: BLE001 - 读不到就用默认
        pass
    return state


def save_analysis_gpt_ui(state: dict, path: str = None) -> None:
    """把当前选择写回 conf/config.json（只动 ANALYSIS_GPT_UI_NODE 这一个节点）。"""
    target = path or analysis_gpt_ui_path()
    try:
        data = {}
        if os.path.isfile(target):
            with open(target, encoding="utf-8") as f:
                data = json.load(f) or {}
        node = dict(ANALYSIS_GPT_UI_DEFAULTS)
        node.update({k: state.get(k, v) for k, v in ANALYSIS_GPT_UI_DEFAULTS.items()})
        data[ANALYSIS_GPT_UI_NODE] = node
        with open(target, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
    except Exception:  # noqa: BLE001 - 记不住选择不该影响生图
        pass


def get_single_analyzer_required_prompt_files(enable_refine=True, enable_outfit_check=False, enable_remove_photo_style=False, enable_recompute_pixiv_tags=False):
    files = [
        SYSTEM_PROMPT_FILE,
        STYLE_ANALY_PROMPT_FILE,
    ]
    if enable_refine:
        files.extend((REFINE_DESC_PROMPT_FILE, REFINE_DESC_SYSTEM_PROMPT_FILE))
    if enable_outfit_check:
        files.append(OUTFIT_CHECK_PROMPT_FILE)
    if enable_remove_photo_style:
        files.append(REMOVE_PHOTO_STYLE_PROMPT_FILE)
    if enable_recompute_pixiv_tags:
        files.append(RECOMPUTE_PIXIV_TAGS_PROMPT_FILE)
    return files


def get_single_analyzer_missing_prompt_files(enable_refine=True, enable_outfit_check=False, enable_remove_photo_style=False, enable_recompute_pixiv_tags=False):
    return find_missing_prompt_files(
        get_single_analyzer_required_prompt_files(
            enable_refine=enable_refine,
            enable_outfit_check=enable_outfit_check,
            enable_remove_photo_style=enable_remove_photo_style,
            enable_recompute_pixiv_tags=enable_recompute_pixiv_tags,
        )
    )


def _load_system_prompt():
    return read_prompt_file(SYSTEM_PROMPT_FILE).strip()

def get_style_analyze_prompt(booru_tag_limit):
    limit = int(booru_tag_limit) if str(booru_tag_limit).strip().isdigit() else 30
    if limit <= 0:
        limit = 30
    return render_prompt_file(STYLE_ANALY_PROMPT_FILE, {"booru_tag_limit": str(limit)}).strip()

def append_extra_llm_prompt(base_prompt, extra_llm_prompt):
    extra_text = str(extra_llm_prompt or "").strip()
    if not extra_text:
        return base_prompt
    return f"{base_prompt.rstrip()}\n\n{extra_text}"

def _is_timeout_error(err) -> bool:
    text = str(err).lower()
    return ("timeout" in text) or ("timed out" in text) or ("readtimeout" in text)

def _clone_image_source(image_source):
    if isinstance(image_source, str):
        return os.path.abspath(image_source)
    if isinstance(image_source, Image.Image):
        try:
            return image_source.copy()
        except Exception:
            return image_source
    return image_source

def _describe_image_source(image_source):
    if isinstance(image_source, str):
        return os.path.abspath(image_source)
    if isinstance(image_source, Image.Image):
        return "剪贴板图片"
    return "未知图片源"

def _generate_task_hash(image_source, submit_time, thread_no):
    seed = f"{_describe_image_source(image_source)}|{submit_time.isoformat()}|{thread_no}"
    return hashlib.md5(seed.encode("utf-8")).hexdigest()[:8]

# ── Gemini 重试识别（用户 2026-10-06：重试过的任务要在队列里看得见） ──────────────
# 只认这两条**已经真实打印**的日志：
#   ① 网络重试（连接失败 / 5xx）：`modules/others/api_backend.py` 的 `[生成/api] 第 N 次重试...`
#   ② 首图审计打回重画：`utils/first_image_audit.py` 的 `🎨 第 N/M 次出图…`（第 2 次起就是重画）
# 别的"重试"字样（重试失败文件、等待重试期间被取消…）不会命中这两条。
_GEMINI_RETRY_KIND_LABELS = {
    "network": "Gemini 请求重试",
    "audit": "首图审计重画",
}

# 「审计没跑完」与「审计把图打回」是两回事（用户 2026-10-07 反馈「有结果的也变红」）：
# 前者（超时 / 审计被取消 / 剩余时间不够）图是好的，按「已完成（审计未完成）」交付，只提示不判失败；
# 只有后者（全部候选被审计**明确**打回）才算需要人工复核。
AUDIT_UNFINISHED_REASONS = ("audit_failed", "audit_cancelled", "budget_tight")
AUDIT_REASON_LABELS = {
    "audit_failed": "审计请求失败（超时/接口错误），未重画",
    "audit_cancelled": "审计期间被取消/超时，未审完",
    "budget_tight": "剩余时间不够再跑一轮审计+重画",
}


def detect_gemini_retry(message):
    """从一行日志里认出「Gemini 又发起了一次尝试」。

    返回 `("network", 第几次) | ("audit", 第几张) | None`；看不懂就返回 None。
    """
    text = str(message or "")
    if "次重试" in text:
        match = re.search(r"第\s*(\d+)\s*次重试", text)
        if match:
            return "network", int(match.group(1))
    if "次出图" in text:
        match = re.search(r"第\s*(\d+)\s*/\s*(\d+)\s*次出图", text)
        if match:
            return "audit", int(match.group(1))
    return None


def _retry_events(record):
    events = (record or {}).get("gemini_retry_events")
    return list(events) if isinstance(events, list) else []


def _retry_count(kind, events):
    """网络重试的"第 N 次"是权威计数；审计重画按事件条数算（事件只记真正的重画）。"""
    if kind == "network":
        numbers = [int(row.get("attempt") or 0) for row in events
                   if isinstance(row, dict) and row.get("kind") == "network"]
        return max(numbers) if numbers else 0
    return sum(1 for row in events if isinstance(row, dict) and row.get("kind") == kind)


def record_gemini_retry(record, kind, attempt=None, at=None):
    """把一次重试写进队列记录，返回是否真的写了（重复事件按幂等处理）。

    返回 (是否变化, 最新总次数, 最新时间文本)。
    """
    if not isinstance(record, dict) or kind not in _GEMINI_RETRY_KIND_LABELS:
        return False, 0, ""
    events = record.setdefault("gemini_retry_events", [])
    stamp = (at or datetime.datetime.now()).strftime("%H:%M:%S")
    number = int(attempt) if attempt else None
    for row in events:
        if not isinstance(row, dict) or row.get("kind") != kind:
            continue
        if number is not None and int(row.get("attempt") or 0) == number:
            return False, _retry_count(kind, events), str(row.get("at") or "")
        if number is None and kind == "audit":
            return False, _retry_count(kind, events), str(row.get("at") or "")
    events.append({"kind": kind, "attempt": number, "at": stamp})
    total = max(1, _retry_count(kind, events))
    record["gemini_retry_note"] = build_gemini_retry_note(record)
    return True, total, stamp


def build_gemini_retry_note(record):
    """一行「已发起重试」摘要（给队列行与任务详情共用；没有重试就返回空串）。"""
    events = _retry_events(record)
    if not events:
        return ""
    kinds = []
    for kind in ("network", "audit"):
        count = _retry_count(kind, events)
        if count > 0:
            kinds.append(f"{_GEMINI_RETRY_KIND_LABELS[kind]} {count} 次")
    if not kinds:
        return ""
    last_at = ""
    for row in events:
        if isinstance(row, dict) and str(row.get("at") or ""):
            last_at = str(row["at"])
    note = "🔁 已发起重试：" + "、".join(kinds)
    if last_at:
        note += f"（最近 {last_at}）"
    return note


def _to_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default

def _sanitize_title_text(text, fallback_text=""):
    """清理标题：去掉英文/罗马字/数字/ASCII 标点，只保留中日韩（CJK/假名/全角）字符。

    用于防御性地处理模型偶尔在 japanese_title / chinese_title 中混入的
    「意义不明英文」（如 'rocking'）、罗马字、数字或 ASCII 标点。
    若清理后为空，则回退到 fallback_text（通常是中文标题）或空串。
    """
    text = str(text or "")
    cleaned = "".join(
        ch for ch in text if ord(ch) > 0x7F and not ch.isspace()
    )
    if cleaned:
        return cleaned
    return str(fallback_text or "").replace("\n", "").strip()

def _normalize_analysis_result(result_json, fallback_data=None, booru_tag_limit=30, preserve_observations=False):
    if not isinstance(result_json, dict):
        return {}
    fallback_data = fallback_data if isinstance(fallback_data, dict) else {}
    preserve_observations = preserve_observations or fallback_data.get("analysis_strategy") == "observe-then-secondary-edit/v1"
    normalized = dict(result_json)
    english_description = (
        result_json.get("english_description")
        or fallback_data.get("english_description")
        or ""
    )
    japanese_title = (
        result_json.get("japanese_title")
        or fallback_data.get("japanese_title")
        or ""
    )
    chinese_title = (
        result_json.get("chinese_title")
        or fallback_data.get("chinese_title")
        or ""
    )
    pixiv_tags = result_json.get("pixiv_tags")
    if pixiv_tags is None:
        pixiv_tags = fallback_data.get("pixiv_tags", [])
    if isinstance(pixiv_tags, str):
        pixiv_tags = [tag.strip() for tag in pixiv_tags.split(",") if tag.strip()]
    if not isinstance(pixiv_tags, list):
        pixiv_tags = []
    short_description = (
        result_json.get("short_description")
        or result_json.get("shortDescription")
        or fallback_data.get("short_description")
        or ""
    )
    booru_tags = (
        result_json.get("booru-tags")
        or result_json.get("booru_tags")
        or result_json.get("booruTags")
        or result_json.get("booru_tag")
        or result_json.get("booruTag")
        or fallback_data.get("booru-tags")
        or []
    )
    limit = int(booru_tag_limit) if str(booru_tag_limit).strip().isdigit() else 30
    if limit <= 0:
        limit = 30
    # age_limit 是每一步都要带的分级字段。有受控证据列表时由证据确定性推导，
    # 不采用模型按档位/吊袜带/短裙猜出来的值；没有证据时才沿用模型值并归一化。
    evidence = normalize_age_evidence(
        result_json.get(AGE_LIMIT_EVIDENCE_FIELD)
        or fallback_data.get(AGE_LIMIT_EVIDENCE_FIELD)
    )
    modeled_age_limit = normalize_age_limit(
        result_json.get(AGE_LIMIT_FIELD)
        or result_json.get("ageLimit")
        or fallback_data.get(AGE_LIMIT_FIELD),
        default="",
    )
    age_limit = derive_age_limit(evidence, default=modeled_age_limit or "") if evidence else modeled_age_limit
    normalized["english_description"] = str(english_description).strip()
    normalized["japanese_title"] = _sanitize_title_text(japanese_title, fallback_text=chinese_title)
    normalized["chinese_title"] = _sanitize_title_text(chinese_title, fallback_text="")
    normalized["pixiv_tags"] = [str(tag).strip() for tag in pixiv_tags if str(tag).strip()]
    normalized["short_description"] = str(short_description).strip()
    normalized[AGE_LIMIT_FIELD] = age_limit or AGE_LIMIT_DEFAULT
    if evidence:
        normalized[AGE_LIMIT_EVIDENCE_FIELD] = evidence
    booru_tags_normalized = normalize_booru_tags(booru_tags, limit=limit)
    normalized["booru-tags"] = booru_tags_normalized if preserve_observations else filter_facial_degrading_tags(booru_tags_normalized)
    if not preserve_observations:
        normalized["english_description"] = filter_facial_degrading_from_text(normalized["english_description"])
        normalized["short_description"] = filter_facial_degrading_from_text(normalized["short_description"])
    return normalized

def _extract_json_candidates_from_text(text):
    """从可能含前置文本 / 多个拼接 JSON 的文本中提取所有可解析的 JSON 对象（dict）。

    有些模型在 json_object 模式下仍会先输出一个「preparing/status」前置对象再接真正的结果对象，
    导致整段 json.loads 失败。此函数逐字符扫描顶层平衡的 {...} 对象，收集所有能解析出的 dict 候选。
    """
    text = str(text or "").strip()
    candidates = []
    if not text:
        return candidates

    # 先尝试整段直接解析（最常见、最可靠）
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            candidates.append(parsed)
    except Exception:
        pass

    # 逐字符扫描顶层平衡对象
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        j = i
        in_str = False
        esc = False
        found_closing = False
        while j < n:
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(text[i:j + 1])
                            if isinstance(parsed, dict):
                                candidates.append(parsed)
                        except Exception:
                            pass
                        i = j + 1
                        found_closing = True
                        break
            j += 1
        if not found_closing:
            break

    # 去重
    seen = set()
    deduped = []
    for c in candidates:
        try:
            key = json.dumps(c, sort_keys=True, ensure_ascii=False)
        except Exception:
            key = repr(c)
        if key not in seen:
            seen.add(key)
            deduped.append(c)
    return deduped


def _score_analysis_json_candidate(candidate, step_label):
    """给候选 JSON 打分，从拼接/前置文本里挑出真正的分析结果对象。

    结果对象通常包含 english_description 及若干结果字段；前置的 status/message 包装对象应被压低。
    """
    result_keys = (
        "english_description", "japanese_title", "chinese_title",
        "short_description", "pixiv_tags", "booru-tags", "booru_tags",
        "aspect_ratio",
    )
    score = 0
    has_english = False
    for key in result_keys:
        if key in candidate:
            if key == "english_description":
                has_english = True
                score += 12
            else:
                score += 3
    if has_english:
        score += 6
    # 前置状态包装 / 思考结构降低优先级
    if "status" in candidate and "message" in candidate:
        score -= 8
    if not has_english and set(candidate.keys()).issubset({"status", "message", "reason"}):
        score -= 20
    return score


def _log_step_diag(message, log_callback=None):
    """把分析步骤的诊断信息同时送到 GUI 回调与 log/<日期>.log。

    分析链路走的是 OpenAI SDK（不经过 api_backend 的请求日志），此前失败原因只 emit 给
    GUI 面板或被 print 到 stdout；GUI 用 pythonw 启动时 stdout 被重定向到 os.devnull，
    于是日志文件与临时目录里什么都查不到。这里统一双写，保证失败可追溯。
    """
    text = str(message or "")
    if log_callback:
        try:
            log_callback(text)
        except Exception:
            pass
    try:
        logger.info(text)
    except Exception:
        pass


def _summarize_raw_content(content, head=2000, tail=800):
    """长返回做「头+尾」摘要：JSON 被 max_completion_tokens 截断时，尾部才是关键证据。"""
    text = "" if content is None else str(content)
    if len(text) <= head + tail:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n...<已省略 {omitted} 字符>...\n{text[-tail:]}"


_STEP_FAILURE_MARKERS = ("发生错误:", "请求错误:", "JSON 解析失败:", "响应 content 为 None", "响应异常")


def _looks_like_step_failure(text):
    return any(marker in str(text or "") for marker in _STEP_FAILURE_MARKERS)


def _safe_json_from_response(response, log_callback=None, step_label="Step"):
    """安全地从 API response 中解析 JSON，并在失败时记录原始响应信息用于调试。"""
    try:
        choice = response.choices[0]
    except (IndexError, AttributeError) as e:
        raw_str = str(response)[:2000]
        msg = f"{step_label} 响应异常 (无法获取 choices[0]): {e}\n原始响应(截断): {raw_str}"
        _log_step_diag(msg, log_callback)
        raise ValueError(msg) from e

    finish_reason = getattr(choice, "finish_reason", "unknown")
    _log_step_diag(f"{step_label} finish_reason: {finish_reason}", log_callback)
    if finish_reason == "content_filter":
        raise ValueError(f"{step_label} 服务端内容过滤导致响应被截断，无法得到有效 JSON；"
                         "请检查输入图片或分析提示词，或改用其他可用的文本分析服务")

    content = getattr(choice.message, "content", None)
    if content is None:
        refusal = getattr(choice.message, "refusal", None)
        details = []
        if refusal:
            details.append(f"refusal: {repr(refusal)}")
        details.append(f"finish_reason: {finish_reason}")
        details.append("content 为 None，可能是 API 安全过滤或模型拒绝响应")
        msg = f"{step_label} 响应 content 为 None ({', '.join(details)})"
        _log_step_diag(msg, log_callback)
        raise ValueError(msg)

    content_preview = _summarize_raw_content(content)
    _log_step_diag(f"{step_label} 原始响应内容(截断): {content_preview}", log_callback)

    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        # 模型可能先输出前置 status/message 对象再接真正的结果对象，导致整段解析失败。
        # 尝试从文本中提取候选并挑选最像结果对象的那个。
        candidates = _extract_json_candidates_from_text(content)
        if candidates:
            best = max(candidates, key=lambda c: _score_analysis_json_candidate(c, step_label))
            _log_step_diag(
                f"{step_label} 原始响应含拼接/前置文本，已自动解析出结果对象 "
                f"(候选 {len(candidates)} 个)",
                log_callback,
            )
            return best
        msg = (
            f"{step_label} JSON 解析失败: {e}\n"
            f"原始内容总长度: {len(str(content))} 字符\n"
            f"原始内容(头+尾): {_summarize_raw_content(content, head=4000, tail=1500)}"
        )
        _log_step_diag(msg, log_callback)
        raise

def calculate_closest_aspect_ratio(image_source):
    """根据输入图片尺寸，从预设列表中计算最贴近的长宽比"""
    try:
        if isinstance(image_source, str):
            img = Image.open(image_source)
        else:
            img = image_source 
        w, h = img.size
        actual_ratio = w / h
        
        target_ratios = {
            "1:1": 1.0,
            "2:3": 2.0 / 3.0,
            "3:2": 3.0 / 2.0,
            "3:4": 3.0 / 4.0,
            "4:3": 4.0 / 3.0,
            "16:9": 16.0 / 9.0,
            "9:16": 9.0 / 16.0
        }
        
        # 寻找实际比例与目标比例差值绝对值最小的键名
        closest_ar = min(target_ratios.keys(), key=lambda k: abs(target_ratios[k] - actual_ratio))
        return closest_ar
    except Exception as e:
        print(f"计算长宽比失败: {e}")
        return "1:1" # 发生异常时默认返回 1:1


def resolve_gpt_first_pass_size(prompt_context=None, analysis_result=None, current_source_path="", *, model=None):
    """Resolve the GPT first-pass size from the analyzed content, never the style image.

    ``request_payload.image_paths`` contains the style reference, so using that list to
    choose a size silently makes a portrait style sheet force portrait output. The
    original analysis input is authoritative. Clipboard inputs have no filesystem
    path, in which case the analyzed ``aspect_ratio`` is the reliable fallback.
    """
    from modules.others.api_backend import (
        normalize_gpt_image2_size,
        pick_gpt_image2_size_for_images,
    )

    prompt_context = prompt_context or {}
    analysis_result = analysis_result or {}
    source_candidates = [
        str(prompt_context.get("source_image_path") or "").strip(),
        str(analysis_result.get("source_image_path") or "").strip(),
        str(current_source_path or "").strip(),
    ]
    for source_path in source_candidates:
        if source_path and os.path.isfile(source_path):
            return pick_gpt_image2_size_for_images([source_path], model=model)

    aspect_ratio = str(
        prompt_context.get("aspect_ratio")
        or analysis_result.get("aspect_ratio")
        or "1:1"
    ).strip() or "1:1"
    return normalize_gpt_image2_size(size=nearest_gpt_image_aspect(aspect_ratio), model=model)


def resolve_first_pass_size_for_task(prompt_context=None, analysis_result=None, current_source_path="",
                                     follow_input: bool = True, manual_size: str = "", *, model=None) -> tuple:
    """本次首图的 ``(尺寸, 来源说明)``：**用户手动选的尺寸优先**。

    界面上的「跟随输入图」勾掉后以手动档为准，不再回头去看输入图或分析产物 —— 用户既然手动
    点了就按他点的出。勾着时才按**输入图**比例挑（`resolve_gpt_first_pass_size`）。
    画风参考图的朝向在任何一支里都不参与：它只提供画法，不决定画幅。
    """
    manual = str(manual_size or "").strip()
    if not follow_input and manual:
        from modules.others.api_backend import normalize_gpt_image2_size
        return normalize_gpt_image2_size(size=manual, model=model), "手动指定"
    return resolve_gpt_first_pass_size(prompt_context, analysis_result, current_source_path, model=model), "按输入图比例"

def _looks_like_base64_text(value: str) -> bool:
    if not isinstance(value, str):
        return False
    compact = value.strip().replace("\n", "").replace("\r", "")
    if len(compact) < 256:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9+/=]+", compact))

def _sanitize_ui_log_data(value):
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            key_lower = str(key).lower()
            if isinstance(item, str) and ("base64" in key_lower or key_lower.startswith("b64") or key_lower == "data"):
                if _looks_like_base64_text(item) or key_lower != "data":
                    sanitized[key] = "<BASE64_IMAGE_DATA_OMITTED>"
                    continue
            sanitized[key] = _sanitize_ui_log_data(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_ui_log_data(item) for item in value]
    if isinstance(value, str):
        text = re.sub(
            r"(data:image\/[a-zA-Z0-9.+-]+;base64,)[A-Za-z0-9+/=\r\n]+",
            r"\1<BASE64_IMAGE_DATA_OMITTED>",
            value
        )
        if _looks_like_base64_text(text):
            return "<BASE64_IMAGE_DATA_OMITTED>"
        if len(text) > 4000:
            return f"{text[:4000]}...(TRUNCATED, total={len(text)})"
        return text
    return value

def _format_ui_log_json(value) -> str:
    try:
        return json.dumps(_sanitize_ui_log_data(value), ensure_ascii=False, indent=2)
    except Exception:
        return str(value)

def compress_and_encode_image(image_source, max_dim=2048, log_callback=None):
    """单图分析专用的图片编码（保留原有 quality=100 与日志行为）。

    实际实现已抽到公共模块 utils/image_encoding.py，这里仅做薄封装以维持
    本模块原有调用契约与输出行为（quality=100、可选 log_callback）。
    """
    return _base_compress_and_encode_image(
        image_source, max_dim=max_dim, quality=100, log_callback=log_callback
    )

def _step_label_refusal_text(step_label):
    """给备用端点用的「这段响应是不是拒绝/空壳」判定。

    拒绝常常是 HTTP 200 + 正常 body（`finish_reason=content_filter`、`refusal`、
    content 为 None、或干脆回一句"抱歉，我无法分析这张图片"），异常路径抓不到它。
    这里把可疑文本挑出来交给 `utils.analysis_fallback.is_refusal_text` 判定。
    """
    def _inspect(response):
        if isinstance(response, tuple) and response:
            response = response[0]
        try:
            choice = response.choices[0]
        except (IndexError, AttributeError, TypeError):
            return ""
        message = getattr(choice, "message", None)
        refusal = str(getattr(message, "refusal", "") or "").strip()
        if refusal:
            return refusal
        content = getattr(message, "content", None)
        if content is None:
            # content 为 None：finish_reason 是唯一线索，直接当拒绝文本交上去
            return f"{step_label} content 为 None (finish_reason: {getattr(choice, 'finish_reason', 'unknown')})"
        if str(getattr(choice, "finish_reason", "") or "") == "content_filter":
            return str(content)
        # content_filter 之外：只有结果里"本该是英文的描述"写着拒绝话术时才当拒绝
        try:
            payload = json.loads(str(content))
        except (TypeError, ValueError):
            return ""
        if not isinstance(payload, dict):
            return ""
        for key in ("english_description", "description", "english"):
            if key in payload:
                return str(payload.get(key) or "")
        return ""

    return _inspect


def step_1_analyze_image(image_source, client, model_name, log_callback=None, booru_tag_limit=30, local_booru_tags=None, pixiv_candidates=None, extra_llm_prompt="", timeout_seconds=120, status_callback=None, cancel_check=None, use_fallback=None):
    mime_type, base64_image = compress_and_encode_image(image_source, log_callback=log_callback)
    if not base64_image:
        if log_callback:
            log_callback("Step 1 失败: 图片压缩或编码失败")
        return None
    try:
        analyze_prompt = get_style_analyze_prompt(booru_tag_limit)
        analyze_prompt = merge_prompt_with_local_booru_tags(analyze_prompt, local_booru_tags)
        analyze_prompt = merge_prompt_with_pixiv_tag_hints(analyze_prompt, pixiv_candidates)
        # 附加生成/改写方向只在 Step 2 使用；Step 1 保持事实观察。
        system_prompt = _load_system_prompt()
        # Vision 请求体只在这里组装一次：主端点与备用端点发的是同一份 kwargs（同一张图、
        # 同一段提示词），区别只有 base_url/model/key —— 见 utils/analysis_fallback.py。
        vision_kwargs = {
            "model": model_name,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": analyze_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{base64_image}", "detail": "high"}
                        }
                    ]
                }
            ],
            "temperature": 0.7,
            "max_completion_tokens": 16384,
            "timeout": timeout_seconds,
        }
        fallback_cfg = load_fallback_config() if use_fallback is None or use_fallback else None

        # 【关键】解析放在第一选择的调用里面：拒绝/空壳响应不是异常，若先返回再解析，
        # 备用端点就永远不会被触发 —— 队列里那条任务会在解析这一步炸掉，明明"备用方案已接住"
        # 却被标成失败。把解析纳入 `call_with_refusal_fallback` 的判定范围，才真正形成
        # 「第一选择被拒 → 备用端点接手 → 任务成功」的闭环。
        # `client=None` 时用第一选择的客户端；备用端点接手时由它把自己的客户端传进来，
        # 于是**两条端点走同一套"发请求 + 解析 + 拒绝判定"**，返回的永远是 (响应, 解析结果)。
        local_client = client

        def _request_and_parse(client=None, **kwargs):
            active = client if client is not None else local_client
            response = active.chat.completions.create(**kwargs)
            parsed = _safe_json_from_response(
                response, log_callback=log_callback, step_label="Step 1")
            choices = getattr(response, "choices", None) or []
            if choices and getattr(getattr(choices[0], "message", None), "refusal", None):
                raise ValueError("Step 1 返回拒绝响应（refusal）")
            if not isinstance(parsed, dict):
                raise ValueError("Step 1 返回的 JSON 不是对象")
            description = str(parsed.get("english_description") or "").strip()
            if is_refusal_text(description):
                raise ValueError("Step 1 返回拒绝/空壳响应：" + description[:120])
            if not description:
                raise ValueError("Step 1 缺少有效 english_description")
            return response, parsed

        response, parsed = call_with_retry(
            lambda: call_with_refusal_fallback(
                call=_request_and_parse,
                request_kwargs=vision_kwargs,
                fallback=fallback_cfg,
                primary_client=client,
                timeout_seconds=timeout_seconds,
                log_callback=log_callback,
                step_label="Step 1 Vision 请求",
                use_fallback=use_fallback,
                refusal_text=_step_label_refusal_text("Step 1"),
                call_handles_parsing=True,
            ),
            settings=load_retry_settings(),
            step_label="Step 1 Vision 请求",
            log_callback=log_callback,
            cancel_check=cancel_check,
        )
        fallback_data = {"booru-tags": normalize_booru_tags(local_booru_tags or [], limit=booru_tag_limit)}
        normalized = _normalize_analysis_result(parsed, fallback_data=fallback_data, booru_tag_limit=booru_tag_limit, preserve_observations=True)
        if not normalize_age_limit(parsed.get(AGE_LIMIT_FIELD) or parsed.get("ageLimit"), default="") and not normalize_age_evidence(parsed.get(AGE_LIMIT_EVIDENCE_FIELD)):
            _log_step_diag(
                f"Step 1 未返回可识别的 age_limit（原值: {parsed.get(AGE_LIMIT_FIELD)!r}），"
                f"按 {AGE_LIMIT_DEFAULT} 兜底写入结果", log_callback)
        else:
            _log_step_diag(f"Step 1 age_limit: {normalized.get(AGE_LIMIT_FIELD)}", log_callback)
        if local_booru_tags:
            normalized["booru_tags_local_candidate"] = normalize_booru_tags(local_booru_tags, limit=booru_tag_limit, output_style="space")
        return normalized
    except Exception as e:
        error_msg = f"Step 1 请求错误: {e}"
        if log_callback:
            log_callback(error_msg)
        if status_callback:
            if _is_timeout_error(e):
                status_callback("timeout")
            elif is_refusal_error(e):
                # 被模型/审核拒绝：不是超时也不是网络错误，单独标一类，
                # 方便日志里一眼区分「对面坏了」和「对面不肯分析这张图」。
                status_callback("refused")
            else:
                status_callback("error")
        print(error_msg)
        return None

def _save_refine_diagnostic(request, source, *, error=None, path=None, log_callback=None):
    """保留文本请求与 Step 1，失败时可追查；不读取客户端、headers 或密钥。"""
    try:
        if path is None:
            directory = os.path.join(BASE_DIR, "cache", "temp", "analysis-refine")
            os.makedirs(directory, exist_ok=True)
            fd, path = tempfile.mkstemp(prefix="step2-", suffix=".json", dir=directory)
            os.close(fd)
        fingerprint = hashlib.sha256(
            json.dumps(request["messages"], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        data = {"step": "refine", "prompt_sha256": fingerprint,
                "request": request, "step1_result": source, "error": error}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        with open(os.path.splitext(path)[0] + ".txt", "w", encoding="utf-8") as handle:
            handle.write(f"Step 2 | model={request['model']} | sha256={fingerprint}\n")
            for message in request["messages"]:
                handle.write(f"\n[{message['role']}]\n{message['content']}\n")
            if error:
                handle.write(f"\n[error]\n{error}\n")
        if error is None:
            _log_step_diag(f"Step 2 请求快照: {path}（prompt sha256={fingerprint[:12]}）", log_callback)
        return path
    except Exception as exc:
        _log_step_diag(f"Step 2 诊断快照保存失败: {type(exc).__name__}", log_callback)
        return None


def step_2_refine_description(original_json_data, client, model_name, booru_tag_limit=30, extra_llm_prompt="", timeout_seconds=120, status_callback=None, log_callback=None, cancel_check=None, atmosphere=None):
    from utils.refine_atmosphere import freeze, refine_note
    atmosphere_plan = freeze(atmosphere)
    original_description = original_json_data.get("english_description", "")
    jp_title = original_json_data.get("japanese_title", "")
    cn_title = original_json_data.get("chinese_title", "")
    tags = original_json_data.get("pixiv_tags", [])
    booru_seed_tags = original_json_data.get("booru-tags", [])
    
    tags_str = json.dumps(tags, ensure_ascii=False)
    
    # 构建模板文件路径并读取
    refine_prompt = render_prompt_file(
        REFINE_DESC_PROMPT_FILE,
        {
            "jp_title": jp_title,
            "cn_title": cn_title,
            "original_description": original_description,
            "tags_str": tags_str,
            "booru_tag_limit": str(int(booru_tag_limit) if str(booru_tag_limit).strip().isdigit() else 30),
            "age_limit": str(original_json_data.get(AGE_LIMIT_FIELD) or "").strip()
                         or "未提供（请按画面自行判断）",
            "age_limit_evidence": json.dumps(
                original_json_data.get(AGE_LIMIT_EVIDENCE_FIELD) or [], ensure_ascii=False),
        }
    ).strip()
    seed_text = ", ".join(normalize_booru_tags(booru_seed_tags, limit=booru_tag_limit))
    if seed_text:
        refine_prompt = (
            f"{refine_prompt}\n\n"
            "booru-tags seed from local model and step1:\n"
            f"{seed_text}\n"
            "Please optimize these booru-tags with your own understanding and keep only final high-quality tags."
        )
    refine_prompt = append_extra_llm_prompt(refine_prompt, extra_llm_prompt)
    refine_prompt += refine_note(atmosphere_plan)
    if original_json_data.get("aspect_ratio"):
        refine_prompt += "\n输入 aspect_ratio: " + json.dumps(original_json_data["aspect_ratio"])
    request_kwargs = None
    diagnostic_path = None
    
    try:
        system_prompt = read_prompt_file(REFINE_DESC_SYSTEM_PROMPT_FILE).strip()
        request_kwargs = dict(
            model=model_name, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": refine_prompt}],
            temperature=0.3, max_completion_tokens=16384, timeout=timeout_seconds,
        )
        # 思考档位：conf/config.json 的 nsfw_reasoning_effort。Step 2 只是改写既有观察，
        # 实测 DeepSeek 官方 `deepseek-flash` 关思考 3.4s / 默认档 23s，输出结构都合法。
        from utils.analysis_secondary import secondary_reasoning_effort
        reasoning_effort = secondary_reasoning_effort()
        if reasoning_effort:
            request_kwargs["reasoning_effort"] = reasoning_effort
        diagnostic_path = _save_refine_diagnostic(
            request_kwargs, original_json_data, log_callback=log_callback)
        response = call_with_retry(
            lambda: client.chat.completions.create(**request_kwargs),
            settings=load_retry_settings(),
            step_label="Step 2 refine 请求",
            log_callback=log_callback,
            cancel_check=cancel_check,
        )
        final_result_json = _safe_json_from_response(response, log_callback=log_callback, step_label="Step 2")
        choices = getattr(response, "choices", None) or []
        if choices and getattr(getattr(choices[0], "message", None), "refusal", None):
            raise ValueError("Step 2 返回拒绝响应（refusal），未完成描述编辑")
        if not isinstance(final_result_json, dict):
            raise ValueError("Step 2 返回的 JSON 不是对象")
        if is_refusal_text(final_result_json.get("english_description", "")):
            raise ValueError("Step 2 返回拒绝响应，未完成描述编辑")
        if not str(final_result_json.get("english_description") or "").strip():
            raise ValueError("Step 2 缺少有效 english_description，不能用原文冒充精修成功")
        final_result_json = _normalize_analysis_result(final_result_json, fallback_data=original_json_data, booru_tag_limit=booru_tag_limit, preserve_observations=True)
        # 将原始描述也存入最终结果，方便后续对比或同时生成
        final_result_json["original_english_description"] = original_description
        final_result_json["source_analysis"] = dict(original_json_data)
        final_result_json["analysis_strategy"] = "observe-then-secondary-edit/v1"
        final_result_json["secondary_text_model"] = model_name
        if atmosphere_plan:
            final_result_json["generation_atmosphere"] = atmosphere_plan
        return final_result_json
    except Exception as e:
        _log_step_diag(f"Step 2 二次加工时发生错误: {e}", log_callback)
        if request_kwargs is not None and diagnostic_path:
            _save_refine_diagnostic(request_kwargs, original_json_data, error=str(e),
                                    path=diagnostic_path, log_callback=log_callback)
        refused = is_refusal_error(e)
        if refused:
            _log_step_diag("Step 2 被服务端过滤或拒绝；已停止后续步骤，未重发同一请求。"
                           "请结合请求快照检查模板、Step 1 描述与附加指令。", log_callback)
        if status_callback:
            status_callback("timeout" if _is_timeout_error(e) else "refused" if refused else "error")
        return None

def step_3_check_outfit_consistency(final_json_data, client, model_name, timeout_seconds=120, outfit_style_override="", status_callback=None, log_callback=None, cancel_check=None):
    fallback_data = dict(final_json_data or {})
    refine_prompt = str(fallback_data.get("english_description") or "").strip()
    original_prompt = str(fallback_data.get("original_english_description") or "").strip()
    pixiv_tags = fallback_data.get("pixiv_tags", [])
    outfit_style_override = str(outfit_style_override or "").strip()
    if not refine_prompt and not original_prompt:
        return fallback_data

    prompt_payload = {
        "english_description": refine_prompt,
        "original_english_description": original_prompt,
        "pixiv_tags": pixiv_tags,
        AGE_LIMIT_FIELD: str(fallback_data.get(AGE_LIMIT_FIELD) or ""),
    }
    user_prompt = render_prompt_file(
        OUTFIT_CHECK_PROMPT_FILE,
        {
            "input_json": json.dumps(prompt_payload, ensure_ascii=False, indent=2),
            "outfit_style_override": outfit_style_override,
        }
    ).strip()

    try:
        system_prompt = _load_system_prompt()
        response = call_with_retry(
            lambda: client.chat.completions.create(
                model=model_name,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_completion_tokens=8192,
                timeout=timeout_seconds
            ),
            settings=load_retry_settings(),
            step_label="Step 3 服装搭配检查请求",
            log_callback=log_callback,
            cancel_check=cancel_check,
        )
        parsed = _safe_json_from_response(response, log_callback=log_callback, step_label="Step 3")
        checked_refine = str(parsed.get("english_description") or refine_prompt).strip()
        checked_original = str(parsed.get("original_english_description") or original_prompt).strip()
        checked_pixiv_tags = parsed.get("pixiv_tags")
        if not isinstance(checked_pixiv_tags, list):
            checked_pixiv_tags = pixiv_tags
        has_person = _to_bool(parsed.get("has_person"), default=bool(refine_prompt or original_prompt))
        modified = _to_bool(parsed.get("modified"), default=False)
        if checked_refine == refine_prompt and checked_original == original_prompt and checked_pixiv_tags == pixiv_tags:
            modified = False

        result = dict(fallback_data)
        result["outfit_check_has_person"] = has_person
        result["outfit_check_modified"] = modified
        result["outfit_check_reason"] = str(parsed.get("reason") or "").strip()

        if modified:
            result["english_description_before_outfit_check"] = refine_prompt
            result["original_english_description_before_outfit_check"] = original_prompt
            result["pixiv_tags_before_outfit_check"] = list(pixiv_tags)
            result["english_description"] = checked_refine
            result["original_english_description"] = checked_original
            result["pixiv_tags"] = checked_pixiv_tags
        return result
    except Exception as e:
        _log_step_diag(f"Step 3 服装搭配检查时发生错误: {e}", log_callback)
        if status_callback:
            status_callback("timeout" if _is_timeout_error(e) else "error")
        return None


def step_4_remove_photo_style(final_json_data, client, model_name, timeout_seconds=120, status_callback=None, log_callback=None, cancel_check=None):
    fallback_data = dict(final_json_data or {})
    english_description = str(fallback_data.get("english_description") or "").strip()
    original_english_description = str(fallback_data.get("original_english_description") or "").strip()
    short_description = str(fallback_data.get("short_description") or "").strip()
    booru_tags = fallback_data.get("booru-tags", [])
    japanese_title = str(fallback_data.get("japanese_title") or "").strip()
    chinese_title = str(fallback_data.get("chinese_title") or "").strip()
    pixiv_tags = fallback_data.get("pixiv_tags", [])
    aspect_ratio = str(fallback_data.get("aspect_ratio") or "").strip()
    age_limit = str(fallback_data.get(AGE_LIMIT_FIELD) or "").strip()

    prompt_payload = {
        "english_description": english_description,
        "original_english_description": original_english_description,
        "short_description": short_description,
        "booru-tags": booru_tags,
        "japanese_title": japanese_title,
        "chinese_title": chinese_title,
        "pixiv_tags": pixiv_tags,
        "aspect_ratio": aspect_ratio,
        AGE_LIMIT_FIELD: age_limit,
        AGE_LIMIT_EVIDENCE_FIELD: fallback_data.get(AGE_LIMIT_EVIDENCE_FIELD, []),
    }
    user_prompt = render_prompt_file(
        REMOVE_PHOTO_STYLE_PROMPT_FILE,
        {
            "input_json": json.dumps(prompt_payload, ensure_ascii=False, indent=2),
        }
    ).strip()

    try:
        system_prompt = _load_system_prompt()
        response = call_with_retry(
            lambda: client.chat.completions.create(
                model=model_name,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_completion_tokens=8192,
                timeout=timeout_seconds
            ),
            settings=load_retry_settings(),
            step_label="Step 4 去除照片风格请求",
            log_callback=log_callback,
            cancel_check=cancel_check,
        )
        parsed = _safe_json_from_response(response, log_callback=log_callback, step_label="Step 4")

        result = dict(fallback_data)
        result["english_description_before_remove_photo"] = english_description
        result["original_english_description_before_remove_photo"] = original_english_description
        result["short_description_before_remove_photo"] = short_description
        result["booru_tags_before_remove_photo"] = list(booru_tags)
        result["pixiv_tags_before_remove_photo"] = list(pixiv_tags)

        new_desc = str(parsed.get("english_description") or english_description).strip()
        new_orig_desc = str(parsed.get("original_english_description") or original_english_description).strip()
        new_short = str(parsed.get("short_description") or short_description).strip()
        new_booru = parsed.get("booru-tags")
        if not isinstance(new_booru, list):
            new_booru = booru_tags
        new_pixiv_tags = parsed.get("pixiv_tags")
        if not isinstance(new_pixiv_tags, list):
            new_pixiv_tags = pixiv_tags

        result["english_description"] = new_desc
        result["original_english_description"] = new_orig_desc
        result["short_description"] = new_short
        result["booru-tags"] = new_booru
        result["pixiv_tags"] = new_pixiv_tags

        return result
    except Exception as e:
        _log_step_diag(f"Step 4 去除照片风格时发生错误: {e}", log_callback)
        if status_callback:
            status_callback("timeout" if _is_timeout_error(e) else "error")
        return None


def step_5_recompute_pixiv_tags(final_json_data, client, model_name, timeout_seconds=120, status_callback=None, log_callback=None, cancel_check=None):
    """Step 5: 基于最终英文描述重新计算 pixiv_tags，确保标签准确反映图片中实际出现的视觉内容。

    当启用了服装搭配检查或去除照片风格等优化选项后，描述与标签可能产生漂移，
    本步骤以最终描述为唯一依据重新生成 pixiv_tags，纠正标签与描述/图片不符的问题。
    """
    fallback_data = dict(final_json_data or {})
    english_description = str(fallback_data.get("english_description") or "").strip()
    short_description = str(fallback_data.get("short_description") or "").strip()
    booru_tags = fallback_data.get("booru-tags", [])
    pixiv_tags = fallback_data.get("pixiv_tags", [])
    if not english_description and not short_description:
        return fallback_data

    prompt_payload = {
        "english_description": english_description,
        "short_description": short_description,
        "booru-tags": booru_tags,
        "pixiv_tags": pixiv_tags,
    }
    user_prompt = render_prompt_file(
        RECOMPUTE_PIXIV_TAGS_PROMPT_FILE,
        {
            "input_json": json.dumps(prompt_payload, ensure_ascii=False, indent=2),
        }
    ).strip()

    try:
        system_prompt = _load_system_prompt()
        response = call_with_retry(
            lambda: client.chat.completions.create(
                model=model_name,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_completion_tokens=8192,
                timeout=timeout_seconds
            ),
            settings=load_retry_settings(),
            step_label="Step 5 重算 pixiv_tags 请求",
            log_callback=log_callback,
            cancel_check=cancel_check,
        )
        parsed = _safe_json_from_response(response, log_callback=log_callback, step_label="Step 5")

        result = dict(fallback_data)
        result["pixiv_tags_before_recompute"] = list(pixiv_tags)

        new_pixiv_tags = parsed.get("pixiv_tags")
        if not isinstance(new_pixiv_tags, list):
            new_pixiv_tags = pixiv_tags
        new_pixiv_tags = [str(tag).strip() for tag in new_pixiv_tags if str(tag).strip()]

        result["pixiv_tags"] = new_pixiv_tags
        result["pixiv_tags_recompute_reason"] = str(parsed.get("reason") or "").strip()
        return result
    except Exception as e:
        _log_step_diag(f"Step 5 重新计算 pixiv_tags 时发生错误: {e}", log_callback)
        if status_callback:
            status_callback("timeout" if _is_timeout_error(e) else "error")
        return None


def _abs_existing(path):
    """把配置/产物里的相对路径（相对项目根）解析成存在的绝对路径；不存在返回空串。"""
    text = str(path or "").strip()
    if not text:
        return ""
    candidates = [text]
    if not os.path.isabs(text):
        candidates.insert(0, os.path.join(BASE_DIR, text))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return ""


def build_first_image_audit_callback(prompt_context, analysis_json_path, style_ref_path,
                                     style_name="", wardrobe=None, styles=None, log_callback=None,
                                     timeout=None):
    """做出图线程用的审计回调：一张候选图 → 审计结论 dict。

    - 审计图：候选图 → 画风参考图（若有）→ 源图（若有，仅文件输入才有路径）；
    - 内容规格直接用分析产物里的 `gpt_image_prompt`（与 gpt 通道同源、比短锚完整），
      短锚在参考优先模式下才是实际生图内容，所以两个都带上；
    - 画风参考图的**具名内容禁区**优先取画风条目的 `reference_content_exclusions`，
      没配时用 `utils.first_image_audit.DEFAULT_FORBIDDEN_ITEMS`；
    - 服装（wardrobe）存在时把服装正文一起放进内容规格：它是本次授权的目标设计。
    """
    log = log_callback or (lambda message: None)
    json_path = _abs_existing(analysis_json_path)
    style_ref = _abs_existing(style_ref_path)
    source_image = _abs_existing((prompt_context or {}).get("source_image_path"))
    forbidden = []
    try:
        from utils.styles import reference_content_items
        style_map = styles
        if style_map is None:
            with open(os.path.join(BASE_DIR, "conf", "config-styles.json"), encoding="utf-8") as handle:
                style_map = json.load(handle) or {}
        forbidden = reference_content_items(style_map, style_name)
    except Exception:  # noqa: BLE001 - 画风条目读不到时用默认禁区，不阻断审计
        forbidden = []

    def _audit(candidate_path, prompt_used, round_index):
        from utils.first_image_audit import audit_first_image, resolve_audit_content
        result = {}
        if json_path:
            try:
                with open(json_path, encoding="utf-8") as handle:
                    result = json.load(handle) or {}
            except (OSError, json.JSONDecodeError) as exc:
                log(f"⚠️ 审计读不到分析产物（{exc}），改用本次提示词作为内容规格。")
        content = str(prompt_used or "").strip()
        full = resolve_audit_content(result, tier="full")
        if full and full not in content:
            content = content + "\n\n" + full
        if not content:
            content = resolve_audit_content(result, tier="short") or str(prompt_used or "")
        wardrobe_text = ""
        if wardrobe:
            try:
                from utils.wardrobe import wardrobe_prompt
                wardrobe_text = wardrobe_prompt(wardrobe)
            except Exception:  # noqa: BLE001
                wardrobe_text = ""
        if wardrobe_text:
            content = content + "\n\nAUTHORIZED WARDROBE TARGET:\n" + wardrobe_text
        log(f"🔍 首图审计（第 {round_index} 张）：内容规格 {len(content)} 字符，"
            f"{'带画风样本' if style_ref else '无画风样本'}，{'带源图' if source_image else '无源图'}，"
            f"禁区 {len(forbidden)} 条")
        try:
            kwargs = {"content": content, "style_ref_path": style_ref,
                      "source_image_path": source_image, "forbidden": forbidden}
            if timeout:
                kwargs["timeout"] = int(timeout)
            return audit_first_image(candidate_path, result, **kwargs)
        except Exception as exc:  # noqa: BLE001 - 审计失败由上层折成「结论无效」
            log(f"⚠️ 首图审计调用失败：{type(exc).__name__}: {exc}")
            raise

    return _audit if (json_path or style_ref) else None


def first_image_audit_settings(config_path: str = "") -> dict:
    """「审计 + 重画」设置：`conf/config.json` 缺键时默认开启、上限 2 张。"""
    from utils.first_image_audit import audit_settings
    path = config_path or os.path.join(BASE_DIR, "conf", "config.json")
    try:
        with open(path, encoding="utf-8") as handle:
            return audit_settings(json.load(handle) or {})
    except (OSError, json.JSONDecodeError):
        return audit_settings({})


def resolve_first_image_audit_timeout(base_timeout_seconds, audit_settings=None) -> int:
    """单次首图审计的秒数上限。

    一次性视觉审计（生成图 + 画风样本 + 源图）实测经常 60–180 秒，2026-10-07 的
    `ReadTimeout: read timeout=180` 就是卡在这个上限上。默认给 180 秒；用户在配置里
    写了 `gemini_audit_timeout_seconds` 就听用户的；最后夹在 [60, 600] 之间。
    """
    configured = (audit_settings or {}).get("timeout_seconds")
    try:
        value = int(configured) if configured else 0
    except (TypeError, ValueError):
        value = 0
    if value <= 0:
        try:
            value = max(180, int(base_timeout_seconds or 0))
        except (TypeError, ValueError):
            value = 180
    return max(60, min(600, value))


def build_publish_name(task_hash, marker, extension):
    """发布文件名：`<task hash>_<时间>-<标记><后缀>`。

    hash 必须在第一个下划线字段（`publish_server.py` 靠它关联投稿 JSON），
    标记 `-aN` 保留这张图是第几次尝试，便于和审计记录对账。

    **后缀只是初值、不是承诺**：aigc2d 的 Gemini 网关会自己决定回 PNG 还是 JPEG，
    真正落盘的后缀由 `utils.first_image_audit.promote_candidate` 按 magic bytes 纠正
    （详见 `utils.image_identity`）。
    """
    ext = str(extension or "").strip() or ".png"
    if not ext.startswith("."):
        ext = "." + ext
    stamp = datetime.datetime.now().strftime("%H%M%S")
    token = os.urandom(3).hex()
    return f"{str(task_hash or 'first')}_{stamp}-{str(marker or 'first')}-{token}{ext}"


def first_image_publish_target(prompt_context, task_hash):
    """Gemini 直出（含重画）的落盘目录与发布文件名。

    - 目录 = 分析产物所在目录（`data/<日期>/`），拿不到时退回当天的 `data/<日期>/`；
    - 开启 `IMAGE_MAKER_TEST_OUTPUT` 时走 `resolve_output_target` 改道测试目录，不污染真实产出；
    - 多张候选由 `utils.first_image_audit.generate_with_audit` 逐张加 `-aN` 标记，见 `build_publish_name`。
    """
    from utils.output_isolation import resolve_output_target
    analysis_json_path = str((prompt_context or {}).get("analysis_json_path") or "").strip()
    directory = os.path.dirname(os.path.abspath(analysis_json_path)) if analysis_json_path \
        else os.path.join("data", datetime.datetime.now().strftime("%Y%m%d"))
    directory, _base = resolve_output_target(directory, "first-image")
    return directory, build_publish_name(task_hash, "first", ".png")


def analysis_queue_row_text(widget, record):
    """分析队列一行文本（模块级：`_refresh_history_item` 会被单独绑到替身上跑）。

    - 第二行 = [状态] 线程#N / 任务号 + 提交时间；
    - 第三行 = 标题 / 画风 / 来源；
    - 第四行 = Gemini 重试过才有：「🔁 已发起重试…」+ 任务 ID（用户 2026-10-06 要求）。
    """
    record = record if isinstance(record, dict) else {}
    status_fn = getattr(widget, "_refresh_history_status_text", None)
    status_text = status_fn(record) if callable(status_fn) else str(record.get("status_text") or "-")
    title = str(record.get("title") or "未命名")
    submit_time_text = record.get("submit_time_text", "-")
    source_desc = str(record.get("source_desc") or "-")
    generated_styles = list(dict.fromkeys(record.get("generation_styles") or []))
    gen_style_note = f" | 生图画风：{'、'.join(generated_styles)}" if generated_styles else ""
    task_hash = str(record.get("task_hash") or "--------")
    text = (
        f"[{status_text}] 线程#{record.get('thread_no', '?')} / {task_hash}  {submit_time_text}\n"
        f"{title} | 画风：{record.get('style_name') or '-'}{gen_style_note} | {source_desc}"
    )
    note = str(record.get("gemini_retry_note") or build_gemini_retry_note(record)).strip()
    if note:
        text += f"\n{note} ｜ 任务 ID {task_hash}"
    warning = str(record.get("pipeline_warning") or "").strip()
    if warning:
        text += f"\n⚠️ {warning}"
    return text


class WorkerThread(QThread):
    log_signal = pyqtSignal(str)
    finish_signal = pyqtSignal(dict)

    def __init__(self, image_source, api_key, base_url, model_name, enable_refine=True, booru_tag_limit=30, extra_llm_prompt="", timeout_seconds=120, enable_outfit_check=False, outfit_style_override="", remove_photo_style=False, use_fallback=None, gpt_prompts=True, atmosphere=None, secondary_config=None):
        super().__init__()
        self.image_source = image_source
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name
        self.enable_refine = bool(enable_refine)
        from utils.analysis_secondary import secondary_text_config
        try:
            self.secondary_config = dict(secondary_config) if secondary_config is not None else secondary_text_config()
        except (OSError, ValueError):
            self.secondary_config = {}
        self.booru_tag_limit = int(booru_tag_limit) if str(booru_tag_limit).strip().isdigit() else 30
        if self.booru_tag_limit <= 0:
            self.booru_tag_limit = 30
        self.extra_llm_prompt = str(extra_llm_prompt or "").strip()
        self.timeout_seconds = int(timeout_seconds) if str(timeout_seconds).strip().isdigit() else 120
        if self.timeout_seconds <= 0:
            self.timeout_seconds = 120
        self.enable_outfit_check = bool(enable_outfit_check)
        self.outfit_style_override = str(outfit_style_override or "").strip()
        self.remove_photo_style = bool(remove_photo_style)
        # 「备用分析端点」开关：None = 跟配置走（默认开）；False = 本次分析不切备用。
        # 之所以做成运行期参数：一次分析的整条链路要按同一次勾选状态走，
        # 不能在跑到一半时被配置改动翻掉。
        self.use_fallback = None if use_fallback is None else bool(use_fallback)
        # gpt-image 专用短提示词字段（`gpt_image_prompt` / `gpt_image_prompt_short`）只服务于
        # **gpt-image 通道**，每档各要一次文本模型调用。只出 Gemini 图的任务（分析后不自动生图，
        # 或生图通道单选 Gemini）根本不会用到这两个字段，跑它们等于白花两次调用与等待时间 ——
        # 由界面按「本次任务会不会真的用上」传进来（见 `_compute_gpt_prompts_for_task`）。
        self.gpt_prompts = bool(gpt_prompts)
        from utils.refine_atmosphere import freeze
        self.atmosphere = freeze(atmosphere)
        self.last_status = "idle"
        self.last_error = ""
        # 右键「重跑并生图」时由界面指定本次分析完成后要生成的提示词类型（original / refined）
        self.meta_force_gen_targets = []
        self._force_cancel_requested = False

    def request_cancel(self, force=False):
        self._force_cancel_requested = bool(force)
        self.requestInterruption()

    def run(self):
        self.last_status = "running"
        self.last_error = ""

        def step_log(message):
            """步骤级日志：进 GUI 面板，同时记录最近一条失败原因供最终汇总使用。"""
            text = str(message)
            if _looks_like_step_failure(text):
                self.last_error = text
            self.log_signal.emit(text)

        if self.isInterruptionRequested():
            self.last_status = "cancelled"
            self.log_signal.emit("任务在开始前已被取消。")
            self.finish_signal.emit({})
            return
        try:
            from utils.net_proxy import describe_current as _proxy_desc, openai_http_kwargs
            self.log_signal.emit(f"网络：{_proxy_desc()}")
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                **openai_http_kwargs(),
            )
        except Exception as e:
            self.last_status = "error"
            self.log_signal.emit(f"初始化 API 客户端失败: {e}")
            self.finish_signal.emit({})
            return

        self.log_signal.emit(f"请求超时设置: {self.timeout_seconds} 秒")
        self.log_signal.emit(f"正在执行本地 booru tagger 分析（tag 上限: {self.booru_tag_limit}）...")
        local_booru_tags = predict_local_booru_tags(self.image_source, booru_tag_limit=self.booru_tag_limit, log_callback=self.log_signal.emit)
        if self.isInterruptionRequested():
            self.last_status = "cancelled"
            self.log_signal.emit("任务已取消（已停止后续分析步骤）。")
            self.finish_signal.emit({})
            return
        if local_booru_tags:
            preview_tags = ", ".join(local_booru_tags[:10])
            self.log_signal.emit(f"本地 booru tagger 候选标签预览（前 10 个）: {preview_tags}")
        else:
            self.log_signal.emit("本地 booru tagger 候选标签为空，将仅使用大模型继续分析")

        # 基于本地 booru 标签匹配 Pixiv 日文标签候选（复用已计算的 booru 标签，避免重复 WD14 推理）
        self.log_signal.emit("正在匹配本地 Pixiv 标签候选...")
        pixiv_candidates = get_local_pixiv_tag_candidates(
            local_booru_tags,
            log_callback=self.log_signal.emit
        )
        if pixiv_candidates:
            self.log_signal.emit(f"本地 Pixiv 标签候选 ({len(pixiv_candidates)} 个): {', '.join(pixiv_candidates)}")
        else:
            self.log_signal.emit("本地 Pixiv 标签候选为空")
        if self.isInterruptionRequested():
            self.last_status = "cancelled"
            self.log_signal.emit("任务已取消（已停止后续分析步骤）。")
            self.finish_signal.emit({})
            return

        if self.extra_llm_prompt:
            self.log_signal.emit("已启用附加 prompts，LLM 请求将追加重点关注要求")
        self._log_fallback_plan(step_log)
        self.log_signal.emit(f"正在使用模型 [{self.model_name}] 开始 Step 1: 读取并压缩图片，发送 Vision 请求...")
        stage_status = {"value": "ok"}
        initial_result = step_1_analyze_image(
            self.image_source,
            client,
            self.model_name,
            log_callback=step_log,
            booru_tag_limit=self.booru_tag_limit,
            local_booru_tags=local_booru_tags,
            pixiv_candidates=pixiv_candidates,
            extra_llm_prompt=self.extra_llm_prompt,
            timeout_seconds=self.timeout_seconds,
            status_callback=lambda status: stage_status.update({"value": status}),
            cancel_check=self.isInterruptionRequested,
            use_fallback=self.use_fallback,
        )
        
        if initial_result:
            # 方式1：只有 Step 1 基于原图视觉分析得到的结果才是“原图真实内容”的标签来源；
            # 精修/重算阶段会按目标审美改写描述（例如注入蕾丝宝石手套），因此最终标签一律以这里为准。
            original_pixiv_tags = list(initial_result.get("pixiv_tags", []) or [])
            original_booru_tags = list(initial_result.get("booru-tags", []) or [])
            self.log_signal.emit("Step 1 完成。初步结果已获取。")
            if self.enable_refine:
                if self.isInterruptionRequested():
                    self.last_status = "cancelled"
                    self.log_signal.emit("任务已取消（Step 2 未执行）。")
                    self.finish_signal.emit({})
                    return
                self.log_signal.emit("正在开始 Step 2: 使用 DeepSeek 次级文本通道转换生成描述（保留 Step 1 原始事实）...")
                stage_status["value"] = "ok"
                try:
                    from utils.analysis_secondary import create_secondary_text_client
                    secondary_client, secondary_model = create_secondary_text_client(
                        self.secondary_config, client_factory=OpenAI, timeout_seconds=self.timeout_seconds)
                except Exception as exc:
                    self.last_status = "error"
                    self.last_error = str(exc)
                    self.log_signal.emit(f"Step 2 次级文本通道不可用：{exc}")
                    self.finish_signal.emit({})
                    return
                self.log_signal.emit(f"Step 2 次级文本模型：{secondary_model}")
                final_result = step_2_refine_description(
                    initial_result,
                    secondary_client,
                    secondary_model,
                    booru_tag_limit=self.booru_tag_limit,
                    extra_llm_prompt=self.extra_llm_prompt,
                    atmosphere=self.atmosphere,
                    timeout_seconds=self.timeout_seconds,
                    status_callback=lambda status: stage_status.update({"value": status}),
                    log_callback=step_log,
                    cancel_check=self.isInterruptionRequested
                )
                if final_result:
                    final_result["aspect_ratio"] = calculate_closest_aspect_ratio(self.image_source)
                    initial_tags = original_pixiv_tags
                    refined_tags = final_result.get("pixiv_tags", [])
                    final_result["pixiv_tags_first"] = initial_tags
                    final_result["pixiv_tags_second"] = refined_tags
                    # 方式1：最终 pixiv_tags 以原图为准；refine 按目标审美改写后的标签仅保留在 pixiv_tags_second 供对比，
                    # 不再用它覆盖分析结果（否则会出现原图没有手套却标上“レース手袋”的问题）。
                    final_result["pixiv_tags"] = initial_tags if initial_tags else refined_tags
                    if original_booru_tags:
                        final_result["booru-tags"] = original_booru_tags
                    if local_booru_tags:
                        final_result["booru_tags_local_candidate"] = normalize_booru_tags(local_booru_tags, limit=self.booru_tag_limit, output_style="space")
                else:
                    if self.isInterruptionRequested() or self._force_cancel_requested:
                        self.last_status = "cancelled"
                        self.log_signal.emit("任务已取消（Step 2 未完成）。")
                        self.finish_signal.emit({})
                        return
                    self.last_status = (stage_status["value"]
                                        if stage_status.get("value") in ("timeout", "refused") else "error")
                    self.log_signal.emit(
                        f"Step 2 执行失败（{self.last_status}），后续步骤已终止；原因见上方 Step 2 诊断信息。"
                    )
            else:
                self.log_signal.emit("已跳过 Step 2 refine。")
                final_result = dict(initial_result)
                final_result["original_english_description"] = initial_result.get("english_description", "")
                final_result["english_description"] = ""
                final_result["aspect_ratio"] = calculate_closest_aspect_ratio(self.image_source)
                final_result["pixiv_tags_first"] = initial_result.get("pixiv_tags", [])
                final_result["pixiv_tags_second"] = []
                if local_booru_tags:
                    final_result["booru_tags_local_candidate"] = normalize_booru_tags(local_booru_tags, limit=self.booru_tag_limit, output_style="space")
            if final_result and self.enable_outfit_check:
                if self.isInterruptionRequested():
                    self.last_status = "cancelled"
                    self.log_signal.emit("任务已取消（服装搭配检查未执行）。")
                    self.finish_signal.emit({})
                    return
                if self.outfit_style_override:
                    self.log_signal.emit(f"Step 3 已启用服装风格覆盖目标: {self.outfit_style_override}")
                self.log_signal.emit("正在开始 Step 3: 检查人物服装搭配是否协调，并按需修订 prompts...")
                outfit_stage_status = {"value": "ok"}
                outfit_checked_result = step_3_check_outfit_consistency(
                    final_result,
                    client,
                    self.model_name,
                    timeout_seconds=self.timeout_seconds,
                    outfit_style_override=self.outfit_style_override,
                    status_callback=lambda status: outfit_stage_status.update({"value": status}),
                    log_callback=step_log,
                    cancel_check=self.isInterruptionRequested
                )
                if outfit_checked_result:
                    if outfit_checked_result.get("outfit_check_modified"):
                        self.log_signal.emit("Step 3 完成。已检测到人物并修订 prompts 中的服装搭配。")
                    else:
                        if outfit_checked_result.get("outfit_check_has_person"):
                            self.log_signal.emit("Step 3 完成。存在人物，但当前服装搭配无需修订。")
                        else:
                            self.log_signal.emit("Step 3 完成。未检测到人物，prompts 保持不变。")
                    final_result = outfit_checked_result
                else:
                    if self.isInterruptionRequested() or self._force_cancel_requested:
                        self.last_status = "cancelled"
                        self.log_signal.emit("任务已取消（服装搭配检查未完成）。")
                        self.finish_signal.emit({})
                        return
                    self.log_signal.emit("Step 3 执行失败，已保留 Step 2 的 prompts 结果。")
            if final_result and self.remove_photo_style:
                if self.isInterruptionRequested():
                    self.last_status = "cancelled"
                    self.log_signal.emit("任务已取消（去除照片风格未执行）。")
                    self.finish_signal.emit({})
                    return
                self.log_signal.emit("正在开始 Step 4: 去除照片风格相关提示词...")
                photo_style_stage_status = {"value": "ok"}
                photo_style_result = step_4_remove_photo_style(
                    final_result,
                    client,
                    self.model_name,
                    timeout_seconds=self.timeout_seconds,
                    status_callback=lambda status: photo_style_stage_status.update({"value": status}),
                    log_callback=step_log,
                    cancel_check=self.isInterruptionRequested
                )
                if photo_style_result:
                    self.log_signal.emit("Step 4 完成。已移除照片风格相关提示词。")
                    final_result = photo_style_result
                else:
                    if self.isInterruptionRequested() or self._force_cancel_requested:
                        self.last_status = "cancelled"
                        self.log_signal.emit("任务已取消（去除照片风格未完成）。")
                        self.finish_signal.emit({})
                        return
                    self.log_signal.emit("Step 4 执行失败，已保留之前的 prompts 结果。")
            # Step 5: 当启用了任一优化选项（服装搭配检查 / 去除照片风格）时，
            # 基于最终描述重新计算 pixiv_tags，纠正多阶段修改导致的标签漂移
            if final_result and (self.enable_outfit_check or self.remove_photo_style):
                if self.isInterruptionRequested():
                    self.last_status = "cancelled"
                    self.log_signal.emit("任务已取消（pixiv_tags 重新计算未执行）。")
                    self.finish_signal.emit({})
                    return
                self.log_signal.emit("正在开始 Step 5: 基于最终描述重新计算 pixiv_tags...")
                recompute_stage_status = {"value": "ok"}
                recomputed_result = step_5_recompute_pixiv_tags(
                    final_result,
                    client,
                    self.model_name,
                    timeout_seconds=self.timeout_seconds,
                    status_callback=lambda status: recompute_stage_status.update({"value": status}),
                    log_callback=step_log,
                    cancel_check=self.isInterruptionRequested
                )
                if recomputed_result:
                    self.log_signal.emit("Step 5 完成。pixiv_tags 已根据最终描述重新计算。")
                    final_result = recomputed_result
                else:
                    if self.isInterruptionRequested() or self._force_cancel_requested:
                        self.last_status = "cancelled"
                        self.log_signal.emit("任务已取消（pixiv_tags 重算未完成）。")
                        self.finish_signal.emit({})
                        return
                    self.log_signal.emit("Step 5 执行失败，已保留之前的 pixiv_tags 结果。")
            # 方式1：无论之后是否启用服装搭配检查 / 去除照片风格 / 重算 pixiv_tags，
            # 最终标签一律以原图（Step 1）为准，避免这些阶段基于“被注入目标审美后的描述”
            # 重新生成的标签（如蕾丝宝石手套）污染分析结果。
            if final_result:
                if not final_result.get("pixiv_tags_second"):
                    derived_tags = final_result.get("pixiv_tags", []) or []
                    if derived_tags and derived_tags != original_pixiv_tags:
                        final_result["pixiv_tags_second"] = derived_tags
                if not final_result.get("pixiv_tags_first"):
                    final_result["pixiv_tags_first"] = original_pixiv_tags
                if original_pixiv_tags:
                    final_result["pixiv_tags"] = original_pixiv_tags
                if original_booru_tags:
                    final_result["booru-tags"] = original_booru_tags
                from utils.refine_atmosphere import apply_result
                if self.enable_refine:
                    apply_result(final_result, self.atmosphere)
                # gpt-image 通道专用短提示词：单独字段，与 Gemini 用的长 prompts 分开（不混用）。
                # 两档：full（≤1400，内容优先）与 short（≤500，要挂画风参考图时用）。
                # 只出 Gemini 图的任务用不到这两个字段，整段跳过（每档各一次文本模型调用）。
                if not getattr(self, "gpt_prompts", True):
                    self.log_signal.emit(
                        "已跳过 gpt-image 专用短提示词（本次任务无需生成这两个字段）。")
                else:
                    try:
                        from utils.analysis_gpt_prompt import (FIELD_KEY, FIELD_MAX_CHARS, SHORT_FIELD_KEY,
                                                               SHORT_FIELD_MAX_CHARS, build_gpt_image_prompt)
                        desc = str(final_result.get("factual_english_description") or final_result.get("english_description") or "").strip()
                        source_ratio = str(final_result.get("aspect_ratio") or "").strip()
                        if desc:
                            text_cfg = {"base_url": self.base_url, "api_key": self.api_key, "model": self.model_name}
                            self.log_signal.emit("正在生成 gpt-image 专用短提示词（完整档 / 短锚档）...")
                            field = build_gpt_image_prompt(desc, text_cfg=text_cfg, max_chars=FIELD_MAX_CHARS,
                                                           tier="full", log_callback=self.log_signal.emit,
                                                           aspect_ratio=source_ratio)
                            if field:
                                final_result[FIELD_KEY] = field
                                self.log_signal.emit(f"gpt-image 完整档 {len(field)} 字符")
                            short_field = build_gpt_image_prompt(desc, text_cfg=text_cfg,
                                                                 max_chars=SHORT_FIELD_MAX_CHARS, tier="short",
                                                                 log_callback=self.log_signal.emit,
                                                                 aspect_ratio=source_ratio)
                            if short_field:
                                final_result[SHORT_FIELD_KEY] = short_field
                                self.log_signal.emit(f"gpt-image 短锚档 {len(short_field)} 字符")
                    except Exception as exc:  # noqa: BLE001 - 附加步骤失败不影响分析结果
                        self.log_signal.emit(f"gpt-image 短提示词生成失败，已跳过: {type(exc).__name__}: {exc}")
                self.last_status = "success"
            if final_result and self.enable_refine:
                apply_result(final_result, self.atmosphere, fields=("gpt_image_prompt", "gpt_image_prompt_short"))
            self.finish_signal.emit(final_result if final_result else {})
        else:
            if self.isInterruptionRequested() or self._force_cancel_requested:
                self.last_status = "cancelled"
            elif stage_status.get("value") in ("timeout", "refused"):
                self.last_status = str(stage_status.get("value"))
            else:
                self.last_status = "error"
            self.log_signal.emit("Step 1 失败，流程终止。")
            self.finish_signal.emit({})

    def _log_fallback_plan(self, log_callback):
        """开跑前把「有没有备用方案、什么条件下切」写进日志。

        这一段是给用户排障用的：分析失败时最常见的问题是「备用方案其实没配齐」
        （少了 key 或 model），只看到一句「被拒绝」会以为是没生效。这里先说清楚。
        """
        if self.use_fallback is False:
            log_callback("备用分析端点：本次分析已手动关闭（配置页勾选框未勾选）。")
            return
        try:
            cfg = load_fallback_config()
        except Exception as exc:  # noqa: BLE001 - 读配置失败不该拖垮分析
            log_callback(f"备用分析端点：配置读取失败，已跳过（{type(exc).__name__}: {exc}）")
            return
        if not cfg.enabled:
            log_callback(
                "备用分析端点：未启用。第一选择被拒时不会自动切换"
                "（在「设置 → 文本分析 API」页勾选『备用方案』并填好端点/模型/Key）。"
            )
            return
        missing = cfg.missing()
        if missing:
            log_callback(f"备用分析端点：配置不完整，已跳过（缺少 {', '.join(missing)}）。")
            return
        swapped_from = str(cfg.extra.get("model_swapped_from") or "").strip()
        if swapped_from:
            log_callback(f"备用分析端点：{swapped_from} 已知不读图，已自动改用 {cfg.model}。")
        log_callback(f"备用分析端点已就绪：{cfg.describe()}")

class ImageGenWorkerThread(QThread):
    log_signal = pyqtSignal(str)
    finish_signal = pyqtSignal(list)

    def __init__(self, prompt, model_name, aspect_ratio, instructions, api_type=None, resolution=None, image_paths=None, verbose_debug=False, file_prefix=None, post_instructions=None, audit_retry=False, audit_callback=None, audit_max_attempts=2, audit_timeout=None, publish_dir="", publish_name="", face_quality_boost=True):
        super().__init__()
        self.prompt = prompt
        self.model_name = model_name
        self.aspect_ratio = aspect_ratio
        self.instructions = instructions
        self.post_instructions = post_instructions or ""
        self.face_quality_boost = bool(face_quality_boost)
        self.api_type = api_type
        self.resolution = resolution
        self.image_paths = list(image_paths or [])
        self.verbose_debug = bool(verbose_debug)
        self.file_prefix = str(file_prefix or "").strip()
        self.last_status = "idle"
        # 「审计 + 重画」：只对 Gemini 直出生效（gpt 通道有自己的身份/人体/终审门禁）。
        # 回调由 GUI 注入（`audit_callback(candidate, prompt, round) -> dict`），线程本身不建客户端。
        self.audit_retry = bool(audit_retry)
        self.audit_callback = audit_callback if callable(audit_callback) else None
        # 没接审计回调时上限必须回到 1：否则这条"只出一次图"的路径会被误当成还有重画额度
        self.audit_max_attempts = max(1, int(audit_max_attempts or 1)) if self.audit_callback else 1
        self.publish_dir = str(publish_dir or "")
        self.publish_name = str(publish_name or "")
        # 单次审计的秒数上限：既传给审计请求，也用来给 `generate_with_audit` 估"还够不够再跑一轮"
        self.audit_timeout = max(60, int(audit_timeout)) if audit_timeout else 0
        # 剩余时间预算（GUI 的生图倒计时）：由 GUI 在启动时喂进来，让审计层自己判断
        # 「还够不够再跑一轮审计+重画」，而不是被倒计时从审计中途掐掉（2026-10-07 用户反馈）
        self.audit_retry_budget = None
        self.audit_summary = {}
        self.last_attempt_files = []
        # 本次跑过的重试：[(kind, 第几次)] —— GUI 在收尾时据此往队列任务上补「已发起重试」
        self.retry_events = []

    def request_cancel(self):
        self.requestInterruption()

    def _log(self, message):
        self.log_signal.emit(message)

    def _message(self, message):
        """唯一出口：队列靠这里认「Gemini 又发起了一次尝试」（网络重试 / 审计重画）。"""
        text = str(message if message is not None else "")
        self.retry_events = getattr(self, "retry_events", [])
        detected = detect_gemini_retry(text)
        if detected:
            self.retry_events.append((detected[0], detected[1]))
        self.log_signal.emit(text)

    def _call_generator(self, prompt):
        """出一次图，返回落盘文件列表（Gemini 通道两种 api_type 共用）。"""
        if self.api_type == "aigc2d":
            result = generate_image_aigc2d(
                prompt=prompt,
                image_paths=self.image_paths,
                model=self.model_name,
                aspect_ratio=self.aspect_ratio,
                instructions=self.instructions,
                api_type=self.api_type,
                resolution=self.resolution,
                file_prefix=self.file_prefix,
                return_metadata=self.verbose_debug,
                cancel_check=lambda: self.isInterruptionRequested(),
                post_instructions=self.post_instructions,
                face_quality_boost=self.face_quality_boost,
            )
        elif is_minimax_h3_api(self.api_type):
            result = generate_image_minimax_h3(
                prompt=prompt,
                image_paths=self.image_paths,
                model=self.model_name,
                aspect_ratio=self.aspect_ratio,
                instructions=self.instructions,
                api_type=self.api_type,
                resolution=self.resolution,
                file_prefix=self.file_prefix,
                return_metadata=self.verbose_debug,
                cancel_check=lambda: self.isInterruptionRequested(),
                post_instructions=self.post_instructions,
            )
        else:
            result = generate_image_whatai(
                prompt=prompt,
                image_paths=self.image_paths,
                model=self.model_name,
                aspect_ratio=self.aspect_ratio,
                instructions=self.instructions,
                api_type=self.api_type,
                resolution=self.resolution,
                file_prefix=self.file_prefix,
                return_metadata=self.verbose_debug,
                cancel_check=lambda: self.isInterruptionRequested(),
                post_instructions=self.post_instructions
            )
        if isinstance(result, dict):
            return list(result.get("saved_files", []) or []), result
        return list(result or []), (result if isinstance(result, dict) else None)

    def _run_with_audit(self):
        """Gemini 直出 + 审计 + 重画；返回最终要交付的文件列表（首图只有一张）。

        每张候选都落在发布目录里，文件名带 `-aN` 标记（第几次尝试）；被审计打回的候选**保留**，
        最终选中的那张**改名**成不带 `-aN` 的发布名（2026-10-07 起不再复制，免得同目录里留一份
        字节完全相同的副本；用户原话「选中即 move 到发布名，留着完全一样的没有意义」），
        队列与发布器仍按 hash 认它。
        """
        from utils.first_image_audit import generate_with_audit
        self._log(f"🔁 已启用「首图审计 + 重画」：最多出 {self.audit_max_attempts} 张，"
                  f"审计不通过就带着失败原因重画。")

        def _generate(prompt, round_index):
            if not (self.publish_dir and self.publish_name):
                files, _meta = self._call_generator(prompt)
                self.last_attempt_files.append((round_index, prompt, list(files)))
                return files
            stem, ext = os.path.splitext(self.publish_name)
            name = f"{stem}-a{round_index}{ext or '.png'}"
            kwargs = {
                "prompt": prompt, "image_paths": self.image_paths, "model": self.model_name,
                "aspect_ratio": self.aspect_ratio, "instructions": self.instructions,
                "api_type": self.api_type, "resolution": self.resolution,
                "file_prefix": os.path.splitext(name)[0], "return_metadata": self.verbose_debug,
                "cancel_check": lambda: self.isInterruptionRequested(),
                "post_instructions": self.post_instructions,
                "save_sub_dir": os.path.abspath(self.publish_dir),
            }
            if self.api_type == "aigc2d":
                kwargs["face_quality_boost"] = self.face_quality_boost
            if self.api_type == "aigc2d":
                generated = generate_image_aigc2d(**kwargs)
            elif is_minimax_h3_api(self.api_type):
                generated = generate_image_minimax_h3(**kwargs)
            else:
                generated = generate_image_whatai(**kwargs)
            files = list(generated.get("saved_files", []) or []) if isinstance(generated, dict) \
                else list(generated or [])
            self.last_attempt_files.append((round_index, prompt, list(files)))
            return files

        def _publish_name(round_index):
            # 发布文件名保持基础名（不带 -aN）：-aN 只用于区分候选，最终交付仍是
            # `<hash>_<时间>-first-<token>.png`。若这里回一个以 -aN 结尾的名字，
            # `promote_candidate` 会算出与候选文件同一个路径、直接判定"无需改名"，
            # 于是交付名里带上了尝试轮次（用户反馈过一次）。
            return str(self.publish_name or "")

        outcome = generate_with_audit(
            _generate,
            prompt=self.prompt,
            max_attempts=self.audit_max_attempts,
            audit=self.audit_callback,
            content=self.post_instructions,
            candidate_dir=self.publish_dir,
            publish_dir=self.publish_dir,
            publish_name=_publish_name if self.publish_name else "",
            record_prefix=os.path.splitext(os.path.basename(self.publish_name or "first-image"))[0],
            log_callback=self._message,
            cancel_check=lambda: self.isInterruptionRequested(),
            retry_budget=self.audit_retry_budget,
            audit_timeout=self.audit_timeout or None,
        )
        self.audit_summary = outcome
        published = str(outcome.get("published") or "")
        return [published] if published else []

    def run(self):
        self.last_status = "running"
        if self.isInterruptionRequested():
            self.last_status = "cancelled"
            self.finish_signal.emit([])
            return
        self._message(f"\n🚀 开始请求生图 API (模型: {self.model_name})...")
        self._message("请耐心等待，这可能需要几十秒的时间...")
        try:
            if self.verbose_debug:
                self.log_signal.emit(
                    "=== 单图调试-完整请求输入 ===\n" + _format_ui_log_json({
                        "api_type": self.api_type,
                        "model": self.model_name,
                        "aspect_ratio": self.aspect_ratio,
                        "resolution": self.resolution,
                        "file_prefix": self.file_prefix,
                        "instructions": self.instructions,
                        "prompt": self.prompt,
                        "image_paths": self.image_paths
                    })
                )
            if self.audit_retry and self.audit_callback is not None:
                saved_files = self._run_with_audit()
                server_raw = None
                if isinstance(self.audit_summary, dict) and self.audit_summary:
                    # 兜底：队列行、任务详情与审计产物都要能看出「这次任务重试过几次」
                    self.retry_events = getattr(self, "retry_events", [])
                    self.retry_events.extend(
                        ("audit", row) for row in range(2, len(self.audit_summary.get("candidates") or []) + 1))
                    self.log_signal.emit(
                        "=== 首图审计结果 ===\n" + _format_ui_log_json({
                            "stopped_reason": self.audit_summary.get("stopped_reason"),
                            "suspended": self.audit_summary.get("suspended"),
                            "selected": self.audit_summary.get("published"),
                            "rounds": [{"round": row.get("round"), "file": row.get("file"),
                                        "verdict": (row.get("audit") or {}).get("verdict"),
                                        "summary": (row.get("audit") or {}).get("summary")}
                                       for row in self.audit_summary.get("candidates") or []],
                        }))
                if self.isInterruptionRequested():
                    self.last_status = "cancelled"
                    self.finish_signal.emit([])
                    return
                self.last_status = "success" if saved_files else "error"
                self.finish_signal.emit(saved_files)
                return
            # 根据 api_type 调用相应的生成函数
            if self.api_type == "aigc2d":
                result = generate_image_aigc2d(
                    prompt=self.prompt, 
                    image_paths=self.image_paths,
                    model=self.model_name, 
                    aspect_ratio=self.aspect_ratio, 
                    instructions=self.instructions,
                    api_type=self.api_type,
                    resolution=self.resolution,
                    file_prefix=self.file_prefix,
                    return_metadata=self.verbose_debug,
                    cancel_check=lambda: self.isInterruptionRequested(),
                    post_instructions=self.post_instructions,
                    face_quality_boost=self.face_quality_boost,
                )
            elif is_minimax_h3_api(self.api_type):
                result = generate_image_minimax_h3(
                    prompt=self.prompt,
                    image_paths=self.image_paths,
                    model=self.model_name,
                    aspect_ratio=self.aspect_ratio,
                    instructions=self.instructions,
                    api_type=self.api_type,
                    resolution=self.resolution,
                    file_prefix=self.file_prefix,
                    return_metadata=self.verbose_debug,
                    cancel_check=lambda: self.isInterruptionRequested(),
                    post_instructions=self.post_instructions,
                )
            else:
                result = generate_image_whatai(
                    prompt=self.prompt, 
                    image_paths=self.image_paths,
                    model=self.model_name, 
                    aspect_ratio=self.aspect_ratio, 
                    instructions=self.instructions,
                    api_type=self.api_type,
                    resolution=self.resolution,
                    file_prefix=self.file_prefix,
                    return_metadata=self.verbose_debug,
                    cancel_check=lambda: self.isInterruptionRequested(),
                    post_instructions=self.post_instructions
                )
            if isinstance(result, dict):
                saved_files = result.get("saved_files", []) or []
                response_payload = {
                    "saved_files": saved_files,
                    "annotation": result.get("annotation", {}),
                    "raw_text": result.get("raw_text", ""),
                }
                server_raw = result.get("server_response_raw")
                if server_raw and isinstance(server_raw, dict) and server_raw:
                    response_payload["server_response_raw"] = server_raw
            else:
                saved_files = result or []
                response_payload = {"saved_files": saved_files}
                server_raw = None

            if self.verbose_debug:
                self.log_signal.emit("=== 单图调试-完整返回 ===\n" + _format_ui_log_json(response_payload))
                if not saved_files and server_raw:
                    self.log_signal.emit("=== 单图调试-服务器原始返回 ===\n" + _format_ui_log_json(server_raw))
                if isinstance(result, dict):
                    replay_script = result.get("replay_script", "")
                    replay_json = result.get("replay_json", "")
                    if replay_script or replay_json:
                        self.log_signal.emit(f"\n📋 请求回放文件（可发送给客服复现）:\n  脚本: {replay_script}\n  数据: {replay_json}")
                if not saved_files:
                    self.log_signal.emit("⚠️ 生图失败：请查看上方的「服务器原始返回」定位问题。")

            if self.isInterruptionRequested():
                self.last_status = "cancelled"
                self.finish_signal.emit([])
                return
            self.last_status = "success" if saved_files else "error"
            self.finish_signal.emit(saved_files)
        except Exception as e:
            self.last_status = "cancelled" if self.isInterruptionRequested() else "error"
            if self.last_status != "cancelled":
                self.log_signal.emit(f"❌ 生图请求发生异常: {e}")
            self.finish_signal.emit([])

class GptImageGenWorkerThread(QThread):
    """gpt-image-2 通道的生图线程：分析内容锚 + 画风参考图 → 出图 → 按勾选跑工序加工。

    与 Gemini 通道（ImageGenWorkerThread）的区别：
    - 不挂原分析图，只挂画风参考图；
    - 提示词 = 画风 prompt_gpt + 与 Gemini 通道同源的分析描述；
    - 默认用源图 + 完整画风图重绘，必要时做一次 source-only 质量修订，再做身份定点修订。
    见 docs/gpt-image-tid-style/BEST-PIPELINE.md。
    """
    log_signal = pyqtSignal(str)
    finish_signal = pyqtSignal(list)

    def __init__(self, request_payload, steps=None, firmware="", size="2:3", quality=None,
                 output_format="png", file_prefix=None, model_name=None, api_type="aigc-2d-gpt",
                 mode="generate", style_ref_path="", style_clauses=None, analysis_result=None,
                 checkpoint_path="", restart_stage=""):
        super().__init__()
        self.request_payload = dict(request_payload or {})
        self.steps = dict(steps or {})
        self.firmware = str(firmware or "")
        self.output_format = output_format
        self.file_prefix = str(file_prefix or "").strip()
        from modules.others.api_backend import get_api_config, default_gpt_image_quality, normalize_gpt_image2_size
        api_cfg = get_api_config(api_type=api_type)
        self.model_name = model_name or api_cfg.get("model") or GPT_IMAGE2_MODEL_DEFAULT
        self.size = normalize_gpt_image2_size(size=size, model=self.model_name)
        self.quality = quality or default_gpt_image_quality(self.model_name, api_cfg.get("quality"))
        self.api_type = api_type
        # Backend routes by final attachments: images -> edits, text only -> generations.
        self.mode = str(mode or "generate")
        # 重绘的第二张参考：画风参考图 + 画风渲染条款（`reference_mode="style"` 时用得上）
        self.style_ref_path = str(style_ref_path or "")
        self.style_clauses = [str(c) for c in (style_clauses or []) if str(c).strip()]
        self.analysis_result = dict(analysis_result or {})
        self.last_status = "idle"
        self.checkpoint_path = checkpoint_path
        self.restart_stage = restart_stage
        self.failed_stage = ""
        self.checkpoint = None

    def request_cancel(self):
        self.requestInterruption()

    def _stage_needed(self, stage, saved):
        from utils.generation_checkpoint import STAGE_LABELS, ANATOMY_GATE_VERSION
        if stage == "hands" and self.checkpoint.data.get("anatomy_gate_version") != ANATOMY_GATE_VERSION:
            # Upgrade hand-only checkpoints without regenerating upstream images.
            self.checkpoint.reset_from(stage)
            self.checkpoint.data["anatomy_gate_version"] = ANATOMY_GATE_VERSION
            self.checkpoint.save()
        if stage == "final_review" and stage not in self.checkpoint.data["stages"]:
            self.checkpoint.reset_from(stage)
        if stage == "pipeline":
            manual = self.request_payload.get("manual_repaint_input")
            if manual and os.path.isfile(manual):
                saved[:] = [manual]
        needed, outputs = self.checkpoint.begin(stage, saved)
        saved[:] = outputs
        self.log_signal.emit(f"[工序断点] {STAGE_LABELS[stage]}：{'执行' if needed else '复用已完成产物'}")
        return needed

    def _stage_done(self, stage, saved):
        if self.checkpoint.data["stages"].get(stage, {}).get("status") == "running":
            self.checkpoint.complete(stage, saved)

    def run(self):
        try:
            self._run_stages()
        except Exception as exc:
            from utils.generation_checkpoint import STAGE_LABELS
            self.last_status = "error"
            if self.checkpoint:
                self.checkpoint.fail(exc)
                self.failed_stage = self.checkpoint.data.get("current_stage", "")
            self.log_signal.emit(f"❌ 工序失败 [{STAGE_LABELS.get(self.failed_stage, self.failed_stage)}]: {exc}；已保留断点，可右键续跑。")
            self.finish_signal.emit([])

    def _run_stages(self):
        from modules.others.api_backend import generate_image_aigc2d_gpt
        from utils.analysis_gen import (first_pass_sub_dir, publish_final_output,
                                        run_face_hair_style_refine, run_gpt_image_pipeline,
                                        save_generation_manifest)
        self.last_status = "running"
        if self.isInterruptionRequested():
            self.last_status = "cancelled"
            self.finish_signal.emit([])
            return
        prompt = self.request_payload.get("prompt", "")
        images = list(self.request_payload.get("image_paths") or [])
        active_steps = [k for k, v in self.steps.items() if isinstance(v, dict) and v.get("enabled")]
        process_sub_dir = first_pass_sub_dir(
            self.steps,
            run_key=f"{self.file_prefix or 'analysis-gpt'}-{self.request_payload.get('style_name') or 'no-style'}",
        )
        if not process_sub_dir and self.analysis_result:
            # GPT-only styles still need anatomy validation before publication.
            process_sub_dir = first_pass_sub_dir(
                {"repaint": {"enabled": True}},
                run_key=f"{self.file_prefix or 'analysis-gpt'}-{self.request_payload.get('style_name') or 'no-style'}")
        from utils.generation_checkpoint import GenerationCheckpoint
        if not self.checkpoint_path:
            checkpoint_sub_dir = process_sub_dir or first_pass_sub_dir(
                {"repaint": {"enabled": True}}, run_key=self.file_prefix or "analysis-gpt")
            directory, _ = resolve_output_target(
                os.path.join("data", datetime.datetime.now().strftime("%Y%m%d"),
                             checkpoint_sub_dir), "checkpoint")
            self.checkpoint_path = os.path.abspath(os.path.join(directory, "generation-checkpoint.json"))
            # Pass the resolved absolute directory to the API as well: otherwise
            # its data/date prefix bypasses test isolation for paid first images.
            if active_steps or self.analysis_result:
                process_sub_dir = os.path.dirname(self.checkpoint_path)
        elif active_steps or self.analysis_result:
            process_sub_dir = os.path.dirname(os.path.abspath(self.checkpoint_path))
        snapshot = dict(request_payload=self.request_payload, steps=self.steps,
                        firmware=self.firmware, size=self.size, quality=self.quality,
                        output_format=self.output_format, file_prefix=self.file_prefix,
                        model_name=self.model_name, api_type=self.api_type, mode=self.mode,
                        style_ref_path=self.style_ref_path, style_clauses=self.style_clauses,
                        analysis_result=self.analysis_result)
        self.checkpoint = GenerationCheckpoint(self.checkpoint_path, snapshot)
        if self.restart_stage:
            self.checkpoint.reset_from(self.restart_stage)
            self.checkpoint.data["snapshot"] = snapshot
            if self.restart_stage == "pipeline":
                # Explicit repaint must not reuse the previous repaint manifest.
                process_sub_dir = os.path.dirname(self.checkpoint_path)
                self.checkpoint.data["pipeline_work_dir"] = os.path.join(
                    process_sub_dir, "pipeline-steps-retry-" + datetime.datetime.now().strftime("%H%M%S%f"))
            self.checkpoint.save()
        saved = []
        first_needed = self._stage_needed("first", saved)
        if first_needed:
            self.log_signal.emit("\n🚀 gpt-image-2 生图（%s，提示词 %d 字符，参考图 %d 张：%s）"
                             % (self.model_name, len(prompt), len(images),
                                "画风参考图" if images else "无"))
        try:
            from utils.first_image_review import generate_first_image
            if first_needed:
                saved, prompt = generate_first_image(generate_image_aigc2d_gpt,
                postprocess_enabled=self.request_payload.get("postprocess_enabled", True),
                analysis_result=self.analysis_result, checkpoint=self.checkpoint,
                log_callback=self.log_signal.emit,
                prompt=prompt, image_paths=images, model=self.model_name, size=self.size,
                quality=self.quality, output_format=self.output_format, n=1,
                api_type=self.api_type, file_prefix=self.file_prefix or "analysis-gpt",
                # 没有后续工序时首图就是最终产物 → 直接落 data/<日期>/（方便发布）；
                # 有工序时它是中间产物，进 analysis-gpt-image/ 子目录。
                save_sub_dir=process_sub_dir,
                mode=self.mode,
                cancel_check=self.isInterruptionRequested,
                )
                self.request_payload["prompt"] = prompt
            elif self.checkpoint.data.get("first_safe_review", {}).get("outputs"):
                self.request_payload["prompt"] = self.checkpoint.data["first_safe_review"]["plan"]["prompt"]
        except Exception as exc:  # noqa: BLE001
            self.log_signal.emit(f"❌ gpt-image-2 生图异常: {exc}")
            raise
        saved = [p for p in (saved or []) if p]
        if not saved:
            raise RuntimeError("GPT 首图接口未返回图片")
        safe_plan = self.checkpoint.data.get("first_safe_review", {}).get("plan")
        if safe_plan and self.checkpoint.data.get("first_safe_review", {}).get("outputs"):
            from utils.first_image_review import apply_safe_plan, safe_repaint_firmware
            later_done = any(self.checkpoint.data["stages"].get(stage, {}).get("status") == "success"
                             for stage in ("pipeline", "identity", "hands", "final_review", "publish"))
            restore_reference = not later_done or bool(self.checkpoint.data.get("safe_style_restore"))
            apply_safe_plan(self.request_payload, self.steps, safe_plan,
                            original_style_ref=self.style_ref_path, restore_reference=restore_reference)
            self.style_ref_path = str(self.request_payload.get("style_ref_path") or "")
            self.style_clauses = list(self.request_payload.get("clauses") or []) + list(self.request_payload.get("proportion_clauses") or [])
            self.firmware = safe_repaint_firmware(self.request_payload, self.firmware)
            if self.request_payload.get("safe_style_restore"):
                self.checkpoint.data["safe_style_restore"] = True
                self.checkpoint.save()
                self.log_signal.emit("[安全替代] GPT 首图不带参考图；Gemini 重绘恢复原画风图，仅迁移画法并保留完整服装。")
            self.log_signal.emit("[安全替代] 后续工序沿用新提示词与参考图策略，原画风的改款要求已移除。")
        self._stage_done("first", saved)
        first_image = saved[0]
        from utils.style_generation import save_style_records
        save_style_records(saved, self.request_payload.get("style_record"))
        process_dir = os.path.dirname(os.path.abspath(first_image)) if active_steps or self.analysis_result else ""
        def record_request(outputs=None):
            try:
                if os.path.isfile(first_image):
                    target = save_generation_manifest(first_image, self.request_payload,
                        model=self.model_name, size=self.size, quality=self.quality, mode=self.mode,
                        steps=self.steps, firmware=self.firmware, outputs=outputs)
                    self.log_signal.emit(f"[gpt 通道] 首图与工序快照：{target}")
            except Exception as exc:
                self.log_signal.emit(f"[gpt 通道] 请求快照保存失败：{exc}")
        record_request()
        if self.request_payload.get("postprocess_enabled") is False:
            if self.isInterruptionRequested():
                self.checkpoint.fail("用户取消", cancelled=True)
                self.last_status = "cancelled"
                self.finish_signal.emit([])
                return
            publish_needed, published = self.checkpoint.begin("publish", saved)
            if publish_needed:
                published_final = publish_final_output(
                    first_image,
                    style_name=self.request_payload.get("style_name", ""),
                    process_dir=process_dir,
                    task_hash=self.file_prefix,
                )
                published = [published_final]
                self.checkpoint.complete("publish", published)
            self.checkpoint.data["postprocess_enabled"] = False
            self.checkpoint.data["status"] = "success"
            self.checkpoint.save()
            self.last_status = "success"
            record_request(published)
            self.log_signal.emit(f"[GPT 直出] 后续工序关闭：首图即最终输出，已发布到日期目录：{published[0]}")
            self.finish_signal.emit(published)
            return
        active = [k for k, v in self.steps.items() if isinstance(v, dict) and v.get("enabled")]
        if active and not self.isInterruptionRequested() and self._stage_needed("pipeline", saved):
            self.log_signal.emit("🧩 工序加工: " + " → ".join(active))
            try:
                saved = run_gpt_image_pipeline(saved, self.steps, firmware=self.firmware,
                                               log_callback=self.log_signal.emit,
                                               final_dir=process_dir,
                                               work_dir=self.checkpoint.data.get("pipeline_work_dir") or os.path.join(process_dir, "pipeline-steps"),
                                               style_ref_path=self.style_ref_path,
                                               style_clauses=self.style_clauses, strict=True) or saved
            except Exception as exc:  # noqa: BLE001 - 工序失败仍保留生图产物
                raise
        self._stage_done("pipeline", saved)
        if (((self.steps.get("repaint") or {}).get("enabled")) and saved
                and bool(self.request_payload.get("face_hair_refine")) and self.style_ref_path
                and os.path.isfile(self.style_ref_path) and not self.isInterruptionRequested()
                and self._stage_needed("face", saved)):
            try:
                refined = run_face_hair_style_refine(
                    saved[-1], self.style_ref_path, style_clauses=self.style_clauses,
                    output_dir=process_dir or os.path.dirname(os.path.abspath(saved[-1])),
                    file_prefix=(self.file_prefix or "analysis-gpt") + "-face-hair-style")
                if not refined:
                    raise RuntimeError("五官修订接口未返回图片")
                if refined:
                    saved = [refined[-1]]
                    self.log_signal.emit("[五官画风修订] 已用完整画风图只修订面部与头发绘画语法。")
            except Exception as exc:
                self.log_signal.emit(
                    f"[五官画风修订] 失败，保留首次重绘图: {type(exc).__name__}: {exc}")
                raise
        self._stage_done("face", saved)
        # 完整画风图只用于第一次重绘。第二次质量修订改用「当前图 + GPT 首图」：
        # 审计从画风图提取具体差异写进文字，但不再次发送画风图，避免参考角色/场景二次侵入。
        if ((self.steps.get("repaint") or {}).get("enabled") and saved
                and bool(self.request_payload.get("skip_quality_refine"))):
            self.log_signal.emit("[质量门禁] 当前画风配置保留首次完整画风图重绘，跳过二次质量修订。")
        if ((self.steps.get("repaint") or {}).get("enabled") and saved and self.style_ref_path
                and os.path.isfile(self.style_ref_path) and not self.isInterruptionRequested()
                and not bool(self.request_payload.get("skip_quality_refine"))
                and not self.request_payload.get("manual_repaint_input")
                and self._stage_needed("quality", saved)):
            try:
                import json as _json
                from utils.refine_quality import (audit_refine_quality, build_quality_correction_prompt,
                                                  should_refine_quality, repair_style_guard,
                                                  record_quality_audit, quality_failure_details)
                from utils.post_process import snapped_aspect_ratio
                from modules.others.api_backend import generate_image_repaint
                quality_dir = process_dir or os.path.dirname(os.path.abspath(saved[-1]))
                actual_prompt = str(self.request_payload.get("prompt") or "")
                proportion_clauses = list(self.request_payload.get("proportion_clauses") or [])
                quality = self.checkpoint.operation("quality-audit-before", lambda: audit_refine_quality(first_image, saved[-1], self.style_ref_path,
                                               first_pass_prompt=actual_prompt,
                                               proportion_clauses=proportion_clauses))
                record_quality_audit(quality, os.path.join(quality_dir, "refine-quality-audit-0.json"),
                                     self.log_signal.emit)
                if should_refine_quality(quality):
                    quality_prompt = build_quality_correction_prompt(quality)
                    quality_prompt += "\n\n" + repair_style_guard(self.request_payload)
                    refined = self.checkpoint.operation("quality-correction", lambda: generate_image_repaint(
                        [saved[-1]], resolution="2K", aspect_ratio=snapped_aspect_ratio(saved[-1]),
                        prompt=quality_prompt,
                        use_detail_suffix=False, save_sub_dir=quality_dir,
                        file_prefix=(self.file_prefix or "analysis-gpt") + "-quality-refine",
                        extra_reference_paths=[first_image]) or [], image=True)
                    if not refined:
                        raise RuntimeError("质量修订接口未返回图片")
                    if refined:
                        saved = [refined[-1]]
                        self.checkpoint.data["last_outputs"] = saved
                        self.checkpoint.save()
                        quality_after = self.checkpoint.operation("quality-audit-after", lambda: audit_refine_quality(
                            first_image, saved[-1], self.style_ref_path,
                            first_pass_prompt=actual_prompt,
                            proportion_clauses=proportion_clauses))
                        audit_path = os.path.join(quality_dir, "refine-quality-audit-1.json")
                        record_quality_audit(quality_after, audit_path, self.log_signal.emit)
                        if should_refine_quality(quality_after) and (
                                quality_after.get("severity") == "major" or any(
                                    float(item.get("confidence") or 0) >= 0.72
                                    for item in quality_after.get("background_drift", []))):
                            raise RuntimeError("质量修订复审仍有明确缺陷或画面漂移，禁止将该候选图作为完成产物：\n"
                                               + quality_failure_details(quality_after) + "\n审计记录：" + audit_path)
                        if should_refine_quality(quality_after):
                            self.log_signal.emit("[质量门禁] 局部缺陷留给后续人体修订，最终复核通过前禁止发布。")
                        self.log_signal.emit(
                            "[质量门禁] 已用当前图 + GPT 首图完成一次文字驱动修订；"
                            "画风图未再次发送。")
                else:
                    self.log_signal.emit("[质量门禁] 未发现需定点修复的高置信质量问题。")
            except Exception as exc:
                self.log_signal.emit(
                    f"[质量门禁] 审计/修订失败，保留当前重绘图: {type(exc).__name__}: {exc}")
                raise
        self._stage_done("quality", saved)
        # 重绘后的身份处理最多两轮定点修订。每轮都拿当前图与实际首图 prompt 重新审计，
        # 只修上一轮仍不符合的稳定身份特征；最终不回退 GPT 首图，以保留线条修复。
        if (((self.steps.get("repaint") or {}).get("enabled") or self.request_payload.get("safe_alternative")) and saved and self.analysis_result
                and not self.isInterruptionRequested() and self._stage_needed("identity", saved)):
            try:
                import json as _json
                from utils.identity_audit import (audit_image_identity, build_identity_correction_prompt,
                                                  identity_gate_action)
                from utils.post_process import snapped_aspect_ratio
                from modules.others.api_backend import generate_image_repaint
                audit_dir = process_dir or os.path.dirname(os.path.abspath(saved[-1]))
                current = saved[-1]
                actual_prompt = str(self.request_payload.get("prompt") or "")
                audit = self.checkpoint.operation("identity-audit-0", lambda: audit_image_identity(
                    current, self.analysis_result, expected_prompt=actual_prompt,
                    **({"wardrobe": self.request_payload["wardrobe"]} if self.request_payload.get("wardrobe") else {})))
                with open(os.path.join(audit_dir, "identity-audit-0.json"), "w", encoding="utf-8") as f:
                    _json.dump(audit, f, ensure_ascii=False, indent=2)
                from utils.audit_display import summary, details
                self.log_signal.emit("[身份审计] " + summary(audit) + "\n" + details(audit))
                skip_identity_refine = bool(self.request_payload.get("skip_identity_refine"))
                if skip_identity_refine:
                    self.log_signal.emit(
                        "[身份门禁] 当前画风明确允许角色设计变体；仅记录审计，不执行身份回改。")
                for correction_round in (() if skip_identity_refine else range(1, 3)):
                    action = identity_gate_action(audit)
                    if action != "correct":
                        if action == "review":
                            self.log_signal.emit("[身份门禁] 审计结果需人工复核；保留当前图。")
                        break
                    correction_prompt = build_identity_correction_prompt(
                        audit, iteration=correction_round, max_iterations=2)
                    from utils.refine_quality import repair_style_guard
                    correction_prompt += "\n\n" + repair_style_guard(self.request_payload)
                    identity_clauses = [str(c).strip() for c in
                                        (self.request_payload.get("identity_correction_clauses") or [])
                                        if str(c).strip()]
                    if identity_clauses:
                        correction_prompt += ("\n\nSTYLE-SPECIFIC CORRECTION GUARDS:\n- "
                                              + "\n- ".join(identity_clauses))
                    corrected = self.checkpoint.operation(f"identity-correct-{correction_round}", lambda: generate_image_repaint(
                        [current], resolution="2K", aspect_ratio=snapped_aspect_ratio(current),
                        prompt=correction_prompt,
                        use_detail_suffix=False, save_sub_dir=audit_dir,
                        file_prefix=(self.file_prefix or "analysis-gpt") + f"-identity-correct-{correction_round}") or [], image=True)
                    if not corrected:
                        raise RuntimeError("身份修订接口未返回图片")
                    current = corrected[-1]
                    saved = [current]
                    self.checkpoint.data["last_outputs"] = saved
                    self.checkpoint.save()
                    audit = self.checkpoint.operation(f"identity-audit-{correction_round}", lambda: audit_image_identity(
                        current, self.analysis_result, expected_prompt=actual_prompt,
                        **({"wardrobe": self.request_payload["wardrobe"]} if self.request_payload.get("wardrobe") else {})))
                    with open(os.path.join(audit_dir, f"identity-audit-{correction_round}.json"),
                              "w", encoding="utf-8") as f:
                        _json.dump(audit, f, ensure_ascii=False, indent=2)
                    saved = [current]
                    self.log_signal.emit("[身份复审] " + summary(audit) + "\n" + details(audit))
                    self.log_signal.emit(
                        f"[身份门禁] 第 {correction_round}/2 轮定点修订完成；"
                        f"复审{'仍有差异' if audit.get('mismatch') else '通过'}。")
                self.log_signal.emit("[身份门禁] 按不回退策略保留最后一轮图。")
                if not skip_identity_refine and identity_gate_action(audit) != "accept":
                    raise RuntimeError("身份复审仍有明确差异或需人工复核，保留候选图，禁止发布")
            except Exception as exc:  # 审计故障不能让已经成功的重绘任务失败
                self.log_signal.emit(f"[身份门禁] 审计/定点修订失败，保留当前重绘图: {type(exc).__name__}: {exc}")
                raise
        self._stage_done("identity", saved)
        # Identity edits can introduce anatomy defects; this check intentionally ignores
        # skip_quality_refine and uses only the current image, never a style reference.
        if (saved and self.analysis_result
                and not self.isInterruptionRequested() and self._stage_needed("hands", saved)):
            import json as _json
            from utils.refine_quality import (audit_hand_quality, build_hand_correction_prompt,
                                              should_refine_quality, repair_style_guard)
            from utils.post_process import snapped_aspect_ratio
            from modules.others.api_backend import generate_image_repaint
            hand_dir = process_dir or os.path.dirname(os.path.abspath(saved[-1]))
            for hand_round in range(3):
                hand_audit = self.checkpoint.operation(
                    f"hands-audit-{hand_round}", lambda: audit_hand_quality(saved[-1]))
                with open(os.path.join(hand_dir, f"hands-audit-{hand_round}.json"),
                          "w", encoding="utf-8") as f:
                    _json.dump(hand_audit, f, ensure_ascii=False, indent=2)
                if hand_audit.get("needs_review"):
                    raise RuntimeError("可见肢体归属不确定，保留断点等待人工复核，不猜测删除或新增肢体")
                if not should_refine_quality(hand_audit):
                    self.log_signal.emit("[人体结构门禁] 逐角色检查手、臂、腿和关节归属，未发现高置信畸形。")
                    break
                if not (self.steps.get("repaint") or {}).get("enabled"):
                    raise RuntimeError("人体审计发现明确畸形；本次关闭重绘，保留候选图等待人工复核")
                if hand_round == 2:
                    raise RuntimeError("两轮人体结构修订后仍有明确畸形，保留断点等待人工复核")
                if self.isInterruptionRequested():
                    break
                hand_prompt = build_hand_correction_prompt(hand_audit)
                hand_prompt += "\n\n" + repair_style_guard(self.request_payload)
                corrected = self.checkpoint.operation(
                    f"hands-correct-{hand_round + 1}", lambda: generate_image_repaint(
                        [saved[-1]], resolution="2K", aspect_ratio=snapped_aspect_ratio(saved[-1]),
                        prompt=hand_prompt, use_detail_suffix=False, save_sub_dir=hand_dir,
                        file_prefix=(self.file_prefix or "analysis-gpt") + f"-hands-correct-{hand_round + 1}") or [],
                    image=True)
                saved = [corrected[-1]]
                self.log_signal.emit(f"[人体结构门禁] 第 {hand_round + 1}/2 轮定点修订完成，继续复审。")
        if not self.isInterruptionRequested():
            self._stage_done("hands", saved)
        post_adjustment = self.request_payload.get("post_adjustment") or {}
        if saved and post_adjustment and not self.isInterruptionRequested() and self._stage_needed("adjust", saved):
            try:
                from utils.analysis_gen import apply_style_post_adjustment
                adjusted = apply_style_post_adjustment(
                    saved[-1], post_adjustment,
                    output_dir=process_dir or os.path.dirname(os.path.abspath(saved[-1])),
                    file_prefix=(self.file_prefix or "analysis-gpt") + "-style-adjusted")
                if adjusted:
                    saved = [adjusted]
                    self.log_signal.emit("[画风确定性收尾] 已应用色彩、曝光或结构线专用校正。")
            except Exception as exc:
                self.log_signal.emit(f"[画风确定性收尾] 失败，保留模型输出: {type(exc).__name__}: {exc}")
                raise
        self._stage_done("adjust", saved)
        # Review the actual final pixels, including identity edits and local finishing.
        # A skip flag disables repainting, not validation of the selected result.
        if (saved and self.analysis_result
                and not self.isInterruptionRequested() and self._stage_needed("final_review", saved)):
            import json as _json
            from utils.refine_quality import audit_refine_quality, should_refine_quality, repair_style_guard
            from utils.refine_quality import review_final_candidate, final_quality_decision, quality_failure_details
            def final_audit_call(candidate):
                if not (self.style_ref_path and os.path.isfile(self.style_ref_path)
                        and self.request_payload.get("repaint_reference_mode", "style") != "none"):
                    from utils.refine_quality import audit_hand_quality
                    return audit_hand_quality(candidate)
                return audit_refine_quality(
                self.request_payload.get("manual_repaint_input") or first_image, candidate, self.style_ref_path,
                first_pass_prompt=(self.firmware if self.request_payload.get("manual_repaint_input") else
                                   str(self.request_payload.get("prompt") or "")),
                proportion_clauses=self.request_payload.get("proportion_clauses") or [],
                final_review=True, style_targets=repair_style_guard(self.request_payload),
                authorized_changes=self.request_payload.get("generation_clauses") or [])
            final_dir = process_dir or os.path.dirname(os.path.abspath(saved[-1]))
            selected, final_audit = review_final_candidate(
                saved[-1], final_audit_call, final_dir,
                operation=lambda key, call: self.checkpoint.operation(key, call, image="-repair-" in key),
                cancel_check=self.isInterruptionRequested, log_callback=self.log_signal.emit)
            saved = [selected]
            with open(os.path.join(final_dir, "final-quality-audit.json"), "w", encoding="utf-8") as f:
                _json.dump(final_audit, f, ensure_ascii=False, indent=2)
            final_decision = final_quality_decision(final_audit)
            if final_decision["action"] not in {"accept", "accept_with_warning"}:
                raise RuntimeError("最终复核未通过，保留候选图与审计，禁止发布：\n" + quality_failure_details(final_audit))
            self.log_signal.emit("[最终复核] 带警告通过：" + final_decision["reason"] if final_decision["action"] == "accept_with_warning" else
                                 "[最终复核] 人体结构、画风与局部明暗可读性通过。" if self.style_ref_path else
                                 "[最终复核] 人体结构检查通过；无画风参考图，不评价原画风贴近度。")
        if (saved and self.request_payload.get("wardrobe")
                and not self.isInterruptionRequested() and self._stage_needed("final_review", saved)):
            from utils.wardrobe import audit_wardrobe, record_wardrobe_audit, wardrobe_audit_key
            spec = self.request_payload["wardrobe"]
            content = str(self.request_payload.get("prompt") or "")
            wardrobe_audit = self.checkpoint.operation(
                "final_review-wardrobe-" + wardrobe_audit_key(saved[-1], spec, content),
                lambda: audit_wardrobe(saved[-1], spec, content))
            final_dir = process_dir or os.path.dirname(os.path.abspath(saved[-1]))
            record_wardrobe_audit(wardrobe_audit, os.path.join(final_dir, "wardrobe-audit.json"))
            from utils.audit_display import summary, details
            self.log_signal.emit("[衣装审计] " + summary(wardrobe_audit) + "\n" + details(wardrobe_audit))
        self._stage_done("final_review", saved)
        if self.isRequestInterruption_requested_safe():
            self.checkpoint.fail("用户取消", cancelled=True)
            self.last_status = "cancelled"
            self.finish_signal.emit([])
            return
        if (active_steps or self.analysis_result) and saved and self._stage_needed("publish", saved):
            try:
                published = publish_final_output(
                    saved[-1], style_name=str(self.request_payload.get("style_name") or ""),
                    process_dir=process_dir, task_hash=self.analysis_result.get("task_hash") or self.file_prefix)
                saved = [published]
                self.log_signal.emit(
                    f"[gpt 通道] 只发布最终图到日期目录：{published}\n"
                    f"[gpt 通道] 首图/重绘/审计/修订过程保留在：{process_dir}")
            except Exception as exc:
                self.log_signal.emit(
                    f"❌ 最终图发布失败，过程产物已保留: {type(exc).__name__}: {exc}")
                raise
        self._stage_done("publish", saved)
        self.checkpoint.data["status"] = "success"
        self.checkpoint.save()
        self.last_status = "success"
        record_request(saved)
        self.finish_signal.emit([p for p in saved if p])

    def isRequestInterruption_requested_safe(self):
        return self.isInterruptionRequested()


class AnimeConvertWorkerThread(QThread):
    """「转化二次元」：当前输入照片作为唯一参考，走图片 edit 接口重绘成日系二次元插画。

    与分析任务无关的独立动作：不建队列记录、不接审计/工序，prompt 固件全文逐字发送
    （`prompts/anime-convert/edit-prompt.md`）。通道跟随界面「生图通道」单选：
    gpt-image → aigc-2d-gpt 的 /images/edits；Gemini → 全局生图配置的 api_type。
    """

    log_signal = pyqtSignal(str)
    finish_signal = pyqtSignal(list)

    def __init__(self, source_path, channel, model_name="", api_type="", resolution=None):
        super().__init__()
        self.source_path = str(source_path)
        self.channel = str(channel or "gemini")
        self.model_name = str(model_name or "")
        self.api_type = str(api_type or "")
        self.resolution = resolution
        self.last_status = "idle"

    def request_cancel(self):
        self.requestInterruption()

    def run(self):
        from utils.anime_convert import run_anime_convert
        self.last_status = "running"
        try:
            saved = run_anime_convert(
                self.source_path, channel=self.channel, model_name=self.model_name,
                api_type=self.api_type, resolution=self.resolution,
                log_callback=self.log_signal.emit,
                cancel_check=self.isInterruptionRequested)
        except Exception as exc:  # noqa: BLE001 - 独立动作：失败只报日志，不影响分析队列
            self.last_status = "error"
            self.log_signal.emit(f"❌ 转化二次元请求失败: {type(exc).__name__}: {exc}")
            self.finish_signal.emit([])
            return
        saved = [p for p in (saved or []) if p]
        if self.isInterruptionRequested():
            self.last_status = "cancelled"
        else:
            self.last_status = "success" if saved else "failed"
        self.finish_signal.emit(saved)


class AnalysisHistoryDetailDialog(QDialog):
    def __init__(self, task_record, parent=None):
        super().__init__(parent)
        self.task_record = dict(task_record or {})
        self.setWindowTitle(f"分析任务详情 #{self.task_record.get('thread_no', '?')}")
        self.resize(760, 620)
        layout = QVBoxLayout()

        header = QLabel(self._build_summary_text())
        header.setWordWrap(True)
        layout.addWidget(header)

        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setPlainText(self._build_detail_text())
        layout.addWidget(self.detail_text)

        action_layout = QHBoxLayout()
        action_layout.addStretch()
        self.open_json_btn = QPushButton("打开 JSON 文件")
        json_path = str(self.task_record.get("saved_json_path") or "").strip()
        self.open_json_btn.setEnabled(bool(json_path and os.path.isfile(json_path)))
        self.open_json_btn.clicked.connect(self._open_json_file)
        action_layout.addWidget(self.open_json_btn)

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        action_layout.addWidget(close_btn)
        layout.addLayout(action_layout)
        self.setLayout(layout)

    def _build_summary_text(self):
        status_text = str(self.task_record.get("status_text") or "未知状态")
        title = str(self.task_record.get("title") or "未命名")
        text = f"线程 #{self.task_record.get('thread_no', '?')} | {status_text} | {title}"
        retry_note = str(self.task_record.get("gemini_retry_note")
                         or build_gemini_retry_note(self.task_record)).strip()
        if retry_note:
            text += f"\n{retry_note}"
        return text

    def _retry_detail_lines(self):
        """任务详情里的重试明细：每一次重试的类型与时间（用户 2026-10-06 要求看得见重试与任务 ID）。"""
        events = [row for row in _retry_events(self.task_record) if isinstance(row, dict)]
        if not events:
            return []
        labels = [_GEMINI_RETRY_KIND_LABELS.get(str(row.get("kind")), str(row.get("kind")))
                  for row in events]
        counts = {label: labels.count(label) for label in dict.fromkeys(labels)}
        task_hash = str(self.task_record.get("task_hash") or "--------")
        total = sum(_retry_count(kind, events) for kind in ("network", "audit"))
        summary = "、".join(f"{label} {count} 次" for label, count in counts.items())
        lines = [f"已发起重试: {total} 次（{summary}）",
                 f"重试任务 ID: {task_hash}",
                 "重试时间: " + "、".join(str(row.get("at") or "-") for row in events)]
        return lines

    def _build_detail_text(self):
        lines = [
            f"线程号: {self.task_record.get('thread_no', '?')}",
            f"状态: {self.task_record.get('status_text', '未知状态')}",
            f"提交时间: {self.task_record.get('submit_time_text', '-')}",
            f"完成时间: {self.task_record.get('finish_time_text', '-')}",
            f"任务 Hash: {self.task_record.get('task_hash', '-')}",
        ]
        lines.extend(self._retry_detail_lines())
        lines.extend([
            f"画风预设: {self.task_record.get('style_name') or '-'}",
            f"图片源: {self.task_record.get('source_desc', '-')}",
            f"标题: {self.task_record.get('title', '未命名')}",
            f"JSON 文件: {self.task_record.get('saved_json_path', '-')}",
        ])
        source_path = str(self.task_record.get("source_path") or "").strip()
        if source_path:
            origin_text = "剪贴板快照" if str(self.task_record.get("source_origin") or "") == "clipboard" else "原图"
            lines.append(f"{origin_text}路径（右键可重跑）: {source_path}")
        prompt_paths = self.task_record.get("saved_prompt_paths") or []
        if prompt_paths:
            lines.append("Prompt 文件:")
            for path in prompt_paths:
                lines.append(f"- {path}")
        result_json = self.task_record.get("result_json")
        lines.append("")
        if result_json:
            lines.append("结果 JSON:")
            lines.append(_format_ui_log_json(result_json))
        else:
            lines.append("结果 JSON: 当前暂无结果数据。")
        return "\n".join(lines)

    def _open_json_file(self):
        json_path = str(self.task_record.get("saved_json_path") or "").strip()
        if not json_path or not os.path.isfile(json_path):
            QMessageBox.warning(self, "提示", "当前任务还没有可打开的 JSON 文件。")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(json_path))

# --- 单图分析核心界面 Widget ---
class SingleAnalyzerWidget(QWidget):
    queued_log = pyqtSignal(str)
    nai_description_requested = pyqtSignal(str)

    def closeEvent(self, event):
        self.dismiss_analysis_head_crops()
        from utils.gui_shutdown import defer_close_until_threads_finish
        if not defer_close_until_threads_finish(self, event):
            super().closeEvent(event)

    def __init__(self, config_getter_func, img_config_getter_func, styles_getter_func, save_img_cfg_callback, ar_policy_getter_func=None, nsfw_default_getter_func=None, nsfw_changed_callback=None, booru_tag_limit_getter_func=None, timeout_getter_func=None, upscale_options_getter_func=None, upscale_options_changed_callback=None, outfit_check_default_getter_func=None, outfit_check_changed_callback=None, remove_photo_style_default_getter_func=None, remove_photo_style_changed_callback=None, outfit_style_history_getter_func=None, outfit_style_default_getter_func=None, outfit_style_changed_callback=None, outfit_style_delete_callback=None, styles_reload_callback=None, persist_ui_state=True, fallback_default_getter_func=None, fallback_changed_callback=None, text_timeout_getter_func=None):
        super().__init__()
        self.queued_log.connect(self._append_log_on_gui, Qt.ConnectionType.QueuedConnection)
        self.persist_ui_state = bool(persist_ui_state)
        self.get_text_config = config_getter_func
        self.get_img_config = img_config_getter_func
        self.get_styles = styles_getter_func
        self.save_img_cfg = save_img_cfg_callback
        self.get_nsfw_default = nsfw_default_getter_func
        self.on_nsfw_changed = nsfw_changed_callback
        self.get_booru_tag_limit = booru_tag_limit_getter_func
        self.get_timeout_seconds = timeout_getter_func
        self.get_text_timeout_seconds = text_timeout_getter_func or timeout_getter_func
        self.get_upscale_options = upscale_options_getter_func
        self.on_upscale_options_changed = upscale_options_changed_callback
        self.get_outfit_check_default = outfit_check_default_getter_func
        self.on_outfit_check_changed = outfit_check_changed_callback
        self.get_remove_photo_style_default = remove_photo_style_default_getter_func
        self.on_remove_photo_style_changed = remove_photo_style_changed_callback
        self.get_outfit_style_history = outfit_style_history_getter_func
        self.get_outfit_style_default = outfit_style_default_getter_func
        self.on_outfit_style_changed = outfit_style_changed_callback
        self.on_outfit_style_deleted = outfit_style_delete_callback
        self.on_styles_reload = styles_reload_callback
        # 备用分析端点：界面勾选状态要写回「设置 → 文本分析 API → 备用方案」
        self.get_fallback_default_from_app = fallback_default_getter_func
        self.on_fallback_changed = fallback_changed_callback
        self.use_fallback_single = True
        
        self.image_source = None
        self.current_aspect_ratio = "1:1"
        self.current_orig_desc = ""
        self.current_refine_desc = ""
        self.current_task_hash = ""
        self._active_analysis_threads = []
        self._analysis_thread_seq = 0
        self._image_gen_thread_seq = 0
        self._post_thread_seq = 0
        self._analysis_history = {}
        self._random_style_by_task_hash = {}

        # 【新增】用来保存正在执行的生图线程池，防止被垃圾回收
        self._active_img_threads = []
        self._head_crop_queue = []
        self._head_crop_dialog = None
        self._auto_gen_groups = {}
        self._img_gen_running = False
        self._img_gen_deadline = None
        self._img_gen_timeout_seconds = 0
        self._img_gen_countdown = TaskCountdown(
            parent=self,
            on_tick=self._on_image_gen_countdown_tick,
            on_timeout=lambda: self.cancel_image_generation(reason="timeout")
        )

        self.get_ar_policy = ar_policy_getter_func
        self._notifier = SystemNotifier(self)
        self._active_post_threads = []
        self._updating_outfit_style_combo = False
        self._outfit_style_history_cache = []
        
        self.initUI()

    def _send_system_notification(self, title, message):
        self._notifier.notify(title, message)
        
    def initUI(self):
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        outer_layout = QVBoxLayout()
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(6)

        # 【布局契约】窗口默认只有 1100x750，而本 Tab 的控件行数远超这个高度：
        # 固定区 = 预览（拖拽落点）+ ② 生成按钮 + 队列 + 日志（用户必须随时看得见，日志以前被
        # gpt 选项行挤成 0 高）；选项区（① 按钮 / 自动生图 / 画风 / 生图通道 / gpt 工序与参数…）
        # 放进滚动容器 —— 它们是一次性设置，滚动看即可。
        # 注意：滚动容器**不接受**拖拽，这样拖图落到选项区时事件会继续上抛到本 Widget（拖拽落点不变）。
        self.image_label = QLabel("请将图片拖拽至此，\n或在窗口内按 Ctrl+V 粘贴")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("QLabel { background-color : #f0f0f0; border: 2px dashed #aaa; font-size: 16px; }")
        self.image_label.setMinimumHeight(160)
        outer_layout.addWidget(self.image_label)

        self.controls_scroll = QScrollArea()
        self.controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setMinimumHeight(100)
        self.controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.controls_body = QWidget()
        layout = QVBoxLayout(self.controls_body)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(4)      # 行距压紧：选项区能少滚一点（内容高度直接省掉 20+ 像素）
        self.controls_scroll.setWidget(self.controls_body)
        # 选项区**按内容高度**取尺寸（不给 stretch）：窗口拉大/最大化时多出来的高度要归
        # 队列和日志，而不是把每一行拉高 —— 否则按钮之间被撑出大片空白（用户 2026-09-24 反馈）。
        outer_layout.addWidget(self.controls_scroll, 0)

        self.send_btn = QPushButton("① 发送并生成分析描述")
        self.send_btn.setFixedHeight(40)
        self.send_btn.clicked.connect(self.process_image)
        self.send_btn.setEnabled(False) 
        analysis_actions = QHBoxLayout()
        analysis_actions.addWidget(self.send_btn)

        # 终止分析：重试等待期间也能立刻中断
        self.cancel_analysis_btn = QPushButton("🛑 终止当前分析（含等待中的重试）")
        self.cancel_analysis_btn.setToolTip(
            "请求终止所有正在进行的分析任务；若此刻在等待重试，会立刻中断等待。\n"
            "已经发出、正在等待对面返回的那一次请求，要等它自己返回或超时"
            "（「设置 → 图片生成 API → 请求超时时间」）才会真正结束。"
        )
        self.cancel_analysis_btn.setEnabled(False)
        self.cancel_analysis_btn.clicked.connect(self.cancel_active_analysis_tasks)
        analysis_actions.addWidget(self.cancel_analysis_btn)

        # 目录批量选择按钮
        self.dir_batch_btn = QPushButton("📁 从目录批量选择图片并分析")
        self.dir_batch_btn.setFixedHeight(36)
        self.dir_batch_btn.clicked.connect(self._open_directory_batch_selector)
        analysis_actions.addWidget(self.dir_batch_btn)
        for button in (self.send_btn, self.cancel_analysis_btn, self.dir_batch_btn):
            button.setFixedHeight(32)
        self.cancel_analysis_btn.setText("🛑 停止分析")
        self.dir_batch_btn.setText("📁 批量分析")
        layout.addLayout(analysis_actions)

        # 【新增】两项自动生成图片的勾选框
        auto_gen_layout = QHBoxLayout()
        auto_gen_layout.addWidget(QLabel("分析完成后："))
        self.auto_gen_orig_cb = QCheckBox("原始提示词生图")
        self.auto_gen_ref_cb = QCheckBox("优化提示词生图")
        auto_gen_layout.addWidget(self.auto_gen_orig_cb)
        auto_gen_layout.addWidget(self.auto_gen_ref_cb)

        # 保存到原图同目录
        self.save_to_source_dir_cb = QCheckBox("仅保存到原图目录")
        self.save_to_source_dir_cb.setToolTip(
            "勾选后，分析结果的 JSON 和 TXT 将保存到原图所在目录，并同步文件修改时间。\n"
            "此时只保留原始描述，跳过描述 refine、服装检查、照片风格清理和生图专用提示词，不生成图片。\n"
            "JSON 可用于直接拖入投稿 Server。\n"
            "仅加载硬盘文件时可用，剪贴板图片无实际文件路径。"
        )
        self.save_to_source_dir_cb.setEnabled(False)
        self.save_to_source_dir_cb.toggled.connect(self._on_save_to_source_dir_toggled)
        auto_gen_layout.addWidget(self.save_to_source_dir_cb)
        auto_gen_layout.addStretch()
        layout.addLayout(auto_gen_layout)

        nsfw_layout = QHBoxLayout()
        self.use_nsfw_cb = QCheckBox("使用nsfw接口")
        self.use_nsfw_cb.setChecked(bool(self.get_nsfw_default()) if self.get_nsfw_default else False)
        self.use_nsfw_cb.toggled.connect(self.on_use_nsfw_toggled)
        nsfw_layout.addWidget(self.use_nsfw_cb)
        self.enable_outfit_check_cb = QCheckBox("服装搭配检查")
        self.enable_outfit_check_cb.setToolTip("分析出 prompts 后，再额外检查人物服装搭配是否协调；若修订，仅覆盖 prompts 相关字段并保留原值备用。")
        self.enable_outfit_check_cb.setChecked(bool(self.get_outfit_check_default()) if self.get_outfit_check_default else False)
        self.enable_outfit_check_cb.toggled.connect(self.on_enable_outfit_check_toggled)
        nsfw_layout.addWidget(self.enable_outfit_check_cb)
        self.remove_photo_style_cb = QCheckBox("去除照片风格")
        self.remove_photo_style_cb.setToolTip("勾选后，在最终产生 prompts 前，再次提交分析模型，去除所有照片类提示词（如 realistic, photo-like 等），但保持原文其他内容不变。\n另外：若检测到自拍挡脸（手/手机/相机/头发/口罩/道具遮住面部），会删除对应遮挡描述与标签，替换为不挡脸的其他动作，只改动作，不动身份、服装与场景。")
        self.remove_photo_style_cb.setChecked(bool(self.get_remove_photo_style_default()) if self.get_remove_photo_style_default else False)
        self.remove_photo_style_cb.toggled.connect(self.on_remove_photo_style_toggled)
        nsfw_layout.addWidget(self.remove_photo_style_cb)
        # 备用分析端点：紧凑勾选框放进这一行（不新增常驻行，布局契约见 AGENTS.md）
        self.use_fallback_cb = QCheckBox("被拒时用备用方案")
        self.use_fallback_cb.setToolTip(
            "第一选择拒绝分析这张图（内容过滤 / refusal / 审核拦截）时，\n"
            "把同一份请求（同一张图、同一段提示词）改发给备用端点重跑一次。\n"
            "备用端点在「设置 → 文本分析 API → 备用方案」配置；\n"
            "第一选择正常返回时不产生任何额外请求。"
        )
        self.use_fallback_single = self.get_fallback_default()
        self.use_fallback_cb.setChecked(self.use_fallback_single)
        self.use_fallback_cb.toggled.connect(self.on_use_fallback_toggled)
        nsfw_layout.addWidget(self.use_fallback_cb)
        nsfw_layout.addStretch()
        layout.addLayout(nsfw_layout)

        outfit_style_layout = QHBoxLayout()
        outfit_style_layout.addWidget(QLabel("分析服装覆盖:"))
        self.outfit_style_combo = QComboBox()
        self.outfit_style_combo.setEditable(True)
        self.outfit_style_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.outfit_style_completer_model = QStringListModel(self)
        self.outfit_style_completer = QCompleter(self.outfit_style_completer_model, self)
        self.outfit_style_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.outfit_style_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.outfit_style_completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.outfit_style_combo.setCompleter(self.outfit_style_completer)
        if self.outfit_style_combo.lineEdit() is not None:
            self.outfit_style_combo.lineEdit().setPlaceholderText("留空则不覆盖，例如：维多利亚风格")
            self.outfit_style_combo.lineEdit().setClearButtonEnabled(True)
            self.outfit_style_combo.lineEdit().editingFinished.connect(self._commit_outfit_style_from_editor)
            self.outfit_style_combo.lineEdit().textEdited.connect(self._filter_outfit_style_history_live)
        self.outfit_style_combo.currentTextChanged.connect(self._on_outfit_style_text_changed)
        self.outfit_style_combo.activated.connect(lambda _idx: self._commit_outfit_style_text(self.outfit_style_combo.currentText(), add_to_history=False))
        outfit_style_layout.addWidget(self.outfit_style_combo, stretch=1)
        self.delete_outfit_style_btn = QPushButton("x")
        self.delete_outfit_style_btn.setFixedWidth(28)
        self.delete_outfit_style_btn.setToolTip("删除当前历史项")
        self.delete_outfit_style_btn.clicked.connect(self._delete_current_outfit_style_history)
        outfit_style_layout.addWidget(self.delete_outfit_style_btn)
        from utils.wardrobe_widget import WardrobeSelector
        self.wardrobe_selector = WardrobeSelector(self)
        outfit_style_layout.addWidget(self.wardrobe_selector)
        self.wardrobe_selector.changed.connect(self._save_gpt_pipeline_ui)
        from utils.refine_atmosphere_widget import RefineAtmosphereSelector
        self.atmosphere_selector = RefineAtmosphereSelector(self)
        outfit_style_layout.addWidget(self.atmosphere_selector)
        self.atmosphere_selector.changed.connect(self._save_gpt_pipeline_ui)
        layout.addLayout(outfit_style_layout)

        upscale_layout = QHBoxLayout()
        self.enable_jpg_upscale_cb = QCheckBox("生图后自动处理 JPG")
        self.enable_jpg_upscale_cb.toggled.connect(self._persist_upscale_options)
        upscale_layout.addWidget(self.enable_jpg_upscale_cb)
        upscale_layout.addWidget(QLabel("模型:"))
        self.upscale_model_combo = QComboBox()
        self.upscale_model_combo.currentTextChanged.connect(self._persist_upscale_options)
        upscale_layout.addWidget(self.upscale_model_combo)
        self.reload_upscale_models_btn = QPushButton("刷新模型")
        self.reload_upscale_models_btn.clicked.connect(self._reload_upscale_models)
        upscale_layout.addWidget(self.reload_upscale_models_btn)
        upscale_layout.addWidget(QLabel("倍率:"))
        self.upscale_by_spin = QDoubleSpinBox()
        self.upscale_by_spin.setRange(1.0, 8.0)
        self.upscale_by_spin.setSingleStep(0.1)
        self.upscale_by_spin.setValue(2.0)
        self.upscale_by_spin.valueChanged.connect(self._persist_upscale_options)
        upscale_layout.addWidget(self.upscale_by_spin)
        upscale_layout.addWidget(QLabel("WebP目标MB:"))
        self.webp_target_mb_spin = QDoubleSpinBox()
        self.webp_target_mb_spin.setRange(0.1, 100.0)
        self.webp_target_mb_spin.setDecimals(1)
        self.webp_target_mb_spin.setSingleStep(0.5)
        self.webp_target_mb_spin.setValue(10.0)
        self.webp_target_mb_spin.valueChanged.connect(self._persist_upscale_options)
        upscale_layout.addWidget(self.webp_target_mb_spin)
        upscale_layout.addStretch()
        layout.addLayout(upscale_layout)

        # 画风选择
        style_select_layout = QHBoxLayout()
        style_select_layout.addWidget(QLabel("生成时使用的画风预设:"))
        self.main_style_combo = QComboBox()
        self.main_style_combo.setMaximumWidth(200)
        style_select_layout.addWidget(self.main_style_combo)
        style_select_layout.addWidget(QLabel("参考模式:"))
        self.style_ref_mode_combo = StyleRefModeCombo(self)
        self.style_ref_mode_combo.setMaximumWidth(130)
        style_select_layout.addWidget(self.style_ref_mode_combo)
        self.style_sample = StyleSampleCombo(self)
        style_select_layout.addWidget(QLabel("画风取样:"))
        style_select_layout.addWidget(self.style_sample)
        self.style_ref_mode_combo.mode_changed.connect(self._refresh_style_ref_availability)
        self.main_style_combo.currentTextChanged.connect(self._on_style_changed)

        # 生图通道与分析配置独立。
        from PyQt6.QtWidgets import QRadioButton, QButtonGroup
        channel_row = QHBoxLayout()
        channel_row.addWidget(QLabel("生图通道:"))
        self.gen_channel_group = QButtonGroup(self)
        self.gen_channel_gemini = QRadioButton("Gemini")
        self.gen_channel_gpt = QRadioButton("gpt-image-2 + 艺术风格")
        self.gen_channel_gemini.setChecked(True)
        self.generation_channels = {"gemini": self.gen_channel_gemini, "gpt-image": self.gen_channel_gpt}
        for channel, label in ANALYSIS_OFFICIAL_CHANNELS.items():
            self.generation_channels[channel] = QRadioButton(label)
        self.generation_channels[seedream_gemini.MODE].setToolTip("Seedream 首图完成后框选头脸，再由 Nano Banana 3 重画。")
        for index, button in enumerate(self.generation_channels.values()):
            self.gen_channel_group.addButton(button, index)
            channel_row.addWidget(button)
        # 「首图审计 + 重画」只作用于 Gemini 直出（gpt 通道已有身份/人体/终审门禁）。
        # 放在通道这一行：不新增常驻行（布局契约：gpt 通道只多两行工序/参数），且始终可见。
        self.gemini_audit_retry = QCheckBox("首图审计")
        self.gemini_audit_retry.setChecked(False)
        self.gemini_audit_retry.setToolTip(
            "Gemini 直出后先审计这一张：内容是否与本次要求一致、有没有把画风参考图的角色/服装/\n"
            "道具/场景搬过来、画法是否跟上了参考图。不通过就带着失败原因重画（上限见右侧）。\n"
            "重画出来的图与原图都留在当天的候选目录里，审计记录写 <hash>-first-image-audit.json。"
        )
        channel_row.addWidget(self.gemini_audit_retry)
        self.gemini_audit_attempts = QComboBox()
        self.gemini_audit_attempts.addItem("最多 2 张", 2)
        self.gemini_audit_attempts.addItem("最多 3 张", 3)
        self.gemini_audit_attempts.setMaximumWidth(96)
        self.gemini_audit_attempts.setToolTip(
            "首图 + 重画的总张数上限（每一张都要计费）。审计调用走文本通道，也会计费。\n"
            "上限用尽仍不合格时：选内容最接近的一张保存，并在队列里标记需要人工复核。"
        )
        channel_row.addWidget(self.gemini_audit_attempts)
        channel_row.addStretch(1)
        self.gen_channel_row = QWidget()
        self.gen_channel_row.setLayout(channel_row)
        layout.addWidget(self.gen_channel_row)

        # gpt-image-2 通道的工序勾选（不选该通道时沿用老逻辑，不受影响）
        pp_row = QHBoxLayout()
        self.gpt_pp_repaint = QCheckBox("重绘提线(Gemini)")
        self.gpt_pp_repaint.setToolTip("仅源图保真重绘：360秒，无自动重试；双图内容检查失败回退工序输入原图。\n明确局部新增最多清除一次并复核；候选和审计记录全部保留。")
        self.gpt_basic_controls = QWidget()
        basic_row = QHBoxLayout(self.gpt_basic_controls)
        basic_row.setContentsMargins(0, 0, 0, 0)
        basic_row.addWidget(self.gpt_pp_repaint)
        from utils.gpt_workflow_widget import GptWorkflowControls
        self.workflow_controls = GptWorkflowControls(self)
        basic_row.addWidget(self.workflow_controls)
        self.workflow_controls.changed.connect(self._on_gen_channel_changed)
        self.gpt_advanced_toggle = QCheckBox("高级选项")
        basic_row.addWidget(self.gpt_advanced_toggle)
        self.gpt_reset_recipe = QPushButton("恢复推荐")
        basic_row.addWidget(self.gpt_reset_recipe)
        channel_row.insertWidget(channel_row.count() - 1, self.gpt_basic_controls)
        self.gpt_advanced_toggle.toggled.connect(self._on_gen_channel_changed)
        self.gpt_reset_recipe.clicked.connect(lambda: self._load_gpt_pipeline_ui(
            dict(ANALYSIS_GPT_UI_DEFAULTS, channel="gpt-image")))
        self.gpt_pp_repaint.setToolTip("把 GPT 首图与完整画风图交给 Gemini 提线；随后按首图 prompt 最多做两轮身份定点修订。")

        self.gpt_pp_structure = QCheckBox("结构线叠加")
        # 「局部重绘贴回」已停用（用户 2026-10-07：裁切贴回废品率奇高）。控件留着读老配置，
        # 但不再进这一行、也不参与生成：`_build_gpt_image_steps()` 恒定传 local=False。
        self.gpt_pp_local = QCheckBox("局部重绘贴回")
        self.gpt_pp_local.setChecked(False)
        self.gpt_pp_local.setEnabled(False)
        self.gpt_pp_local.setVisible(False)
        self.gpt_pp_local.setToolTip(
            "⛔ 已停用（2026-10-07 用户要求）：裁切→重绘→贴回的废品率奇高（模型在裁切里重新构图，贴回原坐标=错位）。\n"
            "修细节请用「衣装重绘」。手动实验仍可用 python tools/local_repaint_composite.py")
        self.gpt_pp_region = QComboBox()
        self.gpt_pp_region.setMaximumWidth(220)          # 标签很长：限宽 + tooltip 兜住完整解释
        try:
            from utils.post_process import REGION_LABELS
            # 第一项 = 实测最稳的多区域链（§二十八）：单区域 subject_no_face 线条最好但约 1/3 概率重排主体出鬼影
            self.gpt_pp_region.addItem("四区串联（实验）", list(STABLE_LOCAL_REGIONS))
            for _key, _label in REGION_LABELS.items():
                self.gpt_pp_region.addItem(_label, _key)
            self.gpt_pp_region.setCurrentIndex(0)
        except Exception:  # noqa: BLE001
            self.gpt_pp_region.addItem("头发", "hair")
        self.gpt_pp_region.setToolTip(
            "局部重绘覆盖哪些区域。默认「稳定四区」= 人物保脸 + 鞋/靴带 + 束腰 + 大腿袜带，逐个重绘并羽化贴回；\n"
            "实测（docs/gpt-image-tid-style/BEST-PIPELINE.md §二十八）：单区域 subject_no_face 线条指标最好，\n"
            "但同一输入重跑约 1/3 概率把主体重排（保脸区的原脸 + 新身体 = 双人鬼影），所以默认用更稳的四区链。"
        )
        pp_row.addWidget(QLabel("gpt 工序:"))
        pp_row.addWidget(self.gpt_pp_structure)
        # 局部重绘（gpt_pp_local / gpt_pp_region）已停用：不再进这一行
        pp_row.addWidget(QLabel("重绘范围:"))
        self.gpt_pp_scope = QComboBox()
        self.gpt_pp_scope.setMaximumWidth(220)           # 同上：范围标签很长，限宽避免把整行撑爆
        try:
            from utils.post_process import REPAINT_SCOPE_LABELS
            for _key, _label in REPAINT_SCOPE_LABELS.items():
                self.gpt_pp_scope.addItem(_label, _key)
            _i = self.gpt_pp_scope.findData("lines_only")
            self.gpt_pp_scope.setCurrentIndex(_i if _i >= 0 else 0)
        except Exception:  # noqa: BLE001
            self.gpt_pp_scope.addItem("只连通线条（不改色不改内容）", "lines_only")
        self.gpt_pp_scope.setToolTip(
            "在整张图上用提示词限制修复范围，不是像素遮罩。所有档位都要求保留身份和设计；模型仍可能改变细节。"
        )
        self.gpt_pp_region.setToolTip("裁切后重绘再贴回，可能产生错位或鬼影；四区串联是历史实验，不作为默认。")
        pp_row.addWidget(self.gpt_pp_scope)
        self.gpt_first_pass_mode = QComboBox()
        self.gpt_first_pass_mode.addItem("首图：自动选择接口", "auto")
        self.gpt_first_pass_mode.addItem("首图：图片输入接口", "edits")
        self.gpt_first_pass_mode.setMaximumWidth(180)
        self.gpt_first_pass_mode.setToolTip("自动：有画风或内容参考图走 edits；无图走 generations。图片输入接口要求有参考图。失败后不切换接口重发。")
        pp_row.addWidget(self.gpt_first_pass_mode)
        pp_row.addStretch(1)
        self.gpt_pp_row = QWidget()
        self.gpt_pp_row.setLayout(pp_row)
        layout.addWidget(self.gpt_pp_row)

        # gpt 通道的「参数」行：画质 / 尺寸 / 首图来源 / 色调 / 加墨。
        # 以前这五组各自占一行，切到 gpt 通道就多出 5 行，把下面固定的队列与日志挤没了
        # （用户 2026-09-24 反馈「UI 混乱、日志看不见」）——现在合并成一行，选项一行、参数一行。
        q_row = QHBoxLayout()
        q_row.addWidget(QLabel("gpt 参数:"))
        self.gpt_quality_combo = QComboBox()
        for _label, _val, _tip in (("high 精细(默认)", "high", "精细质量；费用按实际 token 用量"),
                                   ("xhigh 超精细(2.5)", "xhigh", "仅 GPT Image 2.5 支持"),
                                   ("max 最高(2.5)", "max", "仅 GPT Image 2.5 支持；较高档位不保证每张图都更好"),
                                   ("medium 快省", "medium", "标准质量"),
                                   ("low 预览", "low", "只适合构图预览")):
            self.gpt_quality_combo.addItem(_label, _val)
            self.gpt_quality_combo.setItemData(self.gpt_quality_combo.count() - 1, _tip, 3)  # Qt.ToolTipRole
        self.gpt_quality_combo.setToolTip("首图质量：质量与费用取决于模型及实际返回用量；2.5 可选 xhigh/max。")
        self.gpt_quality_combo.setCurrentIndex(0)
        self.gpt_quality_combo.setMaximumWidth(180)
        q_row.addWidget(self.gpt_quality_combo)

        self.gpt_size_follow_cb = QCheckBox("跟随输入图")
        self.gpt_size_follow_cb.setChecked(True)
        self.gpt_size_follow_cb.setToolTip(
            "按输入图选最接近的画幅，GPT Image 2 系列按约 207 万像素计算尺寸。\n"
            "取消勾选后，可用右侧下拉菜单指定比例。"
        )
        q_row.addWidget(self.gpt_size_follow_cb)

        self.gpt_size_combo = QComboBox()
        for ratio in GPT_IMAGE_ASPECT_RATIOS:
            self.gpt_size_combo.addItem(ratio, ratio)
        self.gpt_size_combo.setCurrentIndex(self.gpt_size_combo.findData("2:3"))
        self.gpt_size_combo.setToolTip("手动指定首图比例（取消左侧「跟随输入图」后生效）。")
        self.gpt_size_combo.setMaximumWidth(128)
        q_row.addWidget(self.gpt_size_combo)

        self.gpt_pp_tone = QCheckBox("色调校准")
        self.gpt_pp_tone.setToolTip(
            "按参考图匹配亮度与饱和度：目标选画风参考图时画面更深更饱和、线条更清楚（画质优先）；\n"
            "选输入照片则更接近照片原色（色彩保真）。只改亮度/饱和度，不动色相。"
        )
        q_row.addWidget(self.gpt_pp_tone)
        self.gpt_pp_tone_target = QComboBox()
        self.gpt_pp_tone_target.addItem("目标=画风参考图", "style")
        self.gpt_pp_tone_target.addItem("目标=输入照片", "photo")
        self.gpt_pp_tone_target.setToolTip("色调校准的目标：画风参考图 = 画质优先；输入照片 = 色彩保真。")
        q_row.addWidget(self.gpt_pp_tone_target)

        self.gpt_pp_ink = QCheckBox("线条加墨")
        self.gpt_pp_ink.setToolTip("只把已有线条压深，让线明显深于局部底色 —— 解决「线条看着稀碎」的问题。")
        q_row.addWidget(self.gpt_pp_ink)

        # 「衣装重绘」：gpt 链**最后一道 Gemini 重绘**（跨实验室那条线也照跑）。标签刻意短，
        # 完整解释进 tooltip —— 这一行是横排的，字太长会把选项区撑宽。
        self.gpt_pp_wardrobe = QCheckBox("衣装重绘")
        self.gpt_pp_wardrobe.setToolTip(
            "最后一道 Gemini 重绘：只画角色**全部衣装**（蕾丝/系带/蝴蝶结/靴袜/荷叶边…），\n"
            "解决细节散乱、糊成一团；件数、配色、材质族、装饰位置与遮挡关系保持不变。\n"
            "用专用固件 prompts/gpt-image-optimize/wardrobe-repair-system.md ——\n"
            "它不套用「重绘提线」那套保守口径（保守口径只修线，不会主动把衣装结构画清楚）。\n"
            "排在「局部重绘」之后、本地「色调校准/加墨」之前；关掉它可省一次 Gemini 调用。"
        )
        q_row.addWidget(self.gpt_pp_wardrobe)
        q_row.addStretch(1)
        self.gpt_param_row = QWidget()
        self.gpt_param_row.setLayout(q_row)
        layout.addWidget(self.gpt_param_row)

        self._on_gen_channel_changed()
        self._load_gpt_pipeline_ui()
        self._connect_gpt_pipeline_signals()

        self.reload_styles_btn = QPushButton("🔄 重新加载配置")
        self.reload_styles_btn.setFixedWidth(120)
        self.reload_styles_btn.clicked.connect(self.reload_styles)
        style_select_layout.addWidget(self.reload_styles_btn)
        
        style_select_layout.addStretch()
        layout.addLayout(style_select_layout)
        layout.addStretch(1)      # 选项区多余的高度收在底部留白里，别把每一行撑开（最大化时最明显）
        

        
        # ---- 以下是固定区（不随选项区滚动）：② 生成图片 / 队列 / 日志，必须一直看得见 ----
        self.bottom_panel = QWidget()
        bottom = QVBoxLayout(self.bottom_panel)
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(6)

        gen_img_layout = QHBoxLayout()
        self.gen_orig_btn = QPushButton("② 生成图片 (基于 原始 提示词)")
        self.gen_orig_btn.setFixedHeight(35)
        self.gen_orig_btn.clicked.connect(lambda: self.trigger_image_generation("original"))
        self.gen_orig_btn.setEnabled(False)

        self.gen_ref_btn = QPushButton("② 生成图片 (基于 优化 提示词)")
        self.gen_ref_btn.setFixedHeight(35)
        self.gen_ref_btn.clicked.connect(lambda: self.trigger_image_generation("refined"))
        self.gen_ref_btn.setEnabled(False)

        # 「转化二次元」：独立动作，不需要先做文本分析——把当前输入照片直接交给
        # 图片 edit 接口（通道跟随上方「生图通道」单选），prompt 固件全文固定。
        self.anime_convert_btn = QPushButton("转化二次元")
        self.anime_convert_btn.setFixedHeight(35)
        self.anime_convert_btn.setEnabled(False)
        self.anime_convert_btn.setToolTip(
            "把当前预览的真人照片作为唯一人物参考，走图片 edit 接口重绘成日系二次元美少女商业插画。\n"
            "提示词为固定全文（prompts/anime-convert/edit-prompt.md），不挂画风参考图。\n"
            "通道跟随「生图通道」单选：gpt-image → /v1/images/edits（模型/画质读 aigc-2d-gpt 配置）；\n"
            "Gemini → 全局生图配置的模型与接口（generateContent，照片作为内联附件）。\n"
            "输出比例锁定为输入照片的最接近官方比例，产物落 data/<日期>/anime-convert/。"
        )
        self.anime_convert_btn.clicked.connect(self.trigger_anime_convert)

        gen_img_layout.addWidget(self.gen_orig_btn)
        gen_img_layout.addWidget(self.gen_ref_btn)
        self.preview_request = QPushButton("预览请求")
        menu = QMenu(self.preview_request)
        for key, label in (("original", "原始提示词"), ("refined", "优化提示词")):
            menu.addAction(label).triggered.connect(lambda checked=False, k=key: self._preview_request(k))
        menu.addSeparator()
        for key, label in (("original", "原始描述"), ("refined", "优化描述")):
            menu.addAction(f"{label} → NAI 写词").triggered.connect(
                lambda checked=False, k=key: self._prepare_nai_description(k))
        self.preview_request.setMenu(menu)
        gen_img_layout.addWidget(self.preview_request)
        gen_img_layout.addWidget(self.anime_convert_btn)

        gen_control_layout = QHBoxLayout()
        self.gen_countdown_label = QLabel("生图超时倒计时: --")
        self.cancel_gen_btn = QPushButton("终止当前生图")
        self.cancel_gen_btn.setEnabled(False)
        self.cancel_gen_btn.clicked.connect(self.cancel_image_generation)
        gen_img_layout.addWidget(self.cancel_gen_btn)
        gen_img_layout.addWidget(self.gen_countdown_label)
        self.gen_orig_btn.setText("② 原始提示词生图")
        self.gen_ref_btn.setText("② 优化提示词生图")
        self.cancel_gen_btn.setFixedHeight(35)
        bottom.addLayout(gen_img_layout)

        history_header_layout = QHBoxLayout()
        # 「队列 N 条 ｜ 进行中 M」是**实时**在跑数：`线程#N` 只是累计提交序号，跑完不回收，
        # 只看那个数字会以为线程没释放（用户 2026-10-06 反馈），这里给一个不打哑谜的口径。
        self.history_summary_label = QLabel(self._queue_summary_text())
        self.history_summary_label.setToolTip(
            "「队列 N 条」= 这个列表里的任务总数（含历史，不会自动清）。\n"
            "「进行中 M」= 此刻真的还有线程在跑的任务数（线程退出即减，跑完就回收）。\n"
            "行里的「线程#N」是**累计提交序号**，给日志与重跑引用用，不是当前线程数。"
        )
        history_header_layout.addWidget(self.history_summary_label)
        history_header_layout.addStretch()
        self.apply_history_btn = QPushButton("设为当前结果")
        self.apply_history_btn.setEnabled(False)
        self.apply_history_btn.clicked.connect(self.apply_selected_history_result)
        history_header_layout.addWidget(self.apply_history_btn)
        self.open_history_btn = QPushButton("查看选中结果")
        self.open_history_btn.setEnabled(False)
        self.open_history_btn.clicked.connect(self.open_selected_history_detail)
        history_header_layout.addWidget(self.open_history_btn)
        bottom.addLayout(history_header_layout)

        self.history_list = QListWidget()
        self.history_list.setMinimumHeight(120)          # 队列常驻：绿色[完成] 就靠它看
        self.history_list.setToolTip(
            "分析队列：每行一条分析任务（批量提交会排进同一列表）。\n"
            "状态 = 该任务**全部工序**的状态：绿色[已完成] 表示分析、生图、后处理都跑完了。\n"
            "行里的「线程#N」是累计提交序号（跑完不回收，给日志与重跑引用用）；\n"
            "真正「还在跑几条」看标题行的「进行中 M」。\n"
            "Gemini 中途重试过（429/5xx 自动重试、首图审计打回重画）会在该任务下面多一行\n"
            "「🔁 已发起重试… ｜ 任务 ID xxxx」。\n"
            "在失败/超时的记录上点右键可「重跑分析」或「重跑分析并生图」。"
        )
        self.history_list.itemSelectionChanged.connect(self._update_history_action_buttons)
        self.history_list.itemDoubleClicked.connect(lambda _item: self.open_selected_history_detail())
        self.history_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history_list.customContextMenuRequested.connect(self._on_history_context_menu)
        bottom.addWidget(self.history_list)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(120)              # 日志常驻：以前被 gpt 选项行挤成 0 高
        log_toolbar_layout = QHBoxLayout()
        log_toolbar_layout.addStretch()
        self.clear_log_btn = QPushButton("清空日志")
        self.clear_log_btn.clicked.connect(self.log_text.clear)
        log_toolbar_layout.addWidget(self.clear_log_btn)
        bottom.addLayout(log_toolbar_layout)
        bottom.addWidget(self.log_text)

        outer_layout.addWidget(self.bottom_panel, 1)   # 多余空间给队列 + 日志（两者都是 Expanding）

        self.setLayout(outer_layout)
        self._reload_upscale_models()
        self.set_upscale_options_defaults(self.get_upscale_options() if self.get_upscale_options else {})
        self.set_outfit_style_options(
            self.get_outfit_style_history() if self.get_outfit_style_history else [],
            self.get_outfit_style_default() if self.get_outfit_style_default else ""
        )

    def _resolve_ar_for_first_stage(self, original_ar: str) -> str:
        """第一次：分析完成后用于保存 prompts 的长宽比"""
        if not self.get_ar_policy:
            return original_ar
        policy = self.get_ar_policy() or {}
        override_first = (policy.get("override_first") or "").strip()
        if override_first.startswith("不覆盖"):
            return original_ar
        # 【修改前】return default_ar
        # 【修改后】返回用户选择的覆盖比例
        return override_first

    def _resolve_ar_for_second_stage(self, original_ar: str) -> str:
        """第二次：真正调用生图接口时的长宽比"""
        if not self.get_ar_policy:
            return original_ar
        policy = self.get_ar_policy() or {}
        override_second = (policy.get("override_second") or "").strip()
        if override_second.startswith("不覆盖"):
            return original_ar
        # 【修改前】return default_ar
        # 【修改后】返回用户选择的覆盖比例
        return override_second


    def update_styles(self, style_keys):
        """由外部 app.py 调用以同步最新的画风列表"""
        curr_main = self.main_style_combo.currentText()
        preferred = curr_main or getattr(self, "_saved_style_selection", "")
        ordered_styles = [name for name in style_keys if name != RANDOM_STYLE_LABEL]
        insert_at = (ordered_styles.index("默认(无附加)") + 1
                     if "默认(无附加)" in ordered_styles else min(1, len(ordered_styles)))
        ordered_styles.insert(insert_at, RANDOM_STYLE_LABEL)
        self.main_style_combo.blockSignals(True)
        self.main_style_combo.clear()
        self.main_style_combo.addItems(ordered_styles)
        if preferred in ordered_styles:
            self.main_style_combo.setCurrentText(preferred)
        self.main_style_combo.blockSignals(False)
        self._refresh_style_ref_availability()

    def _refresh_style_ref_availability(self):
        """加载样式列表后按当前样式的参考图是否存在刷新参考模式可用性。"""
        styles_data = self.get_styles() or {}
        name = self.main_style_combo.currentText()
        if name == RANDOM_STYLE_LABEL:
            from utils.styles import enabled_style_names
            has_ref = any(ref_image_valid(style_ref_image(styles_data, candidate))
                          for candidate in enabled_style_names(styles_data)
                          if candidate != RANDOM_STYLE_LABEL)
        else:
            has_ref = ref_image_valid(style_ref_image(styles_data, name))
        self.style_ref_mode_combo.set_modes_available(has_ref)
        self.style_sample.set_style_options(name, styles_data.get(name))
        self.style_sample.setEnabled(has_ref and (self._selected_generation_channel() != "gemini"
                                                 or self.style_ref_mode_combo.selected_mode() != "off"))
        return has_ref

    def _on_style_changed(self, _name=None):
        self._refresh_style_ref_availability()
        self._saved_style_selection = self.main_style_combo.currentText()
        self._save_gpt_pipeline_ui()

    def _resolve_generation_style(self, selected_name=None):
        """Resolve the UI's random choice exactly once at a task entry point."""
        selected_name = self.main_style_combo.currentText() if selected_name is None else selected_name
        if selected_name != RANDOM_STYLE_LABEL:
            return selected_name
        from utils.styles import enabled_style_names
        candidates = [name for name in enabled_style_names(self.get_styles() or {})
                      if name not in (RANDOM_STYLE_LABEL, "默认(无附加)")]
        if not candidates:
            raise ValueError("没有可用于随机选择的已启用画风预设")
        return random.choice(candidates)

    def reload_styles(self):
        """重新加载 config-styles.json 配置文件"""
        try:
            if self.on_styles_reload:
                self.on_styles_reload()
            else:
                import json
                config_path = os.path.join(BASE_DIR, 'conf', 'config-styles.json')
                with open(config_path, 'r', encoding='utf-8') as f:
                    styles_data = json.load(f)
                from utils.styles import enabled_style_names
                style_keys = enabled_style_names(styles_data)
                self.update_styles(style_keys)
            self.log_msg(f"✅ 已重新加载配置文件")
        except Exception as e:
            self.log_msg(f"❌ 重新加载配置文件失败: {e}")

    def mousePressEvent(self, event):
        self.setFocus()
        super().mousePressEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls(): event.accept()
        else: event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp')):
                self.image_source = file_path
                self.show_preview(file_path)
                self.log_msg(f"已加载图片: {file_path}")
                self.save_to_source_dir_cb.setEnabled(True)
            else:
                self.log_msg("不支持的文件格式，请拖入图片。")

    def keyPressEvent(self, event):
        if (
            event.modifiers() & Qt.KeyboardModifier.ControlModifier
            and event.key() == Qt.Key.Key_V
        ):
            clipboard_img = ImageGrab.grabclipboard()
            if isinstance(clipboard_img, Image.Image):
                self.image_source = clipboard_img
                self.log_msg("已从剪贴板加载图片。")
                self.show_clipboard_preview(clipboard_img)
            else:
                self.log_msg("剪贴板中没有有效的图片。")

    def show_preview(self, filepath):
        pixmap = QPixmap(filepath)
        self.image_label.setPixmap(
            pixmap.scaled(
                self.image_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self.send_btn.setEnabled(True)
        self._sync_anime_convert_btn()
        self.save_to_source_dir_cb.setEnabled(True)

    def show_clipboard_preview(self, pil_image):
        fp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        try:
            pil_image.save(fp, format="PNG")
            fp.close()
            pixmap = QPixmap(fp.name)
        finally:
            try:
                fp.close()
            except Exception:
                pass
            try:
                os.unlink(fp.name)
            except Exception:
                pass
        self.image_label.setPixmap(
            pixmap.scaled(
                self.image_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self.send_btn.setEnabled(True)
        self._sync_anime_convert_btn()
        # 剪贴板图片无实际文件路径，保存到原图目录不适用；
        # 需先取消勾选，避免 _on_save_to_source_dir_toggled 残留禁用两个自动生图 checkbox
        self.save_to_source_dir_cb.setChecked(False)
        self.save_to_source_dir_cb.setEnabled(False)

    def _next_thread_no(self, attr_name):
        next_no = int(getattr(self, attr_name, 0)) + 1
        setattr(self, attr_name, next_no)
        return next_no

    def _build_thread_prefix(self, thread_kind, thread_no, related_thread_no=None):
        prefix = f"[{thread_kind}#{thread_no}]"
        if related_thread_no is not None:
            prefix = f"[{thread_kind}#{thread_no}|分析线程#{related_thread_no}]"
        return prefix

    def _status_to_text(self, status):
        status_map = {
            "running": "进行中",
            "success": "已完成",
            "timeout": "超时",
            "refused": "被拒(未分析)",
            "cancelled": "已取消",
            "error": "失败",
            "idle": "未开始",
        }
        return status_map.get(str(status or "").strip().lower(), "未知状态")

    def _status_to_color(self, status):
        normalized = str(status or "").strip().lower()
        if normalized == "success":
            return QColor("#1b8f3a")
        if normalized == "running":
            return QColor("#0b63c7")
        if normalized in ("timeout", "refused", "error", "cancelled"):
            return QColor("#b23a2b")
        return QColor("#444444")

    def _create_history_record(self, thread_no, image_source_snapshot, submit_time, task_hash, source_path=None):
        task_id = f"analysis-{thread_no}"
        submit_time_text = submit_time.strftime("%Y-%m-%d %H:%M:%S")
        if source_path is None:
            source_path = os.path.abspath(image_source_snapshot) if isinstance(image_source_snapshot, str) else ""
        return {
            "task_id": task_id,
            "thread_no": thread_no,
            "task_hash": task_hash,
            "status": "running",
            "status_text": self._status_to_text("running"),
            "submit_time_text": submit_time_text,
            "finish_time_text": "-",
            "source_desc": _describe_image_source(image_source_snapshot),
            "source_path": str(source_path or ""),
            "source_origin": "clipboard" if self._is_clipboard_source(image_source_snapshot) else "file",
            "title": "处理中",
            "result_json": None,
            "saved_json_path": "",
            "saved_prompt_paths": [],
            "aspect_ratio": "",
            "original_prompt": "",
            "refined_prompt": "",
        }

    def _insert_history_record(self, record):
        task_id = record["task_id"]
        self._analysis_history[task_id] = record
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, task_id)
        self.history_list.insertItem(0, item)
        self._refresh_history_item(task_id)
        self.history_list.setCurrentItem(item)
        self._refresh_queue_summary()

    def _refresh_history_status_text(self, record):
        """状态文案：进行中时把当前阶段也带上（生图 / 后处理），避免"已完成"抢跑。"""
        base = str(record.get("status_text") or self._status_to_text(record.get("status")))
        phase = str(record.get("phase") or "").strip()
        if str(record.get("status") or "").lower() == "running" and phase:
            return f"{base}·{phase}"
        if record.get("failed_stage") and record.get("pipeline_error"):
            from utils.generation_checkpoint import STAGE_LABELS
            base += "·" + STAGE_LABELS.get(record["failed_stage"], record["failed_stage"])
        return base

    def _history_row_text(self, record):
        """队列一行文本（转发到模块级实现，见 `analysis_queue_row_text`）。"""
        return analysis_queue_row_text(self, record)

    def _record_is_in_flight(self, record):
        """这条记录现在还在跑吗（分析线程 / 生图线程 / 后处理线程任一挂着它）。"""
        if not isinstance(record, dict):
            return False
        if str(record.get("status") or "").strip().lower() != "running":
            return False
        task_id = str(record.get("task_id") or "")
        for thread in list(getattr(self, "_active_analysis_threads", []) or []):
            if task_id and str(getattr(thread, "meta_task_id", "") or "") == task_id:
                return True
        task_hash = str(record.get("task_hash") or "").strip()
        belongs = getattr(self, "_pipeline_pending_for_hash", None)
        return bool(task_hash and callable(belongs) and belongs(task_hash))

    def _queue_summary_text(self):
        """队列摘要：条数 + **此刻真正在跑**的条数。

        `线程#N` 是累计提交序号，跑完不回收，所以它只增不减 —— 光看那个数字会以为还有一堆线程
        （用户 2026-10-06 反馈「以前跑完的线程不释放吗」）。这里明确给出实时在跑数。
        """
        history = getattr(self, "_analysis_history", {}) or {}
        total = len(history)
        running = []
        try:
            running = [record for record in list(history.values()) if self._record_is_in_flight(record)]
        except Exception:  # noqa: BLE001 - 摘要只是显示，不能影响队列本身
            running = []
        text = f"历史分析结果：队列 {total} 条 ｜ 进行中 {len(running)}"
        if not running:
            return text
        breakdown = []
        if getattr(self, "_active_analysis_threads", None):
            breakdown.append(f"分析 {len(self._active_analysis_threads)}")
        if getattr(self, "_active_img_threads", None):
            breakdown.append(f"生图 {len(self._active_img_threads)}")
        if getattr(self, "_active_post_threads", None):
            breakdown.append(f"后处理 {len(self._active_post_threads)}")
        if breakdown:
            text += "（" + "、".join(breakdown) + "）"
        return text

    def _refresh_queue_summary(self):
        label = getattr(self, "history_summary_label", None)
        if label is None:
            return
        summariser = getattr(self, "_queue_summary_text", None)
        if not callable(summariser):
            summariser = lambda: (f"历史分析结果：队列 {len(getattr(self, '_analysis_history', {}) or {})} 条")
        try:
            label.setText(summariser())
        except Exception as exc:  # noqa: BLE001 - 摘要只是显示，不能影响队列本身
            self.log_msg(f"⚠️ 队列摘要刷新失败: {exc}")

    def _on_gemini_thread_log(self, thread, text):
        """生图线程的日志出口：原来的逐行转发 + 认「Gemini 又发起了一次尝试」。"""
        detected = detect_gemini_retry(text)
        if detected:
            self._note_gemini_retry(getattr(thread, "meta_task_hash", ""), detected[0], detected[1])
        self.log_msg(text, prefix=self._build_thread_prefix(
            "生图线程",
            getattr(thread, "meta_thread_no", "?"),
            getattr(thread, "meta_analysis_thread_no", None)))

    def _note_gemini_retry(self, task_hash, kind, attempt=None):
        """把一次 Gemini 重试写进该任务的所有队列记录（含重跑产生的记录）。"""
        changed = False
        for task_id in self._history_task_ids_for_hash(task_hash):
            record = self._analysis_history.get(task_id)
            if not isinstance(record, dict):
                continue
            wrote, count, stamp = record_gemini_retry(record, kind, attempt)
            if not wrote:
                continue
            changed = True
            label = _GEMINI_RETRY_KIND_LABELS.get(kind, kind)
            self.log_msg(f"🔁 已发起重试：{label} 第 {count} 次（{stamp}）"
                         f" | 任务 ID {str(task_hash or '--------')}"
                         f" | 队列第 {record.get('thread_no', '?')} 条")
            self._refresh_history_item(task_id)
        if changed:
            self._refresh_queue_summary()
        return changed

    def _refresh_history_item(self, task_id):
        record = self._analysis_history.get(task_id)
        if not record:
            self.log_msg(f"⚠️ _refresh_history_item: 未找到 task_id={task_id} 的历史记录")
            return
        found = False
        for row in range(self.history_list.count()):
            item = self.history_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) != task_id:
                continue
            found = True
            try:
                item.setText(analysis_queue_row_text(self, record))
            except Exception as exc:  # noqa: BLE001 - 行文本渲染失败不能把整条记录刷没
                self.log_msg(f"⚠️ 队列行文本渲染失败，退回基础文案: {exc}")
                item.setText(f"[{record.get('status_text', '-')}] 线程#{record.get('thread_no', '?')} / "
                             f"{record.get('task_hash', '--------')}\n{record.get('title', '未命名')}")
            item.setForeground(self._status_to_color(record.get("status")))
            item.setToolTip(str(record.get("pipeline_error") or "") + "\n" +
                            "\n".join(record.get("generation_checkpoints") or []) +
                            (f"\n⚠️ {record.get('pipeline_warning')}" if record.get("pipeline_warning") else "") +
                            (f"\n{record.get('gemini_retry_note')}" if record.get("gemini_retry_note") else ""))
            break
        if not found:
            self.log_msg(f"⚠️ _refresh_history_item: task_id={task_id} 对应的 QListWidgetItem 未找到，列表可能已被清空")
        refresh = getattr(self, "_refresh_queue_summary", None)
        if callable(refresh):
            refresh()

    def _update_history_record(self, task_id, **kwargs):
        if not task_id:
            self.log_msg(f"⚠️ _update_history_record: task_id 为空，无法更新历史记录。kwargs={kwargs}")
            return
        record = self._analysis_history.get(task_id)
        if not record:
            self.log_msg(f"⚠️ _update_history_record: 未找到 task_id={task_id} 的历史记录，可能已被移除或从未创建。kwargs={kwargs}")
            return
        record.update(kwargs)
        record["status_text"] = self._status_to_text(record.get("status"))
        self._refresh_history_item(task_id)
        refresh = getattr(self, "_refresh_queue_summary", None)
        if callable(refresh):
            refresh()

    def _selected_history_record(self):
        item = self.history_list.currentItem()
        if item is None:
            return None
        task_id = item.data(Qt.ItemDataRole.UserRole)
        return self._analysis_history.get(task_id)

    def _guess_final_products(self, task_hash, date_str=None):
        """兜底：在 data/<日期>/ 里找 **-final- 产物（以最终产物为准的判定依据）。"""
        import glob
        day = date_str or datetime.datetime.now().strftime("%Y%m%d")
        pattern = os.path.join("data", day, f"*{task_hash}*-final-*")
        hits = [p for p in glob.glob(pattern) if os.path.isfile(p)]
        return sorted(hits, key=os.path.getmtime)

    def _history_task_ids_for_hash(self, task_hash):
        """同一个 task_hash 可能有多条记录（重跑），全部都要收尾。"""
        h = str(task_hash or "").strip()
        return [tid for tid, rec in self._analysis_history.items()
                if h and str(rec.get("task_hash") or "").strip() == h]

    def _pipeline_pending_for_hash(self, task_hash):
        """该任务是否还有生图/后处理线程在跑。"""
        h = str(task_hash or "").strip()

        def _belongs(thread):
            if str(getattr(thread, "meta_task_hash", "") or "").strip() == h:
                return True
            return h and h in str(getattr(thread, "meta_task_id", "") or "")

        pending = [t for t in list(self._active_img_threads) + list(getattr(self, "_active_post_threads", []))
                   if _belongs(t)]
        return pending

    def _finalize_task_pipeline(self, task_hash, final_products=None, require_products=True):
        """只有「没有待跑线程 + 有最终产物」时，队列才置为绿色已完成。

        `require_products=False`：只用于本来就不产图的任务，启动生图失败不得降为只分析。
        """
        pending = self._pipeline_pending_for_hash(task_hash)
        if pending:
            kinds = []
            if any(t in self._active_img_threads for t in pending):
                kinds.append("生图")
            if any(t in getattr(self, "_active_post_threads", []) for t in pending):
                kinds.append("后处理")
            for task_id in self._history_task_ids_for_hash(task_hash):
                self._update_history_record(task_id, status="running", phase="+".join(kinds) or "处理中")
            return False
        finalized = False
        for task_id in self._history_task_ids_for_hash(task_hash):
            record = self._analysis_history.get(task_id) or {}
            if record.get("pipeline_error"):
                self._update_history_record(
                    task_id, status="error", phase="",
                    finish_time_text=datetime.datetime.now().strftime("%H:%M:%S"))
                continue
            products = list(final_products or record.get("final_products") or [])
            if not products:
                products = self._guess_final_products(task_hash)     # 以 -final- 产物为准
            if not products and require_products:
                # 生图这条线自己失败了（线程已退出且没产物）→ 标红，别让它永远「进行中·等待最终产物」
                failure = str(record.get("pipeline_error") or "").strip()
                if failure:
                    self._update_history_record(
                        task_id,
                        status="error",
                        phase="",
                        finish_time_text=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    )
                    self.log_msg(f"❌ 队列标记失败（{failure}）：{record.get('title', '未命名')}")
                    continue
                self._update_history_record(
                    task_id, status="error", phase="", pipeline_error="生图工序已结束，但没有最终产物",
                    finish_time_text=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                self.log_msg(f"❌ 任务 {task_hash} 的线程都结束了，但没有最终产物，队列标记失败。")
                continue
            self._update_history_record(
                task_id,
                status="success",
                phase="",
                pipeline_error="",
                finish_time_text=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                final_products=products,
            )
            if products:
                self.log_msg(f"✅ 队列标记完成（以最终产物为准）: {os.path.basename(str(products[-1]))}")
            else:
                self.log_msg("✅ 队列标记完成（本任务不含生图工序，分析结果已落盘）")
            finalized = True
        return finalized

    def _update_history_action_buttons(self):
        record = self._selected_history_record()
        self.open_history_btn.setEnabled(record is not None)
        # 生图失败（status=error）但分析结果本身是好的 → 仍然允许「设为当前结果」，别把可用产物锁死
        self.apply_history_btn.setEnabled(bool(
            record and str(record.get("status") or "").strip().lower() != "running"
            and record.get("result_json")))

    def _apply_history_record_to_current_state(self, record):
        if not record:
            return False
        if str(record.get("status") or "").strip().lower() == "running":
            return False
        result_json = record.get("result_json")
        if not isinstance(result_json, dict):
            return False
        self.current_task_hash = str(record.get("task_hash") or result_json.get("task_hash") or "").strip()
        self.current_aspect_ratio = str(record.get("aspect_ratio") or result_json.get("aspect_ratio") or "1:1").strip() or "1:1"
        self.current_orig_desc = str(record.get("original_prompt") or result_json.get("original_english_description") or "").strip()
        self.current_refine_desc = str(record.get("refined_prompt") or result_json.get("english_description") or "").strip()
        self.gen_orig_btn.setEnabled(bool(self.current_orig_desc))
        self.gen_ref_btn.setEnabled(bool(self.current_refine_desc))
        return True

    def apply_selected_history_result(self):
        record = self._selected_history_record()
        if not record:
            QMessageBox.information(self, "提示", "请先在历史分析结果中选择一条记录。")
            return
        if not self._apply_history_record_to_current_state(record):
            QMessageBox.information(self, "提示", "只有已结束（含「分析成功但生图失败」）并带结果的历史记录才能设为当前结果。")
            return
        self.log_msg(
            f"已将历史分析结果设为当前结果: 线程#{record.get('thread_no', '?')} / {record.get('task_hash', '--------')} / {record.get('title', '未命名')}"
        )

    def open_selected_history_detail(self):
        record = self._selected_history_record()
        if not record:
            QMessageBox.information(self, "提示", "请先在历史分析结果中选择一条记录。")
            return
        dialog = AnalysisHistoryDetailDialog(record, self)
        dialog.exec()

    # ==================== 分析队列右键菜单（拾取历史） ====================

    RERUNNABLE_STATUSES = ("error", "timeout")

    def _history_record_source_path(self, record):
        """取出该记录可重跑的原图路径；剪贴板图片没有路径，返回空串。"""
        path = str((record or {}).get("source_path") or "").strip()
        return os.path.abspath(path) if path else ""

    def _history_record_usable_path(self, record):
        """路径存在才可重跑（原图可能已被移动/删除）。"""
        path = self._history_record_source_path(record)
        return path if path and os.path.isfile(path) else ""

    def _failed_history_records(self):
        """失败/超时的记录，按提交先后排序（新的记录插在列表顶部，这里按线程号还原提交顺序）。"""
        failed = [
            record for record in self._analysis_history.values()
            if str(record.get("status") or "").strip().lower() in self.RERUNNABLE_STATUSES
        ]
        failed.sort(key=lambda record: record.get("thread_no") or 0)
        return failed

    def _on_history_context_menu(self, pos):
        item = self.history_list.itemAt(pos)
        if item is not None:
            self.history_list.setCurrentItem(item)
        else:
            self.history_list.clearSelection()
            self.history_list.setCurrentRow(-1)
        record = self._selected_history_record()
        source_path = self._history_record_source_path(record)
        usable_path = self._history_record_usable_path(record)
        failed_records = self._failed_history_records()
        menu = QMenu(self.history_list)
        idle = not record or not self._pipeline_pending_for_hash(record.get("task_hash"))
        pickup_action = menu.addAction("🧩 拾取历史…")
        pickup_action.setEnabled(idle)
        menu.addSeparator()
        if record is not None and not usable_path:
            hint = menu.addAction("⚠️ 分析源图不可用（文件已移动/删除，或剪贴板快照被清空）")
            hint.setEnabled(False)
            menu.addSeparator()

        clear_failed_action = menu.addAction(f"🧹 清空失败记录（{len(failed_records)}）")
        clear_failed_action.setEnabled(bool(failed_records))

        menu.addSeparator()
        open_product_dir_action = None
        product_path = ""
        if record and str(record.get("status") or "").strip().lower() == "success":
            for path in reversed(record.get("final_products") or []):
                if path and os.path.isfile(path):
                    product_path = os.path.abspath(path)
                    break
            open_product_dir_action = menu.addAction("📂 打开生成图所在目录")
            open_product_dir_action.setEnabled(bool(product_path))
        open_dir_action = menu.addAction("📂 打开源图所在目录")
        open_dir_action.setEnabled(bool(usable_path))
        copy_path_action = menu.addAction("📋 复制源图路径")
        copy_path_action.setEnabled(bool(source_path))
        remove_action = menu.addAction("🗑️ 移除该记录")
        remove_action.setEnabled(bool(record) and str(record.get("status") or "").strip().lower() != "running")

        chosen = menu.exec(self.history_list.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if chosen is pickup_action:
            self._pickup_generation_history(record)
        elif chosen is clear_failed_action:
            self._clear_failed_history_records()
        elif chosen is open_product_dir_action:
            directory = os.path.dirname(product_path)
            if not os.path.isdir(directory) or not QDesktopServices.openUrl(QUrl.fromLocalFile(directory)):
                QMessageBox.warning(self, "打开目录失败", f"无法打开生成图所在目录：\n{directory}")
        elif chosen is open_dir_action:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(usable_path)))
        elif chosen is copy_path_action:
            QApplication.clipboard().setText(source_path)
            self.log_msg(f"📋 已复制源图路径: {source_path}")
        elif chosen is remove_action:
            self._remove_history_record(record)

    def _pickup_generation_history(self, record, checkpoint_path=""):
        from modules.image_analysis.history_pickup import (HistoryPickupDialog,
            branch_from_artifact, discover_generation_checkpoints)
        from utils.analysis_gen import publish_final_output

        checkpoints = discover_generation_checkpoints(
            os.path.join(BASE_DIR, "data"), (record or {}).get("task_hash", ""))
        in_memory = [path for path in (record or {}).get("generation_checkpoints", [])
                     if os.path.isfile(path)]
        checkpoints = list(dict.fromkeys(in_memory + checkpoints))
        path = str(checkpoint_path or "")
        if path and os.path.isfile(path):
            checkpoints = list(dict.fromkeys([path] + checkpoints))
        selected_artifact = None
        if checkpoints:
            try:
                dialog = HistoryPickupDialog(checkpoints, self)
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    return False
                path = dialog.checkpoint_path
                selected_hash = os.path.basename(os.path.dirname(path)).split("-", 1)[0]
                artifact = dialog.selected_artifact
                if dialog.action == "rerun-analysis":
                    # 断点里的图都救不了场（或用户不想要）→ 拿源图重新分析一次
                    return self._offer_analysis_rerun(record, checkpoint_path=path)
                if dialog.action == "resume":
                    if not record or str(record.get("task_hash") or "").lower() != selected_hash.lower():
                        record = self._import_generation_checkpoint(path)
                        if not record:
                            return False
                    branch_path, next_stage = branch_from_artifact(
                        path, artifact["path"], artifact["stage"])
                    self.log_msg(f"[拾取历史] 从 {artifact['label']} 继续：{next_stage}；新断点 {branch_path}")
                    return self._resume_generation_checkpoint(record, branch_path)
                if dialog.action == "publish":
                    process_dir = os.path.dirname(os.path.abspath(path))
                    date_dir = os.path.dirname(os.path.dirname(process_dir))
                    with open(path, encoding="utf-8") as stream:
                        snapshot = json.load(stream).get("snapshot") or {}
                    style_name = (snapshot.get("request_payload") or {}).get("style_name", "")
                    published = publish_final_output(
                        artifact["path"], style_name=style_name, process_dir=process_dir,
                        final_dir=date_dir, task_hash=snapshot.get("file_prefix") or
                        selected_hash, prefer_symlink=True)
                    kind = "软链" if os.path.islink(published) else "副本（系统不允许软链）"
                    if record and str(record.get("task_hash") or "").lower() == selected_hash.lower():
                        record["manual_published"] = published
                    self.log_msg(f"[拾取历史] 人工选图已发布为{kind}：{published}")
                    QMessageBox.information(self, "已发布选中图",
                        f"已建立{kind}：\n{published}\n\n原失败断点与审计记录保留。")
                    return True
            except Exception as exc:
                QMessageBox.warning(self, "拾取历史失败", str(exc))
                return False

        # 走到这里说明「没有可拾取的过程图」：没有断点，或断点里没有可续跑/发布的图。
        # 光弹一句「没有可用的分析提示词」就把用户堵死是不对的 —— 分析产物可能丢了，
        # 但**源图还在**，那就给他一次重新分析的机会（Gemini 与 gpt 通道一视同仁）。
        return self._resolve_record_without_artifacts(record, checkpoint_path=path)

    def _resolve_record_without_artifacts(self, record, checkpoint_path=""):
        """没有可拾取过程图时的统一出口：先试重跑生图，再退到「重新分析」。

        重跑生图那一步会自己看通道（gpt-image 记录、没有提示词，都会转到「重新分析」）。
        """
        if record is None:
            QMessageBox.information(self, "没有生图历史", "没有自动保存的 GPT 生图断点。"
                                    "（选中队列里的某条任务再右键，可重跑它的 Gemini 生图。）")
            return False
        if checkpoint_path:
            # 用户明确挑了一个断点/过程图，但里面没有可续跑或可发布的图 → 直接给「重新分析」
            return self._offer_analysis_rerun(record, checkpoint_path=checkpoint_path)
        return self._rerun_gemini_generation(record)

    def _analysis_rerun_summary(self, record, channel, checkpoint_path=""):
        """重新分析确认框里的清单：来源图 / 画风 / 画幅 / 通道 / 任务号。"""
        record = record or {}
        result_json = record.get("result_json") if isinstance(record.get("result_json"), dict) else {}
        params = record.get("generation_params") if isinstance(record.get("generation_params"), dict) else {}
        source = self._history_record_usable_path(record)
        style_name = str(record.get("style_name") or result_json.get("generation_style_name")
                         or params.get("style_name") or "").strip() or "沿用界面选择"
        aspect_ratio = str(record.get("aspect_ratio") or result_json.get("aspect_ratio") or "").strip() or "按源图重算"
        lines = [
            f"来源图：{os.path.basename(source) if source else '不可用'}",
            f"画风：{style_name}",
            f"画幅：{aspect_ratio}",
            f"生图通道：{self._generation_channel_label(channel)}",
            f"任务号：{record.get('task_hash') or '（新建）'}（沿用原任务号，发布器仍能关联投稿 JSON）",
        ]
        if checkpoint_path:
            lines.append(f"另可见断点（只能从断点图续跑）：{os.path.basename(checkpoint_path)}")
        if str(record.get('status') or '').lower() in ('error', 'timeout', 'refused'):
            lines.append(f"原状态：{record.get('status_text') or record.get('status')}")
        return lines

    @staticmethod
    def _generation_channel_label(channel):
        return ANALYSIS_OFFICIAL_CHANNELS.get(channel, "gpt-image" if channel == "gpt-image" else "Gemini")

    @staticmethod
    def _history_generation_channel(record):
        params = record.get("generation_params")
        options = record.get("analysis_options")
        recorded = (params.get("channel") if isinstance(params, dict) else None) or (
            options.get("channel") if isinstance(options, dict) else None)
        recorded = str(recorded or "").strip()
        return recorded if recorded in ANALYSIS_OFFICIAL_CHANNELS or recorded == "gpt-image" else "gemini"

    def _offer_analysis_rerun(self, record, channel=None, checkpoint_path=""):
        """重新分析一次这条记录的源图（分析产物丢了 / 只有断点没产物时用）。"""
        from modules.image_analysis.history_pickup import AnalysisRerunDialog

        source_path = self._history_record_usable_path(record)
        if not source_path:
            # 「重新分析」完全靠源图：源图没了就没法凭空重建，只能老实告诉用户
            QMessageBox.information(
                self, "无法重新分析",
                "这条记录既没有可重跑的提示词，也没有可用源图"
                "（原图已被移动/删除，或剪贴板快照被清理）。\n"
                "把源图重新拖进预览区再提交分析即可。")
            return False
        task_hash = str((record or {}).get("task_hash") or "").strip()
        if self._pipeline_pending_for_hash(task_hash):
            QMessageBox.information(self, "任务进行中", "该任务还有生图/后处理线程在跑，请等它结束后再重跑。")
            return False
        channel = channel or self._history_generation_channel(record)
        dialog = AnalysisRerunDialog(
            self._analysis_rerun_summary(record, channel, checkpoint_path), channel, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        mode = dialog.mode
        gen_targets = list(dialog.gen_targets) if mode == "generate" else []
        if mode == "generate" and not gen_targets:
            QMessageBox.information(self, "没有可生图的提示词",
                                    "重新分析后要生成图片，请至少勾选一种提示词。")
            return False
        channel_text = self._generation_channel_label(channel)
        self.log_msg(f"🔁 重新分析：线程#{record.get('thread_no', '?')} / {task_hash or '无任务号'}"
                     f" → {os.path.basename(source_path)}（通道 {channel_text}，"
                     f"{'分析后自动生图' if gen_targets else '只做分析'}）")
        return bool(self._rerun_history_record(record, gen_targets=gen_targets, channel=channel,
                                               header_note=f"拾取历史 → 重新分析（{channel_text}）"))

    # -------- Gemini 生图重跑（没有 GPT 断点时的「拾取历史」） --------

    def _gemini_rerun_summary(self, record, result_json, params, targets_available):
        """重跑确认框里展示的参数清单（画风 / 画幅 / 提示词 / 任务号）。"""
        from modules.image_analysis.history_pickup import PROMPT_TYPE_LABELS
        style_name = str(record.get("style_name") or result_json.get("generation_style_name")
                         or (params or {}).get("style_name") or "").strip() or "默认(无附加)"
        aspect_ratio = str(record.get("aspect_ratio") or result_json.get("aspect_ratio")
                           or (params or {}).get("aspect_ratio") or "").strip() or "沿用分析产物"
        length_parts = []
        for key in targets_available:
            text = (result_json.get("original_english_description") if key == "original"
                    else result_json.get("english_description")) or record.get(
                        "original_prompt" if key == "original" else "refined_prompt") or ""
            length_parts.append(f"{PROMPT_TYPE_LABELS[key]} {len(str(text).strip())} 字符")
        return [
            f"生图通道：{self._generation_channel_label(self._history_generation_channel(record))}",
            f"画风：{style_name}",
            f"画幅：{aspect_ratio}",
            f"提示词：{'、'.join(length_parts) or '无'}",
            f"任务号：{record.get('task_hash') or '（新建）'}（沿用原任务号，发布器仍能关联投稿 JSON）",
        ]

    def _ask_gemini_rerun_targets(self, record, available, defaults):
        """弹确认框（可挑提示词）；取消返回空列表。"""
        from modules.image_analysis.history_pickup import GeminiRerunDialog
        result_json = record.get("result_json") if isinstance(record.get("result_json"), dict) else {}
        params = record.get("generation_params") if isinstance(record.get("generation_params"), dict) else {}
        dialog = GeminiRerunDialog(
            self._gemini_rerun_summary(record, result_json, params, list(available)),
            list(available), list(defaults), self,
            channel_label=self._generation_channel_label(self._history_generation_channel(record)))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return []
        return dialog.selected_targets()

    def _rerun_gemini_generation(self, record, prompt_types=None):
        """按历史的通道和提示词新建一次非 GPT 生图任务。"""
        from modules.image_analysis.history_pickup import (available_prompt_types,
                                                          default_rerun_targets, PROMPT_TYPE_LABELS)
        record = record or {}
        params = record.get("generation_params") if isinstance(record.get("generation_params"), dict) else {}
        channel = self._history_generation_channel(record)
        channel_label = self._generation_channel_label(channel)
        if channel == "gpt-image":
            # gpt-image 记录没有断点可续跑时，同样给一次「重新分析」的机会，而不是只弹一句提示
            self.log_msg("[拾取历史] 这条记录是 gpt-image 通道但没有可用断点 → 转「重新分析」。")
            return self._offer_analysis_rerun(record, channel="gpt-image")
        result_json = record.get("result_json") if isinstance(record.get("result_json"), dict) else {}
        available = available_prompt_types(record, result_json)
        if not available:
            # 分析产物丢了（分析没跑完 / 产物被清）→ 用源图重新分析一次，而不是把用户堵死
            self.log_msg("[拾取历史] 这条记录没有可用的分析提示词 → 转「重新分析」。")
            return self._offer_analysis_rerun(record, channel=channel)
        task_hash = str(record.get("task_hash") or "").strip()
        if self._pipeline_pending_for_hash(task_hash):
            QMessageBox.information(self, "任务进行中", "该任务还有生图/后处理线程在跑，请等它结束后再重跑。")
            return False
        targets = [t for t in (prompt_types or []) if t in available]
        if not targets:
            targets = self._ask_gemini_rerun_targets(
                record, available, default_rerun_targets(record, available))
        if not targets:
            return False

        source_path = self._history_record_usable_path(record)
        style_name = str(record.get("style_name") or result_json.get("generation_style_name")
                         or params.get("style_name") or "").strip()
        aspect_ratio = str(record.get("aspect_ratio") or result_json.get("aspect_ratio")
                           or params.get("aspect_ratio") or "").strip()
        bundle = {
            "task_hash": task_hash,
            "wardrobe": dict(params.get("wardrobe") or record.get("wardrobe")
                             or result_json.get("generation_wardrobe") or {}),
            "style_name": style_name,
            "aspect_ratio": aspect_ratio,
            "original_prompt": str(record.get("original_prompt")
                                   or result_json.get("original_english_description") or "").strip(),
            "refined_prompt": str(record.get("refined_prompt")
                                  or result_json.get("english_description") or "").strip(),
            "analysis_json_path": str(record.get("saved_json_path") or "").strip(),
            # 源图只用于画面尺寸/比例参考；分析产物和提示词都在，剪贴板记录也能重跑
            "source_image_path": source_path,
        }
        for key in ("style_sample", "style_ref_mode"):
            if params.get(key):
                bundle[key] = params[key]

        number = self._next_thread_no("_analysis_thread_seq")
        rerun_record = self._create_history_record(number, source_path, datetime.datetime.now(),
                                                   task_hash, source_path=source_path)
        rerun_record.update(
            status="running", status_text=self._status_to_text("running"), phase=f"{channel_label} 生图",
            title=str(record.get("title") or "未命名"), style_name=style_name,
            aspect_ratio=aspect_ratio, original_prompt=bundle["original_prompt"],
            refined_prompt=bundle["refined_prompt"], result_json=record.get("result_json"),
            saved_json_path=bundle["analysis_json_path"], rerun_of=record.get("task_id"),
            source_origin="file" if source_path else "none",
        )
        rerun_record["source_desc"] = (
            f"重跑 {channel_label} 生图（来源：线程#{record.get('thread_no', '?')}"
            + (f" / {os.path.basename(source_path)}" if source_path else " / 无源图，仅用提示词") + "）")
        self._insert_history_record(rerun_record)

        self.log_msg("\n" + ("=" * 72))
        self.log_msg(f"🔁 重跑 {channel_label} 生图：线程#{record.get('thread_no', '?')} / {task_hash}"
                     f" → 新队列任务 线程#{number}（画风 {style_name or '默认'}，画幅 "
                     f"{aspect_ratio or '沿用分析产物'}，提示词 "
                     f"{'、'.join(PROMPT_TYPE_LABELS.get(t, t) for t in targets)}）")
        started = 0
        for target in targets:
            if self.trigger_image_generation(target, is_auto=False, prompt_bundle=bundle,
                                             analysis_thread_no=record.get("thread_no"),
                                             channel=channel):
                started += 1
        if not started:
            self._update_history_record(
                rerun_record["task_id"], status="error", phase="",
                pipeline_error=f"{channel_label} 重跑没有启动，请查看生图日志。")
            return False
        self._update_history_record(rerun_record["task_id"], status="running", phase=f"{channel_label} 生图")
        return True

    def _import_generation_checkpoint(self, path=None):
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择 generation-checkpoint.json 或 GPT 首图的 .request.json", "data", "JSON (*.json)")
        if not path:
            return False
        try:
            from utils.generation_checkpoint import import_generation_checkpoint
            selected = self._selected_history_record() or {}
            path, checkpoint = import_generation_checkpoint(path, self.get_styles(), selected.get("result_json"))
            snapshot = checkpoint["snapshot"]
            number = self._next_thread_no("_analysis_thread_seq")
            record = self._create_history_record(number, "", datetime.datetime.now(),
                                                 snapshot.get("file_prefix") or "analysis-gpt", source_path="")
            record.update(generation_checkpoints=[path], result_json=snapshot.get("analysis_result") or {},
                          title="工序断点：" + snapshot["request_payload"].get("style_name", "默认"),
                          source_desc=os.path.basename(os.path.dirname(path)),
                          status="success" if checkpoint.get("status") == "success" else "error")
            record["status_text"] = self._status_to_text(record["status"])
            self._insert_history_record(record)
            if checkpoint.get("imported_legacy"):
                self.log_msg("[断点导入] 已恢复旧首图及工序配置；旧快照未保存的审计开关/条款取当前画风配置，请核对。")
            return record
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return False

    def _resume_generation_checkpoint(self, record, path, mode="resume"):
        """Replay original settings without re-analysing or re-generating GPT."""
        from utils.gpt_workflow_settings import postprocess_enabled
        if not postprocess_enabled():
            self.log_msg("后续工序关闭，请先勾选「后续工序」再续跑修复或审计。")
            return False
        if not record or self._pipeline_pending_for_hash(record.get("task_hash")):
            return False
        try:
            with open(path, encoding="utf-8") as stream:
                checkpoint = json.load(stream)
            import copy
            snapshot = copy.deepcopy(checkpoint["snapshot"])
            snapshot["request_payload"]["postprocess_enabled"] = True
            if mode == "first":
                snapshot["request_payload"].pop("manual_repaint_input", None)
                # Explicit redraw is a new attempt: use current rendering instructions,
                # while retaining the original GPT image and its actual content prompt.
                from utils.style_gpt import resolve_style_clauses, style_prompt_gpt
                styles = self.get_styles()
                style_name = snapshot["request_payload"].get("style_name", "")
                if style_name in styles:
                    clauses, _ = resolve_style_clauses(styles[style_name])
                    snapshot["request_payload"]["style_text"] = style_prompt_gpt(styles, style_name)
                    snapshot["request_payload"]["clauses"] = clauses
                    snapshot["style_clauses"] = clauses + list(
                        snapshot["request_payload"].get("proportion_clauses") or [])
                    self.log_msg("[重绘重跑] 使用当前画风说明与渲染条款；保留原 GPT 首图及实际内容请求。")
            if mode != "resume":
                snapshot["steps"].setdefault("repaint", {}).update(enabled=True)
            if mode == "current":
                instruction, accepted = QInputDialog.getMultiLineText(
                    self, "Gemini 定点重绘", "描述需要修正的人体 / 姿势问题（保留未提及部分）：")
                if not accepted or not instruction.strip():
                    return False
                snapshot["request_payload"]["manual_repaint_input"] = (checkpoint.get("last_outputs") or [])[-1]
                # Manual instructions explicitly permit anatomy/pose edits; the normal
                # full-scope identity lock would otherwise forbid those very changes.
                snapshot["steps"]["repaint"].update(reference_mode="none", scope="manual")
                snapshot["firmware"] = render_prompt_file(
                    "single-analyzer-manual-repaint.md", {"correction": instruction.strip()})
            if mode != "resume":
                # Keep the original task and recipe intact; repairs are separate attempts.
                from utils.generation_checkpoint import GenerationCheckpoint
                path = os.path.join(os.path.dirname(path), "generation-checkpoint-retry-" +
                                    datetime.datetime.now().strftime("%H%M%S%f") + ".json")
                branch = GenerationCheckpoint(path, snapshot)
                branch.data = copy.deepcopy(checkpoint)
                branch.data["snapshot"] = snapshot
                branch.save()
            thread = GptImageGenWorkerThread(
                **snapshot, checkpoint_path=path,
                restart_stage="pipeline" if mode != "resume" else "")
            thread.meta_thread_no = self._next_thread_no("_image_gen_thread_seq")
            thread.meta_analysis_thread_no = record.get("thread_no")
            thread.meta_task_hash = record.get("task_hash")
            thread.meta_prompt_type = "断点续跑" if mode == "resume" else "Gemini 重新重绘"
            thread.meta_analysis_json_path = record.get("saved_json_path")
            thread.meta_is_auto = False
            record["pipeline_error"] = ""
            record["failed_stage"] = ""
            self._update_history_record(record.get("task_id"), status="running", phase=thread.meta_prompt_type)
            self._active_img_threads.append(thread)
            timeout = int(self.get_timeout_seconds()) if self.get_timeout_seconds else 120
            self._start_image_gen_runtime(self._pipeline_timeout_budget(timeout, thread.steps, thread.request_payload))
            thread.log_signal.connect(self.log_msg)
            thread.finish_signal.connect(lambda files, t=thread: self.on_image_generation_finished(t, files))
            thread.finished.connect(lambda t=thread: self._on_image_thread_stopped(t))
            thread.start()
            return True
        except Exception as exc:
            QMessageBox.warning(self, "无法续跑", str(exc))
            return False

    def _rerun_history_record(self, record, gen_targets=None, header_note=None, channel=None):
        """按记录里的源图（原图或剪贴板快照）重新提交一次分析（可选：分析成功后自动生图）。"""
        usable_path = self._history_record_usable_path(record)
        if not usable_path:
            QMessageBox.warning(
                self, "无法重跑",
                "该记录的分析源图不可用：原图已被移动/删除，或剪贴板快照被清理（cache/temp 可清空）。"
            )
            return False
        origin_text = "剪贴板快照" if str(record.get("source_origin") or "") == "clipboard" else "原图"
        self._commit_outfit_style_text(self.outfit_style_combo.currentText(), add_to_history=True)
        self.log_msg("\n" + ("=" * 72))
        self.log_msg(
            f"🔁 重跑分析：线程#{record.get('thread_no', '?')} / {record.get('task_hash', '--------')}"
            f" / {record.get('title', '未命名')}（原状态: {record.get('status_text', '未知')}）"
            f" → {origin_text} {os.path.basename(usable_path)}"
        )
        thread = self._launch_analysis_task(
            _clone_image_source(usable_path),
            gen_targets=gen_targets,
            channel=channel,
            atmosphere=dict((record.get("analysis_options") or {}).get("generation_atmosphere")
                            or (record.get("result_json") or {}).get("generation_atmosphere") or {}),
            wardrobe=dict(record.get("wardrobe") or (record.get("generation_params") or {}).get("wardrobe")
                          or (record.get("result_json") or {}).get("generation_wardrobe") or {}),
            header_note=header_note or f"重跑来源: 线程#{record.get('thread_no', '?')}"
                                       f"（{record.get('status_text', '未知')}）",
        )
        if thread is None:
            return False
        if thread.meta_force_gen_targets:
            targets_text = " + ".join(
                "原始提示词" if target == "original" else "优化提示词"
                for target in thread.meta_force_gen_targets
            )
            self.log_msg(f"🤖 本次重跑将在分析成功后自动生图：{targets_text}")
        return True

    def _rerun_failed_history_records(self):
        failed_records = self._failed_history_records()
        if not failed_records:
            QMessageBox.information(self, "提示", "当前没有失败或超时的记录。")
            return
        runnable = [record for record in failed_records if self._history_record_usable_path(record)]
        skipped = len(failed_records) - len(runnable)
        if not runnable:
            QMessageBox.warning(
                self, "无法重跑",
                f"{len(failed_records)} 条失败记录的原图都不可用（剪贴板图片或文件已被移动/删除）。"
            )
            return
        message = (
            f"将重跑 {len(runnable)} 条失败/超时记录（沿用当前勾选的选项与超时设置）。"
        )
        if skipped:
            message += f"\n另有 {skipped} 条因原图不可用会被跳过。"
        message += "\n\n是否继续？"
        if QMessageBox.question(self, "重跑失败项", message) != QMessageBox.StandardButton.Yes:
            return
        started = 0
        for record in runnable:
            if self._rerun_history_record(record):
                started += 1
        self.log_msg(f"🔁 重跑失败项完成：已提交 {started}/{len(runnable)} 条。")

    def _remove_history_record(self, record):
        if not record:
            return
        task_id = record.get("task_id")
        if str(record.get("status") or "").strip().lower() == "running":
            QMessageBox.information(self, "提示", "该任务仍在进行中，请等它结束后再移除。")
            return
        self._analysis_history.pop(task_id, None)
        for row in range(self.history_list.count()):
            item = self.history_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == task_id:
                self.history_list.takeItem(row)
                break
        self._update_history_action_buttons()
        self._refresh_queue_summary()
        self.log_msg(
            f"🗑️ 已从分析队列移除记录: 线程#{record.get('thread_no', '?')} / {record.get('task_hash', '--------')}"
        )

    def _clear_failed_history_records(self):
        failed_records = self._failed_history_records()
        if not failed_records:
            QMessageBox.information(self, "提示", "当前没有失败或超时的记录。")
            return
        message = (
            f"将从分析队列中移除 {len(failed_records)} 条失败/超时记录。\n"
            "（只清列表，不动磁盘上已保存的文件）\n\n是否继续？"
        )
        if QMessageBox.question(self, "清空失败记录", message) != QMessageBox.StandardButton.Yes:
            return
        for record in list(failed_records):
            self._remove_history_record(record)
        self.log_msg(f"🧹 已清空 {len(failed_records)} 条失败/超时记录。")

    def log_msg(self, text, prefix=None):
        message = "" if text is None else str(text)
        if prefix:
            lines = message.splitlines()
            if not lines:
                lines = [message]
            message = "\n".join(f"{prefix} {line}" if line else prefix for line in lines)
        # Audit callbacks run inside the image worker. Never layout QTextEdit
        # text there: Qt widgets and their font/layout objects belong to the GUI.
        if QThread.currentThread() != self.thread():
            self.queued_log.emit(message)
            return
        self._append_log_on_gui(message)

    @pyqtSlot(str)
    def _append_log_on_gui(self, message):
        self.log_text.append(message)
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def process_image(self):
        if not self.image_source: return
        self._commit_outfit_style_text(self.outfit_style_combo.currentText(), add_to_history=True)
        image_source_snapshot = _clone_image_source(self.image_source)
        self.log_msg("\n" + ("=" * 72))
        self._launch_analysis_task(image_source_snapshot)

    def _save_clipboard_snapshot(self, pil_image):
        """把剪贴板图片落成 PNG 快照，返回路径（失败返回空串）。

        目的：让「Ctrl+V 粘贴进来」的分析记录也能在队列里右键重跑——
        否则这条记录只有内存里的 PIL 对象，重跑时无源可用。
        """
        try:
            os.makedirs(CLIPBOARD_SNAPSHOT_DIR, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            fd, snapshot_path = tempfile.mkstemp(
                prefix=f"clip-{stamp}-", suffix=".png", dir=CLIPBOARD_SNAPSHOT_DIR
            )
            os.close(fd)
            image = pil_image
            if image.mode not in ("RGB", "RGBA", "L", "P"):
                image = image.convert("RGBA")
            image.save(snapshot_path, format="PNG")
            return os.path.abspath(snapshot_path)
        except Exception as e:
            self.log_msg(f"⚠️ 剪贴板图片快照保存失败，本次记录将无法右键重跑: {e}")
            return ""

    def _is_clipboard_source(self, source):
        if isinstance(source, Image.Image):
            return True
        if not isinstance(source, str) or not source:
            return False
        try:
            root = os.path.normcase(os.path.abspath(CLIPBOARD_SNAPSHOT_DIR))
            path = os.path.normcase(os.path.abspath(source))
            return os.path.commonpath([root, path]) == root
        except ValueError:
            return False

    def _snapshot_analysis_options(self, source, gen_targets=None, channel=None):
        """提交时固定任务意图；剪贴板快照路径不属于用户的原图目录。"""
        forced = [t for t in (gen_targets or []) if t in ("original", "refined")]
        save_to_source = bool(
            not forced and self.save_to_source_dir_cb.isChecked()
            and isinstance(source, str) and os.path.isfile(source)
            and not self._is_clipboard_source(source))
        targets = forced or ([t for t, cb in (("original", self.auto_gen_orig_cb),
                                              ("refined", self.auto_gen_ref_cb)) if cb.isChecked()]
                             if gen_targets is None else [])
        return {"save_to_source": save_to_source,
                "gen_targets": [] if save_to_source else targets,
                "channel": channel or self._selected_generation_channel()}

    def _launch_analysis_task(self, image_source_snapshot, gen_targets=None, header_note=None, wardrobe=None, atmosphere=None, channel=None):
        """统一的分析任务提交入口：单图分析 / 目录批量 / 右键重跑都走这里。

        负责预检（prompt 文件、文本 API 配置）→ 建历史记录 → 装配 WorkerThread 并启动。
        返回 thread；预检不通过返回 None。
        """
        task_options = self._snapshot_analysis_options(image_source_snapshot, gen_targets, channel)
        original_only = task_options["save_to_source"]
        enable_refine = not original_only
        enable_outfit_check = not original_only and self.enable_outfit_check_cb.isChecked()
        remove_photo_style = not original_only and self.remove_photo_style_cb.isChecked()
        # 当启用任一优化选项时，Step 5 会重新计算 pixiv_tags，需要确保对应 prompt 文件存在
        enable_recompute_pixiv_tags = enable_outfit_check or remove_photo_style
        missing_prompt_files = get_single_analyzer_missing_prompt_files(
            enable_refine=enable_refine,
            enable_outfit_check=enable_outfit_check,
            enable_remove_photo_style=remove_photo_style,
            enable_recompute_pixiv_tags=enable_recompute_pixiv_tags,
        )
        if missing_prompt_files:
            missing_text = "\n".join(missing_prompt_files)
            QMessageBox.warning(self, "缺少 Prompt 文件", f"以下 Prompt 文件不存在，请补齐后再执行：\n{missing_text}")
            self.log_msg(f"❌ 缺少 Prompt 文件，已中止分析：\n{missing_text}")
            return None

        base_url, api_key, model_name = self.get_text_config(self.use_nsfw_cb.isChecked())
        if not api_key or not model_name:
            QMessageBox.warning(self, "缺少配置", "文本分析 API Key 和 模型名称不能为空！")
            return None

        try:
            selected_style_name = self._resolve_generation_style()
        except ValueError as exc:
            QMessageBox.warning(self, "随机画风不可用", str(exc))
            return None

        timeout_seconds = int(self.get_text_timeout_seconds()) if self.get_text_timeout_seconds else 180
        booru_tag_limit = int(self.get_booru_tag_limit()) if self.get_booru_tag_limit else 30
        analysis_thread_no = self._next_thread_no("_analysis_thread_seq")
        thread_prefix = self._build_thread_prefix("分析线程", analysis_thread_no)
        submit_time = datetime.datetime.now()
        task_hash = _generate_task_hash(image_source_snapshot, submit_time, analysis_thread_no)
        if self.main_style_combo.currentText() == RANDOM_STYLE_LABEL:
            self._random_style_by_task_hash[task_hash] = selected_style_name

        if header_note:
            self.log_msg(header_note, prefix=thread_prefix)
        self.log_msg("任务已启动...", prefix=thread_prefix)
        self.log_msg(f"图片源: {_describe_image_source(image_source_snapshot)}", prefix=thread_prefix)
        self.log_msg(f"提交时间: {submit_time.strftime('%Y-%m-%d %H:%M:%S')}", prefix=thread_prefix)
        self.log_msg(f"任务 Hash: {task_hash}", prefix=thread_prefix)
        self.log_msg(f"本次画风预设: {selected_style_name}", prefix=thread_prefix)
        self.log_msg(f"文本分析单次请求超时: {timeout_seconds} 秒（每个文本请求独立计时）", prefix=thread_prefix)
        retry_settings = load_retry_settings()
        if retry_settings.enabled and retry_settings.times > 0:
            self.log_msg(
                f"失败重试: 最多 {retry_settings.times} 次，间隔 {format_wait(retry_settings.interval_seconds)}"
                f"（对面 429 限流 / 5xx / 请求超时时触发，可在「设置 → 文本分析 API」调整）",
                prefix=thread_prefix,
            )
        else:
            self.log_msg(
                "失败重试: 已关闭（对面返回 429/5xx 时会直接失败；可在「设置 → 文本分析 API」开启）",
                prefix=thread_prefix,
            )

        clipboard_snapshot_path = ""
        if isinstance(image_source_snapshot, Image.Image):
            clipboard_snapshot_path = self._save_clipboard_snapshot(image_source_snapshot)
            if clipboard_snapshot_path:
                self.log_msg(
                    f"📋 剪贴板图片已存快照（可在队列里右键重跑）: {clipboard_snapshot_path}",
                    prefix=thread_prefix,
                )

        history_record = self._create_history_record(
            analysis_thread_no, image_source_snapshot, submit_time, task_hash,
            source_path=clipboard_snapshot_path or None,
        )
        history_record["style_name"] = selected_style_name
        history_record["wardrobe"] = self.wardrobe_selector.snapshot() if wardrobe is None else dict(wardrobe)
        atmosphere_plan = self.atmosphere_selector.snapshot() if atmosphere is None else dict(atmosphere)
        task_options["generation_atmosphere"] = atmosphere_plan
        task_options["style_sample"] = self.style_sample.currentData()
        task_options["style_ref_mode"] = self.style_ref_mode_combo.selected_mode()
        history_record["analysis_options"] = task_options
        self.log_msg(
            f"本次任务：{'仅保存到原图目录' if task_options['save_to_source'] else '保存到日期目录'}；"
            f"生图目标 {', '.join(task_options['gen_targets']) or '无'}；通道 {task_options['channel']}",
            prefix=thread_prefix)
        self._insert_history_record(history_record)
        if original_only:
            self.log_msg("仅保存到原图目录：只保留 Step 1 原始描述，跳过后续描述优化和生图专用提示词。", prefix=thread_prefix)

        thread = WorkerThread(
            image_source_snapshot,
            api_key,
            base_url,
            model_name,
            enable_refine=enable_refine,
            secondary_config=dict(zip(("base_url", "api_key", "model"), self.get_text_config(True))),
            booru_tag_limit=booru_tag_limit,
            timeout_seconds=timeout_seconds,
            enable_outfit_check=enable_outfit_check,
            outfit_style_override=self.outfit_style_combo.currentText().strip(),
            remove_photo_style=remove_photo_style,
            use_fallback=bool(self.use_fallback_cb.isChecked()),
            atmosphere=atmosphere_plan,
            gpt_prompts=not original_only and self._compute_gpt_prompts_for_task(
                forced_targets=[t for t in (gen_targets or []) if t in ("original", "refined")],
                channel=task_options["channel"]),
        )
        thread.meta_thread_no = analysis_thread_no
        thread.meta_source_snapshot = image_source_snapshot
        thread.meta_task_id = history_record["task_id"]
        thread.meta_task_hash = task_hash
        thread.meta_style_name = selected_style_name
        thread.meta_wardrobe = dict(history_record["wardrobe"])
        thread.meta_analysis_options = task_options
        thread.meta_force_gen_targets = [t for t in (gen_targets or []) if t in ("original", "refined")]
        self._active_analysis_threads.append(thread)
        self._update_analysis_cancel_btn()
        thread.log_signal.connect(
            lambda text, t=thread: self.log_msg(
                text,
                prefix=self._build_thread_prefix("分析线程", getattr(t, "meta_thread_no", "?"))
            )
        )
        thread.finish_signal.connect(lambda result_json, t=thread: self.on_process_finished(t, result_json))
        thread.finished.connect(lambda t=thread: self._on_analysis_thread_stopped(t))
        thread.start()
        return thread

    def on_use_nsfw_toggled(self, checked):
        if self.on_nsfw_changed:
            self.on_nsfw_changed(bool(checked))

    def on_use_fallback_toggled(self, checked):
        """备用方案勾选框：本次分析是否允许切到备用端点。

        只影响之后提交的分析；已经在跑的线程按提交时那份状态走
        （`WorkerThread.use_fallback` 在构造时定型），不会跑到一半被翻掉。
        """
        self.use_fallback_single = bool(checked)
        self.log_msg(
            "备用分析端点: 已开启（第一选择被拒 / 审核拦截时自动改走备用端点）"
            if checked else
            "备用分析端点: 已关闭（第一选择被拒时直接失败，不切换）"
        )
        if self.on_fallback_changed:
            self.on_fallback_changed(bool(checked))

    def on_enable_outfit_check_toggled(self, checked):
        if self.on_outfit_check_changed:
            self.on_outfit_check_changed(bool(checked))

    def on_remove_photo_style_toggled(self, checked):
        if self.on_remove_photo_style_changed:
            self.on_remove_photo_style_changed(bool(checked))

    def _on_save_to_source_dir_toggled(self, checked):
        """保存到原图同目录时，禁用自动生图选项"""
        if checked:
            self.auto_gen_orig_cb.setEnabled(False)
            self.auto_gen_ref_cb.setEnabled(False)
        else:
            self.auto_gen_orig_cb.setEnabled(True)
            self.auto_gen_ref_cb.setEnabled(True)

    def _reload_upscale_models(self):
        current = self.upscale_model_combo.currentText().strip()
        models = list_esrgan_models()
        self.upscale_model_combo.blockSignals(True)
        self.upscale_model_combo.clear()
        self.upscale_model_combo.addItems(models)
        if current:
            self.upscale_model_combo.setCurrentText(current)
        self.upscale_model_combo.blockSignals(False)
        if not models:
            self.log_msg("⚠️ 未找到 ESRGAN 模型，请确认 data/models/ESRGAN 或 models/ESRGAN 目录")
        self._persist_upscale_options()

    def _collect_upscale_options(self):
        raw = {
            "enabled": bool(self.enable_jpg_upscale_cb.isChecked()),
            "model_name": self.upscale_model_combo.currentText().strip(),
            "upscale_mode": 0,
            "upscale_by": float(self.upscale_by_spin.value()),
            "max_side_length": 0,
            "upscale_to_width": 1024,
            "upscale_to_height": 1024,
            "upscale_crop": False,
            "upscaler_2_name": "",
            "upscaler_2_visibility": 0.0,
            "cache_size": 4,
            "webp_target_mb": float(self.webp_target_mb_spin.value()),
        }
        return normalize_upscale_options(raw)

    def _persist_upscale_options(self):
        if self.on_upscale_options_changed:
            self.on_upscale_options_changed(self._collect_upscale_options())

    def set_upscale_options_defaults(self, options):
        opts = normalize_upscale_options(options)
        self.enable_jpg_upscale_cb.blockSignals(True)
        self.enable_jpg_upscale_cb.setChecked(bool(opts.get("enabled", False)))
        self.enable_jpg_upscale_cb.blockSignals(False)
        self.upscale_by_spin.blockSignals(True)
        self.upscale_by_spin.setValue(float(opts.get("upscale_by", 2.0)))
        self.upscale_by_spin.blockSignals(False)
        self.webp_target_mb_spin.blockSignals(True)
        self.webp_target_mb_spin.setValue(float(opts.get("webp_target_mb", 10.0)))
        self.webp_target_mb_spin.blockSignals(False)
        model_name = str(opts.get("model_name", "")).strip()
        if model_name:
            self.upscale_model_combo.setCurrentText(model_name)

    def set_use_nsfw_default(self, checked):
        self.use_nsfw_cb.blockSignals(True)
        self.use_nsfw_cb.setChecked(bool(checked))
        self.use_nsfw_cb.blockSignals(False)

    def get_fallback_default(self):
        getter = getattr(self, "get_fallback_default_from_app", None)
        if getter:
            try:
                return bool(getter())
            except Exception:  # noqa: BLE001 - 读不到就用本地缓存值
                pass
        return bool(getattr(self, "use_fallback_single", True))

    def set_use_fallback_default(self, checked):
        """由「设置 → 文本分析 API → 备用方案」的勾选框同步过来（不触发保存回调）。"""
        self.use_fallback_single = bool(checked)
        self.use_fallback_cb.blockSignals(True)
        self.use_fallback_cb.setChecked(bool(checked))
        self.use_fallback_cb.blockSignals(False)

    def set_outfit_check_default(self, checked):
        self.enable_outfit_check_cb.blockSignals(True)
        self.enable_outfit_check_cb.setChecked(bool(checked))
        self.enable_outfit_check_cb.blockSignals(False)

    def set_remove_photo_style_default(self, checked):
        self.remove_photo_style_cb.blockSignals(True)
        self.remove_photo_style_cb.setChecked(bool(checked))
        self.remove_photo_style_cb.blockSignals(False)

    def set_outfit_style_options(self, history_items, current_text=""):
        items = []
        for item in (history_items or []):
            text = str(item or "").strip()
            if text and text not in items:
                items.append(text)
        self._outfit_style_history_cache = list(items)
        current_text = str(current_text or "").strip()
        self._apply_outfit_style_combo_items(items, current_text)

    def _apply_outfit_style_combo_items(self, items, current_text):
        self._updating_outfit_style_combo = True
        self.outfit_style_combo.blockSignals(True)
        self.outfit_style_combo.clear()
        self.outfit_style_combo.addItems(items)
        self.outfit_style_combo.setCurrentText(current_text)
        self.outfit_style_combo.blockSignals(False)
        self._updating_outfit_style_combo = False
        self.outfit_style_completer_model.setStringList(list(items))
        self._refresh_outfit_style_delete_btn()

    def _filter_outfit_style_history_live(self, text):
        if self._updating_outfit_style_combo:
            return
        keyword = str(text or "").strip().lower()
        if keyword:
            filtered_items = [item for item in self._outfit_style_history_cache if keyword in item.lower()]
        else:
            filtered_items = list(self._outfit_style_history_cache)
        self._apply_outfit_style_combo_items(filtered_items, text)
        if filtered_items:
            self.outfit_style_combo.showPopup()
        else:
            self.outfit_style_combo.hidePopup()

    def _refresh_outfit_style_delete_btn(self):
        current_text = str(self.outfit_style_combo.currentText() or "").strip()
        history_items = self.get_outfit_style_history() if self.get_outfit_style_history else []
        normalized_history = {str(item or "").strip() for item in (history_items or []) if str(item or "").strip()}
        self.delete_outfit_style_btn.setEnabled(bool(current_text and current_text in normalized_history))

    def _on_outfit_style_text_changed(self, _text):
        if self._updating_outfit_style_combo:
            return
        self._refresh_outfit_style_delete_btn()

    def _commit_outfit_style_from_editor(self):
        self._commit_outfit_style_text(self.outfit_style_combo.currentText(), add_to_history=True)

    def _commit_outfit_style_text(self, text, add_to_history):
        if self._updating_outfit_style_combo:
            return
        value = str(text or "").strip()
        if self.on_outfit_style_changed:
            self.on_outfit_style_changed(value, add_to_history=bool(add_to_history and value))
        self._refresh_outfit_style_delete_btn()

    def _delete_current_outfit_style_history(self):
        value = str(self.outfit_style_combo.currentText() or "").strip()
        if not value:
            return
        if self.on_outfit_style_deleted:
            self.on_outfit_style_deleted(value)

    def _update_analysis_cancel_btn(self):
        if hasattr(self, "cancel_analysis_btn"):
            self.cancel_analysis_btn.setEnabled(bool(self._active_analysis_threads))

    def cancel_active_analysis_tasks(self):
        """终止所有正在进行的分析任务；重试等待期间会立刻中断等待。"""
        threads = list(self._active_analysis_threads)
        if not threads:
            self.log_msg("当前没有正在执行的分析任务。")
            self._update_analysis_cancel_btn()
            return
        self.log_msg(f"🛑 正在请求终止 {len(threads)} 个分析任务（含等待中的重试）...")
        for thread in threads:
            try:
                if hasattr(thread, "request_cancel"):
                    thread.request_cancel(force=True)
                else:
                    thread.requestInterruption()
            except Exception:
                pass
        self._update_analysis_cancel_btn()

    def _on_analysis_thread_stopped(self, thread):
        if thread in self._active_analysis_threads:
            self._active_analysis_threads.remove(thread)
        self.send_btn.setEnabled(bool(self.image_source))
        self._update_analysis_cancel_btn()
        self._refresh_queue_summary()     # 实时「进行中」计数：线程退出即收紧
        # 兜底检查：如果线程已退出但历史记录仍处于"处理中"状态，说明 on_process_finished
        # 未能成功更新历史记录（可能是回调异常或信号丢失），此时标记失败，不能凭线程退出标绿。
        # 【例外】本任务还要自动生图/后处理时，记录是**故意**留在 running 的（phase=生图/后处理中），
        # 那种情况必须跳过兜底，否则会把标题改成「已完成（兜底更新）」并抢跑标绿，
        # 随后生图完成又被改回 running —— 队列文案来回跳（用户 2026-09-24 截图就是这个）。
        task_id = getattr(thread, "meta_task_id", "")
        if task_id:
            record = self._analysis_history.get(task_id)
            if record and record.get("status") == "running":
                task_hash = str(record.get("task_hash") or getattr(thread, "meta_task_hash", "") or "").strip()
                if self._pipeline_pending_for_hash(task_hash):
                    self.log_msg(
                        f"⏳ 分析线程 #{getattr(thread, 'meta_thread_no', '?')} 已退出，"
                        f"但该任务的生图/后处理还在跑：队列保持「进行中」，等管线全部结束后再标完成。"
                    )
                    return
                finish_time_text = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                last_error = str(getattr(thread, "last_error", "") or "").strip()
                warn_text = (
                    f"⚠️ 线程 #{getattr(thread, 'meta_thread_no', '?')} 已退出但历史记录仍为「处理中」，正在兜底更新。"
                )
                if last_error:
                    warn_text += f"\n最后一条错误信息: {last_error}"
                self.log_msg(warn_text)
                _log_step_diag(
                    f"⚠️ 分析线程 #{getattr(thread, 'meta_thread_no', '?')} 已退出但未上报结果"
                    f"（可能 run() 内抛出未捕获异常）"
                    + (f"；最后一条错误信息: {last_error}" if last_error else "")
                )
                self._update_history_record(
                    task_id,
                    status="error",
                    phase="",
                    pipeline_error=last_error or "分析线程已退出，但任务未完成收尾",
                    finish_time_text=finish_time_text,
                )

    def on_process_finished(self, thread, result_json):
        analysis_thread_no = getattr(thread, "meta_thread_no", "?")
        thread_prefix = self._build_thread_prefix("分析线程", analysis_thread_no)
        task_status = getattr(thread, "last_status", "unknown")
        task_id = getattr(thread, "meta_task_id", "")
        finish_time_text = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not result_json:
            self._update_history_record(
                task_id,
                status=task_status,
                title="未生成有效结果",
                finish_time_text=finish_time_text,
            )
            if task_status == "timeout":
                self.log_msg("处理失败：请求超时，请检查“请求超时时间”配置是否足够。", prefix=thread_prefix)
                _log_step_diag(f"{thread_prefix} 处理失败：请求超时（超时设置 {getattr(thread, 'timeout_seconds', '?')} 秒）")
                self._send_system_notification("单图分析超时", "任务因请求超时结束，请调整超时配置后重试。")
            elif task_status == "cancelled":
                self.log_msg("任务已取消。", prefix=thread_prefix)
                _log_step_diag(f"{thread_prefix} 任务已取消。")
                self._send_system_notification("单图分析已取消", "当前任务已被取消。")
            else:
                failure_reason = f"处理失败，未能获取到有效的 JSON 数据。（线程状态: {task_status}）"
                last_error = str(getattr(thread, "last_error", "") or "").strip()
                if last_error:
                    failure_reason += f"\n失败原因: {last_error}"
                self.log_msg(failure_reason, prefix=thread_prefix)
                _log_step_diag(f"{thread_prefix} {failure_reason}")
                self._send_system_notification("单图分析失败", "任务已结束但未获取到有效结果。")
            return
        # age_limit 是每条分析结果都必须带的字段：Step 1/2 已写入，这里再兜一次，
        # 防止历史重跑/外部注入的结果漏字段。
        ensure_age_limit(result_json)
        source_snapshot = getattr(thread, "meta_source_snapshot", None)
        if isinstance(source_snapshot, str):
            result_json["source_image_path"] = os.path.abspath(source_snapshot)
        else:
            result_json["source_image_path"] = ""
        task_hash = str(getattr(thread, "meta_task_hash", "") or "").strip()
        if task_hash:
            result_json["task_hash"] = task_hash
        selected_style_name = str(getattr(thread, "meta_style_name", "") or
                                  (self._analysis_history.get(task_id) or {}).get("style_name") or "").strip()
        if not selected_style_name:
            selected_style_name = self._resolve_generation_style()
        result_json["generation_style_name"] = selected_style_name
        result_json["generation_wardrobe"] = dict(getattr(thread, "meta_wardrobe", {}) or {})

        self.log_msg("========== 最终处理结果 ==========", prefix=thread_prefix)
        self.log_msg(json.dumps(result_json, indent=4, ensure_ascii=False), prefix=thread_prefix)
        
        jp_title = result_json.get("japanese_title", "未命名")
        safe_title = re.sub(r'[\\/*?:"<>|]', "", jp_title).strip() or "未命名"
        
        now = datetime.datetime.now()
        now_str = now.strftime("%Y%m%d-%H%M%S")
        date_str = now.strftime("%Y%m%d")
        safe_task_hash = task_hash or "nohash"

        # 确定保存目录和基础文件名（支持保存到原图同目录）
        task_options = getattr(thread, "meta_analysis_options", None)
        if task_options is None:
            task_options = self._snapshot_analysis_options(
                source_snapshot, getattr(thread, "meta_force_gen_targets", None) or None)
        requested_targets = list(task_options["gen_targets"])
        save_to_source = (
            task_options["save_to_source"]
            and isinstance(source_snapshot, str)
            and os.path.isfile(source_snapshot)
            and not self._is_clipboard_source(source_snapshot)
        )
        if save_to_source:
            save_dir = os.path.dirname(os.path.abspath(source_snapshot))
            # 从原图文件名提取 key（_ 分割的第一段），用于 publish_server 匹配
            source_basename = os.path.basename(source_snapshot)
            source_key = os.path.splitext(source_basename)[0].split("_")[0]
            base_filename = f"{now_str}-{source_key}-{safe_title}"
        else:
            save_dir = os.path.join('data', date_str)
            base_filename = f"{now_str}-{safe_task_hash}-{safe_title}"

        # 这份分析 JSON 后续用来生图/投稿；按本次任务所选生图通道标注首图 AI 来源
        # （Seedream → Gemini 这类多 AI 流程取首图 Seedream）。
        result_json["ai_source"] = ai_source_for_channel(task_options.get("channel"))

        # 测试模式下把 data/<日期>/ 的产出改道到 data/test-result/<日期>/ 并加前缀，
        # 避免测试假数据（hash_0 / task_00 / test_hash…）混进真实产出目录
        save_dir, base_filename = resolve_output_target(save_dir, base_filename)

        if not os.path.exists(save_dir): os.makedirs(save_dir)
            
        json_filename = f"{base_filename}.json"
        
        try:
            saved_json_path = os.path.abspath(os.path.join(save_dir, json_filename))
            self._last_saved_json_path = saved_json_path
            with open(os.path.join(save_dir, json_filename), "w", encoding="utf-8") as f:
                json.dump(result_json, f, ensure_ascii=False, indent=4)
            self.log_msg(f"✅ 成功！JSON 结果已保存至: {json_filename}", prefix=thread_prefix)
        except Exception as e:
            saved_json_path = ""
            self._last_saved_json_path = ""
            self.log_msg(f"❌ 保存 JSON 文件时出错: {e}", prefix=thread_prefix)

        try:
            raw_ar = result_json.get("aspect_ratio", "2:3")
            self.current_aspect_ratio = self._resolve_ar_for_first_stage(raw_ar)
            self.log_msg(f"📌 确定的图片长宽比: {self.current_aspect_ratio}", prefix=thread_prefix)

            self.current_refine_desc = result_json.get("english_description", "")
            self.current_orig_desc = result_json.get("original_english_description", "")
            self.current_task_hash = safe_task_hash
            
            
            styles_data = self.get_styles()
            current_fixed_tags = style_prompt(styles_data, selected_style_name)
            
            # 在风格标签和描述之间添加两个回车
            style_part = f"--ar {self.current_aspect_ratio} {current_fixed_tags}".strip()
            # 添加面部质量保护后缀，防止因原图打码等原因导致生成模糊面部
            _face_quality_suffix = "detailed face, clear facial features, sharp focus on face"
            refine_desc_with_face = f"{self.current_refine_desc}, {_face_quality_suffix}" if self.current_refine_desc else self.current_refine_desc
            orig_desc_with_face = f"{self.current_orig_desc}, {_face_quality_suffix}" if self.current_orig_desc else self.current_orig_desc
            final_prompt = f"{style_part}\n\n{refine_desc_with_face}".strip()
            orig_prompt = f"{style_part}\n\n{orig_desc_with_face}".strip()
            
            txt_filename = f"{base_filename}-prompts.txt"
            orig_txt_filename = f"{base_filename}-original-prompts.txt"
            saved_prompt_paths = [
                os.path.abspath(os.path.join(save_dir, txt_filename)),
                os.path.abspath(os.path.join(save_dir, orig_txt_filename))
            ]
            self._last_saved_prompt_paths = saved_prompt_paths
            
            with open(os.path.join(save_dir, txt_filename), "w", encoding="utf-8") as f: f.write(final_prompt)
            with open(os.path.join(save_dir, orig_txt_filename), "w", encoding="utf-8") as f: f.write(orig_prompt)

            # gpt-image 通道专用短提示词（单独文件，不与 Gemini 的长 prompts 混用）：完整档 + 短锚档
            for field_key, suffix, label in (("gpt_image_prompt", "-gpt-image-prompts.txt", "完整档"),
                                             ("gpt_image_prompt_short", "-gpt-image-short-prompts.txt", "短锚档")):
                gpt_field = str(result_json.get(field_key) or "").strip()
                if not gpt_field:
                    continue
                gpt_txt_filename = f"{base_filename}{suffix}"
                gpt_txt_path = os.path.abspath(os.path.join(save_dir, gpt_txt_filename))
                with open(gpt_txt_path, "w", encoding="utf-8") as f:
                    f.write(gpt_field)
                saved_prompt_paths.append(gpt_txt_path)
                self.log_msg(f"✅ gpt-image {label}提示词已保存: {gpt_txt_filename}（{len(gpt_field)} 字符）",
                             prefix=thread_prefix)

            self.log_msg(f"✅ 成功！两份画幅与提示词文件已保存:\n - {txt_filename}\n - {orig_txt_filename}", prefix=thread_prefix)
            
            # 保存到原图同目录时，同步文件修改时间
            if save_to_source:
                self._sync_file_times_to_source(saved_json_path, source_snapshot)
                for prompt_path in saved_prompt_paths:
                    self._sync_file_times_to_source(prompt_path, source_snapshot)
                self.log_msg("🕐 分析结果文件的修改时间已同步到与原图一致", prefix=thread_prefix)
            
            self._apply_history_record_to_current_state({
                "status": "success",
                "result_json": result_json,
                "task_hash": safe_task_hash,
                "aspect_ratio": self.current_aspect_ratio,
                "original_prompt": self.current_orig_desc,
                "refined_prompt": self.current_refine_desc,
            })
            self.log_msg("💡 该结果已设为当前手动生图内容，可直接点击下方按钮继续生成图片。", prefix=thread_prefix)
        except Exception as e:
            saved_prompt_paths = []
            self._last_saved_prompt_paths = []
            self.log_msg(f"❌ 保存提示词 txt 文件时出错: {e}", prefix=thread_prefix)

        # 后面还会自动生图/跑工序时，这一条**不能**先标完成（队列绿得太早就是这里造成的）
        will_auto_gen = (not save_to_source) and bool(requested_targets)
        pipeline_next = will_auto_gen
        self._update_history_record(
            task_id,
            status="running" if pipeline_next else "success",
            phase="生图/后处理中" if pipeline_next else "",
            title=str(result_json.get("japanese_title") or result_json.get("chinese_title") or "未命名"),
            finish_time_text=finish_time_text,
            result_json=result_json,
            saved_json_path=saved_json_path,
            saved_prompt_paths=saved_prompt_paths,
            task_hash=safe_task_hash,
            aspect_ratio=self.current_aspect_ratio,
            original_prompt=self.current_orig_desc,
            refined_prompt=self.current_refine_desc,
        )

        # 【新增】自动执行发图逻辑
        # 直接从 result_json 和 safe_task_hash 构建 prompt_bundle，完全不依赖实例变量
        # 避免多线程竞态条件：多个分析任务几乎同时完成时，实例变量可能被后续任务覆盖
        # 当勾选"保存到原图同目录"时跳过自动生图
        if save_to_source:
            if getattr(thread, "meta_force_gen_targets", None):
                self.log_msg(
                    "⚠️ 已勾选「保存到原图同目录（不生成图片）」，本次重跑请求的生图已跳过。",
                    prefix=thread_prefix,
                )
            self._send_system_notification("单图分析完成", "任务已完成，结果已保存至原图同目录。")
        else:
            local_task_hash = safe_task_hash
            local_aspect_ratio = self._resolve_ar_for_first_stage(result_json.get("aspect_ratio", "2:3"))
            local_orig_desc = result_json.get("original_english_description", "")
            local_refine_desc = result_json.get("english_description", "")
            
            auto_targets = requested_targets
            prompt_bundle = {
                "task_hash": local_task_hash,
                "wardrobe": result_json["generation_wardrobe"],
                "style_name": selected_style_name,
                "style_sample": task_options.get("style_sample", "auto"),
                "style_ref_mode": task_options.get("style_ref_mode", ""),
                "aspect_ratio": local_aspect_ratio,
                # 文件输入时给 GPT 首图直接读取实际像素；剪贴板输入没有路径，
                # 下游会回退到上面的分析比例。不要让画风参考图决定输出方向。
                "source_image_path": (
                    os.path.abspath(source_snapshot)
                    if isinstance(source_snapshot, str) and os.path.isfile(source_snapshot)
                    else ""
                ),
                "original_prompt": local_orig_desc,
                "refined_prompt": local_refine_desc,
                "analysis_json_path": saved_json_path,
            }
            if auto_targets:
                auto_group_id = f"analysis-{analysis_thread_no}"
                self._auto_gen_groups[auto_group_id] = {
                    "expected": 0,
                    "finished": 0,
                    "cancelled": False,
                    "thread_no": analysis_thread_no,
                }
                started_count = 0
                for prompt_type in auto_targets:
                    try:
                        started = self.trigger_image_generation(
                            prompt_type,
                            is_auto=True,
                            prompt_bundle=prompt_bundle,
                            analysis_thread_no=analysis_thread_no,
                            auto_group_id=auto_group_id,
                            channel=task_options["channel"],
                        )
                    except Exception as exc:
                        started = False
                        self.log_msg(f"❌ 自动生图启动失败: {exc}", prefix=thread_prefix)
                    if started:
                        started_count += 1
                    else:
                        self._update_history_record(
                            task_id, pipeline_error=f"自动生图未能启动（{prompt_type}），请查看上方生图错误")
                if started_count > 0:
                    self._auto_gen_groups[auto_group_id]["expected"] = started_count
                    self.log_msg(f"🤖 检测到自动生图任务，共 {started_count} 项，通知将于全部生图结束后发送。", prefix=thread_prefix)
                else:
                    # 一个生图线程都没起来（缺 key / 目标提示词为空…）：本任务到此结束。
                    # 这里只写失败原因，标红交给 `_finalize_task_pipeline` 统一收尾（它会看到
                    # `failed_stage` 这条明确标记）；否则记录会永远吊在「进行中」（2026-10-07 复查发现）。
                    self._auto_gen_groups.pop(auto_group_id, None)
                    self.log_msg("❌ 自动生图没有启动任何任务，分析结果已保留，队列标记失败。",
                                 prefix=thread_prefix)
                    for _tid in self._history_task_ids_for_hash(local_task_hash):
                        rec = self._analysis_history.get(_tid)
                        if rec is not None:
                            rec["failed_stage"] = "publish"
                    self._finalize_task_pipeline(local_task_hash)
                    self._send_system_notification("单图生图失败", "分析结果已保存，但自动生图未能启动。")
            else:
                self._send_system_notification("单图分析完成", "任务已完成并生成结果文件。")

    def _start_image_gen_runtime(self, timeout_seconds):
        if self._head_crop_dialog is not None or self._head_crop_queue:
            self.cancel_gen_btn.setEnabled(True)
            return
        # A later task must not inherit an older, shorter cancellation deadline.
        remaining = self._remaining_image_gen_budget()
        if remaining is not None:
            timeout_seconds = max(int(timeout_seconds), int(remaining) + 1)
        self._img_gen_running = True
        self._img_gen_timeout_seconds = max(1, int(timeout_seconds))
        now = datetime.datetime.now()
        self._img_gen_deadline = now + datetime.timedelta(seconds=self._img_gen_timeout_seconds)
        self.cancel_gen_btn.setEnabled(True)
        self.log_msg(f"生图提交时间: {now.strftime('%Y-%m-%d %H:%M:%S')}")
        self.log_msg(f"生图超时设置: {self._img_gen_timeout_seconds} 秒（预计超时点: {self._img_gen_deadline.strftime('%H:%M:%S')}）")
        self._img_gen_countdown.start(self._img_gen_timeout_seconds)

    def _stop_image_gen_runtime(self):
        self._img_gen_running = False
        self._img_gen_deadline = None
        self._img_gen_timeout_seconds = 0
        self._img_gen_countdown.stop()
        self.cancel_gen_btn.setEnabled(False)
        self.gen_countdown_label.setText("生图超时倒计时: --")

    def _on_image_gen_countdown_tick(self, remain_seconds):
        if not self._img_gen_running:
            self.gen_countdown_label.setText("生图超时倒计时: --")
            return
        remain = int(remain_seconds)
        if remain <= 0:
            self.gen_countdown_label.setText("生图超时倒计时: 0 秒")
            self.log_msg("⏰ 生图超时倒计时已到，正在终止当前生图任务...")
            return
        self.gen_countdown_label.setText(f"生图超时倒计时: {remain} 秒")

    def _remaining_image_gen_budget(self):
        """生图倒计时还剩多少秒（给审计层判断"还够不够再跑一轮"；没在计时返回 None）。"""
        if not getattr(self, "_img_gen_running", False):
            return None
        deadline = getattr(self, "_img_gen_deadline", None)
        if deadline is None:
            return None
        try:
            return max(0.0, (deadline - datetime.datetime.now()).total_seconds())
        except TypeError:
            return None

    def _mark_pipeline_busy(self):
        """进入后处理阶段：保持按钮禁用 + 状态提示，避免看着像已完成。"""
        self.gen_orig_btn.setEnabled(False)
        self.gen_ref_btn.setEnabled(False)
        if self._active_post_threads:
            self.log_msg(f"⏳ 进入后处理阶段（{len(self._active_post_threads)} 个线程）；"
                         "全部结束后按钮才会恢复。")

    def _pipeline_busy(self):
        """还有生图线程或后处理线程在跑 → 整个任务没结束。"""
        return bool(self._active_img_threads or getattr(self, "_active_post_threads", []))

    def _mark_pipeline_idle_if_done(self):
        """只有生图 + 后处理都结束，才恢复按钮并宣告完成。"""
        if self._pipeline_busy():
            pending = []
            if self._active_img_threads:
                pending.append(f"生图 {len(self._active_img_threads)}")
            if getattr(self, "_active_post_threads", []):
                pending.append(f"后处理 {len(self._active_post_threads)}")
            self.log_msg(f"⏳ 仍在执行：{'、'.join(pending)}（全部结束后才算完成）")
            return
        self.gen_orig_btn.setEnabled(True)
        self.gen_ref_btn.setEnabled(True)
        self._sync_anime_convert_btn()      # 生图/后处理都结束：转化二次元按输入图状态恢复
        self._stop_image_gen_runtime()
        self.log_msg("生图与后处理线程已结束；任务结果以队列状态和最终门禁为准。")

    def _on_image_thread_stopped(self, thread):
        """生图线程真正退出（QThread.finished）：清引用 → 队列收尾。

        【关键】`on_image_generation_finished` 里那次 `_finalize_task_pipeline` 必然**失败**（那一刻
        线程自己还在 `_active_img_threads` 里），那时只是把队列标成「进行中·生图」；真正的收尾必须
        放在这里。以前这里什么都不做，只在后处理线程结束时收尾 —— 默认配方根本不产生后处理线程
        （JPG 后处理只对 .jpg 生效），于是队列永远停在「进行中·生图」（用户 2026-09-24 截图）。
        """
        if thread in self._active_img_threads:
            self._active_img_threads.remove(thread)
        if isinstance(thread, AnalysisOfficialImageWorker):
            self._head_crop_queue = [(worker, path) for worker, path in self._head_crop_queue if worker is not thread]
            if self._head_crop_dialog is not None and self._head_crop_dialog[0] is thread:
                self._head_crop_dialog[1].reject()
        task_hash = str(getattr(thread, "meta_task_hash", "") or "").strip()
        if not self._active_img_threads:
            self._stop_image_gen_runtime()
        self._mark_pipeline_idle_if_done()          # 生图 + 后处理都结束才恢复按钮并提示完成
        if task_hash:
            self._finalize_task_pipeline(task_hash)  # 管线没别的线程了 → 有产物就标绿
        self._refresh_queue_summary()               # 实时「进行中」计数：线程退出即收紧

    def cancel_image_generation(self, reason="manual"):
        if not self._active_img_threads:
            self.log_msg("当前没有正在执行的生图任务。")
            return
        for group in self._auto_gen_groups.values():
            group["cancelled"] = True
        running_threads = list(self._active_img_threads)
        self.log_msg(f"正在请求终止 {len(running_threads)} 个生图任务，等待线程自行退出...")
        self._img_gen_running = False
        self._img_gen_deadline = None
        self._img_gen_timeout_seconds = 0
        self._img_gen_countdown.stop()
        self.cancel_gen_btn.setEnabled(False)
        self.gen_countdown_label.setText("生图超时倒计时: 正在退出...")
        self.gen_orig_btn.setEnabled(False)
        self.gen_ref_btn.setEnabled(False)
        if getattr(self, "anime_convert_btn", None) is not None:
            self.anime_convert_btn.setEnabled(False)
        for t in running_threads:
            try:
                if hasattr(t, "request_cancel"):
                    t.request_cancel()
                else:
                    t.requestInterruption()
            except Exception:
                pass
        self.dismiss_analysis_head_crops()
        if reason == "timeout":
            self.log_msg("⏰ 已发出生图超时终止请求，等待当前任务退出。")
            self._send_system_notification("生图任务超时", "自动生图已超时并终止。")
        else:
            self.log_msg("🛑 已发出生图终止请求，等待当前任务退出。")
            self._send_system_notification("生图任务已终止", "当前生图任务已手动取消。")

    def _load_gpt_pipeline_ui(self, state=None):
        """恢复上次的通道 / 工序 / 区域 / 画质选择；老配置按「效果最好的配方」升级一次。"""
        state = load_analysis_gpt_ui() if state is None else state
        self.wardrobe_selector.blockSignals(True)
        self.wardrobe_selector.restore(state.get("wardrobe_selection"))
        self.wardrobe_selector.blockSignals(False)
        self.atmosphere_selector.restore(state.get("atmosphere_selection"))
        self._saved_style_selection = str(state.get("style_selection") or "")
        self.auto_gen_orig_cb.setChecked(bool(state.get("auto_gen_original", False)))
        self.auto_gen_ref_cb.setChecked(bool(state.get("auto_gen_refined", False)))
        for widget, key in ((self.gpt_first_pass_mode, "first_pass_mode"),):
            idx = widget.findData(state.get(key, ANALYSIS_GPT_UI_DEFAULTS[key]))
            widget.setCurrentIndex(max(0, idx))
        self.generation_channels.get(state.get("channel"), self.gen_channel_gemini).setChecked(True)
        self.gpt_pp_repaint.setChecked(bool(state.get("repaint")))
        self.gpt_pp_structure.setChecked(bool(state.get("structure")))
        # 局部重绘已停用：老配置里写着 True 也强制关掉
        self.gpt_pp_local.setChecked(False)
        self.gpt_size_follow_cb.setChecked(bool(state.get("size_follow_input", True)))
        size_ratio = nearest_gpt_image_aspect(state.get("first_pass_size")) or "2:3"
        _size_idx = self.gpt_size_combo.findData(size_ratio)
        if _size_idx >= 0:
            self.gpt_size_combo.setCurrentIndex(_size_idx)
        self._sync_gpt_size_controls()
        self.gpt_pp_tone.setChecked(bool(state.get("tone")))
        self.gpt_pp_ink.setChecked(bool(state.get("ink")))
        # 衣装重绘默认开启（用户 2026-10-07 明确要求）：老配置没有这个键时也走默认
        self.gpt_pp_wardrobe.setChecked(state.get("wardrobe", True) is not False)
        # Gemini 首图审计默认关闭；只恢复明确保存的手动选择。
        self._gemini_audit_enabled = state.get("gemini_audit_retry", False) is True
        self.gemini_audit_retry.setChecked(self._gemini_audit_enabled)
        _ai = self.gemini_audit_attempts.findData(int(state.get("gemini_audit_attempts", 2) or 2))
        self.gemini_audit_attempts.setCurrentIndex(max(0, _ai))
        _ti = self.gpt_pp_tone_target.findData(str(state.get("tone_target") or "style"))
        if _ti >= 0:
            self.gpt_pp_tone_target.setCurrentIndex(_ti)
        regions = [str(r) for r in (state.get("regions") or []) if str(r).strip()]
        idx = self.gpt_pp_region.findData(regions) if regions else -1     # 多区域链按列表匹配
        if idx < 0:
            idx = self.gpt_pp_region.findData(str(state.get("region") or ""))
        if idx >= 0:
            self.gpt_pp_region.setCurrentIndex(idx)                       # 找不到就保持默认（稳定四区）
        idx = self.gpt_quality_combo.findData(str(state.get("quality") or "high"))
        if idx >= 0:
            self.gpt_quality_combo.setCurrentIndex(idx)
        if hasattr(self, "gpt_pp_scope"):
            idx = self.gpt_pp_scope.findData(str(state.get("repaint_scope") or "full"))
            if idx >= 0:
                self.gpt_pp_scope.setCurrentIndex(idx)
        self._on_gen_channel_changed()
        self._save_gpt_pipeline_ui()      # 记下配方版本：本次之后用户自己的改动才会被记住

    def _gpt_pipeline_ui_state(self) -> dict:
        data = self.gpt_pp_region.currentData()
        regions = [str(r) for r in data] if isinstance(data, (list, tuple)) else [str(data or "hair")]
        return {
            "channel": self._selected_generation_channel(),
            "wardrobe_selection": self.wardrobe_selector.selection(),
            "atmosphere_selection": self.atmosphere_selector.selection(),
            "style_selection": self.main_style_combo.currentText() or getattr(self, "_saved_style_selection", ""),
            "auto_gen_original": bool(self.auto_gen_orig_cb.isChecked()),
            "auto_gen_refined": bool(self.auto_gen_ref_cb.isChecked()),
            "repaint": bool(self.gpt_pp_repaint.isChecked()),
            "structure": bool(self.gpt_pp_structure.isChecked()),
            "local": False,          # 局部重绘已停用，界面记忆里也恒定写 False
            "region": regions[0],
            "regions": regions,
            "quality": str(self.gpt_quality_combo.currentData() or "high"),
            "size_follow_input": bool(self.gpt_size_follow_cb.isChecked()),
            "first_pass_size": str(self.gpt_size_combo.currentData() or "2:3"),
            "tone": bool(self.gpt_pp_tone.isChecked()),
            "tone_target": str(self.gpt_pp_tone_target.currentData() or "style"),
            "ink": bool(self.gpt_pp_ink.isChecked()),
            "wardrobe": bool(getattr(self, "gpt_pp_wardrobe", None) is None
                             or self.gpt_pp_wardrobe.isChecked()),
            "gemini_audit_retry": bool(getattr(self, "_gemini_audit_enabled", False)),
            "gemini_audit_attempts": int(getattr(self, "gemini_audit_attempts", None).currentData()
                                         if getattr(self, "gemini_audit_attempts", None) is not None else 2),
            "repaint_scope": str(getattr(self, "gpt_pp_scope", None).currentData()
                                 if getattr(self, "gpt_pp_scope", None) is not None else "full"),
            "recipe_version": GPT_RECIPE_VERSION,
            "first_pass_mode": self.gpt_first_pass_mode.currentData(),
        }

    def _save_gpt_pipeline_ui(self, *_args):
        """任何选择变化都记下来（下次启动自动恢复）。"""
        if self._selected_generation_channel() == "gemini":
            self._gemini_audit_enabled = self.gemini_audit_retry.isChecked()
        if not self.persist_ui_state:
            return
        save_analysis_gpt_ui(self._gpt_pipeline_ui_state())

    def _sync_gpt_size_controls(self, *_args):
        """勾着「跟随输入图」时把手动尺寸档置灰：这次以输入图为准，别让人以为选得动。"""
        combo = getattr(self, "gpt_size_combo", None)
        follow = getattr(self, "gpt_size_follow_cb", None)
        if combo is None or follow is None:
            return
        combo.setEnabled(not follow.isChecked())

    def _connect_gpt_pipeline_signals(self):
        self.gen_channel_group.idToggled.connect(self._generation_channel_changed)
        for widget, signal in ((self.auto_gen_orig_cb, "toggled"),
                               (self.auto_gen_ref_cb, "toggled"),
                               (self.gpt_pp_repaint, "toggled"),
                               (self.gpt_pp_structure, "toggled"),
                               (self.gpt_pp_local, "toggled"),
                               (self.gpt_size_follow_cb, "toggled"),
                               (self.gpt_pp_tone, "toggled"),
                               (self.gpt_pp_ink, "toggled"),
                               (self.gpt_pp_wardrobe, "toggled"),
                               (self.gemini_audit_retry, "toggled"),
                               (self.gemini_audit_attempts, "currentIndexChanged"),
                               (self.gpt_pp_tone_target, "currentIndexChanged"),
                               (self.gpt_pp_scope, "currentIndexChanged"),
                               (self.gpt_pp_region, "currentIndexChanged"),
                               (self.gpt_first_pass_mode, "currentIndexChanged"),
                               (self.gpt_size_combo, "currentIndexChanged"),
                               (self.gpt_quality_combo, "currentIndexChanged")):
            getattr(widget, signal).connect(self._save_gpt_pipeline_ui)
        self.gpt_size_follow_cb.toggled.connect(self._sync_gpt_size_controls)
        self.gemini_audit_retry.toggled.connect(self._on_gen_channel_changed)

    def _selected_generation_channel(self):
        channels = getattr(self, "generation_channels", {})
        return next((channel for channel in ANALYSIS_OFFICIAL_CHANNELS
                     if channel in channels and channels[channel].isChecked()),
                    "gpt-image" if self._gpt_image_channel_active() else "gemini")

    def _generation_channel_changed(self, _index, checked):
        if checked:
            self._on_gen_channel_changed()
            self._save_gpt_pipeline_ui()

    def _gpt_image_channel_active(self) -> bool:
        widget = getattr(self, "gen_channel_gpt", None)
        return bool(widget is not None and widget.isChecked())

    def _compute_gpt_prompts_for_task(self, forced_targets=None, *, channel=None) -> bool:
        """本次分析要不要生成 gpt-image 专用短提示词（两档各一次文本模型调用）。

        `gpt_image_prompt` / `gpt_image_prompt_short` **只有 gpt-image 通道会读**：

        - 生图通道单选 **Gemini**（`gen_channel_gpt` 没勾）且不自动生图 → 跳过（本次用不上）；
        - 勾了自动生图、或有强制生图目标（「重跑分析并生图」会带 `gen_targets`）→ 照常生成
          （那次生图的通道可能被显式指定成 gpt，宁多算一次也不要把要用的字段抽掉）。

        判据与无头链路共用：`utils.analysis_gpt_prompt.should_build_gpt_prompts`。
        """
        from utils.analysis_gpt_prompt import should_build_gpt_prompts
        channel = channel or self._selected_generation_channel()
        if channel in ANALYSIS_OFFICIAL_CHANNELS:
            return False
        return should_build_gpt_prompts(
            channel=channel,
            will_generate=bool(self.auto_gen_orig_cb.isChecked() or self.auto_gen_ref_cb.isChecked()),
            forced_targets=forced_targets,
        )

    def _on_gen_channel_changed(self):
        active = self._gpt_image_channel_active()
        channel = self._selected_generation_channel()
        gemini_active = channel == "gemini"
        from utils.gpt_workflow_settings import postprocess_enabled
        post_enabled = postprocess_enabled()
        for name in ("gpt_pp_repaint", "gpt_pp_structure", "gpt_pp_tone", "gpt_pp_ink", "gpt_pp_wardrobe"):
            control = getattr(self, name, None)
            if control is not None:
                control.setEnabled(post_enabled)
        basic = getattr(self, "gpt_basic_controls", None)
        if basic is not None:
            basic.setVisible(active)
            self.workflow_controls.set_complexity_target(active=active)
        advanced = getattr(self, "gpt_advanced_toggle", None)
        for name in ("gpt_pp_row", "gpt_param_row"):
            row = getattr(self, name, None)
            if row is not None:
                row.setVisible(active and advanced is not None and advanced.isChecked())
        expanded = active and advanced is not None and advanced.isChecked()
        self.controls_scroll.setMinimumHeight(180 if expanded else 100)
        if getattr(self, "style_ref_mode_combo", None) is not None:
            self.style_ref_mode_combo.setEnabled(gemini_active)
            self._refresh_style_ref_availability()
        if expanded:
            from PyQt6.QtCore import QTimer
            if not hasattr(self, "_advanced_reveal_timer"):
                self._advanced_reveal_timer = QTimer(self)
                self._advanced_reveal_timer.setSingleShot(True)
                self._advanced_reveal_timer.timeout.connect(self._reveal_gpt_advanced)
            self._advanced_reveal_timer.start(0)
        # 首图审计只作用于 Gemini 直出：走 gpt 通道时置灰但仍可见（不隐藏，避免"只给文字没有功能"）
        gemini_audit = getattr(self, "gemini_audit_retry", None)
        if gemini_audit is not None:
            gemini_audit.blockSignals(True)
            gemini_audit.setChecked(gemini_active and bool(getattr(self, "_gemini_audit_enabled", False)))
            gemini_audit.blockSignals(False)
            gemini_audit.setEnabled(gemini_active)
        attempts = getattr(self, "gemini_audit_attempts", None)
        if attempts is not None:
            attempts.setEnabled(gemini_active and gemini_audit is not None and gemini_audit.isChecked())

    def _reveal_gpt_advanced(self):
        if self._gpt_image_channel_active() and self.gpt_advanced_toggle.isChecked():
            self.controls_body.layout().activate()
            self.controls_scroll.ensureWidgetVisible(self.gpt_param_row, 0, 12)

    def _build_gpt_image_steps(self) -> dict:
        from utils.gpt_workflow_settings import postprocess_enabled
        if not postprocess_enabled():
            return {}
        from utils.analysis_gen import pipeline_steps_from_flags
        region = getattr(self, "gpt_pp_region", None)
        data = region.currentData() if region is not None else None
        regions = [str(r) for r in data] if isinstance(data, (list, tuple)) else [str(data or "hair")]
        tone_target = "style"
        combo = getattr(self, "gpt_pp_tone_target", None)
        if combo is not None:
            tone_target = str(combo.currentData() or "style")
        scope_combo = getattr(self, "gpt_pp_scope", None)
        # 线条优先配方：Gemini 同时接收 GPT 首图和完整画风图；身份偏离交给两轮闭环修订。
        return pipeline_steps_from_flags(
            repaint=bool(getattr(self, "gpt_pp_repaint", None) and self.gpt_pp_repaint.isChecked()),
            structure=bool(getattr(self, "gpt_pp_structure", None) and self.gpt_pp_structure.isChecked()),
            # 局部重绘已停用（用户 2026-10-07）：恒定 False，勾选框也已摘掉
            local=False,
            local_regions=regions,
            tone=bool(getattr(self, "gpt_pp_tone", None) and self.gpt_pp_tone.isChecked()),
            tone_target=tone_target,
            ink=bool(getattr(self, "gpt_pp_ink", None) and self.gpt_pp_ink.isChecked()),
            # 最后一道重绘：衣装重绘（专用固件，设定逻辑锁在提示词里）
            wardrobe=bool(getattr(self, "gpt_pp_wardrobe", None) is None
                          or self.gpt_pp_wardrobe.isChecked()),
            repaint_ref_mode="style",
            repaint_scope=str(scope_combo.currentData() or "full") if scope_combo is not None else "full",
        )

    def _pipeline_timeout_budget(self, timeout_seconds, steps, request_payload=None) -> int:
        """超时预算 = 每道**联网**工序一份；重绘另预留初审和最多两轮定点修订/复审。

        用户要求：不要用一个总体 120 秒掐掉整条链（high 画质首图常要 120 秒以上，
        后面还有重绘/衣装重绘），而是「一道工序 120 秒」。
        结构线/色调校准/加墨是本地工序（秒级），不算配额，否则超时窗口会被它们虚高；
        局部重绘（已停用）曾经是多区域的**逐个 API 调用**，每个区域各占一份；现在改由
        **衣装重绘**占一份——它是整图重绘、一次调用，但同样是联网工序。
        """
        steps = steps or {}
        if request_payload is not None and request_payload.get("postprocess_enabled") is False:
            from modules.others.api_backend import get_api_config
            from utils.gpt_workflow_settings import generation_timeout_budget
            return generation_timeout_budget(get_api_config(api_type="aigc-2d-gpt"),
                mode=request_payload.get("first_pass_mode", "generate"),
                has_images=bool(request_payload.get("image_paths")))
        slots = 1                                                   # 首图
        fallback_repaint = bool(request_payload and (request_payload.get("style_ref_path") or
                                                       request_payload.get("fallback_style_ref_path")))
        if request_payload is not None:
            slots += 2  # 审核拦截后的文字改良与一次 GPT 重试，按最坏情况预留。
            if request_payload.get("wardrobe"):
                slots += 1  # 独立衣装终审，不挤占原有画风/人体预算。
        if (steps.get("repaint") or {}).get("enabled") or fallback_repaint:
            slots += 17  # 原 9 份 + 人体 5 份 + 最终审计/兜底修复/复审 3 份
            if (request_payload or {}).get("face_hair_refine"):
                slots += 1
        elif request_payload is not None:
            slots += 9  # 安全替代身份审计/两轮修订复审 + 人体 + 最终门禁。
        if (steps.get("wardrobe") or {}).get("enabled"):
            slots += 1  # 衣装重绘：整图一次 Gemini 调用
        if (steps.get("local") or {}).get("enabled"):
            # 停用工序的兜底：万一老断点把 local 打开，仍按区域数给它留预算
            regions = (steps["local"].get("regions") or [steps["local"].get("region") or "hair"])
            slots += max(1, len([r for r in regions if str(r).strip()]))
        # 安全替代可能稍后启用重绘，也需要保留同样的内容检查预算。
        guarded_repaint = bool((steps.get("repaint") or {}).get("enabled") or fallback_repaint)
        # Hybrid refine reserves at most four 360s images plus five 180s texts.
        from utils.gpt_image_refine import NETWORK_TIMEOUT_BUDGET
        refine_enabled = bool((steps.get("repaint") or {}).get("refine"))
        budget = max(1, int(timeout_seconds or 120)) * slots + ((NETWORK_TIMEOUT_BUDGET if refine_enabled else 1080) if guarded_repaint else 0)
        if request_payload is not None:
            from modules.others.api_backend import get_api_config
            from utils.gpt_workflow_settings import generation_timeout_budget
            first_budget = generation_timeout_budget(get_api_config(api_type="aigc-2d-gpt"),
                mode=request_payload.get("first_pass_mode", "generate"),
                has_images=bool(request_payload.get("image_paths")))
            budget += max(0, first_budget - max(1, int(timeout_seconds or 120)))
        return budget

    def _start_gpt_image_thread(self, prompt_type, prompt_context, task_hash, selected_style_name,
                               styles_data, is_auto=False, analysis_thread_no=None, auto_group_id=None,
                               timeout_seconds=120, *, preview=False):
        """gpt-image-2 通道：画风 prompt_gpt + 身份完整锚 → 新建图片 → 工序加工。"""
        from utils.analysis_gen import build_first_pass_request

        analysis_json_path = prompt_context.get("analysis_json_path") or getattr(self, "_last_saved_json_path", "")
        analysis_result = {}
        try:
            import json as _json
            if analysis_json_path and os.path.isfile(analysis_json_path):
                with open(analysis_json_path, encoding="utf-8") as f:
                    analysis_result = _json.load(f) or {}
        except Exception as exc:  # noqa: BLE001
            self.log_msg(f"[gpt 通道] 读取分析产物失败（改用描述文本）: {exc}")

        # 挂画风参考图时优先使用约 1400 字符的身份完整锚：实测 4400+ 字符分析全文会压弱
        # 画风图，而 500 字符短锚容易漏掉发色/瞳色。完整锚同时保留角色颜色、服装和构图。
        content_text = str(analysis_result.get("gpt_image_prompt") or "").strip()
        if not content_text:
            content_text = str(prompt_context.get("original_prompt", "") if prompt_type == "original"
                               else prompt_context.get("refined_prompt", "") or "").strip()
        if not content_text:
            content_text = str(analysis_result.get("english_description")
                               or analysis_result.get("original_english_description") or "").strip()

        # 首图尺寸先定，再组装请求：内容锚开头可能写着分析阶段误判出来的画幅
        # （"Vertical 2:3 illustration" 之类），实测它能压过请求里的 size —— 所以尺寸要一起传进去，
        # 由 build_first_pass_request 按**本次生效尺寸**改写正文。手动指定优先，画风参考图永不参与。
        follow_cb = getattr(self, "gpt_size_follow_cb", None)
        size_combo = getattr(self, "gpt_size_combo", None)
        from modules.others.api_backend import get_api_config
        gpt_cfg = get_api_config(api_type="aigc-2d-gpt")
        model = gpt_cfg.get("model") or GPT_IMAGE2_MODEL_DEFAULT
        if follow_cb is None and size_combo is None:
            size, size_source = None, "控件缺失，沿用线程默认"
        else:
            size, size_source = resolve_first_pass_size_for_task(
                prompt_context, analysis_result,
                self.image_source if isinstance(self.image_source, str) else "",
                follow_input=(follow_cb is None or follow_cb.isChecked()),
                manual_size=str(size_combo.currentData() or "") if size_combo is not None else "",
                model=model)

        # 首图请求统一从 build_first_pass_request 组装（画风说明 + 内容锚 + 排除句 + 渲染语言条款）。
        # 这里以前自己拼、漏传 extra_clauses，导致 GUI 首图永远没有 RENDERING LANGUAGE 段
        # （CLI 是传了的）——2026-09-24 定位并修掉。
        request_payload = build_first_pass_request(
            styles_data, selected_style_name, analysis_result,
            content_text=content_text, tier="short", size=size or "",
            style_sample=prompt_context.get("style_sample", "auto"),
            wardrobe=prompt_context.get("wardrobe") or {})
        if preview:
            from utils.style_preview import show_preview
            return show_preview(self, dict(title="GPT 首图", model=model, prompt=request_payload["prompt"],
                                           paths=request_payload["image_paths"], record=request_payload.get("style_record")))
        from utils.gpt_workflow_settings import postprocess_enabled
        request_payload["postprocess_enabled"] = postprocess_enabled()
        request_payload["first_pass_mode"] = str(self.gpt_first_pass_mode.currentData() or "generate")
        if size:
            self.log_msg(f"[gpt 通道] 尺寸 {size}（{size_source}；画风参考图的朝向不参与）")
        if request_payload.get("aspect_alignment"):
            self.log_msg("[gpt 通道] 内容锚画幅按本次尺寸改写：" +
                         "、".join(request_payload["aspect_alignment"]))
        ref = str(request_payload.get("style_ref_path") or "")
        style_clauses = (list(request_payload.get("clauses") or [])
                         + list(request_payload.get("proportion_clauses") or []))
        _clause_note = {"entry": "画风自带", "derived": "按 prompt_gpt 派生", "none": "无"}.get(
            str(request_payload.get("clauses_source") or "none"), "无")
        self.log_msg(f"[gpt 通道] 画风 {selected_style_name or '默认'}：说明 {request_payload['style_chars']} 字符、"
                     f"内容描述 {request_payload['content_chars']} 字符、"
                     f"参考图 {'画风参考图（不挂分析素材图）' if request_payload['image_paths'] else '无'}、"
                     f"渲染条款 {len(style_clauses)} 条（{_clause_note}）")

        steps = self._build_gpt_image_steps()
        if bool(request_payload.get("skip_repaint")) and (steps.get("repaint") or {}).get("enabled"):
            steps["repaint"]["enabled"] = False
            self.log_msg("[gpt 通道] 此画风以 GPT 首图作为最终图，已跳过容易触发参考泄露或上游拦截的 Gemini 重绘")
        # 画风可单独指定 Gemini 重绘是否再次读取画风图。衣装/主题变换类预设的参考图
        # 含有强角色与道具信息；首图需要它来学习衣装，但重绘再次发送会复制参考角色。
        repaint_reference_mode = str(request_payload.get("repaint_reference_mode") or "style")
        if (steps.get("repaint") or {}).get("enabled"):
            steps["repaint"]["reference_mode"] = repaint_reference_mode
            if repaint_reference_mode == "none" and ref:
                self.log_msg("[gpt 通道] 此画风重绘采用 source-only，画风图仅用于 GPT 首图，避免参考角色泄露")
        enabled_steps = [k for k, v in steps.items() if (v or {}).get("enabled")]
        # 超时按「一道工序一份」算：首图 + 每道工序各给一份（用户要求：不要总体 120s 掐掉整条链）
        step_timeout = int(timeout_seconds or 120)
        timeout_budget = self._pipeline_timeout_budget(step_timeout, steps, request_payload)
        gpt_timeout = int(gpt_cfg.get("timeout") or 600)
        self.log_msg(f"[gpt 通道] 单次 GPT 请求超时 {gpt_timeout} 秒；界面总预算 {timeout_budget} 秒（含允许的重试、工序与收尾）。")
        firmware = ""
        if steps.get("repaint", {}).get("enabled") or steps.get("local", {}).get("enabled"):
            try:
                from utils.gpt_image_optimize import load_config, read_prompt_relative
                conf = load_config() or {}
                firmware = read_prompt_relative(str(conf.get("system_prompt") or ""))
            except Exception as exc:  # noqa: BLE001
                self.log_msg(f"[gpt 通道] 读取重绘固件失败（将用默认固件）: {exc}")

        self.gen_orig_btn.setEnabled(False)
        self.gen_ref_btn.setEnabled(False)
        quality = str(getattr(self, "gpt_quality_combo", None).currentData()
                      if getattr(self, "gpt_quality_combo", None) else "high") or "high"

        if request_payload.get("style_record"):
            request_payload["style_record"]["model"] = model
        thread = GptImageGenWorkerThread(
            request_payload=request_payload, steps=steps, firmware=firmware,
            quality=quality, file_prefix=task_hash or "analysis-gpt", model_name=model,
            mode=str(self.gpt_first_pass_mode.currentData() or "generate"),
            style_ref_path=ref,
            style_clauses=style_clauses,
            analysis_result=analysis_result,
            **({"size": size} if size else {}),
        )
        self.log_msg(f"[gpt 通道] 画质 {quality}（费用按模型实际返回用量）")
        thread.meta_thread_no = self._next_thread_no("_image_gen_thread_seq")
        thread.meta_analysis_thread_no = analysis_thread_no
        thread.meta_is_auto = bool(is_auto)
        thread.meta_prompt_type = prompt_type
        thread.meta_auto_group_id = auto_group_id
        thread.meta_task_hash = task_hash
        thread.meta_analysis_json_path = analysis_json_path
        self._active_img_threads.append(thread)
        self._start_image_gen_runtime(timeout_budget)
        thread.log_signal.connect(
            lambda text, t=thread: self.log_msg(
                text,
                prefix=self._build_thread_prefix("gpt生图线程",
                                                 getattr(t, "meta_thread_no", "?"),
                                                 getattr(t, "meta_analysis_thread_no", None))))
        thread.finish_signal.connect(lambda files, t=thread: self.on_image_generation_finished(t, files))
        thread.finished.connect(lambda t=thread: self._on_image_thread_stopped(t))
        thread.start()
        return True

    def _sync_anime_convert_btn(self, *_args):
        """「转化二次元」可用 = 已加载输入图 且 当前没有生图/后处理线程在跑。"""
        btn = getattr(self, "anime_convert_btn", None)
        if btn is None:
            return
        btn.setEnabled(bool(self.image_source) and not self._pipeline_busy())

    def trigger_anime_convert(self):
        """把当前输入照片交给图片 edit 接口重绘成二次元（独立动作，不进分析队列）。"""
        from utils.anime_convert import ANIME_CONVERT_PROMPT_FILE
        if not self.image_source:
            QMessageBox.warning(self, "缺少图片", "请先拖入或粘贴一张照片，再点击「转化二次元」。")
            return
        if self._pipeline_busy():
            self.log_msg("⏭ 转化二次元已跳过：当前还有生图/后处理任务在执行，请等它结束再试。")
            return
        # 剪贴板输入是内存 PIL 对象：先落快照拿文件路径（edit 接口需要真实文件）
        source_path = ""
        if isinstance(self.image_source, Image.Image):
            source_path = self._save_clipboard_snapshot(self.image_source)
            if not source_path:
                QMessageBox.warning(self, "图片不可用", "剪贴板图片快照保存失败，无法发起转化二次元。")
                return
        else:
            source_path = str(self.image_source)
            if not os.path.isfile(source_path):
                QMessageBox.warning(self, "图片不可用", f"输入图片不存在：{source_path}")
                return
        try:
            from utils.prompt_loader import find_missing_prompt_files
            missing = find_missing_prompt_files([ANIME_CONVERT_PROMPT_FILE])
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "提示词不可用", f"读取转化二次元提示词失败：{exc}")
            return
        if missing:
            QMessageBox.warning(self, "缺少 Prompt 文件", f"以下 Prompt 文件不存在，无法转化：\n{chr(10).join(missing)}")
            return

        gpt_channel = self._gpt_image_channel_active()
        model_name, api_type, resolution = "", "", None
        if gpt_channel:
            from modules.others.api_backend import get_api_config
            gpt_cfg = get_api_config(api_type="aigc-2d-gpt")
            if not gpt_cfg.get("api_key"):
                QMessageBox.warning(self, "缺少配置", "gpt-image 通道 API Key 不能为空，请检查【全局配置】。")
                return
            timeout_seconds = int(gpt_cfg.get("timeout") or 600)
        else:
            _base, img_key, model_name, api_type = self.get_img_config()
            if not img_key:
                QMessageBox.warning(self, "缺少配置", "生图 API Key 不能为空，请检查【全局配置】。")
                return
            timeout_seconds = int(self.get_timeout_seconds()) if self.get_timeout_seconds else 120

        channel_key = "gpt-image" if gpt_channel else "gemini"
        thread_no = self._next_thread_no("_image_gen_thread_seq")
        thread_prefix = self._build_thread_prefix("转化二次元", thread_no)
        if gpt_channel:
            self.log_msg(f"[转化二次元] 通道 {channel_key}｜输入照片: {source_path}｜"
                         f"提示词为固定全文（{ANIME_CONVERT_PROMPT_FILE}），尺寸按输入照片比例收敛。",
                         prefix=thread_prefix)
        else:
            self.log_msg(f"[转化二次元] 通道 {channel_key}（api_type={api_type or '默认'}，"
                         f"模型 {model_name or '配置默认'}）｜输入照片: {source_path}｜"
                         f"提示词为固定全文（{ANIME_CONVERT_PROMPT_FILE}），输出比例锁定输入照片比例。",
                         prefix=thread_prefix)

        self.gen_orig_btn.setEnabled(False)
        self.gen_ref_btn.setEnabled(False)
        self.anime_convert_btn.setEnabled(False)
        thread = AnimeConvertWorkerThread(source_path, channel_key,
                                          model_name=model_name, api_type=api_type,
                                          resolution=resolution)
        thread.meta_thread_no = thread_no
        thread.meta_task_hash = ""            # 独立动作：不关联分析队列任务
        thread.meta_prompt_type = "anime-convert"
        self._active_img_threads.append(thread)   # 挂进生图线程列表：终止按钮/倒计时统一生效
        self._start_image_gen_runtime(timeout_seconds)
        thread.log_signal.connect(lambda text, t=thread: self.log_msg(
            text, prefix=self._build_thread_prefix("转化二次元", getattr(t, "meta_thread_no", "?"))))
        thread.finish_signal.connect(lambda files, t=thread: self._on_anime_convert_finished(t, files))
        thread.finished.connect(lambda t=thread: self._on_image_thread_stopped(t))
        thread.start()

    def _on_anime_convert_finished(self, thread, saved_files):
        thread_prefix = self._build_thread_prefix("转化二次元", getattr(thread, "meta_thread_no", "?"))
        files = [p for p in (saved_files or []) if p]
        if files:
            self.log_msg(f"🎉 转化二次元完成，共 {len(files)} 张：", prefix=thread_prefix)
            for file_path in files:
                self.log_msg(f"📂 保存路径: {file_path}", prefix=thread_prefix)
        elif str(getattr(thread, "last_status", "")) == "cancelled":
            self.log_msg("🛑 转化二次元已取消，本次没有产物。", prefix=thread_prefix)
        else:
            self.log_msg("❌ 转化二次元没有返回图片（失败原因见上方日志与 log/<日期>.log）。", prefix=thread_prefix)

    def _start_official_analysis_image(self, channel, prompt, prompt_type, context, task_hash,
                                       style_name, styles, is_auto, analysis_thread_no, auto_group_id):
        from utils.wardrobe import apply_wardrobe

        source_aspect = context.get("aspect_ratio") or self.current_aspect_ratio
        aspect = self._resolve_ar_for_second_stage(source_aspect) or source_aspect
        try:
            plan = prepare_analysis_generation(channel, analysis_gpt_ui_path(),
                                               apply_wardrobe(prompt, context.get("wardrobe")),
                                               styles, style_name, aspect, style_sample=context["style_sample"])
        except (OSError, ValueError) as exc:
            self.log_msg(f"{ANALYSIS_OFFICIAL_CHANNELS[channel]} 未能开始生图：{exc}")
            if not is_auto:
                QMessageBox.warning(self, "生图配置", str(exc))
            return False
        thread = AnalysisOfficialImageWorker(plan, *first_image_publish_target(context, task_hash))
        thread.meta_thread_no = self._next_thread_no("_image_gen_thread_seq")
        thread.meta_analysis_thread_no = analysis_thread_no
        thread.meta_is_auto = bool(is_auto)
        thread.meta_prompt_type = prompt_type
        thread.meta_auto_group_id = auto_group_id
        thread.meta_task_hash = task_hash
        thread.meta_analysis_json_path = context.get("analysis_json_path", getattr(self, "_last_saved_json_path", ""))
        thread.log_signal.connect(lambda message: self._on_gemini_thread_log(thread, message))
        thread.head_required.connect(lambda path: self._queue_analysis_head_crop(thread, path))
        thread.finish_signal.connect(lambda files: self.on_image_generation_finished(thread, files))
        thread.finished.connect(lambda: self._on_image_thread_stopped(thread))
        self._active_img_threads.append(thread)
        self._mark_pipeline_busy()
        if getattr(self, "anime_convert_btn", None) is not None:
            self.anime_convert_btn.setEnabled(False)
        self._start_image_gen_runtime(thread.timeout_seconds)
        self._note_generation_style(task_hash, style_name)
        self._note_generation_params(task_hash, channel=channel, prompt_type=prompt_type, style_name=style_name,
                                     style_sample=context["style_sample"],
                                     aspect_ratio=aspect, wardrobe=context.get("wardrobe") or {})
        thread.start()
        return True

    def _queue_analysis_head_crop(self, thread, path):
        if thread.isInterruptionRequested():
            return
        if getattr(self, "_shutdown_pending", False) or getattr(self.window(), "_shutdown_pending", False):
            thread.choose_head(None)
            return
        self._head_crop_queue.append((thread, path))
        for task_id in self._history_task_ids_for_hash(thread.meta_task_hash):
            self._update_history_record(task_id, status="running", phase="等待框选头脸")
        self.log_msg(f"Seedream 首图已保存，等待框选头脸：{path}")
        self._img_gen_countdown.stop()
        self._img_gen_running = False
        self._img_gen_deadline = None
        self.gen_countdown_label.setText("生图超时倒计时: 等待框选头脸")
        self._show_next_analysis_head_crop()

    def _show_next_analysis_head_crop(self):
        if self._head_crop_dialog is not None:
            return
        from utils.style_reference_widget import ReferenceCropDialog

        while self._head_crop_queue:
            thread, path = self._head_crop_queue.pop(0)
            if thread.isInterruptionRequested():
                continue
            try:
                dialog = ReferenceCropDialog(path, parent=self)
            except (OSError, ValueError) as exc:
                self.log_msg(f"无法打开 Seedream 首图：{exc}")
                thread.choose_head(None)
                continue
            version = "原始" if thread.meta_prompt_type == "original" else "优化"
            dialog.setWindowTitle(f"框选头脸并用 Gemini 重画 · {version}提示词")
            self._head_crop_dialog = (thread, dialog, path)
            dialog.finished.connect(self._finish_analysis_head_crop)
            dialog.open()
            return
        active = [thread for thread in self._active_img_threads if not thread.isInterruptionRequested()]
        if active and not self._img_gen_running:
            default = int(self.get_timeout_seconds()) if self.get_timeout_seconds else 120
            self._start_image_gen_runtime(max(getattr(thread, "timeout_seconds", default) for thread in active))

    def _finish_analysis_head_crop(self, result):
        thread, dialog, path = self._head_crop_dialog
        self._head_crop_dialog = None
        box = None
        if result == QDialog.DialogCode.Accepted and not thread.isInterruptionRequested():
            try:
                box = dialog.specification()["box"]
                seedream_gemini.inspect_head_box(path, box)
            except (OSError, ValueError) as exc:
                self.log_msg(f"头脸选区无效：{exc}")
                self._head_crop_queue.insert(0, (thread, path))
                dialog.deleteLater()
                self._show_next_analysis_head_crop()
                return
            for task_id in self._history_task_ids_for_hash(thread.meta_task_hash):
                self._update_history_record(task_id, status="running", phase="Gemini 重画")
        dialog.deleteLater()
        thread.choose_head(box)
        self._show_next_analysis_head_crop()

    def dismiss_analysis_head_crops(self):
        queued, self._head_crop_queue = getattr(self, "_head_crop_queue", []), []
        for thread, _path in queued:
            thread.choose_head(None)
        if getattr(self, "_head_crop_dialog", None) is not None:
            self._head_crop_dialog[1].reject()

    def _prepare_nai_description(self, prompt_type):
        text = self.current_orig_desc if prompt_type == "original" else self.current_refine_desc
        if not str(text or "").strip():
            QMessageBox.information(self, "NAI 写词", "请先分析图片或选择有对应描述的历史记录。")
            return
        self.nai_description_requested.emit(text.strip())

    def _preview_request(self, prompt_type):
        try:
            self.trigger_image_generation(prompt_type, preview=True)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "预览请求", str(exc))

    def trigger_image_generation(self, prompt_type, is_auto=False, prompt_bundle=None, analysis_thread_no=None, auto_group_id=None, channel=None, *, preview=False):
        """按分析提示词生图。显式通道用于任务快照或历史重跑。"""
        ui_channel_pinned = channel is None
        channel = self._selected_generation_channel() if ui_channel_pinned else channel
        gpt_channel = channel == "gpt-image"
        if channel not in ANALYSIS_OFFICIAL_CHANNELS:
            if not preview:
                self.save_img_cfg()
            _, img_key, model_name, api_type = self.get_img_config()
            if not gpt_channel and api_type == "novelai":
                message = "当前全局接口为 NovelAI。请从「预览请求」选择「NAI 写词」，逐张预览并提交。"
                if preview:
                    raise ValueError(message)
                self.log_msg(message)
                return False
            if gpt_channel:
                from modules.others.api_backend import get_api_config
                img_key = get_api_config(api_type="aigc-2d-gpt").get("api_key", "")
            if not preview and not img_key:
                if is_auto:
                    self.log_msg("自动生图已跳过：生图 API Key 不能为空，请检查【全局配置】。")
                else:
                    QMessageBox.warning(self, "缺少配置", "生图 API Key 不能为空，请检查【全局配置】。")
                return False
            timeout_seconds = int(self.get_timeout_seconds()) if self.get_timeout_seconds else 120
        
        prompt_context = prompt_bundle or {
            "task_hash": self.current_task_hash,
            "wardrobe": self.wardrobe_selector.snapshot(),
            "aspect_ratio": self.current_aspect_ratio,
            "original_prompt": self.current_orig_desc,
            "refined_prompt": self.current_refine_desc,
            "analysis_json_path": getattr(self, "_last_saved_json_path", ""),
        }
        task_hash = str(prompt_context.get("task_hash") or self.current_task_hash or "").strip()
        prompt_to_use = prompt_context.get("original_prompt", "") if prompt_type == "original" else prompt_context.get("refined_prompt", "")
        if not str(prompt_to_use).strip():
            # gpt 通道的内容来自「分析产物里的描述」，本窗口没带描述时不该直接跳过
            _json_for_gpt = str(prompt_context.get("analysis_json_path") or "").strip()
            if gpt_channel and _json_for_gpt and os.path.isfile(_json_for_gpt):
                self.log_msg("[gpt 通道] 本次没有 prompt 文本 → 直接用分析产物里的描述作为内容")
            else:
                if preview:
                    raise ValueError("请先分析图片或选择有对应提示词的历史记录。")
                self.log_msg(f"{prompt_type} 提示词为空，已跳过本次生图。")
                return False
        # 添加面部质量保护后缀，防止因原图打码等原因导致生成模糊面部
        _face_quality_suffix = "detailed face, clear facial features, sharp focus on face"
        
        selected_style_name = str(prompt_context.get("style_name") or "").strip()
        if not selected_style_name:
            try:
                selected_style_name = (
                    self._random_style_by_task_hash.get(task_hash)
                    if self.main_style_combo.currentText() == RANDOM_STYLE_LABEL else None
                ) or self._resolve_generation_style()
            except ValueError as exc:
                if is_auto:
                    self.log_msg(f"自动生图已跳过：{exc}")
                else:
                    QMessageBox.warning(self, "随机画风不可用", str(exc))
                return False
        self.log_msg(f"[生图入口] 本次画风预设: {selected_style_name}")
        styles_data = self.get_styles() or {}
        has_ref = ref_image_valid(style_ref_image(styles_data, selected_style_name))
        active_mode = self.style_ref_mode_combo.effective_mode(has_ref)
        if has_ref and prompt_context.get("style_ref_mode"):
            active_mode = prompt_context["style_ref_mode"]
        sample = prompt_context.get("style_sample") or self.style_sample.currentData()
        if not has_ref or (channel == "gemini" and active_mode == "off"):
            sample = "preset"
        prompt_context = dict(prompt_context, style_sample=sample)
        if sample != "preset":
            self.log_msg(f"[画风取样] {self.style_sample.itemText(self.style_sample.findData(sample))}")
        from utils.wardrobe import validate_wardrobe_style
        validate_wardrobe_style(styles_data, selected_style_name, prompt_context.get("wardrobe"))
        if preview and gpt_channel:
            return self._start_gpt_image_thread(prompt_type, prompt_context, task_hash, selected_style_name,
                                                styles_data, preview=True)
        if preview and channel in ANALYSIS_OFFICIAL_CHANNELS:
            from utils.style_preview import show_preview, official_stages
            from utils.wardrobe import apply_wardrobe
            source = prompt_context.get("aspect_ratio") or self.current_aspect_ratio
            plan = prepare_analysis_generation(
                channel, analysis_gpt_ui_path(), apply_wardrobe(prompt_to_use, prompt_context.get("wardrobe")),
                styles_data, selected_style_name, self._resolve_ar_for_second_stage(source) or source,
                style_sample=sample, dry_run=True)
            return show_preview(self, *official_stages(plan))
        if channel in ANALYSIS_OFFICIAL_CHANNELS:
            if ui_channel_pinned:
                self._save_gpt_pipeline_ui()
            return self._start_official_analysis_image(
                channel, prompt_to_use, prompt_type, prompt_context, task_hash, selected_style_name,
                styles_data, is_auto, analysis_thread_no, auto_group_id,
            )
        style_context = {}
        try:
            active_instructions, post_instructions, style_ref_paths = build_ref_gen_params(
                styles_data, selected_style_name, active_mode, api_type=api_type, style_sample=sample,
                style_context=style_context
            )
        except (OSError, ValueError) as exc:
            if preview:
                raise
            self.log_msg(f"画风参考无效，未发送：{exc}")
            return False
        from utils.styles import gemini_priority_profile_for
        priority_profile = (gemini_priority_profile_for(
            styles_data, selected_style_name, active_mode, api_type) if not gpt_channel else {})
        from utils.style_reference import style_face_quality_boost
        face_quality_boost = style_face_quality_boost(
            styles_data, selected_style_name, active_mode, api_type)
        if face_quality_boost:
            prompt_to_use = f"{prompt_to_use}, {_face_quality_suffix}"
        from utils.analysis_gen import resolve_gemini_reference_content
        style_entry = (styles_data or {}).get(selected_style_name)
        if not gpt_channel:
            anchored_prompt, anchor_field = resolve_gemini_reference_content(
                style_entry, prompt_context, prompt_to_use, active_mode)
            if anchor_field:
                prompt_to_use = (f"{anchored_prompt}, {_face_quality_suffix}"
                                 if face_quality_boost else anchored_prompt)
                self.log_msg(f"[Gemini 画风] 内容改用 {anchor_field} 纯内容锚，避免长描述里的渲染词压过画风参考图")
            if style_ref_paths:
                from utils.analysis_gen import build_gemini_content_postamble
                # 画风自带的材质/表面条款已经由 `build_ref_gen_params` 拼在 `post_instructions`
                # 里（位置在参考图之后、内容锁之前）；这里只补一句日志便于核对。
                style_surface = surface_clauses_for(styles_data, selected_style_name)
                if style_surface:
                    self.log_msg(f"[Gemini 画风] 图后追加 {len(style_surface)} 条材质/表面条款"
                                 f"（{selected_style_name} 自带，只改表面光泽不改内容）")
                resolved_sample = style_context.get("plan", {}).get("sample", sample)
                if resolved_sample in ("preset", "eye_hair") or active_mode != "priority" or priority_profile:
                    post_instructions = build_gemini_content_postamble(prompt_to_use, post_instructions)
            from utils.wardrobe import apply_wardrobe
            prompt_to_use = apply_wardrobe(prompt_to_use, prompt_context.get("wardrobe"))
            if prompt_context.get("wardrobe") and style_ref_paths:
                from utils.wardrobe import wardrobe_reference_guard
                post_instructions += "\n\n" + wardrobe_reference_guard(prompt_context["wardrobe"])
        if preview:
            from utils.style_preview import show_preview
            from utils.style_generation import style_record
            record = style_record(style_context["plan"], style_context["entry"], style_ref_paths,
                                  prompt=[active_instructions, prompt_to_use, post_instructions], model=model_name)
            return show_preview(self, dict(title="Gemini 首图", prompt=prompt_to_use, model=model_name,
                                           paths=style_ref_paths, record=record,
                                           instructions=active_instructions, post=post_instructions))
        
        self.gen_orig_btn.setEnabled(False)
        self.gen_ref_btn.setEnabled(False)
        if getattr(self, "anime_convert_btn", None) is not None:
            self.anime_convert_btn.setEnabled(False)

        # 【修改】动态实例化线程对象存放至列表，避免并发勾选导致线程互相覆盖报错
        final_gen_ar = self._resolve_ar_for_second_stage(prompt_context.get("aspect_ratio", self.current_aspect_ratio))

        if ui_channel_pinned:
            self._save_gpt_pipeline_ui()
        # ---- gpt-image-2 通道：用 gpt 专用短锚 + 画风参考图出图，再按勾选跑工序 ----
        if gpt_channel:
            started = self._start_gpt_image_thread(
                prompt_type=prompt_type, prompt_context=prompt_context, task_hash=task_hash,
                selected_style_name=selected_style_name, styles_data=styles_data,
                is_auto=is_auto, analysis_thread_no=analysis_thread_no, auto_group_id=auto_group_id,
                timeout_seconds=timeout_seconds)
            if started:
                self._note_generation_style(task_hash, selected_style_name)
                self._note_generation_params(
                    task_hash, channel="gpt-image", prompt_type=prompt_type,
                    wardrobe=prompt_context.get("wardrobe") or {},
                    style_name=selected_style_name, style_ref_mode=active_mode, style_sample=sample,
                    aspect_ratio=str(prompt_context.get("aspect_ratio") or ""))
            return started

        # 首图审计 + 重画（只对 Gemini 直出生效）：源图与画风图都作为审计输入，
        # 内容规格取分析产物里的完整锚 —— 一次性组装好回调交给线程（线程不建客户端）。
        audit_settings = first_image_audit_settings()
        audit_callback = None
        audit_attempts = 1
        # 单次审计请求的秒数上限（与审计回调里的 `timeout=` 同一口径），用于估时与写日志
        audit_window = resolve_first_image_audit_timeout(timeout_seconds, audit_settings)
        if getattr(self, "gemini_audit_retry", None) is not None and self.gemini_audit_retry.isChecked():
            if audit_settings["enabled"]:
                analysis_json_path = prompt_context.get("analysis_json_path",
                                                        getattr(self, "_last_saved_json_path", ""))
                audit_callback = build_first_image_audit_callback(
                    prompt_context, analysis_json_path,
                    style_ref_paths[0] if style_ref_paths else "",
                    style_name=selected_style_name, wardrobe=prompt_context.get("wardrobe"),
                    styles=styles_data, log_callback=self.log_msg, timeout=audit_window)
                audit_attempts = int(getattr(self, "gemini_audit_attempts", None).currentData()
                                     if getattr(self, "gemini_audit_attempts", None) is not None else 2)
                if audit_callback is None:
                    self.log_msg("⏭ 首图审计已跳过：这次没有可用的分析产物路径与画风参考图（剪贴板输入）。")
                else:
                    self.log_msg(f"🔁 首图审计已启用：最多 {audit_attempts} 张，"
                                 f"审计不通过就带着失败原因重画；单次审计上限 {audit_window} 秒"
                                 f"（审计超时不会被当成'图不合格'，只跳过重画并保留产物）。")
            else:
                self.log_msg("⏭ 首图审计已在配置里关闭（gemini_audit_retry_enabled=false）。")

        publish_dir, publish_name = first_image_publish_target(prompt_context, task_hash)
        # 审计时间也要算进预算：审计是一次真实的视觉文本请求（默认上限 180 秒），
        # 以前只按「单张耗时 × 张数」给预算，审计一旦偏慢就被倒计时从**审计中途**掐掉，
        # 结果图已经出好却按"没有产物"标红（用户 2026-10-07 反馈「有结果的也变红」）。
        img_thread = ImageGenWorkerThread(
            prompt=prompt_to_use,
            model_name=model_name,
            aspect_ratio=final_gen_ar,
            face_quality_boost=face_quality_boost,
            instructions=active_instructions,
            api_type=api_type,
            image_paths=style_ref_paths,
            post_instructions=post_instructions,
            file_prefix=task_hash,
            audit_retry=bool(audit_callback),
            audit_callback=audit_callback,
            audit_max_attempts=audit_attempts,
            audit_timeout=audit_window,
            publish_dir=publish_dir,
            publish_name=publish_name,
        )
        if style_context:
            from utils.style_generation import style_record
            img_thread.style_record = style_record(
                style_context["plan"], style_context["entry"], style_ref_paths, model=model_name,
                prompt=[active_instructions, prompt_to_use, post_instructions])
        img_thread.meta_thread_no = self._next_thread_no("_image_gen_thread_seq")
        img_thread.meta_analysis_thread_no = analysis_thread_no
        img_thread.meta_is_auto = bool(is_auto)
        img_thread.meta_prompt_type = prompt_type
        img_thread.meta_auto_group_id = auto_group_id
        img_thread.meta_task_hash = task_hash
        img_thread.meta_analysis_json_path = prompt_context.get("analysis_json_path", getattr(self, "_last_saved_json_path", ""))

        self._active_img_threads.append(img_thread)
        # 新任务加入时补足自身预算；已有截止时间只能延长。
        attempts = max(1, audit_attempts if audit_callback else 1)
        budget = timeout_seconds * attempts + (audit_window * attempts if audit_callback else 0)
        self._start_image_gen_runtime(budget)
        img_thread.audit_retry_budget = self._remaining_image_gen_budget()
        
        img_thread.log_signal.connect(lambda text, t=img_thread: self._on_gemini_thread_log(t, text))
        img_thread.finish_signal.connect(lambda files, t=img_thread: self.on_image_generation_finished(t, files))
        
        # 清除完成的线程并同步按钮状态
        img_thread.finished.connect(lambda t=img_thread: self._on_image_thread_stopped(t))
        img_thread.start()
        self._note_generation_style(task_hash, selected_style_name)
        self._note_generation_params(
            task_hash, channel="gemini", prompt_type=prompt_type,
            wardrobe=prompt_context.get("wardrobe") or {},
            style_name=selected_style_name, style_ref_mode=active_mode, style_sample=sample,
            aspect_ratio=str(final_gen_ar or ""))
        return True

    def _note_generation_style(self, task_hash, style_name):
        """Record the resolved style for every generated image attempt."""
        for task_id in self._history_task_ids_for_hash(task_hash):
            record = self._analysis_history.get(task_id)
            if record is None:
                continue
            styles = record.setdefault("generation_styles", [])
            if style_name not in styles:
                styles.append(style_name)
                self._refresh_history_item(task_id)

    def _note_generation_params(self, task_hash, channel="", prompt_type="", style_name="",
                                aspect_ratio="", style_ref_mode="", wardrobe=None, style_sample="auto"):
        """把这次生图用的通道与参数记在队列记录上，供「拾取历史」原样重跑。

        `prompt_types` 按尝试累积（一条任务可能同时跑原始 + 优化两种提示词），
        重跑对话框据此预勾选；其余字段取最后一次生效的值。
        """
        for task_id in self._history_task_ids_for_hash(task_hash):
            record = self._analysis_history.get(task_id)
            if record is None:
                continue
            params = record.setdefault("generation_params", {})
            params["style_sample"] = style_sample
            if wardrobe is not None:
                params["wardrobe"] = dict(wardrobe)
            for key, value in (("channel", channel), ("style_name", style_name),
                               ("aspect_ratio", aspect_ratio), ("style_ref_mode", style_ref_mode)):
                if str(value or "").strip():
                    params[key] = value
            if prompt_type in ("original", "refined"):
                used = [t for t in (params.get("prompt_types") or []) if t in ("original", "refined")]
                if prompt_type not in used:
                    used.append(prompt_type)
                params["prompt_types"] = used
                params["prompt_type"] = prompt_type

    def on_image_generation_finished(self, thread, saved_files):
        from utils.style_generation import save_style_records
        record = getattr(thread, "style_record", None) or (getattr(thread, "request_payload", None) or {}).get("style_record")
        save_style_records(saved_files, record)
        checkpoint_path = str(getattr(thread, "checkpoint_path", "") or "")
        for task_id in self._history_task_ids_for_hash(getattr(thread, "meta_task_hash", "")):
            rec = self._analysis_history.get(task_id)
            if rec is not None and checkpoint_path:
                paths = rec.setdefault("generation_checkpoints", [])
                if checkpoint_path not in paths:
                    paths.append(checkpoint_path)
                rec["failed_stage"] = getattr(thread, "failed_stage", "")
        # 线程跑过的重试（网络重试 / 审计重画）在这里统一补写一次：中途那次标记万一没送到，
        # 收尾也要让这条任务带上「已发起重试 + 任务 ID」。
        for kind, attempt in (getattr(thread, "retry_events", None) or []):
            self._note_gemini_retry(getattr(thread, "meta_task_hash", ""), kind, attempt)
        prompt_type = getattr(thread, "meta_prompt_type", "unknown")
        is_auto = bool(getattr(thread, "meta_is_auto", False))
        thread_prefix = self._build_thread_prefix(
            "生图线程",
            getattr(thread, "meta_thread_no", "?"),
            getattr(thread, "meta_analysis_thread_no", None)
        )
        
        if saved_files:
            self.log_msg(f"🎉 成功生成了 {len(saved_files)} 张 {prompt_type} 图片！", prefix=thread_prefix)
            for file_path in saved_files:
                self.log_msg(f"📂 保存路径: {file_path}", prefix=thread_prefix)
            task_hash_of_thread = str(getattr(thread, "meta_task_hash", "") or "").strip()
            self._last_gen_task_hash = task_hash_of_thread
            audit = getattr(thread, "audit_summary", None) or {}
            audit_rejected = bool(isinstance(audit, dict) and audit.get("suspended"))
            audit_unfinished = bool(isinstance(audit, dict)
                                    and str(audit.get("stopped_reason") or "") in AUDIT_UNFINISHED_REASONS)
            if audit_rejected:
                rounds = len(audit.get("candidates") or [])
                self.log_msg(f"🚩 首图审计在 {rounds} 张候选里都没有通过（明确打回）；已保留最接近的一张，"
                             f"队列标记为需要人工复核（不自动当作正常产物）。", prefix=thread_prefix)
            elif audit_unfinished:
                # 审计没跑完（超时/被取消/剩余时间不够）：**图是好的**，按「已交付但未审完」处理。
                # 以前这种情况会一路走到「没有产物」→ 队列标红（用户 2026-10-07 反馈）。
                self.log_msg(f"⚠️ 首图审计没跑完（{AUDIT_REASON_LABELS.get(str(audit.get('stopped_reason')), '未知原因')}）："
                             f"产物照常交付，队列按「已完成（审计未完成）」标记，只提示不判失败。",
                             prefix=thread_prefix)
            self._sync_analysis_mtimes(thread, saved_files)
            self._start_jpg_postprocess(saved_files, prompt_type, task_hash=task_hash_of_thread)
            if task_hash_of_thread:
                # 生图产物先记下（后处理结束后它就是"最终产物"的兜底）
                for _tid in self._history_task_ids_for_hash(task_hash_of_thread):
                    rec = self._analysis_history.get(_tid) or {}
                    rec["final_products"] = list(saved_files)
                    rec["pipeline_error"] = ""
                    if isinstance(audit, dict) and audit:
                        rec["first_image_audit"] = {
                            "stopped_reason": audit.get("stopped_reason"),
                            "suspended": audit_rejected,
                            "attempts": len(audit.get("candidates") or []),
                            "selected": str(audit.get("published") or ""),
                        }
                    if audit_rejected:
                        rec["pipeline_error"] = (
                            f"首图审计未通过（{len(audit.get('candidates') or [])} 张候选），需要人工复核："
                            f"{os.path.basename(str(audit.get('published') or ''))}")
                    elif audit_unfinished:
                        rec["pipeline_warning"] = (
                            "首图审计未完成（"
                            + AUDIT_REASON_LABELS.get(str(audit.get("stopped_reason")), "未知原因")
                            + "）；产物已交付，未按失败处理。")
                if not self._finalize_task_pipeline(task_hash_of_thread, final_products=saved_files):
                    self.log_msg("⏳ 生图完成，但管线还没收尾（后处理/线程退出中）：队列保持「进行中」，全部跑完才标记完成。")
        else:
            status = getattr(thread, "last_status", "unknown")
            if status == "cancelled":
                self.log_msg(f"🛑 {prompt_type} 生图已取消。", prefix=thread_prefix)
            else:
                self.log_msg(f"⚠️ 未能生成 {prompt_type} 图片，请检查上方日志，或查看日志文件夹（log）的记录。", prefix=thread_prefix)
            # 没有产物的生图线程一旦退出，队列就不能再等产物了：
            # `_on_image_thread_stopped` 收到这条标记后会把记录标红失败，而不是永远「等待最终产物」
            task_hash_of_thread = str(getattr(thread, "meta_task_hash", "") or "").strip()
            if task_hash_of_thread:
                from utils.generation_checkpoint import STAGE_LABELS
                stage = getattr(thread, "failed_stage", "")
                reason = "生图已取消" if status == "cancelled" else (
                    "工序失败：" + STAGE_LABELS.get(stage, stage) if stage else "生图失败（无产物）")
                checkpoint_data = getattr(getattr(thread, "checkpoint", None), "data", {})
                detail = getattr(thread, "last_error", "") or (
                    str(checkpoint_data.get("error") or "") if isinstance(checkpoint_data, dict) else "")
                if detail:
                    reason += "\n" + detail
                for _tid in self._history_task_ids_for_hash(task_hash_of_thread):
                    rec = self._analysis_history.get(_tid)
                    if rec is not None:
                        rec["pipeline_error"] = reason
        auto_group_id = getattr(thread, "meta_auto_group_id", None)
        if is_auto and auto_group_id:
            group = self._auto_gen_groups.get(auto_group_id)
            if group:
                group["finished"] += 1
                if group["finished"] >= group["expected"] and group["expected"] > 0:
                    should_notify = not group.get("cancelled", False)
                    self._auto_gen_groups.pop(auto_group_id, None)
                    if should_notify:
                        self._send_system_notification("单图分析与自动生图完成", "分析与自动生图任务已全部完成。")

    def _sync_file_times_to_source(self, filepath, source_path):
        """将目标文件的修改时间（mtime/atime）同步到与源文件一致。"""
        try:
            if not os.path.exists(filepath) or not os.path.exists(source_path):
                return
            src_stat = os.stat(source_path)
            os.utime(filepath, (src_stat.st_atime, src_stat.st_mtime))
        except Exception:
            pass  # 静默失败，不影响主流程

    def _sync_analysis_mtimes(self, thread, saved_files):
        """将分析文件（json、两个txt）的修改时间同步到与生成的第一张图片一致"""
        analysis_json_path = getattr(thread, "meta_analysis_json_path", None)
        if not analysis_json_path:
            self.log_msg("⏭ 同步 mtime 跳过：未关联分析 JSON 路径（meta_analysis_json_path 为空）")
            return
        if not saved_files:
            self.log_msg("⏭ 同步 mtime 跳过：saved_files 为空，无生成图片")
            return

        first_img = saved_files[0]
        self.log_msg("🕐 开始同步分析文件 mtime，基准图片: %s" % os.path.basename(first_img))
        try:
            if not os.path.exists(first_img):
                self.log_msg("⚠️ 同步 mtime 跳过：图片文件不存在 %s" % first_img)
                return
            if not os.path.exists(analysis_json_path):
                self.log_msg("⚠️ 同步 mtime 跳过：分析 JSON 文件不存在 %s" % analysis_json_path)
                return

            img_mtime = os.stat(first_img).st_mtime
            img_mtime_str = datetime.datetime.fromtimestamp(img_mtime).strftime("%H:%M:%S")
            self.log_msg("  基准图片 mtime: %s" % img_mtime_str)

            synced = 0
            for fpath, label in ((analysis_json_path, "JSON"),
                                  (analysis_json_path.rsplit(".json", 1)[0] + "-prompts.txt", "优化提示词"),
                                  (analysis_json_path.rsplit(".json", 1)[0] + "-original-prompts.txt", "原始提示词")):
                if os.path.exists(fpath):
                    old_mtime = os.stat(fpath).st_mtime
                    old_str = datetime.datetime.fromtimestamp(old_mtime).strftime("%H:%M:%S")
                    os.utime(fpath, (os.stat(fpath).st_atime, img_mtime))
                    synced += 1
                    self.log_msg("  ✓ %s : %s → %s  (%s)" % (label, old_str, img_mtime_str, os.path.basename(fpath)))
                else:
                    self.log_msg("  ✗ %s 文件不存在，跳过 (%s)" % (label, fpath))

            self.log_msg("🕐 同步完成: %d/3 个文件已同步 mtime" % synced)
        except Exception as e:
            self.log_msg("⚠️ 同步分析文件 mtime 失败: %s" % e)

    def _start_jpg_postprocess(self, saved_files, prompt_type, task_hash=""):
        if not self.enable_jpg_upscale_cb.isChecked():
            return
        jpg_files = [str(path) for path in (saved_files or []) if str(path).lower().endswith((".jpg", ".jpeg"))]
        if not jpg_files:
            return
        options = self._collect_upscale_options()
        if not options.get("model_name"):
            self.log_msg("⚠️ 已启用 JPG 自动处理，但未选择 upscaler 模型，已跳过。")
            return
        thread = JpgAutoUpscaleThread(
            image_paths=jpg_files,
            options=options,
            task_name=f"单图{prompt_type}后处理",
        )
        thread.meta_thread_no = self._next_thread_no("_post_thread_seq")
        thread.meta_task_hash = str(task_hash or getattr(self, "_last_gen_task_hash", "") or "")
        self._active_post_threads.append(thread)
        self._mark_pipeline_busy()
        thread.log_signal.connect(
            lambda text, t=thread: self.log_msg(
                text,
                prefix=self._build_thread_prefix("后处理线程", getattr(t, "meta_thread_no", "?"))
            )
        )
        thread.finish_signal.connect(lambda results, t=thread: self._on_postprocess_finished(t, results))
        thread.finished.connect(lambda t=thread: self._cleanup_post_thread(t))
        thread.start()

    def _on_postprocess_finished(self, thread, results):
        success = 0
        webp_count = 0
        for item in results or []:
            if item.get("fixed_png_path") and not item.get("error"):
                success += 1
            if item.get("webp_path"):
                webp_count += 1
        if success > 0:
            self.log_msg(
                f"✅ JPG 自动处理完成，新增 fixed.png: {success} 张，WebP: {webp_count} 张",
                prefix=self._build_thread_prefix("后处理线程", getattr(thread, "meta_thread_no", "?"))
            )

    def _cleanup_post_thread(self, thread):
        task_hash = str(getattr(thread, "meta_task_hash", "") or "").strip()
        if thread in self._active_post_threads:
            self._active_post_threads.remove(thread)
        self._mark_pipeline_idle_if_done()
        if task_hash:
            self._finalize_task_pipeline(task_hash)
        self._refresh_queue_summary()               # 实时「进行中」计数：线程退出即收紧

    # ==================== 目录批量选择 ====================

    def _open_directory_batch_selector(self):
        """打开目录批量选择对话框，用户确认后将图片加入分析队列。"""
        self._commit_outfit_style_text(self.outfit_style_combo.currentText(), add_to_history=True)

        # 预检查：缺少的 prompt 文件
        enable_outfit_check = self.enable_outfit_check_cb.isChecked()
        enable_remove_photo_style = self.remove_photo_style_cb.isChecked()
        enable_recompute_pixiv_tags = enable_outfit_check or enable_remove_photo_style
        missing_prompt_files = get_single_analyzer_missing_prompt_files(
            enable_refine=True,
            enable_outfit_check=enable_outfit_check,
            enable_remove_photo_style=enable_remove_photo_style,
            enable_recompute_pixiv_tags=enable_recompute_pixiv_tags,
        )
        if missing_prompt_files:
            missing_text = "\n".join(missing_prompt_files)
            QMessageBox.warning(self, "缺少 Prompt 文件", f"以下 Prompt 文件不存在，请补齐后再执行：\n{missing_text}")
            self.log_msg(f"❌ 缺少 Prompt 文件，已中止批量分析：\n{missing_text}")
            return

        base_url, api_key, model_name = self.get_text_config(self.use_nsfw_cb.isChecked())
        if not api_key or not model_name:
            QMessageBox.warning(self, "缺少配置", "文本分析 API Key 和 模型名称不能为空！")
            return

        dialog = DirectoryBatchSelectorDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        image_paths = dialog.get_selected_paths()
        if not image_paths:
            return

        # Record selected images to analyzed history so they can be excluded in future scans.
        from modules.image_analysis.dir_batch_selector import add_to_analyzed_history
        add_to_analyzed_history(image_paths)

        self._submit_batch_images(image_paths)

    def _submit_batch_images(self, image_paths):
        """将一批图片逐个提交到分析队列。"""
        self.log_msg("\n" + ("=" * 72))
        self.log_msg(f"📁 目录批量选择：共 {len(image_paths)} 张图片，开始逐个提交分析...")

        submitted_count = 0
        for filepath in image_paths:
            if not os.path.isfile(filepath):
                self.log_msg(f"  ⚠️ 跳过（文件不存在）: {filepath}")
                continue

            self.image_source = filepath
            self.show_preview(filepath)

            thread = self._launch_analysis_task(
                _clone_image_source(filepath),
                header_note=f"--- [批量 #{submitted_count + 1}/{len(image_paths)}] {os.path.basename(filepath)} ---",
            )
            if thread is None:
                self.log_msg("  ⚠️ 批量提交中止（配置或 prompt 文件校验未通过）。")
                break
            submitted_count += 1

        self.log_msg("\n" + ("=" * 72))
        self.log_msg(f"📁 目录批量选择：已提交 {submitted_count}/{len(image_paths)} 张图片进入分析队列。")
