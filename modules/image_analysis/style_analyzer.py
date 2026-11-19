from pathlib import Path
import os
import json
import random
import datetime
import hashlib
import copy
from PIL import Image
from openai import OpenAI
from utils.task_runtime import append_log_line, set_task_status
from utils.prompt_loader import read_prompt_file, find_missing_prompt_files
from utils.image_encoding import compress_and_encode_image
from modules.others.api_backend import (generate_image_aigc2d, generate_image_aigc2d_gpt,
                                        get_api_config)

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QTextEdit, QListWidget, QListWidgetItem, QFileDialog,
                             QMessageBox, QLabel, QAbstractItemView, QSpinBox, QGroupBox,
                             QFormLayout, QCheckBox, QLineEdit, QTabWidget,
                             QTableWidget, QTableWidgetItem, QInputDialog, QScrollArea,
                             QDialog, QDialogButtonBox, QComboBox)
from modules.image_analysis.style_deep_comparison import create_worker, METRICS, LIMITS
from modules.image_analysis.style_comparison import (StyleComparisonWorker, FORMULA,
    DIMENSIONS, DIMENSION_LABELS, LEGACY_DIMENSIONS, candidates_from_state,
    comparison_inputs, import_style_candidate, resume_seed)
from modules.image_analysis.style_dataset import load_manifest, materialize_dataset
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QIcon, QPixmap


STYLE_ITER_COMMON_PROMPT_FILE = "style-iter-common.md"
STYLE_ITER_RECONCILE_PROMPT_FILE = "style-iter-reconcile.md"
STYLE_ITER_REFINE_PROMPT_FILE = "style-iter-refine.md"
# 项目根目录：用于把「本地指标报告」放到独立子进程里生成（QThread 里先加载 PyQt 再加载 torch 会踩
# WinError 1114，深度指标必须走子进程 —— 与 style_deep_comparison.create_worker 同一约束）。
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STYLE_ITER_FINAL_REVIEW_PROMPT_FILE = "style-iter-final-review.md"
STYLE_ITER_LOCAL_EXTRACT_PROMPT_FILE = "style-iter-local-extract.md"
STYLE_ITER_LOCAL_MERGE_PROMPT_FILE = "style-iter-local-merge.md"
STYLE_ITER_VARIANTS_PROMPT_FILE = "style-iter-variants.md"


def last_completed_round(state):
    return max((int(it["round"]) for it in (state or {}).get("iterations", [])
                if type(it.get("round")) in (int, float)), default=0)


def preserve_previous_final(state):
    """完整续训保留旧终审测试，使用独立 stage 避免被新 final 覆盖。"""
    state = copy.deepcopy(state or {})
    previous = state.get("final_test_images") or {}
    if any(previous.get("generated_files", {}).values()):
        records = state.setdefault("test_images", {})
        base = f"final_baseline_round_{last_completed_round(state)}"
        stage, suffix = base, 1
        while stage in records:
            if records[stage] == previous:
                return state
            suffix += 1
            stage = f"{base}_{suffix}"
        records[stage] = copy.deepcopy(previous)
        state.setdefault("baseline_final_stages", []).append(stage)
    return state


def new_style_run_directory(prefix, source_path=""):
    if source_path:
        parent = os.path.dirname(os.path.abspath(source_path))
        label = "resume-"
    else:
        parent = os.path.join("data", datetime.datetime.now().strftime("%Y%m%d"), "style-extraction", prefix)
        label = "run-"
    return os.path.abspath(os.path.join(parent, label + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")))


def _reference_aspect_ratio(path):
    """把测试画风图比例吸附到 Gemini/GPT-image 共同支持的档位。"""
    ratios = {
        "1:1": 1.0, "2:3": 2.0 / 3.0, "3:2": 3.0 / 2.0,
        "3:4": 3.0 / 4.0, "4:3": 4.0 / 3.0,
        "4:5": 4.0 / 5.0, "5:4": 5.0 / 4.0,
        "9:16": 9.0 / 16.0, "16:9": 16.0 / 9.0,
    }
    try:
        with Image.open(path) as image:
            actual = image.width / image.height
        return min(ratios, key=lambda key: abs(ratios[key] - actual))
    except Exception:
        return "1:1"


def get_style_analyzer_missing_prompt_files():
    return find_missing_prompt_files([
        STYLE_ITER_COMMON_PROMPT_FILE,
        STYLE_ITER_RECONCILE_PROMPT_FILE,
        STYLE_ITER_REFINE_PROMPT_FILE,
        STYLE_ITER_FINAL_REVIEW_PROMPT_FILE,
        STYLE_ITER_LOCAL_EXTRACT_PROMPT_FILE,
        STYLE_ITER_LOCAL_MERGE_PROMPT_FILE,
        STYLE_ITER_VARIANTS_PROMPT_FILE,
    ])


def format_style_prompt_package(master_prompt, variants):
    """把最终多用途 prompt 包格式化给 GUI；JSON 中仍保留结构化字段。"""
    data = variants if isinstance(variants, dict) else {}
    sections = [("MASTER / 完整画风分析", str(master_prompt or "").strip())]
    labels = (
        ("GEMINI FULL / Gemini 生图", "gemini_full_prompt"),
        ("GPT-IMAGE SHORT / GPT 短版", "gpt_image_prompt"),
    )
    for title, key in labels:
        value = str(data.get(key) or "").strip()
        if value:
            sections.append((title, value))
    for title, key in (("OPTIONAL MOTIFS / 可选装饰母题", "optional_motifs"),
                       ("GEMINI REPAINT / 重绘条款", "gemini_repaint_clauses"),
                       ("FACE + HAIR / 五官头发条款", "face_hair_clauses"),
                       ("NEGATIVE RULES / 负面规则", "negative_rules")):
        raw_values = data.get(key) or []
        if isinstance(raw_values, str):
            raw_values = [raw_values]
        values = [str(v).strip() for v in raw_values if str(v).strip()]
        if values:
            sections.append((title, "- " + "\n- ".join(values)))
    profiles = data.get("usage_profiles") or {}
    if isinstance(profiles, dict) and profiles:
        sections.append(("USAGE PROFILES / 使用场合",
                         "\n".join(f"{k}: {v}" for k, v in profiles.items() if str(v).strip())))
    evidence = data.get("evidence_summary") or {}
    if isinstance(evidence, dict) and evidence:
        lines = []
        for key, values in evidence.items():
            clean = [str(v).strip() for v in (values or []) if str(v).strip()]
            if clean:
                lines.append(f"{key}:\n- " + "\n- ".join(clean))
        if lines:
            sections.append(("EVIDENCE / 证据与可变项", "\n".join(lines)))
    return "\n\n".join(f"=== {title} ===\n{text}" for title, text in sections if text)


def normalize_style_prompt_package(package, master_prompt):
    """校验模型返回并附加可直接写入画风配置的字段映射。"""
    data = dict(package) if isinstance(package, dict) else {}

    def string_list(key, minimum=0, maximum=None):
        value = data.get(key) or []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            value = []
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        if maximum is not None:
            cleaned = cleaned[:maximum]
        data[key] = cleaned
        return cleaned if len(cleaned) >= minimum else []

    gemini_full = str(data.get("gemini_full_prompt") or "").strip() or str(master_prompt or "").strip()
    data["gemini_full_prompt"] = gemini_full
    repaint_clauses = string_list("gemini_repaint_clauses", maximum=12)
    face_hair_clauses = string_list("face_hair_clauses", maximum=8)
    optional_motifs = string_list("optional_motifs", maximum=4)
    string_list("negative_rules", maximum=20)
    if not isinstance(data.get("usage_profiles"), dict):
        data["usage_profiles"] = {}
    if not isinstance(data.get("evidence_summary"), dict):
        data["evidence_summary"] = {}

    from utils.style_gpt import repair_prompt_gpt_lenient, validate_prompt_gpt
    gpt_prompt = repair_prompt_gpt_lenient(str(data.get("gpt_image_prompt") or ""))
    ok, errors = validate_prompt_gpt(gpt_prompt)
    data["gpt_image_prompt"] = gpt_prompt
    data["gpt_image_prompt_valid"] = bool(ok)
    data["gpt_image_prompt_errors"] = list(errors)
    data["master_prompt"] = str(master_prompt or "").strip()

    # 这是提取结果到 app 画风配置的明确映射。无效的 GPT 短版不写入，避免后续链路误用。
    # face_hair_clauses stays in the analysis package for manual review. Runtime
    # config exposes only the separately reviewed boolean face_hair_refine switch;
    # do not make a freshly extracted package opt into an extra paid pass.
    style_entry = {
        "prompt": gemini_full,
        "prompt_gpt": gpt_prompt if ok else "",
        "repaint_clauses": repaint_clauses,
        "enabled": True,
    }
    if optional_motifs:
        style_entry["motif_clauses"] = optional_motifs
        style_entry["motif_enabled"] = True
    data["style_entry"] = style_entry
    return data


def format_style_test_results(record):
    """最终提示词旁显示实际测试结果，避免把未出图的版本当成已验证。"""
    labels = {"gemini_direct": "Gemini 直出", "gpt_first_pass": "GPT 首图",
              "gpt_repainted": "GPT→Gemini 重绘"}
    statuses = {"success": "成功（出图状态）", "partial": "部分成功（出图状态）", "failed": "失败",
                "not_run": "未测试", "running": "进行中"}
    lines = ["=== FINAL VERSION TEST / 终审版本测试 ===",
             statuses.get(record.get("status"), "未测试")]
    if record.get("status") in ("success", "partial"):
        lines.append("已出图不代表画风贴合或主体保持通过，需另行比较实际产物。")
    for channel, label in labels.items():
        files = (record.get("generated_files") or {}).get(channel) or []
        detail = (record.get("channel_status") or {}).get(channel) or {}
        lines.append(f"{label}: {statuses.get(detail.get('status'), '未记录状态')}，{len(files)} 张")
        lines.extend(str(path) for path in files)
        if detail.get("error"):
            lines.append(str(detail["error"]))
    return "\n".join(lines)


class StyleIterCancelledError(Exception):
    pass


def _crop_image_regions(image_path, output_dir, crop_count=4):
    """从图片中按比例裁剪多个区域，返回裁剪后的文件路径列表。"""
    crops = []
    try:
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        w, h = img.size

        # Define proportional crop regions for anime character art
        # All regions are horizontally centered with vertical slicing
        regions = [
            # (name, left_ratio, top_ratio, right_ratio, bottom_ratio)
            ("head_hair",    0.15, 0.00, 0.85, 0.42),   # Head & hair region
            ("face_closeup", 0.25, 0.08, 0.75, 0.38),   # Face close-up (tighter)
            ("upper_body",   0.10, 0.28, 0.90, 0.65),   # Upper body / torso
            ("lower_body",   0.10, 0.55, 0.90, 1.00),   # Lower body / legs / skirt
            ("detail_center",0.20, 0.15, 0.80, 0.85),   # Overall detail crop
        ]

        # Only use the requested number of regions
        used_regions = regions[:max(1, min(crop_count, len(regions)))]

        base_name = os.path.splitext(os.path.basename(image_path))[0]
        # Sanitize base name for file system
        safe_base = "".join(c for c in base_name if c.isalnum() or c in "._- ").strip() or "crop"
        # 不同目录允许存在同名参考图；路径哈希防止它们在同一次局部分析里互相覆盖。
        source_hash = hashlib.sha1(os.path.abspath(image_path).encode("utf-8")).hexdigest()[:8]

        for region_name, l, t, r, b in used_regions:
            left = int(w * l)
            top = int(h * t)
            right = int(w * r)
            bottom = int(h * b)

            # Ensure valid crop dimensions
            if right <= left or bottom <= top:
                continue

            crop_img = img.crop((left, top, right, bottom))

            # Save to output directory
            crop_filename = f"{safe_base}_{source_hash}_{region_name}.jpg"
            crop_path = os.path.join(output_dir, crop_filename)
            crop_img.save(crop_path, "JPEG", quality=95)
            crops.append(crop_path)

    except Exception as e:
        print(f"裁剪图片区域时出错 {image_path}: {e}")

    return crops


class StyleIterativeWorkerThread(QThread):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(str)
    save_signal = pyqtSignal(str, str)
    finish_signal = pyqtSignal(str, str, str)

    def __init__(self, image_paths, api_key, base_url, model_name,
                 total_rounds=3, images_per_round=2,
                 existing_state=None, output_dir="", timeout_seconds=120,
                 enable_test_gen=False, test_prompt="",
                 img_api_type="", img_instructions="", img_aspect_ratio="auto",
                 img_model_name="", file_prefix="", seed_prompts="", test_style_ref_path="",
                 dataset_selection=None, repaint_reference_mode="none"):
        super().__init__()
        self.image_paths = list(image_paths)
        self.dataset_selection = dataset_selection
        self.repaint_reference_mode = "style" if repaint_reference_mode == "style" else "none"
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name
        self.total_rounds = int(total_rounds)
        self.images_per_round = int(images_per_round)
        self.existing_state = existing_state
        self.output_dir = str(output_dir or "").strip()
        self.timeout_seconds = int(timeout_seconds)
        self._cancel_requested = False
        # Test generation params
        self.enable_test_gen = bool(enable_test_gen)
        self.test_prompt = str(test_prompt or "").strip()
        self.img_api_type = str(img_api_type or "").strip()
        self.img_model_name = str(img_model_name or "").strip()
        self.img_instructions = str(img_instructions or "").strip()
        self.img_aspect_ratio = str(img_aspect_ratio or "1:1").strip() or "1:1"
        self.file_prefix = str(file_prefix).strip()
        self.seed_prompts = str(seed_prompts or "").strip()
        self.test_style_ref_path = str(test_style_ref_path or "").strip()
        # 每轮/终审出图后自动产出一份本地对比报告（参考图对照 + 泛化对照 + 推荐 prompt 组合）。
        # 纯本地指标计算，不联网、不产生费用；关掉它不会影响提取结果。
        self.per_round_report = True
        # 图片编码缓存：同一张图在一次任务中通常会被多个阶段重复编码，
        # 缓存避免重复的 CPU 压缩与 base64 开销。
        self._image_cache = {}

    def request_cancel(self):
        self._cancel_requested = True
        self.requestInterruption()

    def _check_cancel(self):
        if self._cancel_requested or self.isInterruptionRequested():
            raise StyleIterCancelledError()

    def _encode_image(self, path, max_dim=2048, quality=90):
        """带缓存的图片编码，返回 (mime_type, base64_string)。"""
        key = (path, max_dim, quality)
        if key in self._image_cache:
            return self._image_cache[key]
        mime_type, base64_image = compress_and_encode_image(
            path, max_dim=max_dim, quality=quality
        )
        self._image_cache[key] = (mime_type, base64_image)
        return mime_type, base64_image

    def _pick_image_detail(self, image_count):
        """单次请求内图片较多时降级 detail，避免 `high` 的 token 成倍放大。

        分析阶段对少量图片保持 high 以保留面部等细节保真度；
        大量图片（尤其是最终综合审查、本地批次）改用 auto 由模型决定。
        """
        return "auto" if image_count > 3 else "high"

    def _truncate_text(self, text, limit=800):
        """截断过长的文本，用于迭代历史瘦身，避免上下文被前文的完整 prompt 撑爆。"""
        text = str(text or "").strip()
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + f"\n...(truncated, {len(text)} chars total)"

    def _build_state(self, step_count, iterations, previous=None):
        previous = previous if isinstance(previous, dict) else {}
        state = {
            "version": "2.0",
            "created_at": previous.get("created_at") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": {
                "image_count": len(self.image_paths),
                "images": [os.path.abspath(p) for p in self.image_paths],
            },
            "parameters": {
                "total_rounds": self.total_rounds,
                "images_per_round": self.images_per_round,
                "repaint_reference_mode": self.repaint_reference_mode,
            },
            "iterations": iterations,
            "final_art_style_prompts": "",
            "file_prefix": self.file_prefix,
        }
        # 状态会在每一步重建；必须保留非迭代产物，否则下一轮会抹掉测试图和提示词包。
        for key in ("test_images", "prompt_variants", "final_test_images", "resume_origin", "baseline_final_stages"):
            if key in previous:
                state[key] = previous[key]
        if self.dataset_selection:
            state["dataset_selection"] = self.dataset_selection
        elif previous.get("dataset_selection"):
            state["dataset_selection"] = previous["dataset_selection"]
        state["analysis_warnings"] = [{"step": it.get("step"), "round": it.get("round"),
            "type": it.get("type"), "confidence": it["confidence"], "reason": "分析自报置信度低于 0.8，请结合测试图复核"}
            for it in iterations if type(it.get("confidence")) in (int, float) and it["confidence"] < 0.8]
        return state

    def _save_state(self, state, output_path=None):
        state["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if output_path is None:
            output_path = os.path.join(self.output_dir, "style_iter_result.json")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        return output_path

    def _build_iteration_history_text(self, iterations):
        if not iterations:
            return "No prior iterations."
        lines = []
        for it in iterations:
            it_type = it.get("type", "unknown")
            it_round = it.get("round", "?")
            step = it.get("step", "?")
            # 迭代历史只传递「发生了什么 + 为什么」的差量摘要，
            # 不再重复倒入每一步的完整 prompts 全文（那会让上下文/成本随步数线性膨胀）。
            if it_type == "commonality_extraction":
                mode_label = "Reconcile" if it.get("mode") == "reconcile" else "Extract"
                lines.append(f"[Step {step}] {mode_label} (Round {it_round}): {self._truncate_text(it.get('art_style_prompts', ''), 4000)}")
            elif it_type == "imported_prompts":
                lines.append(f"[Step {step}] Seed Prompts: {self._truncate_text(it.get('art_style_prompts', ''), 4000)}")
            elif it_type == "refinement_check":
                lines.append(f"[Step {step}] Refine Check (Round {it_round}, Check {it.get('check_index', '?')}, confidence {it.get('confidence', '?')})")
                lines.append(f"  Image: {os.path.basename(it.get('image', ''))}")
                lines.append(f"  Differences: {self._truncate_text(it.get('differences_analysis', ''), 800)}")
            elif it_type == "final_review":
                lines.append(f"[Step {step}] Final Review (Round {it_round}, confidence {it.get('confidence', '?')})")
                lines.append(f"  Review Analysis: {self._truncate_text(it.get('final_review_analysis', ''), 800)}")
            elif it_type == "local_extract":
                lines.append(f"[Step {step}] Local Refine Extract (Batch {it.get('batch_index', '?')}, Crop types: {self._truncate_text(it.get('crop_types_analyzed', ''), 200)}, confidence {it.get('confidence', '?')})")
                lines.append(f"  Findings: {self._truncate_text(it.get('localized_style_findings', ''), 800)}")
            elif it_type == "local_merge":
                lines.append(f"[Step {step}] Local Refine Merge (confidence {it.get('confidence', '?')})")
                lines.append(f"  Merge Analysis: {self._truncate_text(it.get('merge_analysis', ''), 800)}")
        return "\n".join(lines)

    def _get_current_prompts(self, iterations):
        # 注意：local_extract 记录并不修改 prompts（它只产出局部发现，
        # 真正改动 prompts 的是紧随其后的 local_merge）。因此这里刻意不处理
        # local_extract，让循环自然 fall-through 到上一条真实 prompts（常见为
        # local_merge / refinement_check / commonality_extraction）。
        for it in reversed(iterations):
            if it.get("type") == "final_review":
                return it.get("prompts_after", "")
            if it.get("type") == "local_merge":
                return it.get("prompts_after", "")
            if it.get("type") == "refinement_check":
                return it.get("prompts_after", "")
            if it.get("type") == "commonality_extraction":
                return it.get("art_style_prompts", "")
            if it.get("type") in ("imported_prompts", "selected_version_seed"):
                return it.get("art_style_prompts", "")
        return ""

    def _assemble_test_generation_requests(self, variants, style_ref, aspect_ratio, motif_prompt,
                                           model_overrides=None):
        """把三路测试**要发出去的东西**组装出来（唯一组装点，不发送任何请求）。

        第四轮 P0.3 的教训：预检与实际发送必须共用同一段组装代码，否则「dry-run 对了」不能
        证明真正发出去的文字和图片是对的。跨字段合并验证（无联网预检）就是靠调用这个方法
        拿到「实际生效提示词 / 输入图顺序 / 参数」，而不是自己另拼一份。

        `model_overrides` 只给无头/验证链路用：节点没配模型时（或要做跨模型对照时）显式指定，
        值记进请求审计；界面链路不传它，行为与以前完全一致。
        """
        from utils.analysis_gen import build_gpt_image_request
        from utils.post_process import default_pipeline
        from utils.styles import compose_style_prompt
        from utils.style_gpt import resolve_style_clauses

        overrides = dict(model_overrides or {})
        assembled = {
            "gemini_direct": {},
            "gpt_first_pass": {},
            "gpt_repaint": {"steps": {}, "style_ref_path": style_ref, "style_clauses": []},
            "errors": {},
        }
        # Gemini 那一段单独收口：它失败（例如节点没配模型）不能阻止 GPT 那一路的组装，
        # 预检也要能把「哪一路为什么没组装出来」如实报出来。
        try:
            gemini_cfg = get_api_config(api_type="aigc2d")
            gemini_model = str(overrides.get("gemini_model") or gemini_cfg.get("model") or "").strip()
            if not gemini_model:
                raise RuntimeError("aigc2d 节点未配置 Gemini 图片模型")
            gemini_style = "\n\n".join(v for v in (
                variants.get("gemini_full_prompt") or "", motif_prompt) if v)
            gemini_prompt = compose_style_prompt(
                gemini_style,
                self.test_prompt, style_ref_attached=bool(style_ref), content_image_count=0)
            assembled["gemini_direct"] = {
                "prompt": gemini_prompt, "image_paths": [style_ref] if style_ref else [],
                "model": gemini_model, "aspect_ratio": aspect_ratio, "resolution": "2K",
                "api_type": "aigc2d", "face_quality_boost": False,
            }
        except Exception as exc:  # noqa: BLE001 - 记下来交给调用方决定，不吞掉原因
            assembled["gemini_error"] = f"{type(exc).__name__}: {exc}"

        # GPT 那一段单独收口：短版校验失败或节点没配模型时，Gemini 那一路的组装结果仍要返回 ——
        # 否则「不发 GPT 请求」会退化成「连预检都做不出来」，调用方也拿不到失败原因。
        try:
            if not variants.get("gpt_image_prompt_valid"):
                raise ValueError("GPT 短版校验失败，未发送 GPT 生图请求："
                                 + "；".join(variants.get("gpt_image_prompt_errors") or []))
            gpt_prompt = str(variants.get("gpt_image_prompt") or "").strip()
            repaint_clauses = [str(v).strip() for v in
                               (variants.get("gemini_repaint_clauses") or []) if str(v).strip()]
            if not repaint_clauses:
                repaint_clauses, _ = resolve_style_clauses({"prompt_gpt": gpt_prompt})
            generation_clauses = repaint_clauses + ([motif_prompt] if motif_prompt else [])
            request_payload = build_gpt_image_request(
                {}, style_text=gpt_prompt, style_ref_path=style_ref,
                content_text=self.test_prompt, extra_clauses=generation_clauses)
            gpt_cfg = get_api_config(api_type="aigc-2d-gpt")
            gpt_model = str(overrides.get("gpt_model") or gpt_cfg.get("model") or "").strip()
            if not gpt_model:
                raise RuntimeError("aigc-2d-gpt 节点未配置 GPT 图片模型")
            assembled["gpt_first_pass"] = {
                "prompt": request_payload["prompt"], "image_paths": request_payload["image_paths"],
                "model": gpt_model, "aspect_ratio": aspect_ratio, "api_type": "aigc-2d-gpt",
                "mode": "generate", "quality": None, "size": None,
                "content_chars": request_payload.get("content_chars"),
                "style_chars": request_payload.get("style_chars"),
                "clauses": list(generation_clauses),
            }
            steps = default_pipeline()
            steps["repaint"].update({"enabled": True, "reference_mode": self.repaint_reference_mode,
                                     "scope": "full",
                                     "clauses_without_image": self.repaint_reference_mode == "none"})
            assembled["gpt_repaint"] = {"steps": steps, "style_ref_path": style_ref,
                                        "style_clauses": list(repaint_clauses)}
        except Exception as exc:  # noqa: BLE001 - 记下来交给调用方决定，不吞掉原因
            assembled["gpt_error"] = f"{type(exc).__name__}: {exc}"
        return assembled

    def _generate_test_image(self, current_prompts, round_num, output_path, prompt_variants=None,
                             stage="round"):
        """每轮输出三路，重绘参考图是否附带由显式模式决定。"""
        self._check_cancel()
        variants = normalize_style_prompt_package(prompt_variants or {}, current_prompts)
        style_ref = self.test_style_ref_path if os.path.isfile(self.test_style_ref_path) else ""
        if not style_ref:
            style_ref = next((p for p in self.image_paths if os.path.isfile(p)), "")
        aspect_ratio = str(self.img_aspect_ratio or "").strip()
        if not aspect_ratio or aspect_ratio.lower() == "auto":
            aspect_ratio = _reference_aspect_ratio(style_ref)
        test_id = "final" if stage == "final" else f"round-{round_num:02d}"
        test_label = "终审版本" if stage == "final" else f"Round {round_num}"
        round_dir = os.path.join(self.output_dir, "test-generations", test_id)
        os.makedirs(round_dir, exist_ok=True)
        self.log_signal.emit(
            f"[{test_label}] 三路测试：Gemini 直出 + GPT-image-2 首图 + Gemini 重绘（参考模式={self.repaint_reference_mode}）")
        self.log_signal.emit(f"  测试画风参考图: {style_ref or '(无有效参考图)'}")
        self.progress_signal.emit(f"{test_label} — Gemini / GPT / 重绘测试生图中…")
        cancel_check = lambda: self._cancel_requested or self.isInterruptionRequested()
        outputs = {"gemini_direct": [], "gpt_first_pass": [], "gpt_repainted": []}
        self._test_generation_errors = {}
        from utils.styles import motif_prompt_from_clauses
        motif_prompt = motif_prompt_from_clauses(variants.get("optional_motifs") or [])

        gemini_request = {}
        assembled = self._assemble_test_generation_requests(
            variants, style_ref, aspect_ratio, motif_prompt,
            model_overrides=getattr(self, "model_overrides", None))
        try:
            if assembled.get("gemini_error"):
                raise RuntimeError(assembled["gemini_error"])
            gemini_request = assembled["gemini_direct"]
            outputs["gemini_direct"] = generate_image_aigc2d(
                prompt=gemini_request["prompt"], image_paths=gemini_request["image_paths"] or None,
                model=gemini_request["model"], aspect_ratio=aspect_ratio,
                resolution=gemini_request["resolution"], api_type="aigc2d", save_sub_dir=round_dir,
                file_prefix=f"{test_id}-gemini-direct", face_quality_boost=False,
                cancel_check=cancel_check, log_callback=self.log_signal.emit) or []
        except Exception as exc:
            self._test_generation_errors["gemini_direct"] = f"{type(exc).__name__}: {exc}"
            self.log_signal.emit(f"  Gemini 直出失败，继续 GPT 对照: {type(exc).__name__}: {exc}")

        self._check_cancel()
        try:
            if assembled.get("gpt_error"):
                raise ValueError(assembled["gpt_error"])
            from utils.analysis_gen import run_gpt_image_pipeline
            first_payload = assembled["gpt_first_pass"]
            first = generate_image_aigc2d_gpt(
                prompt=first_payload["prompt"], image_paths=first_payload["image_paths"],
                model=first_payload["model"], aspect_ratio=aspect_ratio,
                api_type="aigc-2d-gpt", save_sub_dir=round_dir,
                file_prefix=f"{test_id}-gpt-first", mode="generate",
                cancel_check=cancel_check, log_callback=self.log_signal.emit) or []
            outputs["gpt_first_pass"] = list(first)
            if first:
                repaint = assembled["gpt_repaint"]
                outputs["gpt_repainted"] = run_gpt_image_pipeline(
                    first, repaint["steps"], final_dir=round_dir,
                    work_dir=os.path.join(round_dir, "gpt-repaint-steps"),
                    style_ref_path=repaint["style_ref_path"], style_clauses=repaint["style_clauses"],
                    log_callback=self.log_signal.emit, strict=True) or []
        except Exception as exc:
            failed_channel = "gpt_repainted" if outputs["gpt_first_pass"] else "gpt_first_pass"
            self._test_generation_errors[failed_channel] = f"{type(exc).__name__}: {exc}"
            self.log_signal.emit(f"  GPT 首图/重绘失败，已保留其他通道结果: {type(exc).__name__}: {exc}")

        for channel, files in outputs.items():
            self.log_signal.emit(f"  {channel}: {len(files)} 张")
            for path in files:
                self.log_signal.emit(f"    {path}")
        return outputs

    def _test_image_record(self, current_prompts, variants, outputs, round_num=None,
                           enabled=True):
        channel_status = {}
        errors = getattr(self, "_test_generation_errors", {})
        for channel in ("gemini_direct", "gpt_first_pass", "gpt_repainted"):
            files = outputs.get(channel) or []
            status = "success" if files else "failed"
            error = "" if files else errors.get(channel, "接口未返回图片；此通道未通过测试")
            if not enabled:
                status, error = "not_run", "测试生图已关闭"
            elif channel == "gpt_first_pass" and not files and variants.get("gpt_image_prompt_valid") is False:
                status, error = "not_run", errors.get(channel) or ("GPT 短版校验失败，未发送 GPT 生图请求：" + "；".join(variants.get("gpt_image_prompt_errors") or []))
            elif channel == "gpt_repainted" and not outputs.get("gpt_first_pass"):
                status, error = "not_run", "GPT 首图未成功，无法进行重绘测试"
            channel_status[channel] = {"status": status, "image_count": len(files), "error": error}
        passed = sum(bool(outputs.get(channel)) for channel in channel_status)
        status = "success" if passed == 3 else "partial" if passed else "failed"
        if not enabled:
            status = "not_run"
        record = {
            "prompts_used": current_prompts, "prompt_variants": variants,
            "test_prompt": self.test_prompt,
            "style_reference": self.test_style_ref_path or (
                self.image_paths[0] if self.image_paths else ""),
            "generated_files": outputs, "status": status, "channel_status": channel_status,
            "repaint_reference_mode": self.repaint_reference_mode,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if round_num is not None:
            record["round"] = round_num
        return record

    def _write_round_report(self, state, round_num, label="round"):
        """每轮出图后产出一份自包含对比报告（与画风无关，任何数据集/轮次都能出）。

        - 参考图 = 本次提取用到的**全部**源图（`state["dataset"]["images"]`），
          候选 = 本轮/终审生成的三路图；指标走共享入口 `utils.style_similarity.compare_images`
          （**不复制任何公式**），因此报告里的数字与「双图页 / 多图画风提取的深度指标」同源。
        - 内容：候选×参考八组指标、**泛化对照**（每个候选 × 每一张参考图的中位/最好/最差）、
          参考图墙、**推荐的 prompt 组合**（按 gram 中位排序）。
        - 纯本地计算，不调用任何联网 API；失败只记日志，不影响主流程。
        """
        if not getattr(self, "per_round_report", True):
            return ""
        refs = [p for p in (state.get("dataset", {}).get("images") or []) if os.path.isfile(p)]
        tests = state.get("test_images") or {}
        if label == "final":
            # 终审记录优先；历史 state 里的键名不一致时（旧任务只有 round_*）退到最后一个出图轮次
            record = state.get("final_test_images") or tests.get("final") or (
                tests[sorted(tests)[-1]] if tests else {})
        else:
            record = tests.get(f"round_{round_num}") or {}
        candidates = []
        for channel, files in (record.get("generated_files") or {}).items():
            for index, path in enumerate(files or []):
                if path and os.path.isfile(path):
                    candidates.append({"id": f"{channel}#{index + 1} · {os.path.basename(path)}",
                                       "path": path})
        if not refs or not candidates:
            self.log_signal.emit(f"  （对比报告跳过：参考图 {len(refs)} 张 / 候选 {len(candidates)} 张）")
            return ""
        name = f"comparison-{label}.html" if label == "final" else f"comparison-{label}-{round_num:02d}.html"
        target = os.path.join(self.output_dir, name)
        self.log_signal.emit(
            f"  📊 生成对比报告：{len(candidates)} 候选 × {len(refs)} 参考图（本地指标，不发 API）…")
        try:
            from utils.generation_report import build_payload, write_report
            payload = build_payload(
                refs, candidates,
                meta={"画风": self.file_prefix or "style", "轮次": label,
                      "参考图数": len(refs), "候选数": len(candidates),
                      "状态": record.get("status", "未记录"),
                      "重绘参考模式": record.get("repaint_reference_mode", "未记录"),
                      "指标口径": "style-similarity/2（整图八组，与双图页同源）"})
            path = write_report(payload, target)
            self.log_signal.emit(f"  📊 已写出 {name}")
            return path
        except Exception as exc:  # noqa: BLE001 —— 报告失败不能影响提取主流程
            # GUI 进程里 PyQt 先于 torch 加载会让 c10.dll 初始化失败（WinError 1114），
            # 这是项目已知约束：深度指标必须走独立子进程（与 style_deep_comparison 一致）。
            self.log_signal.emit(
                f"  ⚠️ 进程内计算失败（{type(exc).__name__}），改用独立子进程重算…")
        try:
            import subprocess
            import sys as _sys
            python = _sys.executable
            if os.path.basename(python).lower() == "pythonw.exe":
                python = os.path.join(os.path.dirname(python), "python.exe")
            arguments = [python, "-u", os.path.join(BASE_DIR, "tools", "make_generation_report.py"),
                         "--references"] + refs + ["--images"] + [c["path"] for c in candidates] + \
                        ["--out", target, "--device", "auto-cpu"]
            result = subprocess.run(arguments, cwd=BASE_DIR, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=3600,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            if os.path.isfile(target):
                self.log_signal.emit(f"  📊 已写出 {name}（子进程）")
                return target
            self.log_signal.emit(f"  ⚠️ 子进程报告失败：{(result.stderr or result.stdout or '')[-300:]}")
        except Exception as exc:  # noqa: BLE001
            self.log_signal.emit(f"  ⚠️ 对比报告生成失败（不影响提取）：{type(exc).__name__}: {exc}")
        return ""

    def _step_commonality_extraction(self, client, iterations, current_round, current_prompts):
        self._check_cancel()
        current_prompts = str(current_prompts or "").strip()

        # 折中方案：没有可用基线时（全新数据集第 1 轮）才做"从零提取"；
        # 已有基线时（导入的种子 prompts 第 1 轮、以及所有后续轮次），改为
        # "对账式精修"——在继承的基线上对照全部图保持/补充/删除，贴近 LoRA 的增量继承。
        has_base = bool(current_prompts)
        if has_base:
            mode = "reconcile"
            prompt_file = STYLE_ITER_RECONCILE_PROMPT_FILE
            self.log_signal.emit(f"[Round {current_round}] Phase 1: 在对账基线上对照全部参考图精修画风 prompts...")
            self.progress_signal.emit(f"Round {current_round}/{getattr(self, 'end_round', self.total_rounds)} — 对账精修中…")
        else:
            mode = "extract"
            prompt_file = STYLE_ITER_COMMON_PROMPT_FILE
            self.log_signal.emit(f"[Round {current_round}] Phase 1: 提取图片共性，生成艺术风格 prompts...")
            self.progress_signal.emit(f"Round {current_round}/{getattr(self, 'end_round', self.total_rounds)} — 共性提取中…")

        prompt_text = read_prompt_file(prompt_file).strip()

        if has_base:
            # 附加继承的当前基线 + 精简的历史，给到 LLM 作对账依据
            context_text = (
                "\n\n=== CURRENT ART STYLE PROMPTS (AUTHORITATIVE BASE TO RECONCILE) ===\n"
                f"{current_prompts}\n\n"
            )
            if iterations:
                history_text = self._build_iteration_history_text(iterations)
                if history_text and history_text != "No prior iterations.":
                    context_text += (
                        "=== ITERATION HISTORY (WHAT CHANGED & WHY, AS REGRESSION GUARD) ===\n"
                        f"{history_text}\n\n"
                    )
            prompt_text += context_text + (
                "Now reconcile the base prompts above against ALL reference images below: "
                "keep every statement that is still true, add any missing style dimensions you now see, "
                "remove or soften anything the majority contradict, and preserve the opening directive "
                "and structure of the base prompts. Output the full revised prompt."
            )

        content_list = [{"type": "text", "text": prompt_text}]

        image_detail = self._pick_image_detail(len(self.image_paths))
        for index, path in enumerate(self.image_paths, start=1):
            self._check_cancel()
            self.log_signal.emit(f"  [{index}/{len(self.image_paths)}] 编码图片: {os.path.basename(path)}")
            mime_type, base64_image = self._encode_image(path)
            if base64_image:
                content_list.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{base64_image}",
                        "detail": image_detail
                    }
                })

        self._check_cancel()
        self.log_signal.emit("  正在向 LLM 发送请求，请耐心等待...")

        response = client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": content_list}],
            temperature=0.7,
            max_completion_tokens=4096,
            timeout=self.timeout_seconds,
        )
        self._check_cancel()

        art_style_prompts = response.choices[0].message.content.strip()
        self.log_signal.emit(f"  Phase 1 完成（{mode}）。")

        iteration_record = {
            "step": len(iterations) + 1,
            "type": "commonality_extraction",
            "mode": mode,
            "round": current_round,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "art_style_prompts": art_style_prompts,
            "model_used": self.model_name,
        }
        iterations.append(iteration_record)
        return iterations, art_style_prompts

    def _step_refinement_check(self, client, iterations, current_round, check_index, image_path, current_prompts):
        self._check_cancel()
        basename = os.path.basename(image_path)
        self.log_signal.emit(f"[Round {current_round}] Phase 2 [{check_index}/{self.images_per_round}]: 检查图片 \"{basename}\"...")
        self.progress_signal.emit(f"Round {current_round}/{getattr(self, 'end_round', self.total_rounds)} — 图片检查 {check_index}/{self.images_per_round}")

        history_text = self._build_iteration_history_text(iterations)

        refine_prompt = read_prompt_file(STYLE_ITER_REFINE_PROMPT_FILE).strip()
        refine_prompt += (
            "\n\n=== CURRENT ART STYLE PROMPTS (TO EVALUATE & REVISE) ===\n"
            f"{current_prompts}\n\n"
            "=== ITERATION HISTORY (ALL PREVIOUS STEPS) ===\n"
            f"{history_text}\n\n"
            "Please analyze the image above against the Current Art Style Prompts, "
            "consider the Iteration History, and produce your JSON response with differences_found and revised_prompts."
        )

        mime_type, base64_image = self._encode_image(image_path)
        if not base64_image:
            self.log_signal.emit(f"  跳过：无法编码图片 {basename}")
            return iterations, current_prompts

        self._check_cancel()
        self.log_signal.emit("  正在向 LLM 发送风格差异分析请求...")

        response = client.chat.completions.create(
            model=self.model_name,
            response_format={"type": "json_object"},
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": refine_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}",
                            "detail": "high"
                        }
                    }
                ]}
            ],
            temperature=0.5,
            max_completion_tokens=8192,
            timeout=self.timeout_seconds,
        )
        self._check_cancel()

        try:
            result_json = json.loads(response.choices[0].message.content.strip())
        except json.JSONDecodeError as e:
            self.log_signal.emit(f"  警告：JSON 解析失败 ({e})，保留当前 prompts 不变。")
            return iterations, current_prompts

        differences_found = str(result_json.get("differences_found", "")).strip()
        revised_prompts = str(result_json.get("revised_prompts", current_prompts)).strip()
        confidence = result_json.get("confidence", 0.5)

        if not revised_prompts:
            revised_prompts = current_prompts

        self.log_signal.emit(f"  检查完成 (置信度: {confidence})。差异: {differences_found[:200]}...")

        iteration_record = {
            "step": len(iterations) + 1,
            "type": "refinement_check",
            "round": current_round,
            "check_index": check_index,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image": os.path.abspath(image_path),
            "prompts_before": current_prompts,
            "differences_analysis": differences_found,
            "prompts_after": revised_prompts,
            "confidence": confidence,
            "model_used": self.model_name,
        }
        iterations.append(iteration_record)
        return iterations, revised_prompts

    def _step_local_refinement(self, client, iterations, current_prompts, total_rounds):
        """在所有轮次完成后，将所有参考图裁剪为局部区域，分批发送给 LLM 提取局部细节，再合并到主 prompts。"""
        self._check_cancel()
        self.log_signal.emit(f"[Local Refine] 所有 {total_rounds} 轮迭代完成，开始局部区域精细化分析...")
        self.progress_signal.emit("局部细化中 — 裁剪区域并分批分析…")

        # 1) Create unique temp directory for crops per run
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        crop_dir = os.path.join(self.output_dir, f"local_crops_{timestamp}")
        os.makedirs(crop_dir, exist_ok=True)

        # 2) Crop all images
        crop_groups = {name: [] for name in (
            "head_hair", "face_closeup", "upper_body", "lower_body", "detail_center")}
        self.log_signal.emit(f"  [Local Refine] 正在裁剪 {len(self.image_paths)} 张参考图...")
        for index, path in enumerate(self.image_paths, start=1):
            self._check_cancel()
            crops = _crop_image_regions(path, crop_dir, crop_count=5)
            for crop_path in crops:
                for region_name in crop_groups:
                    if os.path.splitext(crop_path)[0].endswith("_" + region_name):
                        crop_groups[region_name].append(crop_path)
                        break
            self.log_signal.emit(f"  [Local Refine] [{index}/{len(self.image_paths)}] {os.path.basename(path)} → {len(crops)} 个局部区域")

        all_crops = [crop for crops in crop_groups.values() for crop in crops]
        if not all_crops:
            self.log_signal.emit("  [Local Refine] 警告：未能生成任何裁剪区域，跳过局部细化。")
            return iterations, current_prompts

        self.log_signal.emit(f"  [Local Refine] 共生成 {len(all_crops)} 个局部裁剪区域。")

        # 3) 按同一区域跨参考图分批。旧逻辑每批恰好是同一张图的五个区域，
        # 会诱导模型把该角色/服装当画风；现在每批直接比较不同图片的同类区域。
        BATCH_SIZE = 5
        crop_batches = []
        for region_name, region_crops in crop_groups.items():
            for offset in range(0, len(region_crops), BATCH_SIZE):
                crop_batches.append((region_name, region_crops[offset:offset + BATCH_SIZE]))
        localized_findings = []
        for batch_num, (region_name, batch_crops) in enumerate(crop_batches, start=1):
            self._check_cancel()
            total_batches = len(crop_batches)

            self.log_signal.emit(
                f"  [Local Refine] 批次 {batch_num}/{total_batches}：跨图分析 {len(batch_crops)} 个 {region_name} 区域...")
            self.progress_signal.emit(f"局部细化 — 批次 {batch_num}/{total_batches}")

            content_list = [{
                "type": "text",
                "text": (
                    read_prompt_file(STYLE_ITER_LOCAL_EXTRACT_PROMPT_FILE).strip() +
                    "\n\nNOTE: These are CROPPED LOCAL REGIONS from reference images. "
                    "Your findings will later be merged into a main art style description. "
                    f"All images in this batch are the same region type ({region_name}) from DIFFERENT references. "
                    "Report a trait only when it recurs across the references; never infer a style rule from one "
                    "character, colour, garment, object or pose. Focus on localized rendering mechanics that may "
                    "not be visible in full-image views." +
                    "\n\n=== CURRENT MAIN ART STYLE PROMPTS (REFERENCE ONLY, DO NOT RETYPE) ===\n" +
                    (current_prompts if current_prompts.strip() else "(no main prompts yet — extract from scratch)") +
                    "\n\nReport ONLY localized findings that are NOT already captured in the main prompts above. "
                    "Do NOT restate general style traits that are already covered; emphasis should be on NEW, "
                    "close-up-visible granular detail. If everything is already covered, say so briefly."
                )
            }]

            batch_detail = self._pick_image_detail(len(batch_crops))
            for crop_path in batch_crops:
                mime_type, base64_image = self._encode_image(crop_path)
                if base64_image:
                    crop_stem = os.path.splitext(os.path.basename(crop_path))[0]
                    content_list.append({"type": "text", "text": "CROP REGION: " + crop_stem})
                    content_list.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}",
                            "detail": batch_detail
                        }
                    })

            self._check_cancel()
            response = client.chat.completions.create(
                model=self.model_name,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": content_list}],
                temperature=0.5,
                max_completion_tokens=4096,
                timeout=self.timeout_seconds,
            )
            self._check_cancel()

            try:
                result_json = json.loads(response.choices[0].message.content.strip())
            except json.JSONDecodeError as e:
                self.log_signal.emit(f"  [Local Refine] 批次 {batch_num} JSON 解析失败 ({e})，跳过。")
                continue

            findings = str(result_json.get("localized_style_findings", "")).strip()
            crop_types = str(result_json.get("crop_types_analyzed", "")).strip() or region_name
            confidence = result_json.get("confidence", 0.5)

            if findings:
                localized_findings.append({
                    "batch": batch_num,
                    "crop_types": crop_types,
                    "findings": findings,
                    "confidence": confidence,
                })
                self.log_signal.emit(f"  [Local Refine] 批次 {batch_num} 完成 (置信度: {confidence})，发现: {findings[:120]}...")

                # Record intermediate extraction in iterations
                it_record = {
                    "step": len(iterations) + 1,
                    "type": "local_extract",
                    "round": f"round-{total_rounds}-local-extract-batch-{batch_num}",
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "batch_index": batch_num,
                    "region_name": region_name,
                    "crop_count": len(batch_crops),
                    "crop_types_analyzed": crop_types,
                    "localized_style_findings": findings,
                    "confidence": confidence,
                    "model_used": self.model_name,
                }
                iterations.append(it_record)
            else:
                self.log_signal.emit(f"  [Local Refine] 批次 {batch_num} 完成但无有效发现。")

        if not localized_findings:
            self.log_signal.emit("  [Local Refine] 所有批次均未产生有效发现，跳过合并。")
            return iterations, current_prompts

        # 4) Merge all localized findings into main prompts
        self._check_cancel()
        self.log_signal.emit(f"  [Local Refine] 正在合并 {len(localized_findings)} 组局部发现到主 prompts...")
        self.progress_signal.emit("局部细化 — 合并局部发现到主描述中")

        all_findings_text = "\n\n---\n\n".join(
            f"### Batch {f['batch']} (Crop types: {f['crop_types']}, Confidence: {f['confidence']})\n{f['findings']}"
            for f in localized_findings
        )

        merge_prompt = (
            read_prompt_file(STYLE_ITER_LOCAL_MERGE_PROMPT_FILE).strip() +
            "\n\n=== MAIN ART STYLE PROMPTS (TO ENRICH) ===\n" +
            current_prompts +
            "\n\n=== LOCALIZED STYLE FINDINGS (FROM CROPPED REGIONS) ===\n" +
            all_findings_text +
            "\n\nPlease merge the localized findings into the main prompts and return your JSON response."
        )

        self._check_cancel()
        response = client.chat.completions.create(
            model=self.model_name,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": merge_prompt}],
            temperature=0.5,
            max_completion_tokens=8192,
            timeout=self.timeout_seconds,
        )
        self._check_cancel()

        try:
            result_json = json.loads(response.choices[0].message.content.strip())
        except json.JSONDecodeError as e:
            self.log_signal.emit(f"  [Local Refine] 合并 JSON 解析失败 ({e})，保留原 prompts。")
            return iterations, current_prompts

        merge_analysis = str(result_json.get("merge_analysis", "")).strip()
        merged_prompts = str(result_json.get("merged_prompts", current_prompts)).strip()
        confidence = result_json.get("confidence", 0.5)

        if not merged_prompts:
            merged_prompts = current_prompts

        self.log_signal.emit(f"  [Local Refine] 合并完成 (置信度: {confidence})。")
        self.log_signal.emit(f"  [Local Refine] 合并分析: {merge_analysis[:300]}...")

        merge_record = {
            "step": len(iterations) + 1,
            "type": "local_merge",
            "round": f"round-{total_rounds}-local-merge",
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prompts_before": current_prompts,
            "merge_analysis": merge_analysis,
            "batches_merged": len(localized_findings),
            "prompts_after": merged_prompts,
            "confidence": confidence,
            "model_used": self.model_name,
        }
        iterations.append(merge_record)
        return iterations, merged_prompts

    def _step_final_review(self, client, iterations, current_prompts, total_rounds):
        """在所有轮次完成后，将所有参考图和最终 prompts 发送给 LLM 做一次最终审查。"""
        self._check_cancel()
        self.log_signal.emit(f"[Final Review] 所有 {total_rounds} 轮迭代已完成，正在进行最终综合审查...")
        self.progress_signal.emit("最终审查中 — 综合所有参考图进行最终修正…")

        content_list = [{
            "type": "text",
            "text": read_prompt_file(STYLE_ITER_FINAL_REVIEW_PROMPT_FILE).strip()
        }]

        # Include iteration history as context
        history_text = self._build_iteration_history_text(iterations)
        context_text = (
            "\n\n=== FINAL ART STYLE PROMPTS (AFTER ALL ROUNDS) ===\n"
            f"{current_prompts}\n\n"
            "=== COMPLETE ITERATION HISTORY ===\n"
            f"{history_text}\n\n"
            "Now review ALL reference images below against the Final Prompts and produce your JSON response."
        )
        content_list[0]["text"] += context_text

        # Encode ALL reference images
        image_detail = self._pick_image_detail(len(self.image_paths))
        for index, path in enumerate(self.image_paths, start=1):
            self._check_cancel()
            self.log_signal.emit(f"  [Final Review] [{index}/{len(self.image_paths)}] 编码图片: {os.path.basename(path)}")
            mime_type, base64_image = self._encode_image(path)
            if base64_image:
                content_list.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{base64_image}",
                        "detail": image_detail
                    }
                })

        self._check_cancel()
        self.log_signal.emit("  [Final Review] 正在向 LLM 发送最终综合审查请求，请耐心等待...")

        response = client.chat.completions.create(
            model=self.model_name,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": content_list}],
            temperature=0.5,
            max_completion_tokens=8192,
            timeout=self.timeout_seconds,
        )
        self._check_cancel()

        try:
            result_json = json.loads(response.choices[0].message.content.strip())
        except json.JSONDecodeError as e:
            self.log_signal.emit(f"  [Final Review] 警告：JSON 解析失败 ({e})，保留最终 prompts 不变。")
            return iterations, current_prompts

        final_analysis = str(result_json.get("final_review_analysis", "")).strip()
        final_prompts = str(result_json.get("final_prompts", current_prompts)).strip()
        confidence = result_json.get("confidence", 0.5)

        if not final_prompts:
            final_prompts = current_prompts

        self.log_signal.emit(f"  [Final Review] 审查完成 (置信度: {confidence})。")
        self.log_signal.emit(f"  [Final Review] 分析摘要: {final_analysis[:300]}...")

        iteration_record = {
            "step": len(iterations) + 1,
            "type": "final_review",
            "round": f"round-{total_rounds}-after",
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prompts_before": current_prompts,
            "final_review_analysis": final_analysis,
            "prompts_after": final_prompts,
            "confidence": confidence,
            "model_used": self.model_name,
        }
        iterations.append(iteration_record)
        return iterations, final_prompts

    def _step_prompt_variants(self, client, current_prompts):
        """把最终主描述转换成 Gemini/GPT/重绘等不同用途的结构化 prompt 包。"""
        self._check_cancel()
        self.log_signal.emit("[Prompt Pack] 正在生成 Gemini、GPT-image、重绘与场景化提示词…")
        self.progress_signal.emit("生成多用途画风提示词包…")
        prompt_text = (read_prompt_file(STYLE_ITER_VARIANTS_PROMPT_FILE).strip()
                       + "\n\n=== VERIFIED MASTER STYLE PROMPT ===\n" + current_prompts)
        content_list = [{"type": "text", "text": prompt_text}]
        image_detail = self._pick_image_detail(len(self.image_paths))
        for path in self.image_paths:
            self._check_cancel()
            mime_type, base64_image = self._encode_image(path)
            if base64_image:
                content_list.append({"type": "image_url", "image_url": {
                    "url": f"data:{mime_type};base64,{base64_image}", "detail": image_detail}})
        response = client.chat.completions.create(
            model=self.model_name,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": content_list}],
            temperature=0.35,
            max_completion_tokens=8192,
            timeout=self.timeout_seconds,
        )
        self._check_cancel()
        try:
            package = json.loads(response.choices[0].message.content.strip())
        except json.JSONDecodeError as exc:
            self.log_signal.emit(f"[Prompt Pack] JSON 解析失败 ({exc})，仅保留主提示词。")
            return {}
        if not isinstance(package, dict):
            return {}
        package = normalize_style_prompt_package(package, current_prompts)
        gpt_prompt = package["gpt_image_prompt"]
        ok = package["gpt_image_prompt_valid"]
        errors = package["gpt_image_prompt_errors"]
        self.log_signal.emit(
            f"[Prompt Pack] 完成：GPT 短版 {len(gpt_prompt)} 字符，"
            f"{'校验通过' if ok else '需人工复核: ' + '; '.join(errors)}。")
        return package

    def run(self):
        try:
            self._check_cancel()
            from utils.net_proxy import openai_http_kwargs
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                **openai_http_kwargs(),
            )
        except Exception as e:
            self.log_signal.emit(f"初始化 API 客户端失败: {e}")
            self.finish_signal.emit("error", "", "")
            return

        # Determine output directory
        if not self.output_dir:
            self.output_dir = new_style_run_directory(self.file_prefix or "style")
        self.output_dir = os.path.abspath(self.output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

        # Initialize or load existing state
        if self.existing_state and isinstance(self.existing_state, dict):
            self.existing_state = preserve_previous_final(self.existing_state)
            iterations = self.existing_state.get("iterations", [])
            self.log_signal.emit(f"📂 已加载已有训练状态，包含 {len(iterations)} 个迭代步骤。")
            # Determine starting round from existing iterations
            if iterations:
                # Filter only numeric rounds (exclude final_review entries with string rounds like "round-3-after")
                numeric_rounds = [it.get("round", 1) for it in iterations
                                  if isinstance(it.get("round", 1), (int, float))]
                last_round = int(max(numeric_rounds)) if numeric_rounds else 0
                start_round = last_round + 1
                self.log_signal.emit(f"  上次训练到了 Round {last_round}，将从 Round {start_round} 继续。")
            else:
                start_round = 1
        else:
            iterations = []
            start_round = 1

        self.end_round = start_round + self.total_rounds - 1
        self.log_signal.emit(f"🚀 新增 {self.total_rounds} 轮（Round {start_round}–{self.end_round}），每轮检查 {self.images_per_round} 张图片。")
        self.log_signal.emit(f"📁 数据集共 {len(self.image_paths)} 张图片。")
        self.log_signal.emit(f"💾 输出目录: {self.output_dir}")

        current_prompts = ""

        # 续训时从已有迭代中恢复最后已知的 baselines，使 Phase 1 走"对账精修"
        # 而不是从零重提、丢掉之前的成果。
        if self.existing_state and iterations:
            current_prompts = self._get_current_prompts(iterations)
            if current_prompts:
                self.log_signal.emit(f"📂 已恢复基线 Prompts（{len(current_prompts)} 字符），将从该基线继续对账精修。")

        # Inject seed prompts as initial iteration if provided and not loading existing state
        if self.seed_prompts and not self.existing_state:
            self.log_signal.emit(f"📝 已导入初始 Prompts 作为训练起点。")
            seed_record = {
                "step": 0,
                "type": "imported_prompts",
                "round": 0,
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "art_style_prompts": self.seed_prompts,
                "model_used": "",
            }
            iterations.insert(0, seed_record)
            current_prompts = self.seed_prompts

        state = self._build_state(len(iterations), iterations, self.existing_state)
        prefix = self.file_prefix if self.file_prefix else "style"
        output_path = os.path.join(self.output_dir, f"{prefix}_style_iter_result.json")

        try:
            for round_num in range(start_round, start_round + self.total_rounds):
                self._check_cancel()

                # Adjust images_per_round if dataset is too small
                effective_images_per_round = min(self.images_per_round, len(self.image_paths))
                if effective_images_per_round < self.images_per_round:
                    self.log_signal.emit(f"⚠️ 图片数量 ({len(self.image_paths)}) 不足每轮检查数 ({self.images_per_round})，已自动调整为 {effective_images_per_round}。")

                # Phase 1: Commonality extraction / reconciliation (with inherited base)
                iterations, current_prompts = self._step_commonality_extraction(
                    client, iterations, round_num, current_prompts
                )
                state = self._build_state(len(iterations), iterations, state)
                state["final_art_style_prompts"] = current_prompts
                self._save_state(state, output_path)
                self.log_signal.emit(f"  💾 已保存 (step {len(iterations)})")

                # Phase 2: Refinement checks
                available_images = list(self.image_paths)
                selected_images = random.sample(
                    available_images,
                    min(effective_images_per_round, len(available_images))
                )

                for check_idx, image_path in enumerate(selected_images, start=1):
                    self._check_cancel()
                    iterations, current_prompts = self._step_refinement_check(
                        client, iterations, round_num, check_idx, image_path, current_prompts
                    )
                    state = self._build_state(len(iterations), iterations, state)
                    state["final_art_style_prompts"] = current_prompts
                    self._save_state(state, output_path)
                    self.log_signal.emit(f"  💾 已保存 (step {len(iterations)})")

                # Phase 3 (optional): Test image generation
                if self.enable_test_gen and self.test_prompt:
                    self._check_cancel()
                    # 每轮都把当时的母版派生成同一套 Gemini/GPT 专用提示词，再做双通道对照。
                    # 这样比较的是轮次进展，而不是让 GPT 被 400–800 词母版长度压制。
                    round_variants = self._step_prompt_variants(client, current_prompts)
                    test_outputs = self._generate_test_image(
                        current_prompts, round_num, output_path, prompt_variants=round_variants)
                    if "test_images" not in state:
                        state["test_images"] = {}
                    state["test_images"][f"round_{round_num}"] = self._test_image_record(
                        current_prompts, round_variants, test_outputs, round_num)
                    self._save_state(state, output_path)
                    self._write_round_report(state, round_num)

                self.log_signal.emit(f"✅ Round {round_num} 完成。")

            # Local refinement: crop all images into regions, batch-analyze, merge into prompts
            iterations, current_prompts = self._step_local_refinement(
                client, iterations, current_prompts, self.end_round
            )
            state = self._build_state(len(iterations), iterations, state)
            state["final_art_style_prompts"] = current_prompts
            self._save_state(state, output_path)
            self.log_signal.emit(f"  💾 局部细化结果已保存 (step {len(iterations)})")

            # Final comprehensive review: send all images + final prompts to LLM
            iterations, current_prompts = self._step_final_review(
                client, iterations, current_prompts, self.end_round
            )
            state = self._build_state(len(iterations), iterations, state)
            state["final_art_style_prompts"] = current_prompts
            self._save_state(state, output_path)
            self.log_signal.emit(f"  💾 最终审查结果已保存 (step {len(iterations)})")

            # Derive channel-specific prompt variants only after the master prompt is stable.
            prompt_variants = self._step_prompt_variants(client, current_prompts)
            state["prompt_variants"] = prompt_variants
            self._save_state(state, output_path)
            # 每轮测试发生在局部细化/终审之前；必须另测真正输出的最终提示词包。
            final_outputs = {"gemini_direct": [], "gpt_first_pass": [], "gpt_repainted": []}
            test_enabled = bool(self.enable_test_gen and self.test_prompt)
            if test_enabled:
                state["final_test_images"] = self._test_image_record(
                    current_prompts, prompt_variants, final_outputs)
                state["final_test_images"]["status"] = "running"
                self._save_state(state, output_path)
                final_outputs = self._generate_test_image(
                    current_prompts, self.end_round, output_path,
                    prompt_variants=prompt_variants, stage="final")
                self._check_cancel()
            state["final_test_images"] = self._test_image_record(
                current_prompts, prompt_variants, final_outputs, enabled=test_enabled)
            self._save_state(state, output_path)
            self._write_round_report(state, self.end_round, label="final")
            display_text = format_style_prompt_package(current_prompts, prompt_variants)
            display_text += "\n\n" + format_style_test_results(state["final_test_images"])
            self.log_signal.emit(format_style_test_results(state["final_test_images"]))

            self.log_signal.emit("=" * 60)
            self.log_signal.emit(f"🎉 全部 {self.total_rounds} 轮迭代完成！")
            self.log_signal.emit(f"📄 最终结果已保存至: {output_path}")
            self.log_signal.emit(f"📊 共执行 {len(iterations)} 个步骤。")
            self.finish_signal.emit("success", display_text, output_path)

        except StyleIterCancelledError:
            self.log_signal.emit("🛑 已取消多轮迭代画风提取任务。")
            if iterations:
                state = self._build_state(len(iterations), iterations, state)
                state["final_art_style_prompts"] = self._get_current_prompts(iterations)
                try:
                    self._save_state(state, output_path)
                    self.log_signal.emit(f"💾 已保存当前进度至: {output_path}")
                except Exception:
                    pass
            self.finish_signal.emit("cancelled", self._get_current_prompts(iterations), output_path)
        except Exception as e:
            self.log_signal.emit(f"❌ 多轮迭代发生错误: {e}")
            if iterations:
                state = self._build_state(len(iterations), iterations, state)
                state["final_art_style_prompts"] = self._get_current_prompts(iterations)
                try:
                    self._save_state(state, output_path)
                except Exception:
                    pass
            self.finish_signal.emit("error", self._get_current_prompts(iterations), output_path)


class ImageDropListWidget(QListWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setIconSize(QSize(100, 100))
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        for url in urls:
            file_path = url.toLocalFile()
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp')):
                self.add_image_item(file_path)

    def truncate_text(self, text, max_len=16):
        if len(text) <= max_len:
            return text
        name, ext = os.path.splitext(text)
        keep_len = max_len - len(ext) - 3
        if keep_len > 0:
            return name[:keep_len] + "..." + ext
        return text[:max_len] + "..."

    def add_image_item(self, file_path):
        for i in range(self.count()):
            if self.item(i).data(Qt.ItemDataRole.UserRole) == file_path:
                return

        item = QListWidgetItem(self)
        item.setData(Qt.ItemDataRole.UserRole, file_path)

        filename = os.path.basename(file_path)
        item.setText(self.truncate_text(filename))
        item.setToolTip(filename)

        pixmap = QPixmap(file_path)
        if not pixmap.isNull():
            item.setIcon(
                QIcon(
                    pixmap.scaled(
                        100,
                        100,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
            )
        self.addItem(item)

    def set_image_paths(self, paths):
        self.clear()
        for p in paths:
            if os.path.isfile(p):
                self.add_image_item(p)


class StyleDatasetImportDialog(QDialog):
    """加载 agent 筛图清单并展示全量审查结果；确认后才复制图片。"""
    def __init__(self, manifest_path, parent=None):
        super().__init__(parent)
        self.manifest_path = manifest_path
        self.validated = None
        self.setWindowTitle("导入识图 Agent 筛选结果")
        self.resize(950, 640)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("源图目录（跨机器可重新指定）："))
        self.source_input = QLineEdit()
        self.source_input.editingFinished.connect(self.validate)
        row.addWidget(self.source_input, 1)
        relocate = QPushButton("重新指定目录")
        relocate.clicked.connect(self.relocate)
        row.addWidget(relocate)
        check = QPushButton("校验清单")
        check.clicked.connect(self.validate)
        row.addWidget(check)
        layout.addLayout(row)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["文件", "决定", "成稿", "一致性", "细节", "洁净度", "加权分"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.show_row)
        layout.addWidget(self.table, 1)
        details = QHBoxLayout()
        self.preview = QLabel()
        self.preview.setFixedSize(150, 150)
        details.addWidget(self.preview)
        self.reason = QTextEdit()
        self.reason.setReadOnly(True)
        self.reason.setMaximumHeight(155)
        details.addWidget(self.reason, 1)
        layout.addLayout(details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText("复制入选图片并导入训练")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.validate()

    def relocate(self):
        root = QFileDialog.getExistingDirectory(self, "选择清单对应的源图目录", self.source_input.text())
        if root:
            self.source_input.setText(root)
            self.validate()

    def validate(self):
        self.validated = None
        self.ok.setEnabled(False)
        self.table.setRowCount(0)
        self.preview.clear()
        self.reason.clear()
        try:
            validated = load_manifest(self.manifest_path, self.source_input.text().strip() or None)
            self.validated = validated
            self.source_input.setText(validated["source_root"])
            document = validated["manifest"]
            self.summary.setText(f"{validated['style_name']}：审查 {validated['reviewed_count']} 张，入选 {validated['selected_count']}/{document['requested_count']} 张。\n"
                "分项由外部 agent 判断；加权分=成稿×30%+画风一致性×30%+细节×25%+洁净度×15%，选集还考虑多样性，不强制取最高分。\n"
                + document["selection_summary"] + ("\n不足数量：" + document["shortfall_reason"] if document.get("shortfall_reason") else ""))
            self.table.setRowCount(len(validated["rows"]))
            for index, record in enumerate(validated["rows"]):
                scores = record["scores"] or {}
                values = [record["path"], "入选" if record["decision"] == "selected" else "排除",
                          *[scores.get(k, "—") for k in ("completeness", "style_consistency", "detail_readability", "artifact_cleanliness")], record["selection_score"]]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    item.setToolTip(record["reason"])
                    self.table.setItem(index, col, item)
            self.table.resizeColumnsToContents()
            self.table.selectRow(next(i for i, r in enumerate(validated["rows"]) if r["path"] == document["reference_image"]))
            self.ok.setEnabled(True)
        except (ValueError, OSError, KeyError) as exc:
            self.summary.setText("校验失败，不能导入：" + str(exc))

    def show_row(self):
        if not self.validated:
            return
        index = self.table.currentRow()
        if not 0 <= index < len(self.validated["rows"]):
            return
        record = self.validated["rows"][index]
        pixmap = QPixmap(os.path.join(self.validated["source_root"], record["path"]))
        self.preview.setPixmap(pixmap.scaled(150, 150, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.reason.setPlainText(record["path"] + "\n" + record["reason"] + "\n标签：" + ", ".join(record["tags"])
            + "\nSHA256：" + record["sha256"] + ("\n推荐参考图理由：" + self.validated["manifest"]["reference_reason"] if record["path"] == self.validated["manifest"]["reference_image"] else ""))


class StyleAnalyzerWidget(QWidget):
    def __init__(self, config_getter_func, timeout_getter_func=None,
                 img_config_getter_func=None, styles_getter_func=None,
                 test_gen_default_getter_func=None, test_gen_changed_callback=None,
                 test_prompt_getter_func=None, test_prompt_changed_callback=None,
                 styles_reload_callback=None):
        super().__init__()
        self.get_config = config_getter_func
        self.get_timeout = timeout_getter_func
        self.get_img_config = img_config_getter_func
        self.get_styles = styles_getter_func
        self.get_test_gen_default = test_gen_default_getter_func
        self.on_test_gen_changed = test_gen_changed_callback
        self.get_test_prompt_default = test_prompt_getter_func
        self.on_test_prompt_changed = test_prompt_changed_callback
        self.thread = None
        self.comparison_thread = None
        self.deep_thread = None
        self._deep_result = {}
        self.styles_reload_callback = styles_reload_callback
        self._comparison_result = {}
        self._loaded_json_path = ""
        self._existing_state = None
        self._loaded_image_paths = []
        self._output_dir = ""
        self._imported_prompts = ""
        self._dataset_selection = None
        self._run_deep_after_comparison = False
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        # Top: hint
        top_layout = QHBoxLayout()
        hint_label = QLabel("拖拽多张同画风图片至下方区域进行多轮迭代综合分析：")
        top_layout.addWidget(hint_label)

        self.add_btn = QPushButton("添加图片")
        self.add_btn.clicked.connect(self.browse_images)
        self.clear_btn = QPushButton("清空列表")
        self.clear_btn.clicked.connect(self.clear_images)
        self.import_selection_btn = QPushButton("导入 Agent 筛图清单")
        self.import_selection_btn.clicked.connect(self.import_dataset_manifest)

        top_layout.addStretch()
        top_layout.addWidget(self.add_btn)
        top_layout.addWidget(self.import_selection_btn)
        top_layout.addWidget(self.clear_btn)
        layout.addLayout(top_layout)

        # Image list
        self.image_list = ImageDropListWidget()
        self.image_list.setMinimumHeight(150)
        layout.addWidget(self.image_list)

        # Parameters group
        params_group = QGroupBox("迭代参数")
        params_layout = QFormLayout()

        self.total_rounds_spin = QSpinBox()
        self.total_rounds_spin.setRange(1, 50)
        self.total_rounds_spin.setValue(5)
        self.total_rounds_spin.setToolTip("首次默认 5 轮；打开旧结果后表示本次新增轮数，默认 3 轮")
        params_layout.addRow("本次新增轮数:", self.total_rounds_spin)

        self.images_per_round_spin = QSpinBox()
        self.images_per_round_spin.setRange(1, 100)
        self.images_per_round_spin.setValue(4)
        self.images_per_round_spin.setToolTip("每轮随机抽取多少张图片进行差异检查和修正")
        params_layout.addRow("每轮检查图片数:", self.images_per_round_spin)

        self.file_prefix_input = QLineEdit()
        self.file_prefix_input.setPlaceholderText("必填，用于区分不同画风的 JSON 文件名，如 cyberpunk、watercolor")
        self.file_prefix_input.setClearButtonEnabled(True)
        self.file_prefix_input.setToolTip("此前缀将作为 JSON 文件名的一部分，避免不同画风结果互相覆盖")
        self.file_prefix_input.setStyleSheet("QLineEdit { background-color: #fffdf0; }")
        params_layout.addRow("* 画风前缀:", self.file_prefix_input)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        # Test generation group
        test_gen_group = QGroupBox("测试生图")
        test_gen_layout = QFormLayout()

        self.enable_test_gen_cb = QCheckBox("每轮及终审后测试：Gemini 直出 / GPT 首图 / GPT→Gemini 重绘")
        self.enable_test_gen_cb.setToolTip(
            "勾选后，每轮使用相同主体和同一画风参考图生成三份可比产物：Gemini 直接生成、"
            "GPT-image-2 首图，以及该首图经 Gemini 画风文字重绘后的结果（可选附带完整画风图）。"
            "局部细化和终审后，再用最终提示词包额外测试这三路，结果单独保存，不覆盖每轮产物。"
        )
        self.enable_test_gen_cb.setChecked(
            bool(self.get_test_gen_default()) if self.get_test_gen_default else True
        )
        self.enable_test_gen_cb.toggled.connect(self._on_test_gen_toggled)
        test_gen_layout.addRow(self.enable_test_gen_cb)

        self.test_prompt_input = QLineEdit()
        self.test_prompt_input.setPlaceholderText(
            "输入测试提示词，例如：1girl, solo, standing, looking at viewer"
        )
        self.test_prompt_input.setClearButtonEnabled(True)
        # 自动保存输入内容
        self.test_prompt_input.editingFinished.connect(self._on_test_prompt_changed)
        # 恢复上次保存的内容
        if self.get_test_prompt_default:
            saved = self.get_test_prompt_default()
            if saved:
                self.test_prompt_input.setText(saved)
        test_gen_layout.addRow("测试提示词:", self.test_prompt_input)

        ref_row = QHBoxLayout()
        self.test_ref_input = QLineEdit()
        self.test_ref_input.setPlaceholderText("可选；留空时使用图片列表第一张作为测试画风参考图")
        self.test_ref_input.setClearButtonEnabled(True)
        self.test_ref_btn = QPushButton("选择…")
        self.test_ref_btn.clicked.connect(self._browse_test_reference)
        ref_row.addWidget(self.test_ref_input)
        ref_row.addWidget(self.test_ref_btn)
        test_gen_layout.addRow("测试画风参考图:", ref_row)
        self.repaint_style_ref_cb = QCheckBox("重绘附带完整画风图（可能复制参考角色）")
        self.repaint_style_ref_cb.setChecked(False)
        self.repaint_style_ref_cb.setToolTip("默认只以 GPT 首图和本轮画风文字重绘；勾选后增加完整画风图作对照。两种模式都需主体复核。")
        test_gen_layout.addRow(self.repaint_style_ref_cb)

        test_gen_group.setLayout(test_gen_layout)
        layout.addWidget(test_gen_group)

        # Import JSON
        import_layout = QHBoxLayout()
        self.import_json_btn = QPushButton("📂 打开训练结果 / 继续训练")
        self.import_json_btn.clicked.connect(self.import_existing_json)
        self.clear_import_btn = QPushButton("清除导入")
        self.clear_import_btn.setEnabled(False)
        self.clear_import_btn.clicked.connect(self.clear_imported_state)
        self.import_prompts_btn = QPushButton("📝 导入已有 Prompts")
        self.import_prompts_btn.setToolTip("输入已有的艺术风格 Prompts 文本作为训练起点，从 Round 1 开始迭代优化")
        self.import_prompts_btn.clicked.connect(self.import_prompts_text)
        import_layout.addWidget(self.import_json_btn)
        import_layout.addWidget(self.clear_import_btn)
        import_layout.addWidget(self.import_prompts_btn)
        import_layout.addStretch()
        self.import_status_label = QLabel("")
        self.import_status_label.setStyleSheet("color: #1b8f3a; font-weight: bold;")
        import_layout.addWidget(self.import_status_label)
        layout.addLayout(import_layout)

        # Action buttons
        action_layout = QHBoxLayout()
        self.analyze_btn = QPushButton("开始多轮迭代画风提取")
        self.analyze_btn.setFixedHeight(40)
        self.analyze_btn.clicked.connect(self.start_analysis)
        self.cancel_btn = QPushButton("取消任务")
        self.cancel_btn.setFixedHeight(40)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_analysis)
        self.clear_log_btn = QPushButton("清空日志")
        self.clear_log_btn.setFixedHeight(40)
        self.clear_log_btn.clicked.connect(lambda: self.log_text.clear())
        action_layout.addWidget(self.analyze_btn)
        action_layout.addWidget(self.cancel_btn)
        action_layout.addWidget(self.clear_log_btn)
        layout.addLayout(action_layout)

        # Status
        self.status_label = QLabel("状态: 就绪")
        self.status_label.setStyleSheet("color: gray;")
        layout.addWidget(self.status_label)

        # Progress
        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet("color: #0b63c7; font-weight: bold;")
        layout.addWidget(self.progress_label)

        # Log area
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText("这里会显示任务日志...")
        self.log_text.setMaximumHeight(140)
        layout.addWidget(self.log_text)

        # Result area
        result_header = QHBoxLayout()
        result_title = QLabel("最终多用途画风 Prompt 包:")
        result_title.setToolTip(
            "包含完整母版、Gemini 完整重绘、五官/头发、GPT-image 短版、"
            "不同构图与身份约束强度的使用场景，以及负面规则和证据摘要。")
        result_header.addWidget(result_title)
        result_header.addStretch()
        self.auto_compare_cb = QCheckBox("完成后自动比较")
        self.auto_compare_cb.setChecked(True)
        self.auto_compare_cb.setToolTip("分批调用当前文本视觉模型评分，每批最多 4 个候选；覆盖校验失败最多补试一次。相同批次复用已保存评分，不重新生图。")
        result_header.addWidget(self.auto_compare_cb)
        self.compare_btn = QPushButton("比较并选最佳")
        self.compare_btn.clicked.connect(self.start_comparison)
        result_header.addWidget(self.compare_btn)
        self.auto_deep_cb = QCheckBox("自动深度指标")
        self.auto_deep_cb.setChecked(True)
        self.auto_deep_cb.setToolTip("分析和视觉比较结束后自动计算本地指标，按旁边设备选择执行，不调用额外生图 API")
        result_header.addWidget(self.auto_deep_cb)
        self.deep_btn = QPushButton("计算深度指标")
        self.deep_btn.clicked.connect(self.start_deep_comparison)
        result_header.addWidget(self.deep_btn)
        self.deep_device_combo = QComboBox()
        for label, value in (("NPU 优先", "auto-npu"), ("CUDA 优先", "auto"), ("仅 CUDA GPU", "cuda"), ("仅 Intel NPU", "npu"), ("仅 CPU", "cpu")):
            self.deep_device_combo.addItem(label, value)
        self.deep_device_combo.setToolTip("默认 NPU → CUDA → CPU；仅 Intel NPU 不回退到 GPU。显式指定不可用时报告错误。NPU 使用独立 FP16 口径。")
        result_header.addWidget(self.deep_device_combo)
        self.import_style_btn = QPushButton("加入画风列表")
        self.import_style_btn.setEnabled(False)
        self.import_style_btn.clicked.connect(self.import_selected_style)
        self.report_btn = QPushButton("查看报告")
        self.report_btn.clicked.connect(self.open_comparison_report)
        self.resume_btn = QPushButton("从选中版本续训")
        self.resume_btn.clicked.connect(self.resume_selected_version)
        self.open_output_dir_btn = QPushButton("打开输出目录")
        self.open_output_dir_btn.setEnabled(False)
        self.open_output_dir_btn.clicked.connect(self._open_output_dir)
        result_header.addWidget(self.open_output_dir_btn)
        layout.addLayout(result_header)

        self.result_edit = QTextEdit()
        self.result_edit.setPlaceholderText(
            "迭代完成后，这里会显示完整母版及 Gemini / GPT-image / 专项修订等多用途版本…")
        self.result_tabs = QTabWidget()
        self.result_tabs.addTab(self.result_edit, "提示词包")
        comparison_page = QWidget()
        comparison_layout = QVBoxLayout(comparison_page)
        comparison_actions = QHBoxLayout()
        comparison_actions.addWidget(self.report_btn)
        comparison_actions.addWidget(self.import_style_btn)
        comparison_actions.addWidget(self.resume_btn)
        comparison_actions.addStretch()
        comparison_layout.addLayout(comparison_actions)
        self.formula_label = QLabel(FORMULA + "\n视觉评分是模型判断，并非相似度百分比；门禁未通过或不确定不入选。同分按候选 ID 排序。")
        self.formula_label.setWordWrap(True)
        comparison_layout.addWidget(self.formula_label)
        self.score_table = QTableWidget(0, len(DIMENSIONS) + 5)
        self.score_table.setHorizontalHeaderLabels(["候选 / 通道", *[DIMENSION_LABELS[k] for k in DIMENSIONS], "画风相似评分", "主体", "总分", "门禁"])
        self.score_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.score_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.score_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.score_table.itemSelectionChanged.connect(self.show_selected_comparison)
        comparison_layout.addWidget(self.score_table, 1)
        self.score_details = QTextEdit()
        self.score_details.setReadOnly(True)
        self.score_details.setMaximumHeight(110)
        comparison_layout.addWidget(self.score_details)
        self.score_table.itemDoubleClicked.connect(self.open_comparison_image)
        self.result_tabs.addTab(comparison_page, "比较结果（双击查看图）")
        deep_page = QWidget()
        deep_layout = QVBoxLayout(deep_page)
        self.deep_report_btn = QPushButton("查看深度指标报告")
        self.deep_report_btn.clicked.connect(self.open_deep_report)
        deep_actions = QHBoxLayout()
        deep_actions.addWidget(self.deep_report_btn)
        self.face_regions_btn = QPushButton("面部 / 发丝定位…")
        self.face_regions_btn.clicked.connect(self.edit_face_regions)
        deep_actions.addWidget(self.face_regions_btn)
        self.deep_auto_regions = QCheckBox("自动面部定位（文本 API）")
        self.deep_auto_regions.setToolTip("开启后逐张请求 / 复用面部发丝候选，未确认定位不计正式均值。旧提取任务默认关闭，避免自动追加文本调用。")
        deep_actions.addWidget(self.deep_auto_regions)
        deep_layout.addLayout(deep_actions)
        self.deep_table = QTableWidget(0, 6)
        self.deep_table.setColumnCount(10)
        self.deep_table.setHorizontalHeaderLabels(["候选", "CSD ↑", "Gram ↓", "AdaIN ↓", "LPIPS ↓", "明度 ↑", "边缘 ↑", "线条 ↑", "负空间 ↑", "有效配对"])
        self.deep_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.deep_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.deep_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.deep_table.itemSelectionChanged.connect(self.show_deep_details)
        self.deep_metric_tabs = QTabWidget()
        self.deep_metric_tabs.addTab(self.deep_table, "整图八组")
        self.deep_face_table = QTableWidget(0, 4)
        self.deep_face_table.setHorizontalHeaderLabels(["候选", "面部 / 发丝指标", "正式均值", "有效配对"])
        self.deep_face_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.deep_metric_tabs.addTab(self.deep_face_table, "面部与发丝细项")
        deep_layout.addWidget(self.deep_metric_tabs, 1)
        self.deep_details = QTextEdit()
        self.deep_details.setReadOnly(True)
        self.deep_details.setMinimumHeight(45)
        self.deep_details.setMaximumHeight(75)
        self.deep_details.setPlainText(LIMITS)
        deep_layout.addWidget(self.deep_details)
        self.result_tabs.addTab(deep_page, "深度指标")
        layout.addWidget(self.result_tabs, 1)

        # Output info
        self.output_path_label = QLabel("")
        self.output_path_label.setStyleSheet("color: gray; font-size: 11px;")
        self.output_path_label.setWordWrap(True)
        layout.addWidget(self.output_path_label)

        # 仅图片与参数滚动；开始/取消及状态必须留在固定区。
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        while layout.itemAt(0).layout() is not action_layout:
            item = layout.takeAt(0)
            if item.widget() is not None:
                controls_layout.addWidget(item.widget())
            elif item.layout() is not None:
                controls_layout.addLayout(item.layout())
        self.controls_scroll = QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setWidget(controls)
        self.controls_scroll.setMaximumHeight(320)
        self.controls_scroll.setMinimumHeight(120)
        layout.insertWidget(0, self.controls_scroll)
        self.setLayout(layout)

    def start_comparison(self):
        if self.thread is not None or self.comparison_thread is not None or self.deep_thread is not None:
            return
        if not self._loaded_json_path:
            QMessageBox.information(self, "需要结果", "请先打开已有训练结果，或完成一次带测试生图的提取。")
            return
        self._comparison_result = {}
        self.import_style_btn.setEnabled(False)
        self.score_table.setRowCount(0)
        self.set_running_state(True)
        self.compare_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)
        self.import_json_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.score_details.setPlainText("正在对全部原图和各轮/终审测试图统一评分…")
        self.result_tabs.setCurrentIndex(1)
        self.log_msg("自动比较：" + FORMULA)
        timeout = max(1, int(self.get_timeout())) if self.get_timeout else 120
        self.comparison_thread = StyleComparisonWorker(self._loaded_json_path, self.get_config(), timeout, self)
        self.comparison_thread.progress.connect(self.log_msg)
        self.comparison_thread.progress.connect(self.progress_label.setText)
        self._run_deep_after_comparison = self.auto_deep_cb.isChecked()
        self.comparison_thread.completed.connect(self.on_comparison_completed)
        self.comparison_thread.finished.connect(self._comparison_stopped)
        self.comparison_thread.start()

    def edit_face_regions(self):
        if self.thread or self.comparison_thread or self.deep_thread:
            return
        if not self._loaded_json_path:
            QMessageBox.information(self, "需要结果", "请先打开含源图和候选图的提取结果。")
            return
        from PyQt6.QtWidgets import QInputDialog
        from modules.image_analysis.style_deep_comparison import input_manifest
        from modules.image_analysis.style_regions_dialog import StyleRegionsDialog
        try:
            state = json.loads(Path(self._loaded_json_path).read_text(encoding="utf-8"))
            inputs = input_manifest(state)
            entries = [("参考 " + str(i), r["path"]) for i, r in enumerate(inputs["references"], 1)] + [(c["id"], c["path"]) for c in inputs["candidates"]]
            labels = [f"{i + 1}. {label} · {os.path.basename(path)}" for i, (label, path) in enumerate(entries)]
            selected, accepted = QInputDialog.getItem(self, "选择定位图片", "源图 / 各轮候选图", labels, 0, False)
            if accepted:
                path = entries[labels.index(selected)][1]
                if StyleRegionsDialog(path, self.get_config, self).exec():
                    self._deep_result = {}
                    self.deep_table.setRowCount(0)
                    self.deep_face_table.setRowCount(0)
                    self.deep_details.setPlainText("区域定位已更新；请重新计算指标。")
        except Exception as exc:
            QMessageBox.information(self, "定位", str(exc))

    def start_deep_comparison(self):
        if self.thread or self.comparison_thread or self.deep_thread:
            return
        if not self._loaded_json_path:
            QMessageBox.information(self, "需要结果", "请先打开包含测试图的训练结果。")
            return
        self.set_running_state(True)
        self._deep_result = {}
        self.deep_table.setRowCount(0)
        self.deep_face_table.setRowCount(0)
        self.result_tabs.setCurrentIndex(2)
        self.deep_details.setPlainText("正在独立进程计算本地指标；不调用评分或生图 API。首次加载模型可能较慢。")
        self.deep_thread = create_worker(self._loaded_json_path, self.deep_device_combo.currentData(), self,
                                        locate_regions=self.deep_auto_regions.isChecked(),
                                        region_config=self.get_config() if self.deep_auto_regions.isChecked() else None)
        self.deep_thread.progress.connect(self.progress_label.setText)
        self.deep_thread.completed.connect(self.on_deep_completed)
        self.deep_thread.finished.connect(self._deep_stopped)
        self.deep_thread.start()

    def _deep_stopped(self):
        worker = self.deep_thread
        self.deep_thread = None
        self.set_running_state(False)
        if worker:
            worker.deleteLater()

    def on_deep_completed(self, result, error):
        if error:
            self.deep_details.setPlainText(error)
            self.log_msg("深度指标失败：" + error)
            return
        self._deep_result = result
        self.deep_table.setRowCount(len(result["rows"]))
        for index, row in enumerate(result["rows"]):
            order = ("csd", "gram", "adain", "lpips", "tone", "edges", "lines", "space")
            summary = {m: row["summary"].get(m, {"mean": None, "count": 0, "expected": len(result["inputs"]["references"])}) for m in order}
            values = [row["id"], *[format(summary[m]["mean"], ".8g") if summary[m]["mean"] is not None else "缺失" for m in order],
                      " / ".join(f"{m}:{summary[m]['count']}/{summary[m]['expected']}" for m in order)]
            for column, value in enumerate(values):
                self.deep_table.setItem(index, column, QTableWidgetItem(value))
        self.deep_table.resizeColumnsToContents()
        from utils.style_face_metrics import LABELS as FACE_LABELS
        face_rows = [(row["id"], m, summary) for row in result["rows"] for m, summary in row.get("face_summary", {}).items()]
        self.deep_face_table.setRowCount(len(face_rows))
        for index, (ident, metric, summary) in enumerate(face_rows):
            values = (ident, FACE_LABELS[metric], format(summary["mean"], ".6g") if summary["mean"] is not None else "未确认 / 缺失", f"{summary['count']}/{summary['expected']}")
            for column, text in enumerate(values):
                self.deep_face_table.setItem(index, column, QTableWidgetItem(text))
        self.deep_face_table.resizeColumnsToContents()
        self.deep_details.setPlainText(json.dumps(result["backend"], ensure_ascii=False, indent=2) + "\n" + LIMITS)
        if not self._comparison_result:
            self.set_task_state("error", "深度指标完成；视觉复核未完成，未选型")
            self.progress_label.setText("深度指标完成；视觉复核未完成，尚未选用任何画风版本")
            self.deep_details.append("\n视觉复核未完成：本地指标不检查主体替换。请重新比较并观察报告。")
        self.log_msg(f"深度指标 {result['status']}：{result['backend']['actual']} / {result['backend']['precision']}；报告 {result['report_path']}")

    def show_deep_details(self):
        index = self.deep_table.currentRow()
        rows = self._deep_result.get("rows", [])
        if 0 <= index < len(rows):
            self.deep_details.setPlainText(json.dumps({"backend": self._deep_result["backend"], **rows[index]}, ensure_ascii=False, indent=2))

    def open_deep_report(self):
        path = self._deep_result.get("report_path", "")
        if path and os.path.isfile(path):
            os.startfile(path)
        else:
            QMessageBox.information(self, "报告", "请先计算深度指标。")

    def open_comparison_report(self):
        path = self._comparison_result.get("report_path", "")
        if path and os.path.isfile(path):
            os.startfile(os.path.abspath(path))
        else:
            QMessageBox.information(self, "报告", "请先执行比较生成报告。")

    def resume_selected_version(self):
        if self.thread or self.comparison_thread or self.deep_thread:
            return
        row = self.selected_comparison_row()
        if not row:
            QMessageBox.information(self, "选择版本", "请先在比较结果中选中一行。")
            return
        rounds, accepted = QInputDialog.getInt(self, "继续迭代", f"从 {row['id']} 再分析几轮？", 3, 1, 50)
        if not accepted:
            return
        try:
            with open(self._loaded_json_path, encoding="utf-8") as source:
                state = json.load(source)
            seed, record = resume_seed(state, row["id"], self._loaded_json_path)
            self._existing_state = seed
            self._imported_prompts = ""
            self.image_list.set_image_paths(seed["dataset"]["images"])
            self._loaded_image_paths = self._get_image_paths()
            self.test_prompt_input.setText(record["test_prompt"])
            self.test_ref_input.setText(record["style_reference"])
            self.repaint_style_ref_cb.setChecked(seed["parameters"]["repaint_reference_mode"] == "style")
            self._dataset_selection = seed.get("dataset_selection")
            self.total_rounds_spin.setValue(rounds)
            self.file_prefix_input.setText(seed["file_prefix"])
            self._output_dir = os.path.join(os.path.dirname(self._loaded_json_path), "resume-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            self.log_msg(f"从 {row['id']} 的提示词开始新增 {rounds} 轮；新结果：{self._output_dir}")
            self.start_analysis()
        except Exception as exc:
            QMessageBox.warning(self, "无法续训", str(exc))

    def _comparison_stopped(self):
        worker = self.comparison_thread
        self.comparison_thread = None
        self.set_running_state(False)
        self.show_selected_comparison()
        if worker:
            worker.deleteLater()
        run_deep = self._run_deep_after_comparison
        self._run_deep_after_comparison = False
        if run_deep and self._loaded_json_path:
            self.start_deep_comparison()

    def on_comparison_completed(self, result, error):
        self._comparison_result = result
        if error:
            self.set_task_state("error", "视觉复核失败，未选型")
            self.score_table.setRowCount(0)
            self.import_style_btn.setEnabled(False)
            self.formula_label.setText("视觉复核失败：未选出最佳版本；深度指标独立完成也不能替代主体复核。点击比较可复用已完成批次。")
            self.progress_label.setText("分析已完成；视觉比较失败，选型未完成")
            self.score_details.setPlainText("比较失败；未选择最佳版本：" + error)
            self.log_msg("比较失败：" + error)
            return
        self.score_table.setRowCount(len(result["rows"]))
        dimensions = result.get("dimensions") or (LEGACY_DIMENSIONS if result.get("version") == "style-comparison-v1" else DIMENSIONS)
        self.score_table.setColumnCount(len(dimensions) + 5)
        self.score_table.setHorizontalHeaderLabels(["候选 / 通道", *[DIMENSION_LABELS[k] for k in dimensions], "画风相似评分", "主体", "总分", "门禁"])
        self.formula_label.setText(result.get("formula", FORMULA) + "\n视觉量表评分，非算法距离或相似百分比；论文和未计算指标的说明见报告。")
        best_index = None
        for index, row in enumerate(result["rows"]):
            values = [row["id"], *[row[key] for key in dimensions], row["style_score"],
                      row["subject_fidelity"], row["total"], "通过" if row["eligible"] else "排除"]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(row["reason"] + "\n" + row["path"])
                if 1 <= col <= len(dimensions):
                    evidence = row.get("dimension_evidence", {}).get(dimensions[col - 1])
                    if evidence:
                        item.setToolTip("源图：" + evidence["reference"] + "\n候选：" + evidence["candidate"] + "\n差异：" + evidence["difference"])
                self.score_table.setItem(index, col, item)
            if row["id"] == result["best_id"]:
                best_index = index
        self.score_table.resizeColumnsToContents()
        if best_index is not None:
            self.score_table.selectRow(best_index)
        else:
            self.score_details.setPlainText("全部候选被排除，没有可自动选用的版本。")
        tied = result.get("tied_best_ids", [])
        self.set_task_state("success", "视觉复核完成；并列候选待人工选择" if len(tied) > 1 else "视觉复核完成；观察报告后手动选用")
        if len(tied) > 1:
            self.formula_label.setText(self.formula_label.text() + f"\n{len(tied)} 个候选并列；默认行仅按 ID 排序，请结合图片与深度报告手动选用。")
        self.log_msg("比较完成，" + (f"{len(tied)} 个并列候选，待人工选择：" if len(tied) > 1 else "最佳：") + str(result["best_id"]) + ("（复用评分）" if result.get("cached") else ""))

    def selected_comparison_row(self):
        index = self.score_table.currentRow()
        rows = self._comparison_result.get("rows", [])
        return rows[index] if 0 <= index < len(rows) else None

    def show_selected_comparison(self):
        row = self.selected_comparison_row()
        self.import_style_btn.setEnabled(bool(row and not self.thread and not self.comparison_thread and not self.deep_thread))
        self.import_style_btn.setText("手动选用（未过门禁）" if row and not row["eligible"] else "加入画风列表")
        if row:
            self.score_details.setPlainText(f"{row['id']}\n0.85 × {row['style_score']} + 0.15 × {row['subject_fidelity']} = {row['total']}（按原始分项计算，显示保留三位小数）\n"
                + row["reason"] + "\n门禁：" + json.dumps(row["gates"], ensure_ascii=False) + "\n" + row["path"])
            self.score_details.append("分组分数：" + json.dumps(row.get("group_scores", {}), ensure_ascii=False) + "\n将鼠标放到分项分数上查看证据；完整论文依据见报告。")

    def open_comparison_image(self, item):
        row = self.selected_comparison_row()
        if row and os.path.isfile(row["path"]):
            os.startfile(row["path"])

    def import_selected_style(self):
        row = self.selected_comparison_row()
        if not row:
            return
        name, accepted = QInputDialog.getText(self, "加入画风列表", "英文画风名（已有名字不会覆盖）：", text=self.file_prefix_input.text().strip())
        if not accepted:
            return
        try:
            with open(self._loaded_json_path, encoding="utf-8") as source:
                state = json.load(source)
            base_url, _, model = self.get_config()
            if comparison_inputs(state, model, base_url)[3] != self._comparison_result["input_hash"]:
                raise ValueError("图片或模型已改变，请重新比较")
            state["automatic_comparison"] = self._comparison_result
            import_style_candidate(state, row["id"], name.strip(), "conf/config-styles.json", "data/style-ref", allow_excluded=True)
            if self.styles_reload_callback:
                self.styles_reload_callback()
            self.log_msg(f"已加入画风列表：{name}，来源 {row['id']}；完整描述、GPT 短版、重绘条款和原始画风参考图已保存。")
            QMessageBox.information(self, "已加入", f"{name} 已加入画风选择，参考图已复制保存。")
        except Exception as exc:
            QMessageBox.warning(self, "无法导入", str(exc))

    def _get_image_paths(self):
        paths = []
        for i in range(self.image_list.count()):
            path = self.image_list.item(i).data(Qt.ItemDataRole.UserRole)
            if path and os.path.isfile(path):
                paths.append(path)
        return paths

    def import_dataset_manifest(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 agent 的 selection-manifest.json", "", "JSON Files (*.json)")
        if not path:
            return
        dialog = StyleDatasetImportDialog(path, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.validated:
            return
        try:
            imported = materialize_dataset(dialog.validated, "data/style-datasets")
            self.apply_dataset_selection(imported, path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "筛图清单导入失败", str(exc))

    def apply_dataset_selection(self, imported, source_manifest):
        self.clear_imported_state()
        self._dataset_selection = {**imported, "source_manifest": os.path.abspath(source_manifest)}
        self.image_list.set_image_paths(imported["image_paths"])
        self._loaded_image_paths = list(imported["image_paths"])
        self.file_prefix_input.setText(imported["style_name"])
        self.test_ref_input.setText(imported["reference_path"])
        self._output_dir = ""  # 开始新的画风训练，不接续旧结果目录。
        self.import_status_label.setText(f"Agent 筛图：{len(imported['image_paths'])} 张")
        self.log_msg("已导入筛图清单并复制入选图片：" + imported["directory"])
        self.log_msg("源图保留。请填写固定测试主体并设置轮次，再开始训练。")

    def browse_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        for f in files:
            self.image_list.add_image_item(f)

    def clear_images(self):
        self.image_list.clear()
        self._loaded_image_paths = []

    def _browse_test_reference(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择每轮对照使用的画风参考图", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if path:
            self.test_ref_input.setText(path)

    def _on_test_gen_toggled(self, checked):
        if self.on_test_gen_changed:
            self.on_test_gen_changed(bool(checked))

    def _on_test_prompt_changed(self):
        if self.on_test_prompt_changed:
            self.on_test_prompt_changed(self.test_prompt_input.text())

    def set_test_gen_default(self, checked):
        self.enable_test_gen_cb.blockSignals(True)
        self.enable_test_gen_cb.setChecked(bool(checked))
        self.enable_test_gen_cb.blockSignals(False)

    def set_test_prompt_default(self, text):
        if text and not self.test_prompt_input.text():
            self.test_prompt_input.blockSignals(True)
            self.test_prompt_input.setText(str(text).strip())
            self.test_prompt_input.blockSignals(False)

    def import_existing_json(self):
        json_path, _ = QFileDialog.getOpenFileName(
            self, "选择已有的训练结果 JSON", "",
            "JSON Files (*.json);;All Files (*.*)"
        )
        if not json_path:
            return

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                existing_state = json.load(f)
        except Exception as e:
            QMessageBox.warning(self, "导入失败", f"无法读取 JSON 文件:\n{e}")
            return

        if not isinstance(existing_state, dict):
            QMessageBox.warning(self, "格式错误", "JSON 文件格式不正确。")
            return

        iterations = existing_state.get("iterations", [])
        if not iterations:
            QMessageBox.warning(self, "数据为空", "JSON 文件中没有迭代记录。")
            return

        dataset_images = existing_state.get("dataset", {}).get("images", [])
        if dataset_images:
            existing_dataset = [p for p in dataset_images if os.path.isfile(p)]
            if not existing_dataset:
                QMessageBox.warning(
                    self, "图片路径失效",
                    "JSON 中记录的图片路径在当前环境下均不存在。\n"
                    "您仍需手动添加图片到下方列表，但迭代历史将被加载。"
                )
            else:
                self.image_list.set_image_paths(existing_dataset)
                self._loaded_image_paths = existing_dataset

        self._existing_state = existing_state
        self.total_rounds_spin.setValue(3)
        self.images_per_round_spin.setValue(int((existing_state.get("parameters") or {}).get("images_per_round", 4)))
        self.repaint_style_ref_cb.setChecked((existing_state.get("parameters") or {}).get("repaint_reference_mode", "style") == "style")
        test_record = existing_state.get("final_test_images") or next(iter((existing_state.get("test_images") or {}).values()), {})
        self.test_prompt_input.setText(test_record.get("test_prompt", ""))
        self.test_ref_input.setText(test_record.get("style_reference", ""))
        self.enable_test_gen_cb.setChecked(any((test_record.get("generated_files") or {}).values()))
        self._dataset_selection = existing_state.get("dataset_selection")
        self._loaded_json_path = json_path
        self._comparison_result = {}
        self.import_style_btn.setEnabled(False)
        self.score_table.setRowCount(0)
        cached = existing_state.get("automatic_comparison")
        review_status = existing_state.get("automatic_comparison_status") or {}
        if review_status.get("status") == "failed":
            self.on_comparison_completed({}, f"已完成 {review_status.get('evaluated', 0)}/{review_status.get('expected', 0)} 个候选；" + review_status.get("error", ""))
        elif cached:
            self.on_comparison_completed(cached, "")
        self._deep_result = {}
        self.deep_table.setRowCount(0)
        self.deep_face_table.setRowCount(0)
        self.deep_details.setPlainText(LIMITS)
        if existing_state.get("deep_feature_comparison"):
            self.on_deep_completed(existing_state["deep_feature_comparison"], "")

        # 从文件名或状态中提取画风前缀，自动填入输入框
        basename = os.path.basename(json_path)
        suffix = "_style_iter_result.json"
        if basename.endswith(suffix) and len(basename) > len(suffix):
            filename_prefix = basename[:-len(suffix)]
        else:
            filename_prefix = ""

        # 若状态中尚未记录 file_prefix，自动补写
        state_prefix = existing_state.get("file_prefix", "")
        if not state_prefix and filename_prefix:
            existing_state["file_prefix"] = filename_prefix
            self.log_msg(f"  已从文件名恢复 file_prefix: \"{filename_prefix}\"（原文件保留）")

        # 自动填入前缀输入框
        prefix_to_fill = state_prefix or filename_prefix
        if prefix_to_fill:
            self.file_prefix_input.setText(prefix_to_fill)

        # Filter only numeric rounds for display
        numeric_rounds = [it.get("round", 1) for it in iterations
                          if isinstance(it.get("round", 1), (int, float))]
        last_round = int(max(numeric_rounds)) if numeric_rounds else 0
        total_steps = len(iterations)
        self.import_status_label.setText(
            f"已导入: {os.path.basename(json_path)} "
            f"(已完成 {last_round} 轮, {total_steps} 个步骤)"
        )
        self.clear_import_btn.setEnabled(True)
        self.log_msg(f"📂 已导入训练状态: {os.path.basename(json_path)}")
        self.log_msg(f"   已完成 {last_round} 轮, 共 {total_steps} 个步骤。")

        final_prompts = existing_state.get("final_art_style_prompts", "")
        if final_prompts:
            self.result_edit.setPlainText(format_style_prompt_package(
                final_prompts, existing_state.get("prompt_variants") or {}))

        if dataset_images:
            missing_images = [p for p in dataset_images if not os.path.isfile(p)]
            if missing_images:
                self.log_msg(f"   ⚠️ {len(missing_images)} 张图片路径已失效，请手动添加。")

    def clear_imported_state(self):
        self._deep_result = {}
        self.deep_table.setRowCount(0)
        self.deep_face_table.setRowCount(0)
        self.deep_details.setPlainText(LIMITS)
        self._existing_state = None
        self._output_dir = ""
        self.total_rounds_spin.setValue(5)
        self.repaint_style_ref_cb.setChecked(False)
        self._loaded_json_path = ""
        self._loaded_image_paths = []
        self._imported_prompts = ""
        self._dataset_selection = None
        self._comparison_result = {}
        self.import_style_btn.setEnabled(False)
        self.score_table.setRowCount(0)
        self.score_details.clear()
        self.import_status_label.setText("")
        self.clear_import_btn.setEnabled(False)
        self.import_prompts_btn.setText("📝 导入已有 Prompts")
        self.import_status_label.setStyleSheet("color: #1b8f3a; font-weight: bold;")
        self.log_msg("已清除导入的训练状态。")

    def import_prompts_text(self):
        from PyQt6.QtWidgets import QInputDialog
        text, ok = QInputDialog.getMultiLineText(
            self, "导入已有 Prompts",
            "请粘贴已有的艺术风格 Prompts 文本：\n\n这些 Prompts 将作为训练起点，从 Round 1 开始迭代优化。",
            self._imported_prompts if self._imported_prompts else ""
        )
        if not ok or not text.strip():
            return
        self._imported_prompts = text.strip()
        self.import_status_label.setText("已导入外部 Prompts (将从 Round 1 开始训练)")
        self.import_status_label.setStyleSheet("color: #c77d0f; font-weight: bold;")
        self.import_prompts_btn.setText("📝 已导入 Prompts ✏️")
        self.clear_import_btn.setEnabled(True)
        self.result_edit.setPlainText(self._imported_prompts)
        self.log_msg(f"📝 已导入外部 Prompts 作为训练起点 ({len(self._imported_prompts)} 字符)。")
        self.log_msg(f"   将从 Round 1 开始迭代优化。")

    def log_msg(self, text):
        append_log_line(self.log_text, text)

    def set_task_state(self, state, detail=""):
        set_task_status(self.status_label, state, detail)

    def set_running_state(self, running, cancelling=False):
        self.deep_btn.setEnabled(not running)
        self.face_regions_btn.setEnabled(not running)
        self.deep_auto_regions.setEnabled(not running)
        self.deep_device_combo.setEnabled(not running)
        self.compare_btn.setEnabled(not running)
        self.resume_btn.setEnabled(not running)
        self.import_style_btn.setEnabled(not running and bool(self.selected_comparison_row()))
        self.analyze_btn.setEnabled(not running)
        self.add_btn.setEnabled(not running)
        self.import_selection_btn.setEnabled(not running)
        self.clear_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running and (not cancelling))
        self.import_json_btn.setEnabled(not running)
        self.clear_import_btn.setEnabled(not running and bool(self._existing_state or self._imported_prompts))
        self.import_prompts_btn.setEnabled(not running)
        self.total_rounds_spin.setEnabled(not running)
        self.images_per_round_spin.setEnabled(not running)
        self.enable_test_gen_cb.setEnabled(not running)
        self.repaint_style_ref_cb.setEnabled(not running)
        self.test_prompt_input.setEnabled(not running)
        self.test_ref_input.setEnabled(not running)
        self.test_ref_btn.setEnabled(not running)
        self.file_prefix_input.setEnabled(not running)

        if not running:
            self.progress_label.setText("")

    def start_analysis(self):
        image_paths = self._get_image_paths()

        missing_prompt_files = get_style_analyzer_missing_prompt_files()
        if missing_prompt_files:
            missing_text = "\n".join(missing_prompt_files)
            QMessageBox.warning(self, "缺少 Prompt 文件", f"以下 Prompt 文件不存在，请补齐后再执行：\n{missing_text}")
            self.log_msg(f"❌ 缺少 Prompt 文件，已中止：\n{missing_text}")
            return

        if not image_paths and not self._loaded_image_paths:
            QMessageBox.information(self, "提示", "请至少添加两张同画风图片。")
            return

        # Use loaded paths if image list is empty but we have loaded state
        effective_paths = image_paths if image_paths else self._loaded_image_paths
        if len(effective_paths) < 2:
            QMessageBox.warning(
                self, "参考图不足",
                "多图共性提取至少需要两张同画风参考图；单张图片无法区分画风共性与角色、服装或场景内容。")
            return

        total_rounds = self.total_rounds_spin.value()
        images_per_round = self.images_per_round_spin.value()

        # Validate file prefix
        file_prefix = self.file_prefix_input.text().strip()
        if not file_prefix:
            QMessageBox.warning(self, "缺少画风前缀", "请填写「画风前缀」字段（必填）。\n\n该前缀用于区分不同画风的 JSON 文件名，例如 cyberpunk、watercolor。")
            return

        # Basic sanitization: reject suspicious characters
        invalid_chars = set(r'\/:*?"<>|')
        if any(c in file_prefix for c in invalid_chars):
            QMessageBox.warning(self, "无效前缀", f"画风前缀不能包含以下字符：\\ / : * ? \" < > |")
            return

        if len(effective_paths) < images_per_round:
            reply = QMessageBox.warning(
                self, "图片数量不足",
                f"数据集仅有 {len(effective_paths)} 张图片，但每轮需要检查 {images_per_round} 张。\n\n"
                f"请添加更多图片或将「每轮检查图片数」调整为 ≤ {len(effective_paths)}。",
                QMessageBox.StandardButton.Ok
            )
            return

        base_url, api_key, model_name = self.get_config()

        if not api_key or not model_name:
            QMessageBox.warning(self, "缺少配置", "请确保在【全局配置】中配置了文本分析的 API Key 和模型！")
            return

        # Test generation validation
        enable_test_gen = self.enable_test_gen_cb.isChecked()
        test_prompt = self.test_prompt_input.text().strip()
        if enable_test_gen and not test_prompt:
            QMessageBox.warning(self, "缺少测试提示词", "已勾选「每轮结束后生成测试图片」，但未输入测试提示词。\n请在下方输入框填写测试提示词，或取消勾选测试生图。")
            return
        test_style_ref_path = self.test_ref_input.text().strip()
        if enable_test_gen and test_style_ref_path and not os.path.isfile(test_style_ref_path):
            QMessageBox.warning(self, "参考图无效", "测试画风参考图不存在，请重新选择或清空以使用列表第一张。")
            return

        # Image generation config for test images
        img_api_type = ""
        img_model_name = ""
        img_instructions = ""
        # 两条图片通道分别读取 aigc2d / aigc-2d-gpt 节点；测试比例跟随画风参考图。
        # 旧的 get_img_config 只表示一个当前全局节点，不能同时代表两条通道。
        img_aspect_ratio = "auto"

        timeout_seconds = int(self.get_timeout()) if self.get_timeout else 120
        timeout_seconds = max(1, timeout_seconds)
        self._output_dir = new_style_run_directory(file_prefix, self._loaded_json_path if self._existing_state else "")
        if self._existing_state:
            self._existing_state = copy.deepcopy(self._existing_state)
            self._existing_state.setdefault("resume_origin", {}).update(
                source_json=os.path.abspath(self._loaded_json_path),
                previous_completed_round=last_completed_round(self._existing_state))

        self.set_running_state(True)
        self.set_task_state("running", f"准备迭代 {total_rounds} 轮")
        self.log_msg(f"\n{'=' * 60}")
        self.log_msg(f"开始多轮迭代画风提取：共 {total_rounds} 轮，每轮检查 {images_per_round} 张图片。")
        self.log_msg(f"数据集: {len(effective_paths)} 张图片。")
        self.result_edit.clear()
        self.progress_label.setText("准备中…")

        self.thread = StyleIterativeWorkerThread(
            image_paths=effective_paths,
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            total_rounds=total_rounds,
            images_per_round=images_per_round,
            existing_state=self._existing_state,
            output_dir=self._output_dir,
            timeout_seconds=timeout_seconds,
            enable_test_gen=enable_test_gen,
            test_prompt=test_prompt,
            img_api_type=img_api_type,
            img_model_name=img_model_name,
            img_instructions=img_instructions,
            img_aspect_ratio=img_aspect_ratio,
            file_prefix=file_prefix,
            seed_prompts=self._imported_prompts if not self._existing_state else "",
            test_style_ref_path=test_style_ref_path,
            repaint_reference_mode="style" if self.repaint_style_ref_cb.isChecked() else "none",
            dataset_selection=({**self._dataset_selection,
                "manual_image_list_modified": effective_paths != self._dataset_selection.get("image_paths")}
                if self._dataset_selection else None),
        )
        self.thread.log_signal.connect(self.log_msg)
        self.thread.progress_signal.connect(self.progress_label.setText)
        self.thread.finish_signal.connect(self.on_analysis_finished)
        self.thread.save_signal.connect(self._on_save_signal)
        self.thread.start()

    def cancel_analysis(self):
        if self.deep_thread is not None:
            self.deep_thread.requestInterruption()
            self.set_running_state(True, cancelling=True)
            self.log_msg("已请求停止本地深度指标进程。")
            return
        if self.comparison_thread is not None:
            self._run_deep_after_comparison = False
            self.comparison_thread.requestInterruption()
            self.log_msg("已请求取消比较，等待当前评分请求结束。")
            return
        if self.thread is None:
            self.log_msg("当前没有正在运行的任务。")
            return
        self.thread.request_cancel()
        self.set_running_state(True, cancelling=True)
        self.set_task_state("cancelling", "等待当前步骤结束")
        self.log_msg("已请求取消任务，等待当前步骤结束...")

    def _on_save_signal(self, output_path, result_text):
        self.output_path_label.setText(f"最新保存: {output_path}")
        self.open_output_dir_btn.setEnabled(True)
        if result_text:
            self.result_edit.setPlainText(result_text)

    def on_analysis_finished(self, status, text, output_path):
        self._deep_result = {}
        self.deep_table.setRowCount(0)
        self.deep_face_table.setRowCount(0)
        self.deep_details.setPlainText(LIMITS)
        thread = self.thread
        self.thread = None
        self.set_running_state(False)

        if thread is not None:
            thread.deleteLater()

        self._output_dir = os.path.dirname(output_path) if output_path else ""
        self._loaded_json_path = output_path or ""
        if output_path and os.path.isfile(output_path):
            try:
                with open(output_path, encoding="utf-8") as source:
                    latest = json.load(source)
                if latest.get("iterations"):
                    self._existing_state = latest
                    self.total_rounds_spin.setValue(3)
                    if latest.get("analysis_warnings"):
                        self.log_msg("分析包含低置信记录，详见报告：" + json.dumps(latest["analysis_warnings"], ensure_ascii=False))
            except (OSError, ValueError):
                pass
        self.output_path_label.setText(f"输出文件: {output_path}" if output_path else "")
        self.open_output_dir_btn.setEnabled(bool(output_path))

        if status == "success" and text:
            self.result_edit.setPlainText(text)
            final_status = "not_run"
            if output_path:
                try:
                    with open(output_path, encoding="utf-8") as source:
                        final_status = (json.load(source).get("final_test_images") or {}).get(
                            "status", "not_run")
                except (OSError, ValueError):
                    final_status = "not_run"
            labels = {"success": "三路已出图", "partial": "部分成功", "failed": "失败",
                      "not_run": "未测试", "running": "未完成"}
            summary = "提取完成；终审版本测试：" + labels.get(final_status, "未测试")
            self.set_task_state("error" if final_status in ("partial", "failed", "running")
                                else "success", summary)
            self.progress_label.setText(summary)
            self.log_msg("多轮迭代画风提取完成。")
            if getattr(self, "auto_compare_cb", None) is not None and self.auto_compare_cb.isChecked() and output_path and final_status != "not_run":
                self.start_comparison()
            elif getattr(self, "auto_deep_cb", None) is not None and self.auto_deep_cb.isChecked() and output_path and final_status in ("success", "partial"):
                self.start_deep_comparison()
        elif status == "cancelled":
            self.set_task_state("cancelled", "任务已取消")
            if text:
                self.result_edit.setPlainText(text)
        else:
            self.set_task_state("error", "请查看任务日志")
            if text:
                self.result_edit.setPlainText(text)
            if status != "cancelled":
                QMessageBox.warning(self, "错误", "分析过程中发生错误，请查看任务日志。")

    def _open_output_dir(self):
        import subprocess
        target_dir = self._output_dir
        if not target_dir or not os.path.isdir(target_dir):
            if self.output_path_label.text():
                candidate = self.output_path_label.text().replace("输出文件: ", "").replace("最新保存: ", "").strip()
                if candidate:
                    target_dir = os.path.dirname(candidate)
        if target_dir and os.path.isdir(target_dir):
            try:
                os.startfile(target_dir)
            except Exception:
                subprocess.run(["explorer", target_dir], shell=True)
        else:
            QMessageBox.information(self, "提示", "输出目录尚不存在。")
