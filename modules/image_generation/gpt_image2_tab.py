"""gpt-image-2 专用 Tab（同一界面切换 new.aigc2d / autodl 两个站点）。

- 站点下拉：
  - `new.aigc2d` → `apis.aigc-2d-gpt`，走 `generate_image_aigc2d_gpt`（按画幅比例计算尺寸）
  - `autodl` → `apis.autodl`，走 `generate_image_openai_image`（尺寸含 auto / 1792x1024）
- 模式下拉：生图 / 编辑
  - 生图：不挂参考图 → `/v1/images/generations`；挂了参考图 → 自动走 `/v1/images/edits` 垫图
  - 编辑：至少 1 张图
- 两个站点都支持 gpt-image-2，参考图上限 16 张
- 模型下拉列出该站点的 gpt-image 家族（aigc2d 含 2.5 的 flare / sunburst 及其 `-c` 计费版，
  autodl 只有 gpt-image-2）；下拉仍可手输，另有「刷新模型列表」按 `GET /v1/models` 现拉
- 参考图用缩略图网格（`ref_image_grid.RefImageGrid`）展示：可点 × 删除、拖动缩略图调整顺序，
  单击预览（正文有焦点时插入 Image N）、双击打开所在目录；重排自动同步正文图号
- 配置只从 conf/config.json 读取（`apis.*` + 顶层 `gpt_image2` 记忆），不受「设置」里全局 API 类型影响
"""
import json
import logging
import os
import time
import traceback
from copy import deepcopy

from PyQt6.QtCore import Qt, QSize, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap, QTextCursor
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from modules.image_generation.ref_image_grid import RefImageGrid, collect_image_paths
from modules.others.api_backend import (
    CONFIG_DIR,
    GPT_IMAGE2_MAX_REFERENCE_IMAGES,
    GPT_IMAGE2_MODEL_DEFAULT,
    default_gpt_image_model,
    default_gpt_image_quality,
    GPT_IMAGE2_MODEL_NOTES,
    GPT_IMAGE2_OUTPUT_FORMATS,
    GPT_IMAGE2_SITE_AIGC2D,
    GPT_IMAGE2_SITE_API_TYPES,
    GPT_IMAGE2_SITE_AUTODL,
    GPT_IMAGE2_SITE_DEFAULT_SIZES,
    GPT_IMAGE2_SITE_FILE_PREFIXES,
    GPT_IMAGE2_SITE_MODELS,
    GPT_IMAGE2_SITE_SAVE_SUB_DIRS,
    GPT_IMAGE2_SITE_SIZES,
    GPT_IMAGE2_SIZE_SQUARE,
    generate_image_aigc2d_gpt,
    generate_image_openai_image,
    generate_image_repaint,
    get_api_config,
    is_gpt_image_model,
    list_available_models,
    normalize_gpt_image2_size,
    pick_gpt_image2_size_for_images,
    pick_gpt_image_models,
    resolve_images_endpoint,
    resolve_models_endpoint,
    supports_gpt_image_complexity,
)
from utils.gpt_image_size import nearest_gpt_image_aspect
from utils.post_process import DEFAULT_FEATHER, DEFAULT_STRUCTURE_STRENGTH, REGION_LABELS
from utils.gpt_image_optimize import (
    ASPECT_RATIO_AUTO,
    ASPECT_RATIO_OPTIONS as REPAINT_DEFAULT_ASPECT_OPTIONS,
    DEFAULTS as REPAINT_DEFAULTS,
    build_repaint_prompt,
    image_aspect_ratio_label,
    is_auto_aspect_ratio,
    load_config as load_repaint_config,
    plan_output as plan_repaint_output,
    resolve_aspect_ratio,
    save_config as save_repaint_config,
)

# 站点/接口映射统一来自 api_backend（GUI 与 tools/gpt_image2_gen.py 共用一份，避免漂移）
SITE_AIGC2D = GPT_IMAGE2_SITE_AIGC2D
SITE_AUTODL = GPT_IMAGE2_SITE_AUTODL
API_TYPE_BY_SITE = GPT_IMAGE2_SITE_API_TYPES
SAVE_SUB_DIR_BY_SITE = GPT_IMAGE2_SITE_SAVE_SUB_DIRS
CONFIG_STYLES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                 "conf", "config-styles.json")
STYLE_NONE = "默认(无附加)"
FILE_PREFIX_BY_SITE = GPT_IMAGE2_SITE_FILE_PREFIXES
DEFAULT_SIZE_BY_SITE = GPT_IMAGE2_SITE_DEFAULT_SIZES

SIZE_LABELS = {
    "auto": "自动 auto",
    "1024x1024": "方形 1024x1024",
    "1536x1024": "横向 1536x1024",
    "1792x1024": "宽幅 1792x1024",
    "1024x1536": "纵向 1024x1536",
}
SIZE_CHOICES_BY_SITE = {
    site: tuple((SIZE_LABELS.get(value, value), value) for value in sizes)
    for site, sizes in GPT_IMAGE2_SITE_SIZES.items()
}
QUALITY_CHOICES = (
    ("max 最高（2.5）", "max"),
    ("xhigh 超精细（2.5）", "xhigh"),
    ("high 精细(较慢较贵)", "high"),
    ("medium 标准", "medium"),
    ("low 快速草稿", "low"),
    ("auto 服务端默认", "auto"),
)

CONFIG_IMAGE_FILE = os.path.join(CONFIG_DIR, "config.json")   # 图片配置已并入统一 config.json
CONFIG_NODE = "gpt_image2"

MODE_GENERATE = "生图"
MODE_EDIT = "编辑"
# 重绘：以「已有产物」为输入走 Gemini 重绘提线（见 docs/gpt-image-optimize/）
MODE_REPAINT = "重绘(Gemini优化产物)"
MODE_CHOICES = (MODE_GENERATE, MODE_EDIT, MODE_REPAINT)
IMAGE_FILTER = "图片 (*.png *.jpg *.jpeg *.webp *.bmp)"
# 尺寸=自动：按参考图实际比例在 1536x1024 / 1024x1536 / 1024x1024 里挑（宽图不会输出竖图）
SIZE_FOLLOW_INPUT = "auto-follow-input"

# ---------------- 推荐配方（与「图片分析」Tab 的 gpt 通道默认一致）----------------
# 「重绘 + 色调校准（目标=画风参考图）+ 线条加墨」是分析 Tab 实测的默认配方
# （`single_analyzer.ANALYSIS_GPT_UI_DEFAULTS`），本 Tab 以前只有「线条加墨」默认勾上、
# 重绘开关跟固件里的 `enabled:false` 走，等于没有默认；这里补一个可一键恢复的默认配方。
# 结构线叠加 / 局部重绘仍是实验工序（局部重绘有鬼影风险，见 post_process 注释），默认关。
RECOMMENDED_REPAINT_ENABLED = True
RECOMMENDED_POST = {
    "repaint": RECOMMENDED_REPAINT_ENABLED,
    "structure": False,
    "tone": True,
    "tone_target": "style",
    "ink": True,
    # 「衣装重绘」：用户 2026-10-07 明确要求默认带上 —— 直出/重绘后的衣装细节常常散乱，
    # 这一道专用固件重绘是把它画清楚的唯一一步（本地色调/加墨救不了结构）。
    "wardrobe": True,
    "local": False,
    "local_region": "hair",
    "local_feather": DEFAULT_FEATHER,
    "structure_strength": DEFAULT_STRUCTURE_STRENGTH,
}
# 复选框一行的文案里「重绘」这个名字会随模式变（生图/编辑=可选链式重绘，重绘模式=恒定走重绘）。
# 文案刻意短：这些开关是横排的，字太长会把整行撑出横向滚动条（完整解释都在 tooltip 里）。
REPAINT_CHECK_TEXT = {
    MODE_GENERATE: "出图后立即重绘优化",
    MODE_EDIT: "出图后立即重绘优化",
    MODE_REPAINT: "重绘优化（本模式恒定执行）",
}
POST_TOGGLE_TEXT = "▸ 后处理参数（结构线强度 / 局部区域）"
REPAINT_TOGGLE_TEXT = "▸ 重绘参数（模型 / 分辨率 / 比例 / 次数）"


def _read_config_image() -> dict:
    try:
        with open(CONFIG_IMAGE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _set_combo_by_data(combo: QComboBox, value, fallback=None):
    for candidate in (value, fallback):
        if candidate is None:
            continue
        index = combo.findData(candidate)
        if index < 0:
            index = combo.findText(str(candidate))
        if index >= 0:
            combo.setCurrentIndex(index)
            return


def mask_secret(value: str) -> str:
    """把 key/token 打成 sk-abc…wxyz，便于在日志里确认用的是哪把 key 而不泄露。"""
    text = str(value or "")
    if not text:
        return "(空)"
    if len(text) <= 12:
        return text[:2] + "***"
    return f"{text[:6]}…{text[-4:]}(len={len(text)})"


class BackendLogHandler(logging.Handler):
    """把 api_backend 的 logger 记录转发到 Tab 日志栏（含请求 URL / payload / 服务器原始返回 / 错误）。"""

    def __init__(self, sink):
        super().__init__(level=logging.INFO)
        self._sink = sink

    def emit(self, record):
        try:
            self._sink(self.format(record))
        except Exception:
            pass


def format_request_dump(params: dict, api_cfg: dict, site: str, api_type: str, mode: str) -> list:
    """生成提交前的详细日志行（不含明文 key）。"""
    images = list(params.get("image_paths") or [])
    base_url = str(api_cfg.get("base_url") or "")
    endpoint = resolve_images_endpoint(base_url, has_images=bool(images), api_type=api_type)
    complexity = api_cfg.get("complexity") or "auto"
    complexity_label = f"complexity={complexity}  " if (
        site == SITE_AIGC2D and supports_gpt_image_complexity(params.get("model"))) else ""
    lines = [
        f"[请求] 站点={site}  API类型={api_type}  模式={mode}",
        f"[请求] 端点={endpoint}  （{'参考图≥1 → /images/edits' if images else '无参考图 → /images/generations'}）",
        f"[请求] 模型={params.get('model')}  尺寸={params.get('size')}  画质={params.get('quality') or '(配置默认)'}  "
        f"{complexity_label}格式={params.get('output_format') or '(配置默认)'}  张数={params.get('n', 1)}",
        f"[请求] base_url={base_url or '(未配置)'}  api_key={mask_secret(api_cfg.get('api_key'))}  "
        f"timeout={api_cfg.get('timeout', '(默认)')}s  max_retries={api_cfg.get('max_retries', 1)}",
    ]
    prompt = str(params.get("prompt") or "")
    lines.append(f"[请求] prompt（{len(prompt)} 字）: {prompt[:200]}{'…' if len(prompt) > 200 else ''}")
    if images:
        lines.append(f"[请求] 参考图 {len(images)} 张:")
        for index, path in enumerate(images, 1):
            size_text = f"{os.path.getsize(path)} bytes" if os.path.isfile(path) else "文件不存在!"
            lines.append(f"        - 图{index}: {path}  ({size_text})")
    else:
        lines.append("[请求] 参考图: 无")
    return lines


class ResizableImagePreview(QLabel):
    """原图留在控件内部，缩放不参与父布局尺寸计算。"""
    clicked = pyqtSignal()
    def __init__(self, parent=None):
        super().__init__("预览", parent)
        self._original_pixmap = QPixmap()
        self.setMinimumSize(160, 80)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("border: 1px solid #888;")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not self._original_pixmap.isNull():
            self.clicked.emit()
        super().mousePressEvent(event)

    def sizeHint(self):
        return QSize(160, 80)

    def minimumSizeHint(self):
        return QSize(160, 80)

    def setText(self, text):
        self._original_pixmap = QPixmap()
        super().setText(text)

    def setPixmap(self, pixmap):
        self._original_pixmap = pixmap
        self._fit_image()

    def _fit_image(self):
        if not self._original_pixmap.isNull():
            super().setPixmap(self._original_pixmap.scaled(
                self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_image()


class ProductImageDialog(QDialog):
    """Full image viewer with selectable path and explicit zoom controls."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.resize(1000, 800)
        layout = QVBoxLayout(self)
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        layout.addWidget(self.path_edit)
        controls = QHBoxLayout()
        self.zoom_label = QLabel()
        for label, callback in (('适应窗口', self.fit), ('100%', lambda: self.zoom(1)),
                                ('放大 +', lambda: self.zoom(self.scale * 1.25)),
                                ('缩小 −', lambda: self.zoom(self.scale / 1.25)),
                                ('复制路径', lambda: QApplication.clipboard().setText(self.path_edit.text()))):
            button = QPushButton(label)
            button.clicked.connect(callback)
            controls.addWidget(button)
        controls.addWidget(self.zoom_label)
        layout.addLayout(controls)
        self.scroll = QScrollArea()
        self.image_label = QLabel()
        self.scroll.setWidget(self.image_label)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.scroll, stretch=1)
        self.original = QPixmap()
        self.scale = 1

    def load_image(self, path):
        self.original = QPixmap(path)
        self.path_edit.setText(os.path.abspath(path))
        self.path_edit.setToolTip(os.path.abspath(path))
        self.setWindowTitle('产物大图 — ' + os.path.basename(path))
        self.zoom(1)
        QTimer.singleShot(0, self.fit)

    def zoom(self, scale):
        if self.original.isNull():
            return
        self.scale = max(0.05, min(8, scale))
        pixmap = self.original.scaled(self.original.size() * self.scale,
                                      Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(pixmap)
        self.image_label.resize(pixmap.size())
        self.zoom_label.setText(f'{self.scale:.0%}')

    def fit(self):
        if not self.original.isNull():
            size = self.scroll.viewport().size()
            self.zoom(min(size.width() / self.original.width(), size.height() / self.original.height()))


class PricingWorker(QThread):
    """后台拉价目表（/api/pricing），避免首屏卡在网络请求上。"""
    done = pyqtSignal(bool)

    def run(self):
        try:
            from utils.cost_estimate import fetch_pricing
            pricing = fetch_pricing()
            ok = bool((pricing or {}).get("models"))
        except Exception:  # noqa: BLE001
            ok = False
        self.done.emit(ok)


class PostProcessWorker(QThread):
    """后台跑勾选的后处理工序（结构线叠加 / 局部重绘+羽化贴回 / 衣装重绘 / 色调校准 / 线条加墨）。"""
    log = pyqtSignal(str)
    done = pyqtSignal(list)

    def __init__(self, paths, steps, firmware=None, parent=None, style_ref_path=None):
        super().__init__(parent)
        self.paths = list(paths or [])
        self.steps = steps or {}
        self.firmware = firmware
        self.style_ref_path = style_ref_path

    def run(self):
        try:
            from utils.post_process import run_pipeline
            # 通用 `firmware` 只喂给「重绘提线 / 局部重绘」；「衣装重绘」有自己的专用固件
            # （`steps["wardrobe"]["firmware"]`），在 run_pipeline 里优先取它。
            result = run_pipeline(self.paths, self.steps, firmware=self.firmware,
                                  log_callback=self.log.emit, style_ref_path=self.style_ref_path)
        except Exception as exc:  # noqa: BLE001 - 后处理失败不能让结果列表空掉
            self.log.emit(f"[后处理] 失败，改为使用重绘/生图原始产物：{type(exc).__name__}: {exc}")
            result = list(self.paths)
        self.done.emit(result)


class RefineRetryWorker(QThread):
    log = pyqtSignal(str)
    done = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, record_path, stage, force, parent=None, audit_only=False):
        super().__init__(parent)
        self.record_path, self.stage, self.force = record_path, stage, force
        self.audit_only = audit_only

    def run(self):
        try:
            from utils.gpt_image_refine import refine_image
            path = refine_image('', image_options={}, resume_record=self.record_path,
                                start_stage=self.stage, force_candidate=self.force,
                                resume_audit_only=self.audit_only,
                                log_callback=self.log.emit, cancel_check=self.isInterruptionRequested)
            from utils.refine_delivery import deliver_refine
            paths = deliver_refine(path, self.record_path, getattr(self, 'delivery_recipe', {'steps': {}, 'style_ref_path': ''}), self.log.emit)
            self.done.emit(paths)
        except Exception as exc:
            self.error.emit(f'{type(exc).__name__}: {exc}')


class GptImage2Worker(QThread):
    """按站点调用对应后端；aigc2d 通道才支持取消与实时日志。

    当 `repaint_params` 非空时走「生图 → 重绘」链：先出图，再逐张送去 Gemini 重绘提线，
    **以重绘产物作为最终产物**（原始产物路径仍会写进日志，便于回溯 / 对比）。
    """

    log = pyqtSignal(str)
    done = pyqtSignal(list)
    error = pyqtSignal(str)
    raw_done = pyqtSignal(list)   # 链式模式下先回传「未重绘的原始产物」

    def __init__(self, backend, params: dict, parent=None, repaint_params: dict = None, color_record=None, wardrobe_spec=None):
        super().__init__(parent)
        self.backend = backend
        self.params = dict(params or {})
        self.repaint_params = dict(repaint_params) if repaint_params else None
        self.color_record = color_record or {}
        self.wardrobe_spec = dict(wardrobe_spec or {})

    def run(self):
        params = dict(self.params)
        backend_name = getattr(self.backend, "__name__", str(self.backend))
        if self.backend is generate_image_aigc2d_gpt:
            params.setdefault("cancel_check", lambda: self.isInterruptionRequested())
            params.setdefault("log_callback", lambda message: self.log.emit(str(message)))

        # 把 api_backend 的 logger 接到日志栏：请求 URL / 请求体 / 服务器原始返回 / 错误原因都会出现
        handler = BackendLogHandler(lambda message: self.log.emit(message))
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", datefmt="%H:%M:%S"))
        backend_logger = logging.getLogger("whatai_logger")
        backend_logger.addHandler(handler)
        started = time.perf_counter()
        self.log.emit(f"[后端] 调用 {backend_name}(...) ...")
        try:
            files = self.backend(**params)
            elapsed = time.perf_counter() - started
            if isinstance(files, dict):
                files = files.get("saved_files") or []
            saved = [p for p in (files or []) if p]
            from utils.wardrobe import record_wardrobe_outputs
            record_wardrobe_outputs(saved, self.wardrobe_spec, params.get("prompt", ""))
            from utils.theme_color import record_outputs
            record_outputs(self.color_record, saved)
            from utils.style_generation import save_style_records
            save_style_records(saved, getattr(self, "style_record", None))
            if saved:
                self.log.emit(f"[后端] 成功返回 {len(saved)} 张，耗时 {elapsed:.1f}s")
            else:
                self.log.emit(
                    f"[后端] 返回 0 张图片，耗时 {elapsed:.1f}s —— 失败原因见上方后端日志"
                    "（HTTP 状态码 / 服务器原始返回 / data 节点缺失 / 审核拦截 / 网络异常）"
                )
                self.done.emit([])
                return
            if not self.repaint_params:
                self.done.emit(saved)
                return

            self.raw_done.emit(list(saved))
            rp = dict(self.repaint_params)
            rp.setdefault("cancel_check", lambda: self.isInterruptionRequested())
            rp.setdefault("log_callback", lambda message: self.log.emit(str(message)))
            rp["return_metadata"] = False
            rp_started = time.perf_counter()
            self.log.emit(f"===== 进入重绘阶段：{len(saved)} 张待优化（模型 {rp.get('model')} @{rp.get('resolution')}）=====")
            repainted = generate_image_repaint(source_paths=saved, **rp)
            repainted = [p for p in (repainted or []) if p]
            record_wardrobe_outputs(repainted, self.wardrobe_spec, rp.get("prompt", ""), stage="repaint")
            self.log.emit(
                f"[重绘] 完成 {len(repainted)}/{len(saved)} 张，耗时 {time.perf_counter() - rp_started:.1f}s"
            )
            if not repainted:
                self.log.emit("[重绘] 未产出重绘结果，已回退为以原始生图产物作为结果。")
                self.done.emit(list(saved))
                return
            self.done.emit(list(repainted))
        except Exception as exc:  # noqa: BLE001 - 线程内异常统一回传 UI
            elapsed = time.perf_counter() - started
            from utils.theme_color import record_failure
            try:
                record_failure(self.color_record, type(exc).__name__)
            except OSError as record_exc:
                self.log.emit(f"[配色记录] 未能保存失败状态: {type(record_exc).__name__}")
            self.log.emit(f"[后端] 抛异常（耗时 {elapsed:.1f}s）: {type(exc).__name__}: {exc}")
            self.log.emit(traceback.format_exc())
            self.error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            backend_logger.removeHandler(handler)


class ModelListWorker(QThread):
    """后台拉取站点模型列表（`GET /v1/models`），避免刷新按钮卡住界面。"""

    done = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, api_type: str, config_path: str = None, timeout: int = 20, parent=None):
        super().__init__(parent)
        self.api_type = api_type
        self.config_path = config_path
        self.timeout = timeout

    def run(self):
        try:
            models = list_available_models(
                api_type=self.api_type, config_path=self.config_path, timeout=self.timeout
            )
            self.done.emit(list(models or []))
        except Exception as exc:  # noqa: BLE001 - 线程内异常统一回传 UI
            self.error.emit(f"{type(exc).__name__}: {exc}")


class GptImage2Widget(QWidget):
    SIZE_FOLLOW_INPUT = SIZE_FOLLOW_INPUT          # 尺寸=自动（跟随参考图比例）
    """gpt-image-2 生图 / 编辑台（new.aigc2d 与 autodl 双站点）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._post_worker = None
        self._post_retry_available = False
        self._model_worker = None
        self._live_models = {}
        self._loading = False
        # 重绘模式会把固件正文填进提示词框；这里记录"上次填的是哪份固件"和"进入前的原文"
        self._repaint_last_preset = ""
        self._mode_prompt_backup = ""
        self._mode_prompt_active = ""
        self.setAcceptDrops(True)
        self.initUI()
        self.load_defaults()
        self._refresh_workflow_controls()
        self.refresh_api_hint()
        # 长度护栏 + 成本估算（先用内置价目快照显示，首次显示窗口时再拉一次网络价目刷新）
        self._connect_budget_signals()
        self.model_combo.currentTextChanged.connect(self._refresh_complexity_control)
        self._refresh_budget()

    def showEvent(self, event):  # noqa: N802 - Qt 命名
        super().showEvent(event)
        self._start_pricing_refresh()

    def _connect_budget_signals(self):
        """勾选框 / 画质 / 尺寸 / 参考图变化都会影响长度与成本估算，统一挂到刷新上。"""
        for widget, signal in ((getattr(self, "repaint_check", None), "toggled"),
                               (getattr(self, "structure_check", None), "toggled"),
                               (getattr(self, "local_repaint_check", None), "toggled"),
                               (getattr(self, "post_tone_check", None), "toggled"),
                               (getattr(self, "post_ink_check", None), "toggled"),
                               (getattr(self, "quality_combo", None), "currentIndexChanged"),
                               (getattr(self, "model_combo", None), "currentTextChanged"),
                               (getattr(self, "size_combo", None), "currentIndexChanged"),
                               (getattr(self, "site_combo", None), "currentIndexChanged")):
            if widget is not None:
                getattr(widget, signal).connect(lambda *_: self._refresh_budget())

        # 功能开关本身常驻可见，勾选即生效；这里只补"参数状态变化要提示/落盘"的两类联动
        self.post_tone_target.currentIndexChanged.connect(self._on_tone_target_changed)
        self.post_ink_check.toggled.connect(lambda _c: self.save_defaults())

    @property
    def image_paths(self) -> list:
        """当前参考图路径（顺序即提交给 `/images/edits` 的 image[] 顺序）。"""
        return self.image_grid.paths()

    # ---------------- UI ----------------
    def initUI(self):
        # Configuration loading can report errors before the log row is added.
        self.log_view = QPlainTextEdit(self)
        layout = QVBoxLayout(self)

        # 顶部参数区：**宽屏横排**（2026-09-30 用户反馈「上半部分高度不够」后压缩）。
        # 原来这里是 QFormLayout 一行一个控件（站点/模式/模型/尺寸/尺寸提示/画质/输出格式/张数 = 8 行），
        # 直排吃掉了上半屏，把队列与日志挤下去。现在是 3 行：
        #   行 0 = 站点 | 模式              行 1 = 模型(+刷新) | 尺寸(+自动尺寸提示)
        #   行 2 = 画质 | 输出格式 | 张数
        # 每行一个 QHBoxLayout（纵向 Fixed）—— **不要用 QGridLayout**：它的 minimumSize 比你按列
        # 量出来的实际需求还大 20%（实测 1078 vs 整页 ~890），会平白给整页加一条横向滚动条。
        top = QVBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)

        def _line():
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            return row

        def _fixed_row(hbox):
            holder = QWidget()
            hbox.setContentsMargins(0, 0, 0, 0)
            holder.setLayout(hbox)
            holder.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            return holder

        def _cell_label(text):
            label = QLabel(text)
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return label

        self.site_combo = QComboBox()
        self.site_combo.addItem(SITE_AIGC2D, SITE_AIGC2D)
        self.site_combo.addItem(SITE_AUTODL, SITE_AUTODL)
        self.site_combo.currentIndexChanged.connect(lambda _index: self.on_site_changed(self.current_site()))

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(list(MODE_CHOICES))
        self.mode_combo.currentTextChanged.connect(self.on_mode_changed)
        self.mode_combo.setToolTip(
            "生图：gpt-image 出图（挂参考图则自动走 edits 垫图）\n"
            "编辑：对已挂的图做 gpt-image 编辑\n"
            "重绘：用 Gemini 3 Pro Image 对已有产物做『重绘提线』——修手、连通发丝、\n"
            "      保住蕾丝/褶皱结构（提示词固件在 prompts/gpt-image-optimize/）"
        )

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)     # 下拉选常见模型，也允许手输新模型名
        self.model_combo.setToolTip(
            "下拉列出该站点可用的 gpt-image 系列（含 2.5 的 flare / sunburst 与 -c 计费版）；\n"
            "也可以直接手输模型名；点「刷新模型列表」按站点接口现拉一次。"
        )
        self.refresh_models_btn = QPushButton("刷新模型列表")
        self.refresh_models_btn.setToolTip("GET {base_url}/v1/models，按站点拉取可用模型")
        self.refresh_models_btn.clicked.connect(self.refresh_models)

        self.size_combo = QComboBox()
        self.size_info_label = QLabel("")
        self.size_info_label.setStyleSheet("color: #666; font-size: 11px;")
        self.size_info_label.setToolTip("实际请求尺寸。GPT Image 2 系列的比例预设按约 207 万像素计算。")

        self.quality_combo = QComboBox()
        for label, value in QUALITY_CHOICES:
            self.quality_combo.addItem(label, value)

        self.output_format_combo = QComboBox()
        self.output_format_combo.addItems(list(GPT_IMAGE2_OUTPUT_FORMATS))

        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 10)
        self.n_spin.setValue(1)

        # 行 0：站点 | 模式
        row0 = _line()
        row0.addWidget(_cell_label("站点:"), 0)
        row0.addWidget(self.site_combo, 3)
        row0.addWidget(_cell_label("模式:"), 0)
        row0.addWidget(self.mode_combo, 3)
        from utils.gpt_workflow_widget import GptWorkflowControls
        self.workflow_controls = GptWorkflowControls(self)
        self.workflow_controls.changed.connect(self._refresh_workflow_controls)
        row0.addWidget(self.workflow_controls)
        top.addWidget(_fixed_row(row0))

        # 行 1：模型 + 刷新 | 尺寸 + 自动尺寸提示
        row1 = _line()
        row1.addWidget(_cell_label("模型:"), 0)
        row1.addWidget(self.model_combo, 4)
        row1.addWidget(self.refresh_models_btn, 1)
        row1.addWidget(_cell_label("尺寸:"), 0)
        row1.addWidget(self.size_combo, 0)
        row1.addWidget(self.size_info_label, 2)
        top.addWidget(_fixed_row(row1))

        # 行 2：画质 | 输出格式 | 张数
        row2 = _line()
        row2.addWidget(_cell_label("画质:"), 0)
        row2.addWidget(self.quality_combo, 3)
        row2.addWidget(_cell_label("输出格式:"), 0)
        row2.addWidget(self.output_format_combo, 2)
        row2.addWidget(_cell_label("张数:"), 0)
        row2.addWidget(self.n_spin, 0)
        self.n_hint_label = QLabel("一次一张")
        self.n_hint_label.setStyleSheet("color: #666; font-size: 11px;")
        self.n_hint_label.setVisible(False)
        row2.addWidget(self.n_hint_label, 0)
        row2.addStretch(1)
        top.addWidget(_fixed_row(row2))
        layout.addLayout(top)

        # ---------------- 产物优化 + 后处理：开关横向排列，参数收进折叠区 ----------------
        # 布局取舍（2026-09-30 用户反馈「上半截全重叠在一起了」后重排）：
        # ① **功能开关（勾选框）全部塞进一行横排**，不再每个开关独占一行 —— 重绘 / 结构线叠加 /
        #    局部重绘 / 色调校准 + 目标 / 线条加墨 / 重试失败步骤 / 恢复推荐 原来是 8 行、
        #    加上顶部 8 行表单，上半屏全被开关占满；② **只有参数**（结构线强度 / 局部区域 / 羽化、
        #    重绘模型 / 分辨率 / 比例 / 次数）留在折叠区里；③ 顶部给一个「恢复推荐」，默认配方与
        #    「图片分析」Tab 的 gpt 通道一致（重绘 + 色调校准(目标=画风参考图) + 线条加墨）。
        # 注意：整块常驻会给 Tab 增加 ~270px 最小高度，一旦超过窗口高度，Qt 就会把可拉伸的
        # prompt_edit 压到最小值（输入框看起来过小）——所以折叠的是参数，不是功能本身。
        self._repaint_config = load_repaint_config()
        self.repaint_check = QCheckBox(REPAINT_CHECK_TEXT[MODE_GENERATE])
        self.repaint_check.setToolTip(
            "默认流程：gpt-image 出图/编辑 → 源图诊断 → 按需针对性修复 → 背景清理 → 独立衣装 → 整体/头发与光照（逐步审计）。\n"
            "诊断识别服装材质，有明确证据时在固定整体修复追加两句英文质感与光照要求。\n"
            "生图和编辑两种模式都支持（gpt-image 出的分辨率都偏低，重绘顺带提分辨率与细节）。\n"
            "自动重绘只发送每张源图作为 Image 1，保留源图自己的画法、构图与内容。\n"
            "优化最多4图5分析（图片360秒、分析180秒），无自动重试；失败回退输入，候选与记录保留。\n"
            "流程已内置独立衣装修复，不重复执行额外衣装后处理；保真效果仍需人工检查。\n"
            "配置 refine_enabled=false 可恢复旧单步保真流程；手动重绘仍使用编辑框指令。\n"
            "原始产物路径会写进日志，方便回头对比。\n"
            "参数与提示词固件：prompts/gpt-image-optimize/（理论见 docs/gpt-image-optimize/）。"
        )
        self.repaint_check.toggled.connect(self.on_repaint_toggled)

        # ---------------- 后处理流水线（每道工序一个勾选框，可任意组合） ----------------
        # 结构线叠加 = 纯本地像素精修（不调模型）；局部重绘 = 按区域裁切重绘再羽化贴回（一次 Gemini 调用）。
        # 实测见 docs/gpt-image-tid-style/README.md §4.20 / §4.21。
        self.structure_check = QCheckBox("结构线叠加（本地）")
        self.structure_check.setToolTip(
            "抽出画面里的长结构边，按局部色调整色后按强度叠回：纯本地、几毫秒、零 API 成本，不改画面内容。\n"
            "实测三族平均骨架段长 +6~22%、端点密度最多 −16%，配色与饱和度几乎不动。"
        )

        self.local_repaint_check = QCheckBox("局部重绘 + 羽化贴回")
        self.local_repaint_check.setToolTip(
            "⛔ 已停用（2026-10-07 用户要求）：裁切→重绘→贴回的废品率奇高 ——\n"
            "模型会在裁切框里重新构图，贴回原坐标就是一块错位内容（历史还出过「多出来的椅子腿 + 水平拼接缝」）。\n"
            "想修细节请用「衣装重绘」（整图、不裁切）或「重绘范围」。\n"
            "手动实验仍可用 CLI：python tools/local_repaint_composite.py --image <图> --region hair"
        )
        self.local_repaint_check.setChecked(False)
        self.local_repaint_check.setEnabled(False)
        # 不再进开关行：控件留着（老配置仍能读写），但不显示，免得误勾
        self.local_repaint_check.setVisible(False)

        self.post_tone_check = QCheckBox("色调校准")
        self.post_tone_check.setToolTip(
            "按参考图匹配亮度/饱和度：目标选画风参考图时画面更深更饱和、线条更清楚（画质优先）；\n"
            "选输入照片则更接近照片原色（色彩保真）。只改亮度/饱和度，不动色相。"
        )
        self.post_tone_target = QComboBox()
        self.post_tone_target.addItem("目标=画风参考图", "style")
        self.post_tone_target.addItem("目标=输入照片", "photo")
        self.post_tone_target.setToolTip("色调校准的目标：画风参考图 = 画质优先；输入照片 = 色彩保真。")

        self.post_ink_check = QCheckBox("线条加墨")
        self.post_ink_check.setToolTip("只把已有线条压深，让线明显深于局部底色 —— 解决「线条看着稀碎」的问题。")

        self.post_wardrobe_check = QCheckBox("衣装重绘")
        self.post_wardrobe_check.setToolTip(
            "自动 refine 已包含整体衣装修复，启用时不重复执行此工序。\n"
            "最后一道 Gemini 重绘：只画角色**全部衣装**（蕾丝/系带/蝴蝶结/靴袜/荷叶边…），\n"
            "解决细节散乱、糊成一团；件数、配色、材质族、装饰位置与遮挡关系保持不变。\n"
            "用的是专用固件 prompts/gpt-image-optimize/wardrobe-repair-system.md ——\n"
            "不套用「重绘提线」那套保守口径（保守口径只修线，不会主动把衣装结构画清楚）。\n"
            "排在「局部重绘」之后、本地「色调校准/加墨」之前。"
        )

        # 后处理失败重试：读取 pipeline-steps/pipeline-manifest.json，从失败节点继续
        self.post_retry_btn = QPushButton("重试失败步骤")
        self.post_retry_btn.setEnabled(False)
        self.post_retry_btn.setToolTip(
            "后处理按「源图保真重绘及内容检查 → 结构线叠加 → 衣装重绘 → 色调校准 → 加墨」执行，每步产物与状态记录在\n"
            "<产物目录>/pipeline-steps/pipeline-manifest.json；\n"
            "某步失败时点这里会跳过已成功的步骤，只重跑失败的那一步。"
        )
        self.post_retry_btn.clicked.connect(self.retry_failed_post_steps)

        self.post_reset_btn = QPushButton("恢复推荐")
        self.post_reset_btn.setToolTip(
            "恢复与「图片分析」Tab 一致的推荐配方：\n"
            "重绘 ✓ / 色调校准 ✓（目标=画风参考图）/ 线条加墨 ✓；结构线叠加与局部重绘默认关。\n"
            "参数同时回到默认（结构线强度 %.2f、羽化 %d）。" % (DEFAULT_STRUCTURE_STRENGTH, DEFAULT_FEATHER)
        )
        self.post_reset_btn.clicked.connect(self.reset_post_defaults)

        # 开关**横排**（两行，按处置顺序分组）；参数（结构线强度 / 局部区域 / 羽化、重绘
        # 模型 / 分辨率 / 比例 / 次数）在下方两个折叠区里，默认收起 —— 否则这些行会把提示词输入框压成一条。
        switch_row = QVBoxLayout()
        switch_row.setContentsMargins(0, 0, 0, 0)
        switch_row.setSpacing(4)

        # 第一行：一次出图之后会动到画面的工序。
        # 「局部重绘 + 羽化贴回」**已停用**（用户 2026-10-07：废品率奇高），控件不再进这一行。
        post_row = QHBoxLayout()
        post_row.setContentsMargins(0, 0, 0, 0)
        post_row.setSpacing(10)
        for widget in (self.repaint_check, self.structure_check):
            post_row.addWidget(widget)
        post_row.addStretch(1)
        # 第二行：本地收尾工序（色调校准 + 目标 / 线条加墨）与两个动作按钮。
        # 「衣装重绘」放这一行的最前面 —— 它是**联网重绘**里最后一道，排在本地工序之前。
        finish_row = QHBoxLayout()
        finish_row.setContentsMargins(0, 0, 0, 0)
        finish_row.setSpacing(10)
        for widget in (self.post_wardrobe_check, self.post_tone_check, self.post_tone_target,
                       self.post_ink_check, self.post_retry_btn, self.post_reset_btn):
            finish_row.addWidget(widget)
        finish_row.addStretch(1)

        switch_row.addLayout(post_row)
        switch_row.addLayout(finish_row)
        self.post_switch_row = QWidget()
        self.post_switch_row.setLayout(switch_row)
        self.post_switch_row.setToolTip(
            "功能开关全部常驻可见（上下两行）：① 出图后的画面工序（重绘 / 结构线叠加 / 局部重绘）；\n"
            "② 联网的「衣装重绘」（最后一道重绘）与本地收尾（色调校准 + 目标、线条加墨）+ 动作按钮。"
        )
        layout.addWidget(self.post_switch_row)

        self.post_toggle_btn = QPushButton(POST_TOGGLE_TEXT)
        self.post_toggle_btn.setCheckable(True)
        self.post_toggle_btn.setToolTip("展开/收起后处理参数；开关本身在上面的横排里。")
        self.post_toggle_btn.toggled.connect(lambda on: self.post_panel.setVisible(bool(on)))

        self.repaint_toggle_btn = QPushButton(REPAINT_TOGGLE_TEXT)
        self.repaint_toggle_btn.setCheckable(True)
        self.repaint_toggle_btn.setToolTip(
            "展开/收起重绘参数；不用的平时收起，输入框才有正常高度。\n"
            "重绘模型默认 gemini-3.1-flash-image（Nano Banana 2）。"
        )
        self.repaint_toggle_btn.toggled.connect(self.on_repaint_panel_toggled)

        # 两个折叠按钮共用一行：参数区本来默认收起，没必要各占一行
        toggle_row = QHBoxLayout()
        toggle_row.setContentsMargins(0, 0, 0, 0)
        toggle_row.setSpacing(10)
        toggle_row.addWidget(self.post_toggle_btn)
        toggle_row.addWidget(self.repaint_toggle_btn)
        toggle_row.addStretch(1)
        self.param_toggle_row = QWidget()
        self.param_toggle_row.setLayout(toggle_row)
        layout.addWidget(self.param_toggle_row)

        self.post_panel = QWidget()
        self.post_panel.setVisible(False)
        post_form = QFormLayout(self.post_panel)
        post_form.setContentsMargins(16, 0, 0, 0)
        self.structure_strength_spin = QDoubleSpinBox()
        self.structure_strength_spin.setRange(0.05, 1.0)
        self.structure_strength_spin.setSingleStep(0.05)
        self.structure_strength_spin.setValue(DEFAULT_STRUCTURE_STRENGTH)
        self.structure_strength_spin.setToolTip("结构线不透明度；0.28 默认、0.50 明显、0.70 以上偏硬。")
        post_form.addRow("结构线强度:", self.structure_strength_spin)
        self.local_region_combo = QComboBox()
        for key, label in REGION_LABELS.items():
            self.local_region_combo.addItem(label, key)
        self.local_region_combo.setCurrentIndex(max(0, self.local_region_combo.findData("hair")))
        self.local_region_combo.setToolTip(
            "局部重绘区域：\n"
            "  头发 / 脸部 / 头部 / 裙子 / 上半身 —— 固定比例区\n"
            "  整个人物 —— 自动检测人物框（GrabCut 前景 + 人脸锚点，裁到不切发梢裙摆）\n"
            "  人物（不含面部）—— 同样的人物框，但**脸区保留原像素**（贴回时反向羽化排除），适合只想修衣服/头发又不想动脸\n"
            "  整张 —— 等于全图重绘（不如勾「出图后立即重绘优化」划算）"
        )
        post_form.addRow("局部重绘区域:", self.local_region_combo)
        self.local_feather_spin = QSpinBox()
        self.local_feather_spin.setRange(8, 200)
        self.local_feather_spin.setValue(DEFAULT_FEATHER)
        self.local_feather_spin.setToolTip("贴回时的羽化半径（像素），越大接缝越柔和、改动越局部。")
        post_form.addRow("贴回羽化:", self.local_feather_spin)
        layout.addWidget(self.post_panel)

        self.repaint_panel = QWidget()
        repaint_panel_layout = QVBoxLayout(self.repaint_panel)
        repaint_panel_layout.setContentsMargins(16, 0, 0, 0)   # 缩进表示从属于上面那个勾选框
        repaint_panel_layout.setSpacing(4)

        repaint_form = QFormLayout()
        self.repaint_model_combo = QComboBox()
        self.repaint_model_combo.setEditable(True)
        for name in (self._repaint_config.get("model_options") or REPAINT_DEFAULTS["model_options"]):
            self.repaint_model_combo.addItem(str(name))
        saved_repaint_model = str(self._repaint_config.get("model") or REPAINT_DEFAULTS["model"])
        if self.repaint_model_combo.findText(saved_repaint_model) < 0:
            self.repaint_model_combo.addItem(saved_repaint_model)
        self.repaint_model_combo.setCurrentText(saved_repaint_model)
        self.repaint_model_combo.setToolTip(
            "重绘模型（走 apis.aigc2d 的 /v1beta/models/{model}:generateContent）。\n"
            "默认 gemini-3.1-flash-image = Nano Banana 2；可在这里选择其他重绘模型。"
        )
        repaint_form.addRow("重绘模型:", self.repaint_model_combo)
        for key, label in (("refine_background_model", "背景清理模型:"),
                           ("refine_clothing_model", "衣装及整体模型:")):
            combo = QComboBox()
            combo.setEditable(True)
            combo.addItems([str(name) for name in self._repaint_config.get("model_options", [])])
            combo.setCurrentText(str(self._repaint_config.get(key) or REPAINT_DEFAULTS[key]))
            combo.setToolTip("自动refine按阶段使用此模型；独立手动重绘使用上方重绘模型。")
            setattr(self, key + "_combo", combo)
            repaint_form.addRow(label, combo)
            combo.currentTextChanged.connect(lambda _value: self.save_repaint_defaults())
            combo.currentTextChanged.connect(lambda _value: self._refresh_budget())

        self.repaint_resolution_combo = QComboBox()
        for value in (self._repaint_config.get("resolution_options") or REPAINT_DEFAULTS["resolution_options"]):
            self.repaint_resolution_combo.addItem(str(value))
        saved_resolution = str(self._repaint_config.get("resolution") or REPAINT_DEFAULTS["resolution"])
        if self.repaint_resolution_combo.findText(saved_resolution) < 0:
            self.repaint_resolution_combo.addItem(saved_resolution)
        self.repaint_resolution_combo.setCurrentText(saved_resolution)
        repaint_form.addRow("重绘分辨率:", self.repaint_resolution_combo)

        self.repaint_aspect_combo = QComboBox()
        for value in (self._repaint_config.get("aspect_ratio_options") or REPAINT_DEFAULT_ASPECT_OPTIONS):
            self.repaint_aspect_combo.addItem(
                "auto（跟随源图比例）" if is_auto_aspect_ratio(value) else value, value
            )
        saved_aspect = resolve_aspect_ratio(self._repaint_config, ASPECT_RATIO_AUTO)
        _set_combo_by_data(self.repaint_aspect_combo, saved_aspect, ASPECT_RATIO_AUTO)
        self.repaint_aspect_combo.setToolTip(
            "auto（默认）= 读取每张源图比例并显式提交最接近的模型比例；\n"
            "防止多参考重绘自行变为方图；服务器返回错比例时会保留文件并停止后续工序。\n"
            "只有确实要强制输出比例时才选具体值。"
        )
        repaint_form.addRow("输出宽高比:", self.repaint_aspect_combo)
        # 选了"强制比例"就该立刻出现提醒，所以要跟着刷新提示
        self.repaint_aspect_combo.currentIndexChanged.connect(lambda _i: self._refresh_repaint_hint())

        self.repaint_repeat_spin = QSpinBox()
        self.repaint_repeat_spin.setRange(1, 4)
        self.repaint_repeat_spin.setValue(max(1, int(self._repaint_config.get("repeat") or 1)))
        self.repaint_repeat_spin.setToolTip("重绘是抽卡：同一张源图多跑几次，挑手/发丝最好的那张。")
        repaint_form.addRow("每张重绘次数:", self.repaint_repeat_spin)
        repaint_panel_layout.addLayout(repaint_form)

        # 只在**异常/警告**时显示的提示（正常情况下界面上的控件自己就能说明一切，不再重复复述状态）
        self.repaint_notice = QLabel("")
        self.repaint_notice.setWordWrap(True)
        self.repaint_notice.setMinimumWidth(420)
        self.repaint_notice.setMaximumHeight(64)
        self.repaint_notice.setStyleSheet("color: #b26a00;")
        self.repaint_notice.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        repaint_panel_layout.addWidget(self.repaint_notice)
        layout.addWidget(self.repaint_panel)
        # 默认收起参数；勾选框（功能开关）始终可见
        self.repaint_panel.setVisible(False)
        self.repaint_toggle_btn.setChecked(False)
        self._refresh_repaint_hint()

        self.api_hint = QLabel("")
        self.api_hint.setWordWrap(True)
        layout.addWidget(self.api_hint)

        prompt_header = QHBoxLayout()
        prompt_header.addWidget(QLabel("提示词 (prompt):"))
        prompt_header.addStretch()
        self.reference_example_btn = QPushButton("插入引用示例")
        self.reference_example_btn.clicked.connect(self._insert_reference_example)
        prompt_header.addWidget(self.reference_example_btn)
        layout.addLayout(prompt_header)
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText("生图: 描述画面; 编辑: 说明要改什么、保留什么")
        # 给足最小高度：这一块是布局里唯一可拉伸的编辑区，最小高度太小就会被挤成一条
        self.prompt_edit.setMinimumHeight(140)
        self.prompt_edit.setToolTip("提示词编辑区（可拖动下方边框调整高度）")
        layout.addWidget(self.prompt_edit)

        self.reference_guide_label = QLabel("")
        self.reference_guide_label.setWordWrap(True)
        self.reference_guide_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.reference_guide_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.reference_guide_label)

        # 注意：这段文字**不要堆太长**，QLabel 的最小宽度会传染给整个 Tab（用户 2026-09-30 反馈过
        # 「绿色字成了两行、完全打乱布局」）。逐工序成本明细与口径说明都放悬浮提示。
        self.budget_label = QLabel("")
        self.budget_label.setWordWrap(False)
        self.budget_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.budget_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.budget_label.setToolTip(
            "长度：软上限 2000 字符（超过它画风参考图基本失效）、硬上限 15000 字符"
            "（本中转站实测 15662 字符直接断连），官网上限 32000。\n"
            "自动重绘成本含最多2次内容审计和1次条件清除，属于上限估算；无需清除时只做初审。\n"
            "成本：按中转站公开价目 + 本项目实测 token 用量估算（new-api 口径），"
            "分组倍率取实测路由分组（gpt-image → Openai-Gpt-1，Gemini 图片 → Discounted-Banana-1）。"
        )
        layout.addWidget(self.budget_label)
        self.prompt_edit.textChanged.connect(self._refresh_budget)

        self.ref_label = QLabel("")
        self.ref_label.setWordWrap(True)
        self.ref_label.setToolTip(
            "顺序就是提交给接口的 image[] 顺序：先拖入/添加，再拖动缩略图排序。\n"
            "单击缩略图预览，双击打开所在目录，点右上角 ×（或右键菜单）删除。"
        )
        layout.addWidget(self.ref_label)

        # 画风选择：gpt-image 通道用 config-styles.json 里的 prompt_gpt 短版 + 画风的参考图
        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("画风:"))
        self.style_combo = QComboBox()
        self.style_combo.setMinimumWidth(190)
        self.style_combo.setToolTip(
            "选择画风后：提示词自动带上该画风的「gpt-image 专用短版说明」(prompt_gpt)，\n"
            "生图时还会带上渲染条款和已启用的装饰母题。\n"
            "你插入的图按缩略图顺序编号为图1～图N；画风局部排在素材后，系统画风全图最后提交，\n"
            "同时在提示词里写明两者的职责分工——避免把画风参考图的角色/服装/构图搬进来。\n"
            "要改画风说明就编辑 conf/config-styles.json 的 prompt_gpt 字段（或跑 tools/convert_styles_gpt.py）。"
        )
        self.style_combo.currentIndexChanged.connect(self._on_style_changed)
        style_row.addWidget(self.style_combo)
        from utils.style_ref_widget import StyleSampleCombo
        self.style_sample = StyleSampleCombo(self)
        self.style_sample.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.style_sample.setMinimumContentsLength(9)
        self.style_sample.currentIndexChanged.connect(lambda: self._refresh_reference_guide())
        self.style_sample.currentIndexChanged.connect(self._refresh_budget)
        style_row.addWidget(self.style_sample)
        from utils.wardrobe_widget import WardrobeSelector
        self.wardrobe_selector = WardrobeSelector(self)
        style_row.addWidget(self.wardrobe_selector)
        self.wardrobe_selector.changed.connect(self._refresh_budget)
        from utils.theme_color_widget import ThemeColorSelector
        self.color_selector = ThemeColorSelector(self, scope="gpt_image2", context_getter=lambda: self.prompt_edit.toPlainText())
        style_row.addWidget(self.color_selector)
        self.color_selector.changed.connect(self._refresh_budget)
        self.style_info_label = QLabel("")
        self.style_info_label.setWordWrap(True)
        style_row.addWidget(self.style_info_label, stretch=1)
        layout.addLayout(style_row)
        self.reload_styles()

        # 附件栏：用户自己插入的图就是「参考图」，画风自带的参考图由上面的「画风」下拉管，两者不要混叫
        self.ref_header_label = QLabel("参考图（自己插入的素材图；在提示词里写明图号、用途和要改变的内容）:")
        layout.addWidget(self.ref_header_label)
        self.image_grid = RefImageGrid(
            max_images=GPT_IMAGE2_MAX_REFERENCE_IMAGES,
            parent=self,
            compact_when_empty=True,    # 空列表时不吃缩略图高度，把空间让给提示词编辑框
            compact_thumb_size=72,      # 有图时用小缩略图 + 紧凑高度：附件栏不再把界面撑爆
        )
        self.image_grid.images_changed.connect(self._on_images_changed)
        self.image_grid.reference_clicked.connect(self._on_reference_clicked)
        self.image_grid.image_clicked.connect(self.show_preview)
        self.image_grid.image_double_clicked.connect(self.open_containing_dir)
        layout.addWidget(self.image_grid)
        self._on_images_changed([])

        img_btn_row = QHBoxLayout()
        self.add_btn = QPushButton("添加图片")
        self.add_btn.clicked.connect(self.add_images)
        img_btn_row.addWidget(self.add_btn)
        self.clear_btn = QPushButton("清空图片")
        self.clear_btn.clicked.connect(self.clear_images)
        img_btn_row.addWidget(self.clear_btn)
        self.refresh_cfg_btn = QPushButton("刷新接口配置")
        self.refresh_cfg_btn.clicked.connect(self.refresh_api_hint)
        img_btn_row.addWidget(self.refresh_cfg_btn)
        self.copy_log_btn = QPushButton("复制日志")
        self.copy_log_btn.clicked.connect(self.copy_log)
        img_btn_row.addWidget(self.copy_log_btn)
        img_btn_row.addStretch(1)
        layout.addLayout(img_btn_row)

        action_row = QHBoxLayout()
        self.preview_request = QPushButton("预览请求")
        self.preview_request.clicked.connect(self._preview_request)
        action_row.addWidget(self.preview_request)
        self.generate_btn = QPushButton("开始生成")
        self.generate_btn.clicked.connect(self.generate)
        action_row.addWidget(self.generate_btn)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_generation)
        action_row.addWidget(self.cancel_btn)
        self.status_label = QLabel("就绪")
        action_row.addWidget(self.status_label, stretch=1)
        layout.addLayout(action_row)

        body_row = QHBoxLayout()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("运行日志")
        body_row.addWidget(self.log_view, stretch=1)
        self.preview_label = ResizableImagePreview()
        self.preview_label.clicked.connect(lambda: self.open_product_image(getattr(self, '_preview_path', '')))
        body_row.addWidget(self.preview_label, stretch=1)
        layout.addLayout(body_row, stretch=1)

        # 结果列表：**只能占一行高度、宽度永不随文件名变长**（用户 2026-09-30 反馈
        # 「产出图片后文件名太长会把这部分界面撑开、直接穿透到右边」）。
        # 长文件名走省略号，完整路径放 tooltip（日志里也有）。
        self.result_list = QListWidget()
        self.result_list.setMaximumHeight(90)
        self.result_list.setMinimumHeight(68)     # 约 3 行：再多会把上面的日志/预览压掉
        self.result_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.result_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.result_list.setUniformItemSizes(True)
        self.result_list.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.result_list.setToolTip("双击打开所在目录；完整路径见悬浮提示与运行日志。")
        self.result_list.itemDoubleClicked.connect(self.open_item)
        self.result_list.itemClicked.connect(lambda item: self.open_product_image(item.data(Qt.ItemDataRole.UserRole)))
        self.result_list.currentItemChanged.connect(lambda *_: self.refresh_refine_status())
        layout.addWidget(self.result_list)

        self._refine_record_path = None
        self._refine_live_path = None
        self.refine_status_view = QPlainTextEdit()
        self.refine_status_view.setReadOnly(True)
        self.refine_status_view.setMaximumHeight(150)
        self.refine_status_view.setPlaceholderText('选择产物后显示 refine 工序状态；可载入历史记录或图片。')
        layout.addWidget(self.refine_status_view)
        refine_row = QHBoxLayout()
        self.refine_load_btn = QPushButton('载入 refine 记录/产物')
        self.refine_load_btn.clicked.connect(self.load_refine_product)
        self.refine_stage_combo = QComboBox()
        from utils.refine_state import STAGES, LABELS
        for stage in STAGES:
            self.refine_stage_combo.addItem(LABELS[stage], stage)
        self.refine_continue_btn = QPushButton('从断点继续')
        self.refine_continue_btn.setToolTip('接口审计异常自动最多重试3次，复用已有图片；仍失败可点击只补复审，通过后继续。审计不通过不自动重试。')
        self.refine_continue_btn.clicked.connect(self.continue_refine)
        self.refine_retry_btn = QPushButton('重画该步骤并继续')
        self.refine_force_btn = QPushButton('采用该候选并继续')
        self.refine_retry_btn.setToolTip('显式新增一次请求：从所选步骤原输入重画，通过审计后继续。旧记录与候选保留。')
        self.refine_force_btn.setToolTip('人工采用所选步骤已返回的候选，记录覆盖决定，从下一步继续；后续审计仍生效。')
        self.refine_retry_btn.clicked.connect(lambda: self.retry_refine(False))
        self.refine_force_btn.clicked.connect(lambda: self.retry_refine(True))
        self.refine_stage_combo.currentIndexChanged.connect(lambda *_: self.preview_refine_stage())
        for widget in (self.refine_load_btn, self.refine_stage_combo, self.refine_continue_btn):
            refine_row.addWidget(widget)
        layout.addLayout(refine_row)
        refine_actions = QHBoxLayout()
        refine_actions.addWidget(self.refine_retry_btn)
        refine_actions.addWidget(self.refine_force_btn)
        layout.addLayout(refine_actions)
        self.refine_timer = QTimer(self)
        self.refine_timer.setInterval(2000)
        self.refine_timer.timeout.connect(self.refresh_refine_status)
        self.refine_timer.start()
        self.refresh_refine_buttons()

        result_btn_row = QHBoxLayout()
        self.add_results_to_ref_btn = QPushButton("把结果加入参考图")
        self.add_results_to_ref_btn.setToolTip(
            "把结果列表里的图片加成参考图，随后用「重绘」模式再优化一轮（迭代重绘）。"
        )
        self.add_results_to_ref_btn.clicked.connect(self.add_results_to_reference)
        result_btn_row.addWidget(self.add_results_to_ref_btn)
        self.repaint_results_btn = QPushButton("重绘结果列表的图")
        self.repaint_results_btn.setToolTip("直接对结果列表里的图跑一轮 Gemini 重绘（不需要先加参考图）。")
        self.repaint_results_btn.clicked.connect(self.repaint_selected_results)
        result_btn_row.addWidget(self.repaint_results_btn)
        self.clear_results_btn = QPushButton("清空结果")
        self.clear_results_btn.clicked.connect(self.result_list.clear)
        result_btn_row.addWidget(self.clear_results_btn)
        result_btn_row.addStretch(1)
        layout.addLayout(result_btn_row)

        from utils.image_prompt_optimizer_widget import PromptOptimizerControl
        self.prompt_optimizer = PromptOptimizerControl(
            self, self.prompt_edit, self._prompt_optimizer_context, self._append_log,
            supported=lambda: self.mode_combo.currentText() != MODE_REPAINT,
            generation_busy=self._pipeline_busy,
            state_getter=lambda: tuple(self.image_paths),
        )
        self.optimize_prompt_btn = self.prompt_optimizer.button
        prompt_header.insertWidget(1, self.optimize_prompt_btn)
        self._populate_sizes(SITE_AIGC2D)
        self.on_mode_changed(self.mode_combo.currentText())

    def _prompt_optimizer_context(self):
        size = self.resolve_request_size()
        return {"channel": "gpt", "mode": "edit" if self.mode_combo.currentText() == MODE_EDIT else "generate",
                "size": size, "style": self.style_combo.currentText(),
                "content_attachment_count": len(self.image_paths)}

    def current_site(self) -> str:
        return str(self.site_combo.currentData() or SITE_AIGC2D)

    def on_site_changed(self, site: str):
        if self._loading:
            return
        self._apply_site_defaults(site)
        self.refresh_api_hint()
        self._append_log(f"已切换到站点: {site}（API类型 {API_TYPE_BY_SITE.get(site, '')}）")

    def _looks_like_preset(self, text: str, preset: str) -> bool:
        """粗判提示词框里是不是固件原文（忽略空白差异）。只用于决定切模式时要不要保留。"""
        a = " ".join(str(text or "").split())
        b = " ".join(str(preset or "").split())
        return bool(b) and bool(a) and a == b

    def _repaint_preset_text(self) -> str:
        """当前固件（主 prompt + 细节后缀）的完整正文，用于填进重绘模式的提示词框。"""
        try:
            return build_repaint_prompt(self.current_repaint_config())
        except Exception as exc:  # noqa: BLE001 - 装载失败不该让界面起不来
            self._append_log(f"[重绘] 固件装载失败: {type(exc).__name__}: {exc}")
            return ""

    def on_mode_changed(self, mode: str):
        mode_text = str(mode)
        self._refresh_complexity_control()
        if hasattr(self, "wardrobe_selector"):
            self.wardrobe_selector.setEnabled(mode_text != MODE_REPAINT)
        # 勾选框文案随模式变：重绘模式下它恒为生效状态（置灰），写「出图后立即重绘」会误导
        if hasattr(self, "repaint_check"):
            self.repaint_check.setText(REPAINT_CHECK_TEXT.get(mode_text, REPAINT_CHECK_TEXT[MODE_GENERATE]))
        if mode_text == MODE_REPAINT:
            # 进入重绘模式：**总是把固件正文填进提示词框**。
            # 这样用户能直接看到实际在用的重绘提示词（含修手/保蕾丝等约束），
            # 也就明白"只填自己的描述"为什么体现不出修复效果。
            # 生图/编辑那边原本的文字先存起来，切回去时还原。
            previous = self.prompt_edit.toPlainText()
            if previous and not self._looks_like_preset(previous, self._repaint_last_preset):
                self._mode_prompt_backup = previous
            self._mode_prompt_active = "repaint"
            preset = self._repaint_preset_text()
            if preset:
                self._repaint_last_preset = preset
                self.prompt_edit.setPlainText(preset)
            self.prompt_edit.setPlaceholderText("已填入重绘固件（可直接修改）；清空则回退为使用固件原文")
        else:
            if self._mode_prompt_active == "repaint":
                # 离开重绘模式：把生图/编辑那边原来的文字还给用户，避免固件串到生图框
                self.prompt_edit.setPlainText(self._mode_prompt_backup or "")
                self._mode_prompt_active = ""
            if mode_text == MODE_EDIT:
                self.prompt_edit.setPlaceholderText(
                    "编辑: 说明要改什么、保留什么（例: 把背景换成日落海滩，保留人物姿势与服装）"
                )
            else:
                self.prompt_edit.setPlaceholderText("生图：描述画面；有素材时写“图1提供人设，让TA跑步”，并说明要保留什么、改变什么。")
        self._refresh_repaint_hint()
        self._on_images_changed(self.image_paths)
        if hasattr(self, "prompt_optimizer"):
            self.prompt_optimizer.refresh()

    def reset_post_defaults(self):
        """「恢复推荐」：把重绘/后处理开关与参数拉回推荐配方（与「图片分析」Tab 的 gpt 通道一致）。

        只有 GUI 状态变化 + 落盘，不额外弹窗：勾选框自己就说明了当前设置
        （界面控件已表达的状态不要再写一遍文字）。
        """
        self._apply_post_state(dict(RECOMMENDED_POST))
        self.save_repaint_defaults()
        self.save_defaults()
        self._refresh_repaint_hint()
        self._refresh_budget()
        self._append_log("[配方] 已恢复推荐默认：重绘优化 ✓ / 色调校准 ✓(目标=画风参考图) / 线条加墨 ✓；"
                         "结构线叠加与局部重绘关")

    def _apply_post_state(self, state: dict):
        """把一份配方（勾选框 + 参数）套到界面上；`repaint` 缺省时不动重绘勾选框。"""
        state = state or {}
        if "repaint" in state and hasattr(self, "repaint_check"):
            self.repaint_check.setChecked(bool(state["repaint"]))
        if "structure" in state:
            self.structure_check.setChecked(bool(state["structure"]))
        if "tone" in state:
            self.post_tone_check.setChecked(bool(state["tone"]))
        if "tone_target" in state:
            _set_combo_by_data(self.post_tone_target, state.get("tone_target"), "style")
        if "ink" in state:
            self.post_ink_check.setChecked(bool(state["ink"]))
        if "wardrobe" in state and hasattr(self, "post_wardrobe_check"):
            self.post_wardrobe_check.setChecked(bool(state["wardrobe"]))
        if "local" in state:
            # 已停用：读回来也强制关掉（老配置里可能还写着 local=True）
            self.local_repaint_check.setChecked(False)
        if "local_region" in state:
            idx = self.local_region_combo.findData(state.get("local_region"))
            if idx >= 0:
                self.local_region_combo.setCurrentIndex(idx)
        if "local_feather" in state:
            try:
                self.local_feather_spin.setValue(max(8, int(state.get("local_feather") or DEFAULT_FEATHER)))
            except (TypeError, ValueError):
                pass
        if "structure_strength" in state:
            try:
                self.structure_strength_spin.setValue(
                    float(state.get("structure_strength") or DEFAULT_STRUCTURE_STRENGTH))
            except (TypeError, ValueError):
                pass

    def post_default_state(self) -> dict:
        """推荐配方（与「图片分析」Tab 的 gpt 通道默认一致）。"""
        return dict(RECOMMENDED_POST)

    # ---------------- 产物优化（重绘） ----------------
    def on_repaint_panel_toggled(self, expanded: bool):
        """展开/收起**重绘参数**（模型/分辨率/比例/次数）；开关本身常驻可见，不在折叠区里。"""
        if hasattr(self, "repaint_panel"):
            self.repaint_panel.setVisible(bool(expanded))
        arrow = "▾" if expanded else "▸"
        self.repaint_toggle_btn.setText(arrow + REPAINT_TOGGLE_TEXT[1:])

    def repaint_enabled(self) -> bool:
        """本次是否会走重绘。

        - 重绘模式：恒定走重绘（勾选框无意义，界面上置灰）
        - 生图 / 编辑模式：由「出图后立即重绘优化」勾选框决定。
          编辑模式同样支持——gpt-image 的 edits 出的图分辨率同样偏低，重绘一步到位。
        - 重绘模式下再叠一层重绘没有意义，所以那种情况不看勾选框。
        """
        from utils.gpt_workflow_settings import postprocess_enabled
        if not postprocess_enabled():
            return False
        mode_text = self.mode_combo.currentText()
        if mode_text == MODE_REPAINT:
            return True
        if mode_text in (MODE_GENERATE, MODE_EDIT):
            return bool(self.repaint_check.isChecked())
        return False

    def current_repaint_config(self) -> dict:
        # 固件可能已在磁盘修订；新请求不能继续使用窗口启动时缓存的旧画法。
        conf = load_repaint_config()
        conf["model"] = self.repaint_model_combo.currentText().strip() or REPAINT_DEFAULTS["model"]
        for key in ("refine_background_model", "refine_clothing_model"):
            conf[key] = getattr(self, key + "_combo").currentText().strip() or REPAINT_DEFAULTS[key]
        conf["resolution"] = self.repaint_resolution_combo.currentText().strip() or REPAINT_DEFAULTS["resolution"]
        conf["aspect_ratio"] = str(
            self.repaint_aspect_combo.currentData() or self.repaint_aspect_combo.currentText() or ASPECT_RATIO_AUTO
        ).strip() or ASPECT_RATIO_AUTO
        conf["repeat"] = int(self.repaint_repeat_spin.value())
        return conf

    def _refresh_repaint_hint(self):
        """只显示**异常/需要提醒**的信息。

        界面上的控件（勾选框、模型/分辨率/比例/次数下拉）自己就说明了当前设置，
        再复述一遍「当前：…」纯属噪音，已删除；这里只留三类提醒：
        1) 提示词固件装载失败；2) 重绘 API key 未配置；3) 输出比例被强制成非 auto。
        """
        conf = self._repaint_config
        notices = []
        try:
            build_repaint_prompt(conf)
        except Exception as exc:  # noqa: BLE001 - 提示词文件缺失不该让界面起不来
            notices.append(f"⚠ 重绘提示词装载失败：{type(exc).__name__}: {exc}")
        api_type = str(conf.get("api_type") or "aigc2d")
        if not str(get_api_config(api_type=api_type).get("api_key") or "").strip():
            notices.append(f"⚠ 重绘不可用：{self._key_hint(api_type)}")
        if hasattr(self, "repaint_aspect_combo"):
            chosen = self.current_repaint_config().get("aspect_ratio")
            if not is_auto_aspect_ratio(chosen):
                sources = list(self.image_paths)
                labels = [image_aspect_ratio_label(p) for p in sources[:3]]
                labels = [x for x in labels if x]
                source_state = f"（源图实际 {'、'.join(labels)}）" if labels else ""
                notices.append(f"⚠ 输出比例被强制为 {chosen}{source_state}，与源图不一致时可能被拉伸")
        if hasattr(self, "post_tone_check") and self.post_tone_check.isChecked() \
                and not self.tone_reference_path():
            # 色调校准是本地工序，但没有目标图它就没法比色 —— 这种"勾了但不生效"必须说出来
            wants = "画风参考图" if str(self.post_tone_target.currentData() or "style") == "style" else "输入图"
            notices.append(f"⚠ 色调校准已勾选但没有可用目标（需要{wants}）")
        if hasattr(self, "repaint_notice"):
            self.repaint_notice.setText("；".join(notices))
            self.repaint_notice.setVisible(bool(notices))

        mode_text = self.mode_combo.currentText() if hasattr(self, "mode_combo") else MODE_GENERATE
        if hasattr(self, "repaint_check"):
            # 生图 / 编辑模式都由这个勾选框决定是否链式重绘；重绘模式恒定走重绘，勾选框无意义 → 置灰仍可见
            from utils.gpt_workflow_settings import postprocess_enabled
            self.repaint_check.setEnabled(postprocess_enabled() and mode_text != MODE_REPAINT)
            if hasattr(self, "post_wardrobe_check"):
                self.post_wardrobe_check.setEnabled(postprocess_enabled() and not self.automatic_refine_enabled())
        # 参数在三种模式下都可调（编辑模式也会走重绘；重绘模式更不用说）
        for widget in (self.repaint_model_combo, self.repaint_resolution_combo,
                       self.repaint_aspect_combo, self.repaint_repeat_spin):
            widget.setEnabled(True)

    def on_repaint_toggled(self, _checked: bool):
        self._refresh_repaint_hint()
        self.save_repaint_defaults()

    def save_repaint_defaults(self):
        """把重绘选项写回 prompts/gpt-image-optimize/config.json（用户改了就不用每次重设）。"""
        conf = load_repaint_config()
        conf["enabled"] = bool(self.repaint_enabled())
        conf["model"] = self.repaint_model_combo.currentText().strip() or REPAINT_DEFAULTS["model"]
        for key in ("refine_background_model", "refine_clothing_model"):
            conf[key] = getattr(self, key + "_combo").currentText().strip() or REPAINT_DEFAULTS[key]
        conf["resolution"] = self.repaint_resolution_combo.currentText().strip() or REPAINT_DEFAULTS["resolution"]
        conf["aspect_ratio"] = str(
            self.repaint_aspect_combo.currentData() or self.repaint_aspect_combo.currentText() or ASPECT_RATIO_AUTO
        ).strip() or ASPECT_RATIO_AUTO
        conf["repeat"] = int(self.repaint_repeat_spin.value())
        try:
            save_repaint_config(conf)
            self._repaint_config = load_repaint_config()
        except Exception as exc:  # noqa: BLE001 - 存默认值失败不该阻断生图
            self._append_log(f"保存重绘默认值失败(忽略): {exc}")

    def build_repaint_request(self, sources, wardrobe=None) -> dict:
        """组装 `generate_image_repaint` 的参数（供 Worker 调用，也便于测试）。"""
        conf = self.current_repaint_config()
        # 只有独立重绘模式的正文才是用户编辑的修复指令。
        # 生图/编辑正文描述内容，不能带着旧的渲染后缀覆盖重绘固件。
        manual = self.mode_combo.currentText() == MODE_REPAINT
        override = self.prompt_edit.toPlainText().strip() if manual else build_repaint_prompt(conf)
        if not manual:
            from utils.repaint_content_guard import source_repaint_prompt
            override = source_repaint_prompt()
        if wardrobe:
            from utils.wardrobe import wardrobe_continuity
            override = (override or build_repaint_prompt(conf)) + "\n\n" + wardrobe_continuity(wardrobe)
        params = {
            "api_type": str(conf.get("api_type") or REPAINT_DEFAULTS["api_type"]),
            "model": str(conf.get("model") or REPAINT_DEFAULTS["model"]),
            "resolution": str(conf.get("resolution") or REPAINT_DEFAULTS["resolution"]),
            # auto 时后端逐张读取源图比例，显式下发模型支持的比例。
            "aspect_ratio": resolve_aspect_ratio(conf, ASPECT_RATIO_AUTO),
            "repeat": int(conf.get("repeat") or 1),
            "save_sub_dir": str(conf.get("save_sub_dir") or REPAINT_DEFAULTS["save_sub_dir"]),
            "return_metadata": False,
        }
        if override:
            params["prompt"] = override
        if not manual:
            params["use_detail_suffix"] = False
        if not manual:
            params.update(content_guard=True, request_timeout=360, retry_limit=0, repeat=1)
            params["refine"] = bool(conf.get("refine_enabled", True))
            params.update({key: conf[key] for key in ("refine_background_model", "refine_clothing_model")})
        return params

    def automatic_refine_enabled(self):
        from utils.gpt_workflow_settings import postprocess_enabled
        return (postprocess_enabled() and self.mode_combo.currentText() != MODE_REPAINT and self.repaint_check.isChecked()
                and bool(self.current_repaint_config().get("refine_enabled", True)))

    def _refresh_workflow_controls(self):
        from utils.gpt_workflow_settings import postprocess_enabled
        enabled = postprocess_enabled()
        for name in ("repaint_check", "structure_check", "post_wardrobe_check", "post_tone_check", "post_ink_check"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(enabled)
        if enabled:
            self.repaint_check.setEnabled(self.mode_combo.currentText() != MODE_REPAINT)
            self.post_wardrobe_check.setEnabled(not self.automatic_refine_enabled())
        if hasattr(self, "api_hint"):
            self.refresh_api_hint()
        self._refresh_budget()

    def _refresh_complexity_control(self, *_args):
        self.workflow_controls.set_complexity_target(
            active=self.current_site() == SITE_AIGC2D and self.mode_combo.currentText() != MODE_REPAINT,
            model=self.current_model(),
        )

    def add_results_to_reference(self):
        paths = [self.result_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.result_list.count())]
        paths = [p for p in paths if p]
        if not paths:
            QMessageBox.information(self, "提示", "结果列表为空。")
            return
        self._add_paths(paths)
        self.mode_combo.setCurrentText(MODE_REPAINT)
        self._append_log(f"[重绘] 已把 {len(paths)} 张结果加入参考图并切到重绘模式，点「开始生成」即可迭代重绘。")

    def repaint_selected_results(self):
        """不用先加参考图：直接对结果列表里的图跑一轮重绘。"""
        if self._pipeline_busy():
            return
        paths = [self.result_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.result_list.count())]
        paths = [p for p in paths if p]
        if not paths:
            QMessageBox.information(self, "提示", "结果列表为空（先生成，或先添加图片到参考图）。")
            return
        conf = self.current_repaint_config()
        if not str(get_api_config(api_type=str(conf.get("api_type") or REPAINT_DEFAULTS["api_type"])).get("api_key") or "").strip():
            QMessageBox.warning(self, "提示", f"apis.{conf.get('api_type')} 缺少 api_key，无法重绘。")
            return
        self.save_repaint_defaults()
        params = self.build_repaint_request(paths)
        params["source_paths"] = paths
        self.log_view.clear()
        self._append_log(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} 重绘结果列表 {len(paths)} 张 =====")
        self._append_log(f"[重绘] 模型 {params['model']} @{params['resolution']}，每张 {params['repeat']} 次")
        self.generate_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.status_label.setText("重绘中...")
        self.preview_label.setText("重绘中...")
        self._worker = GptImage2Worker(generate_image_repaint, params, self)
        self._worker.log.connect(self._append_log)
        recipe = self._freeze_post_recipe()
        self._worker.done.connect(lambda paths, recipe=recipe: self.on_done(paths, recipe))
        self._worker.error.connect(self.on_error)
        self._watch_generation_worker(self._worker)
        self._worker.start()

    def _populate_sizes(self, site: str):
        self.size_combo.blockSignals(True)
        self.size_combo.clear()
        if site == SITE_AIGC2D:
            self.size_combo.addItem("自动（跟随参考图比例）", SIZE_FOLLOW_INPUT)
        for label, value in SIZE_CHOICES_BY_SITE.get(site, SIZE_CHOICES_BY_SITE[SITE_AIGC2D]):
            self.size_combo.addItem(label, value)
        self.size_combo.blockSignals(False)

    def _populate_models(self, site: str, data: dict = None, live_models=None):
        """按站点填模型下拉：站点常用清单 + 该站点已保存的模型 + 刷新拿到的实时清单。"""
        api_type = API_TYPE_BY_SITE.get(site, "")
        api_cfg = ((data or {}).get("apis") or {}).get(api_type) or {}
        saved = str(api_cfg.get("model") or "").strip()
        if live_models is None:
            live_models = self._live_models.get(site)
        self._set_model_choices(
            pick_gpt_image_models(site=site, models=live_models, extra=[saved]),
            saved or default_gpt_image_model(api_type),
        )

    def _set_model_choices(self, models, current: str):
        """重建模型下拉（模型名原样作为条目文本，说明放悬浮提示）。"""
        self.model_combo.blockSignals(True)
        try:
            self.model_combo.clear()
            for name in models or []:
                self.model_combo.addItem(name)
                note = GPT_IMAGE2_MODEL_NOTES.get(name)
                if note:
                    self.model_combo.setItemData(
                        self.model_combo.count() - 1, f"{name}：{note}", Qt.ItemDataRole.ToolTipRole
                    )
            if current:
                self.model_combo.setCurrentText(current)
        finally:
            self.model_combo.blockSignals(False)

    def current_model(self) -> str:
        return self.model_combo.currentText().strip() or default_gpt_image_model(API_TYPE_BY_SITE.get(self.current_site(), ""))

    def refresh_models(self):
        """按当前站点 GET /v1/models，把 gpt-image 系列填进下拉（后台线程，不卡界面）。"""
        site = self.current_site()
        api_type = API_TYPE_BY_SITE.get(site, "")
        cfg = get_api_config(api_type=api_type)
        if not str(cfg.get("api_key") or "").strip():
            QMessageBox.warning(
                self, "提示", self._key_hint(api_type) + "，无法获取模型列表。"
            )
            return
        if self._model_worker is not None and self._model_worker.isRunning():
            return
        endpoint = resolve_models_endpoint(str(cfg.get("base_url") or ""), api_type=api_type)
        self._append_log(f"[模型] 获取 {site} 模型列表: GET {endpoint}")
        self.refresh_models_btn.setEnabled(False)
        self.refresh_models_btn.setText("获取中...")
        self._model_worker = ModelListWorker(api_type=api_type, config_path=CONFIG_IMAGE_FILE, parent=self)
        self._model_worker.done.connect(lambda models, site=site: self._on_models_fetched(models, site))
        self._model_worker.error.connect(self._on_models_fetch_error)
        self._model_worker.finished.connect(lambda worker=self._model_worker: self._on_model_worker_finished(worker))
        self._model_worker.start()

    def _on_models_fetched(self, models, site=None):
        site = site or self.current_site()
        self._live_models[site] = list(models or [])
        if site != self.current_site():
            self._append_log(f"[模型] {site} 的模型列表已缓存，当前站点未改变。")
            return
        current = self.current_model()
        choices = pick_gpt_image_models(site=site, models=self._live_models[site], extra=[current])
        self._set_model_choices(choices, current)
        family = [name for name in choices if is_gpt_image_model(name)]
        self._append_log(
            f"[模型] {site} 返回 {len(models or [])} 个模型，其中 gpt-image/dall-e 系列 {len(family)} 个已入下拉: "
            f"{', '.join(family)}"
        )
        self.status_label.setText(f"模型列表已更新（{len(family)} 个）")

    def _on_models_fetch_error(self, message):
        self._append_log(f"[模型] 获取模型列表失败: {message}")
        QMessageBox.warning(
            self, "获取失败", f"获取模型列表失败：{message}\n请检查该站点的 base_url / api_key / 网络。"
        )

    def _on_model_worker_finished(self, worker=None):
        worker = worker or self._model_worker
        if worker is not self._model_worker:
            if worker is not None:
                worker.deleteLater()
            return
        self.refresh_models_btn.setEnabled(True)
        self.refresh_models_btn.setText("刷新模型列表")
        self._model_worker = None
        if worker is not None:
            worker.deleteLater()

    def _key_hint(self, api_type: str) -> str:
        """缺 key 时的提示文案：说明两种来源（配置文件 / 环境变量），不暴露任何密钥值。

        节点配置要连着取（`_env_key_names` 需要 `env_slug`）——`aigc-2d-gpt` 的密钥变量
        可能与 `aigc2d` 共用（`IMAGE_MAKER_AIGC2D_API_KEY`），只按节点名提示会指向一个
        根本不存在的变量名。
        """
        from modules.others.api_backend import _env_key_names

        try:
            cfg = get_api_config(api_type=api_type)
        except Exception:  # noqa: BLE001 - 提示文案不该因为读配置失败而崩
            cfg = {}
        names = _env_key_names(api_type, cfg)
        if cfg.get("_gpt_dedicated_key"):
            from utils.gpt_workflow_settings import KEY_ENV
            return "GPT 专用 key 未配置：点击「GPT配置」填写，或设置 " + KEY_ENV
        env_hint = f"，或设环境变量 {names[0]}" if names else ""
        return f"apis.{api_type} 缺少 api_key（可在 conf/config.json 填写{env_hint}）"

    # ---------------- 配置 ----------------
    def refresh_api_hint(self):
        site = self.current_site()
        api_type = API_TYPE_BY_SITE.get(site, "")
        cfg = get_api_config(api_type=api_type)
        base_url = str(cfg.get("base_url") or "(未配置)")
        key_state = {
            "config": "已配置(conf/config.json)",
            "none": "未配置(请到设置→图片生成 API 填写，或设环境变量)",
        }.get(str(cfg.get("_api_key_source") or ""), "")
        if not key_state:
            key_state = f"已配置({cfg.get('_api_key_source')})"   # env:VARNAME，只暴露变量名
        model = str(cfg.get("model") or default_gpt_image_model(api_type))
        cancel_state = "支持取消" if site == SITE_AIGC2D else "不支持中断(请求返回后才结束)"
        self.api_hint.setText(
            f"站点: {site}  (API类型 {api_type})    接口: {base_url}    模型: {model}    "
            f"API Key: {key_state}    取消: {cancel_state}"
        )

    def _site_node(self, data: dict, site: str) -> dict:
        node = data.get(CONFIG_NODE) if isinstance(data.get(CONFIG_NODE), dict) else {}
        sites = node.get("sites") if isinstance(node.get("sites"), dict) else {}
        per_site = sites.get(site) if isinstance(sites.get(site), dict) else {}
        per_site = dict(per_site)
        if site == SITE_AIGC2D:
            # 兼容早期扁平结构 {"size": ..., "quality": ...}
            for key in ("model", "size", "quality", "output_format", "n"):
                if key not in per_site and key in node:
                    per_site[key] = node[key]
        return per_site

    def _apply_site_defaults(self, site: str):
        data = _read_config_image()
        self._populate_sizes(site)
        self._populate_models(site, data)
        per_site = self._site_node(data, site)
        fallback_size = DEFAULT_SIZE_BY_SITE.get(site, GPT_IMAGE2_SIZE_SQUARE)
        # 没有历史选择时，aigc2d 默认「自动（跟随参考图比例）」——固定竖图会让宽图输入输出成竖图
        if site == SITE_AIGC2D and not per_site.get("size"):
            fallback_size = SIZE_FOLLOW_INPUT
        saved_size = per_site.get("size")
        if saved_size and site == SITE_AIGC2D:
            if str(saved_size) != SIZE_FOLLOW_INPUT:
                saved_size = nearest_gpt_image_aspect(saved_size)
        _set_combo_by_data(self.size_combo, saved_size, fallback_size)
        _set_combo_by_data(self.quality_combo, per_site.get("quality"), default_gpt_image_quality(self.current_model()))
        output_format = str(per_site.get("output_format") or "png").lower()
        if self.output_format_combo.findText(output_format) >= 0:
            self.output_format_combo.setCurrentText(output_format)
        try:
            saved_n = max(1, min(10, int(per_site.get("n") or 1)))
        except (TypeError, ValueError):
            saved_n = 1
        self.n_spin.setValue(saved_n)
        # autodl 通道一次一张，没有 n 参数
        self.n_spin.setEnabled(site != SITE_AUTODL)
        if hasattr(self, "n_hint_label"):
            self.n_hint_label.setVisible(site == SITE_AUTODL)
        self._refresh_complexity_control()

    def load_defaults(self):
        data = _read_config_image()
        node = data.get(CONFIG_NODE) if isinstance(data.get(CONFIG_NODE), dict) else {}
        self._loading = True
        try:
            site = str(node.get("site") or SITE_AIGC2D)
            if self.site_combo.findData(site) < 0:
                site = SITE_AIGC2D
            self.site_combo.setCurrentIndex(self.site_combo.findData(site))
            self._apply_site_defaults(site)
            mode = str(node.get("mode") or MODE_GENERATE)
            if mode in MODE_CHOICES:
                self.mode_combo.setCurrentText(mode)
            saved_style = node.get("style")
            self.wardrobe_selector.restore(node.get("wardrobe_selection"))
            if saved_style and hasattr(self, "style_combo"):
                idx = self.style_combo.findText(str(saved_style))
                if idx >= 0:
                    self.style_combo.setCurrentIndex(idx)
            repaint_node = node.get("repaint") if isinstance(node.get("repaint"), dict) else {}
            post_node = node.get("post_process") if isinstance(node.get("post_process"), dict) else {}
            if not repaint_node and not post_node:
                # 从没保存过 → 用推荐配方（与「图片分析」Tab 的 gpt 通道默认同一套），
                # 而不是沿用固件里那个 `enabled:false`（那样「默认选项」等于全关）。
                self._apply_post_state(dict(RECOMMENDED_POST))
            if hasattr(self, "repaint_check"):
                saved_enabled = repaint_node.get("enabled")
                if saved_enabled is None:
                    saved_enabled = self.repaint_check.isChecked()
                self.repaint_check.setChecked(bool(saved_enabled))
                if repaint_node.get("model"):
                    self.repaint_model_combo.setCurrentText(str(repaint_node["model"]))
                if repaint_node.get("resolution"):
                    self.repaint_resolution_combo.setCurrentText(str(repaint_node["resolution"]))
                if repaint_node.get("aspect_ratio") is not None and hasattr(self, "repaint_aspect_combo"):
                    _set_combo_by_data(self.repaint_aspect_combo, repaint_node.get("aspect_ratio"), ASPECT_RATIO_AUTO)
                try:
                    self.repaint_repeat_spin.setValue(max(1, int(repaint_node.get("repeat") or 1)))
                except (TypeError, ValueError):
                    self.repaint_repeat_spin.setValue(1)
            if hasattr(self, "structure_check"):
                tone_target = post_node.get("tone_target")
                self.post_tone_check.setChecked(
                    bool(post_node["tone_enabled"]) if "tone_enabled" in post_node
                    else (RECOMMENDED_POST["tone"] if not post_node else False))
                _set_combo_by_data(self.post_tone_target, tone_target, RECOMMENDED_POST["tone_target"])
                self.post_ink_check.setChecked(
                    bool(post_node["ink_enabled"]) if "ink_enabled" in post_node
                    else (RECOMMENDED_POST["ink"] if not post_node else False))
                if hasattr(self, "post_wardrobe_check"):
                    # 老配置没有这个键：按推荐配方走（开），用户想关就在界面上取消勾选
                    self.post_wardrobe_check.setChecked(
                        bool(post_node["wardrobe_enabled"]) if "wardrobe_enabled" in post_node
                        else RECOMMENDED_POST["wardrobe"])
                if post_node:
                    self.structure_check.setChecked(bool(post_node.get("structure_enabled")))
                    try:
                        self.structure_strength_spin.setValue(float(post_node.get("structure_strength") or 0.5))
                    except (TypeError, ValueError):
                        pass
                    # 「局部重绘 + 羽化贴回」已停用：老配置里写的 local_enabled 一并不再生效
                    self.local_repaint_check.setChecked(False)
                    region = str(post_node.get("local_region") or "hair")
                    idx = self.local_region_combo.findData(region)
                    if idx >= 0:
                        self.local_region_combo.setCurrentIndex(idx)
                    try:
                        self.local_feather_spin.setValue(max(8, int(post_node.get("local_feather") or 48)))
                    except (TypeError, ValueError):
                        pass
                    if post_node.get("panel_open"):
                        self.post_toggle_btn.setChecked(True)
                        self.post_panel.setVisible(True)
        finally:
            self._loading = False

    def _on_tone_target_changed(self, _index=None):
        """切换色调校准目标：重算提示（目标可能不存在）并落盘。"""
        self._refresh_repaint_hint()
        self.save_defaults()

    def save_defaults(self):
        data = _read_config_image()
        node = data.get(CONFIG_NODE) if isinstance(data.get(CONFIG_NODE), dict) else {}
        site = self.current_site()
        sites = node.get("sites") if isinstance(node.get("sites"), dict) else {}
        sites = dict(sites)
        sites[site] = {
            "model": self.current_model(),
            "size": self.size_combo.currentData() or DEFAULT_SIZE_BY_SITE.get(site, GPT_IMAGE2_SIZE_SQUARE),
            "quality": self.quality_combo.currentData() or "high",
            "output_format": self.output_format_combo.currentText().strip() or "png",
            "n": int(self.n_spin.value()),
        }
        node["sites"] = sites
        node["site"] = site
        node["wardrobe_selection"] = self.wardrobe_selector.selection()
        node["mode"] = self.mode_combo.currentText()
        if hasattr(self, "style_combo"):
            node["style"] = self.style_combo.currentText()
        if hasattr(self, "repaint_check"):
            node["repaint"] = {
                "enabled": bool(self.repaint_check.isChecked()),
                "model": self.repaint_model_combo.currentText().strip(),
                "resolution": self.repaint_resolution_combo.currentText().strip(),
                "aspect_ratio": self.current_repaint_config().get("aspect_ratio") or ASPECT_RATIO_AUTO,
                "repeat": int(self.repaint_repeat_spin.value()),
            }
        if hasattr(self, "structure_check"):
            node["post_process"] = {
                "structure_enabled": bool(self.structure_check.isChecked()),
                "structure_strength": float(self.structure_strength_spin.value()),
                "local_enabled": bool(self.local_repaint_check.isChecked()),
                "local_region": str(self.local_region_combo.currentData() or "hair"),
                "local_feather": int(self.local_feather_spin.value()),
                "tone_enabled": bool(self.post_tone_check.isChecked()),
                "tone_target": str(self.post_tone_target.currentData() or "style"),
                "ink_enabled": bool(self.post_ink_check.isChecked()),
                "wardrobe_enabled": bool(getattr(self, "post_wardrobe_check", None) is None
                                         or self.post_wardrobe_check.isChecked()),
                "panel_open": bool(self.post_toggle_btn.isChecked()),
            }
        data[CONFIG_NODE] = node
        try:
            with open(CONFIG_IMAGE_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
        except Exception as exc:  # noqa: BLE001 - 记默认值失败不该阻断生图
            self._append_log(f"保存本 Tab 默认值失败(忽略): {exc}")

    # ---------------- 图片 ----------------
    def _on_images_changed(self, paths):
        # 缩略图出现/消失会改变网格高度，让布局把富余空间重新分给提示词编辑框
        if hasattr(self, "image_grid"):
            self.image_grid.updateGeometry()
        self._refresh_reference_guide()
        self._refresh_repaint_hint()

    def _reference_example(self):
        from utils.prompt_loader import render_prompt_file
        count = len(self.image_paths)
        if not count:
            return ""
        extra = [render_prompt_file("gpt-reference-example-extra-zh.md", {"image_index": i}).strip()
                 for i in range(2, count + 1)]
        _style_text, style_ref = self.current_style_block()
        style = render_prompt_file("gpt-reference-example-style-zh.md", {
            "style_index": count + 1 + len(self._style_detail_references())}).strip() if style_ref else ""
        return render_prompt_file("gpt-reference-example-zh.md", {
            "extra_roles": "\n" + "\n".join(extra) if extra else "",
            "style_reference": "\n" + style if style else ""}).strip()

    def _insert_reference_example(self):
        example = self._reference_example()
        if example:
            self.prompt_edit.appendPlainText(example)

    def _on_reference_clicked(self, path, number):
        # 卡片不抢焦点：只有正在编辑正文时才插入，查看图片仍可单击预览。
        if self.mode_combo.currentText() != MODE_REPAINT and self.prompt_edit.hasFocus():
            cursor = self.prompt_edit.textCursor()
            prefix = "" if cursor.atBlockStart() else " "
            cursor.insertText(f"{prefix}Image {number} ")
            self.prompt_edit.setTextCursor(cursor)

    def _update_reference_numbers(self, order):
        from utils.image_references import reference_changes
        previous = getattr(self, "_reference_order", [])
        self._reference_order = order
        if not previous or previous == order:
            return
        if self.mode_combo.currentText() == MODE_REPAINT:
            backup = str(self._mode_prompt_backup or "")
            for start, end, replacement in reversed(reference_changes(backup, previous, order)):
                backup = backup[:start] + replacement + backup[end:]
            self._mode_prompt_backup = backup
            return
        text = self.prompt_edit.toPlainText()
        changes = reference_changes(text, previous, order)
        if not changes:
            return
        saved_cursor = self.prompt_edit.textCursor()
        edit = QTextCursor(self.prompt_edit.document())
        edit.beginEditBlock()
        for start, end, replacement in reversed(changes):
            # Qt 文本位置按 UTF-16 计数，emoji 等字符不能按 Python 索引直接定位。
            edit.setPosition(len(text[:start].encode("utf-16-le")) // 2)
            edit.setPosition(len(text[:end].encode("utf-16-le")) // 2, QTextCursor.MoveMode.KeepAnchor)
            edit.insertText(replacement)
        edit.endEditBlock()
        self.prompt_edit.setTextCursor(saved_cursor)

    def _style_detail_references(self):
        from utils.style_reference import sampled_details
        from utils.style_generation import plan_style
        _text, reference = self.current_style_block()
        name = self.current_style_name()
        try:
            sample = self.style_sample.currentData() if hasattr(self, "style_sample") else "auto"
            styles, plan = plan_style(getattr(self, "_styles_data", {}), name, "gpt", sample)
            details = sampled_details(styles.get(name), reference, plan["sample"]) if reference else []
            self._style_detail_error = ""
            return details
        except (OSError, ValueError) as exc:
            self._style_detail_error = str(exc)
            return []  # Request preparation repeats validation and blocks sending.

    def _refresh_reference_guide(self):
        if not hasattr(self, "reference_guide_label"):
            return
        repaint = self.mode_combo.currentText() == MODE_REPAINT
        self.reference_guide_label.setVisible(not repaint)
        self.reference_example_btn.setVisible(not repaint)
        paths = self.image_paths if hasattr(self, "image_grid") else []
        count = len(paths)
        _style_text, style_ref = self.current_style_block()
        if hasattr(self, "style_sample"):
            name = self.current_style_name()
            self.style_sample.set_style_options(name, self._styles_data.get(name))
            self.style_sample.setEnabled(bool(style_ref) and not repaint)
        details = self._style_detail_references() if not repaint else []
        style_index = count + len(details) + 1
        order = [("content", os.path.normcase(os.path.abspath(path))) for path in paths]
        if style_ref:
            order.extend(("style-detail", item["sha256"]) for item in details)
            order.append(("system-style",))
        self._update_reference_numbers(order)
        limit = GPT_IMAGE2_MAX_REFERENCE_IMAGES - bool(style_ref) - len(details)
        if hasattr(self, "image_grid"):
            self.image_grid.max_images = limit if not repaint else GPT_IMAGE2_MAX_REFERENCE_IMAGES
            self.image_grid.set_auxiliary_image("" if repaint else style_ref, number=style_index)
        if hasattr(self, "ref_label"):
            mode_hint = "重绘=源图" if repaint else ("编辑=至少1张素材" if self.mode_combo.currentText() == MODE_EDIT else "生图=素材可留空")
            user_limit = GPT_IMAGE2_MAX_REFERENCE_IMAGES if repaint else limit
            self.ref_label.setText(f"已选 {count}/{user_limit} 张素材（{mode_hint}；拖动缩略图排序，图号随顺序变化）")
        self.reference_example_btn.setEnabled(bool(count))
        if count:
            user_range = "图1" if count == 1 else f"图1～图{count}"
            summary = f"{user_range} = 你插入的素材（按缩略图顺序）"
            if style_ref:
                summary += f"；图{style_index} = 系统画风图。"
            else:
                summary += "；未附加系统画风图。"
            summary += "\n正文中点击图片可插入 Image N；排序后 Image N / 图N 引用自动更新。请写清每张图用途和修改要求。"
        elif style_ref:
            summary = f"图{style_index} = 系统画风图；角色、动作和场景请用文字描述。上传人设图后，它将成为图1，画风图顺延。"
        else:
            summary = "上传后按图1、图2…引用，并写明每张图用途（人设 / 姿势 / 服装 / 背景）；选择画风后系统画风图排最后。"
        if count > limit and not repaint:
            summary += f"\n共{style_index}张超出上限：请移除素材图或局部参考。"
        if details:
            summary += "\n附加局部参考：" + "、".join(f"图{count+i+1}（{item['role']}）" for i, item in enumerate(details))
        if getattr(self, "_style_detail_error", ""):
            summary += "\n局部参考无效，发送前需修正：" + self._style_detail_error
        self.reference_guide_label.setText(summary)
        mapping = [f"图{i}：{os.path.basename(path)}（用户素材）" for i, path in enumerate(paths, 1)]
        if style_ref:
            mapping.extend(f"图{count+i+1}：{item['role']}（局部画风参考）" for i, item in enumerate(details))
            mapping.append(f"图{style_index}：{os.path.basename(style_ref)}（系统画风）")
        detail = "\n".join(mapping) + "\n\n" + (self._reference_example() if count else summary)
        detail += "\n\n光标在正文时点击缩略图，在光标处插入 Image N；系统画风图也可点击引用。排序时正文编号自动更新，删除被引用图片会标记待修正。"
        detail += "\n官方指南：https://developers.openai.com/cookbook/examples/multimodal/image-gen-models-prompting-guide"
        self.reference_guide_label.setToolTip(detail)
        self.reference_example_btn.setToolTip(detail + "\n点击将示例追加到正文，原有文字保留；请按实际任务修改示例。")

    def add_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择参考图", "", IMAGE_FILTER)
        self._add_paths(paths or [])

    def _add_paths(self, paths):
        """追加参考图，返回新增数量（超上限的会提示并忽略）。"""
        added, ignored = self.image_grid.add_paths(paths)
        if added:
            self._append_log(f"已添加 {added} 张参考图，当前 {self.image_grid.count()} 张")
        if ignored:
            QMessageBox.information(
                self, "提示", f"最多 {GPT_IMAGE2_MAX_REFERENCE_IMAGES} 张参考图，超出的 {ignored} 张已忽略。"
            )
        return added

    def clear_images(self):
        self.image_grid.clear()

    def dragEnterEvent(self, event):  # noqa: N802 - Qt 接口
        if collect_image_paths(event.mimeData()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event):  # noqa: N802 - Qt 接口
        paths = collect_image_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        self._add_paths(paths)
        event.acceptProposedAction()

    # ---------------- 生成 ----------------
    def resolve_request_size(self):
        """把「自动」解析成实际尺寸：有参考图就按参考图比例，否则用站点默认。"""
        site = self.current_site()
        fallback = DEFAULT_SIZE_BY_SITE[site]
        raw = self.size_combo.currentData() or fallback
        if site != SITE_AIGC2D:
            self.size_info_label.clear()
            return str(raw)
        model = self.current_model()
        if raw == SIZE_FOLLOW_INPUT:
            size = pick_gpt_image2_size_for_images(self.image_paths, fallback=fallback, model=model)
        else:
            size = normalize_gpt_image2_size(size=raw, model=model)
        self.size_info_label.setText(size.replace("x", "×"))
        return size

    def _preview_request(self):
        from utils.style_preview import show_preview
        if self.mode_combo.currentText() == MODE_REPAINT:
            QMessageBox.information(self, "预览请求", "独立重绘请使用工序预览。")
            return
        try:
            _, args = self.build_request(preview=True)
            show_preview(self, dict(title="GPT 首图", model=args["model"], prompt=args["prompt"],
                                    paths=args["image_paths"], record=args["style_record"]))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "预览请求", str(exc))

    def build_request(self, *, preview=False):
        """按当前站点组装 (后端函数, 调用参数)，供 Worker 调用（也便于测试）。"""
        site = self.current_site()
        raw_prompt = self.prompt_edit.toPlainText().strip()
        from utils.image_references import REMOVED_REFERENCE
        if REMOVED_REFERENCE in raw_prompt:
            raise ValueError("正文有已移除图片引用，请删除该标记或点击正确图片重新引用。")
        model = self.current_model()
        size = self.resolve_request_size() if hasattr(self, "resolve_request_size") else (
            self.size_combo.currentData() or DEFAULT_SIZE_BY_SITE.get(site, GPT_IMAGE2_SIZE_SQUARE))
        quality = self.quality_combo.currentData() or "high"
        output_format = self.output_format_combo.currentText().strip() or "png"
        mode_text = self.mode_combo.currentText()

        # 画风：gpt-image 通道用 prompt_gpt 短版；画风参考图追加到内容图**之后**（最后一张）
        from utils.styles import compose_style_prompt, ordered_reference_images
        style_name = self.current_style_name()
        style_text, style_ref = self.current_style_block()
        content_images = list(self.image_paths)
        from utils.style_generation import content_rule, plan_style, style_record
        task = "edit" if mode_text == MODE_EDIT else ("material" if content_images else "text")
        sample = self.style_sample.currentData() if hasattr(self, "style_sample") else "auto"
        styles, plan = plan_style(self._styles_data, style_name, "gpt", sample, task)
        if len(content_images) + bool(style_ref) > GPT_IMAGE2_MAX_REFERENCE_IMAGES:
            raise ValueError("素材图与系统画风图合计最多16张；请移除一张素材图或取消画风，避免画风图被截掉。")
        missing = [path for path in content_images if not os.path.isfile(path)]
        if missing:
            raise ValueError("素材图已不存在，请移除或重新添加以保持图号一致：" + os.path.basename(missing[0]))
        from utils.theme_color import apply_theme_color, theme_style
        color = self.color_selector.snapshot() if hasattr(self, "color_selector") else {}
        active_post = any(cfg.get("enabled") for cfg in self.post_pipeline_steps().values()) if color else False
        raw_with_color = apply_theme_color(raw_prompt, color,
            image_paths=ordered_reference_images(content_images, style_ref, style_ref_attached=bool(style_ref)),
            mode="generate" if mode_text == MODE_GENERATE else "edit",
            post_enabled=self.repaint_enabled() or active_post,
            content_prompt=raw_prompt)
        style_text = theme_style(style_text, color)
        rendering = ""
        if mode_text == MODE_GENERATE:
            from utils.style_gpt import gpt_generation_style_blocks
            style_text, rendering = gpt_generation_style_blocks(
                styles, style_name, style_text, custom_palette=bool(color.get("profile")))
        prompt = compose_style_prompt(style_text, raw_prompt,
                                      style_ref_attached=bool(style_ref),
                                      content_image_count=len(content_images))
        if rendering:
            prompt += "\n\n" + rendering
        from utils.wardrobe import apply_wardrobe, validate_wardrobe_style
        wardrobe = self.wardrobe_selector.snapshot()
        if not preview:
            self._prepared_wardrobe = wardrobe
        validate_wardrobe_style(self._styles_data, style_name, wardrobe)
        prompt = apply_wardrobe(prompt, wardrobe)
        # 配色只追加一次，且落点校验依据原正文，不把衣装注入视为已有授权物体。
        if color:
            prompt += raw_with_color[len(raw_prompt):]
        if not preview:
            self._prepared_color = color
        image_paths = ordered_reference_images(content_images, style_ref, style_ref_attached=bool(style_ref))
        from utils.style_reference import append_gpt_style_details
        prompt, image_paths = append_gpt_style_details(
            prompt, image_paths, styles.get(style_name),
            style_ref, len(content_images), sample=plan["sample"])
        if content_rule(plan):
            prompt += "\n\n" + content_rule(plan)
        record = style_record(plan, styles.get(style_name), image_paths, len(content_images),
                              prompt=prompt, model=model)
        if preview:
            return None, dict(prompt=prompt, image_paths=image_paths, model=model, style_record=record)
        self._prepared_style = record
        # 按最终附件（含自动追加的画风图）选接口，避免 generate 强制把图片发到
        # generations 的非标准 image 字段，再因上游不支持而回退重发。
        mode = "edit" if mode_text == MODE_EDIT or image_paths else "generate"
        if style_text:
            self._append_log(f"[画风] {style_name}：说明 {len(style_text)} 字符"
                             + (f" + 参考图 {os.path.basename(style_ref)}（提交顺序最后一张）" if style_ref
                                else "（该画风无参考图）"))

        if site == SITE_AUTODL:
            params = {
                "prompt": prompt,
                "image_paths": image_paths,
                "model": model,
                "aspect_ratio": "1:1",       # 尺寸由 size 直控
                "instructions": "",
                "api_type": API_TYPE_BY_SITE[site],
                "save_sub_dir": SAVE_SUB_DIR_BY_SITE[site],
                "file_prefix": FILE_PREFIX_BY_SITE[site],
                "return_metadata": False,
                "size": size,
                "quality": quality,
                "output_format": output_format,
            }
            return generate_image_openai_image, params

        params = {
            "prompt": prompt,
            "image_paths": image_paths,
            "model": model,
            "size": size,
            "quality": quality,
            "output_format": output_format,
            "n": int(self.n_spin.value()),
            "mode": mode,
            "api_type": API_TYPE_BY_SITE[site],
            "save_sub_dir": SAVE_SUB_DIR_BY_SITE[site],
            "file_prefix": FILE_PREFIX_BY_SITE[site],
            "return_metadata": False,
        }
        return generate_image_aigc2d_gpt, params

    def build_repaint_backend_request(self):
        """重绘模式下的 (后端函数, 参数)：直接对当前参考图（= 产物）走 Gemini 重绘。"""
        params = self.build_repaint_request(list(self.image_paths))
        params["source_paths"] = list(self.image_paths)
        return generate_image_repaint, params

    def generate(self):
        if self._pipeline_busy():
            return
        site = self.current_site()
        mode = self.mode_combo.currentText()
        api_type = API_TYPE_BY_SITE.get(site, "")
        if mode == MODE_REPAINT and hasattr(self, "color_selector") and self.color_selector.is_active():
            QMessageBox.warning(self, "配色设置", "配色与色调规则仅用于无参考图首图，请在配色规则中关闭色调及配色后再重绘")
            return

        # ---- 分支 1：重绘模式（输入=已拖入的产物）----
        if mode == MODE_REPAINT:
            from utils.gpt_workflow_settings import postprocess_enabled
            if not postprocess_enabled():
                QMessageBox.information(self, "后续工序关闭", "请先勾选「后续工序」再执行 Gemini 重绘。")
                return
            if not self.image_paths:
                QMessageBox.warning(
                    self, "提示",
                    "重绘模式需要至少 1 张图片：把 gpt-image 产物拖进「参考图」区，或先点「添加图片」。\n"
                    "（也可以先正常生图，再点「重绘结果列表的图」）",
                )
                return
            repaint_conf = self.current_repaint_config()
            repaint_api_type = str(repaint_conf.get("api_type") or REPAINT_DEFAULTS["api_type"])
            if not str(get_api_config(api_type=repaint_api_type).get("api_key") or "").strip():
                QMessageBox.warning(
                    self, "提示",
                    self._key_hint(repaint_api_type) + "，无法重绘。",
                )
                return
            self.save_repaint_defaults()
            backend, params = self.build_repaint_backend_request()
            self.log_view.clear()
            self._append_log(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} 开始重绘（源图 {len(self.image_paths)} 张）=====")
            self._append_log(
                f"[重绘] 模型 {params['model']} @{params['resolution']} ，每张 {params['repeat']} 次；"
                f"提示词来源: {'界面输入(覆盖)' if params.get('prompt') else str(repaint_conf.get('system_prompt'))}"
            )
            self._append_log("[状态] 已发出重绘请求，等待服务器返回（2K 单张通常 30~90 秒）...")
            self.generate_btn.setEnabled(False)
            self.cancel_btn.setEnabled(True)
            self.status_label.setText("重绘中...(2K 单张约 30~90s)")
            self.preview_label.setText("重绘中...")
            self._worker = GptImage2Worker(backend, params, self)
            self._worker.log.connect(self._append_log)
            recipe = self._freeze_post_recipe()
            self._worker.done.connect(lambda paths, recipe=recipe: self.on_done(paths, recipe))
            self._worker.error.connect(self.on_error)
            self._watch_generation_worker(self._worker)
            self._worker.start()
            return

        # ---- 分支 2/3：生图（可勾选接着重绘） / gpt-image 编辑 ----
        if not self.prompt_edit.toPlainText().strip():
            QMessageBox.warning(self, "提示", "请输入提示词")
            return
        if mode == MODE_EDIT and not self.image_paths:
            QMessageBox.warning(self, "提示", "编辑模式至少需要 1 张图片")
            return
        if not str(get_api_config(api_type=api_type).get("api_key") or "").strip():
            QMessageBox.warning(
                self,
                "提示",
                self._key_hint(api_type) + "，请先在「设置 → 图片生成 API」里填写。",
            )
            return
        # 生图与编辑都支持出图后接着重绘（gpt-image 两种模式出的分辨率都偏低）
        from utils.gpt_workflow_settings import postprocess_enabled
        chain_repaint = postprocess_enabled() and bool(self.repaint_check.isChecked()) and mode in (MODE_GENERATE, MODE_EDIT)
        if chain_repaint:
            repaint_api_type = str(self.current_repaint_config().get("api_type") or REPAINT_DEFAULTS["api_type"])
            if not str(get_api_config(api_type=repaint_api_type).get("api_key") or "").strip():
                QMessageBox.warning(
                    self, "提示",
                    "已勾选「出图后立即重绘优化」，但 " + self._key_hint(repaint_api_type) + "。",
                )
                return
            self.save_repaint_defaults()

        self.save_defaults()
        try:
            backend, params = self.build_request()
            from utils.theme_color import record_request
            color_record = record_request(getattr(self, "_prepared_color", {}), params["prompt"],
                model=params["model"], channel=params["api_type"],
                context={"entry": "gpt_image2", "size": params.get("size"), "quality": params.get("quality")})
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "生成设置", str(exc))
            return
        repaint_params = None
        if chain_repaint:
            repaint_params = self.build_repaint_request(list(self.image_paths),
                                                        wardrobe=self._prepared_wardrobe)
            repaint_params.pop("source_paths", None)

        self.log_view.clear()
        self._append_log(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} 开始生成 =====")
        for line in format_request_dump(params, get_api_config(api_type=api_type), site, api_type, mode if mode != MODE_REPAINT else "edit"):
            self._append_log(line)
        self._append_log(f"[后端] 将要调用: {getattr(backend, '__name__', backend)}(...)")
        if chain_repaint:
            if repaint_params.get('refine'):
                self._append_log(
                    f"[链路] 生图 → 源图诊断 → 按需针对性修复 → 背景清理 → 独立衣装 → 整体/头发与光照（逐步审计）"
                    f"（{repaint_params.get('model')} @{repaint_params.get('resolution')}）。"
                    "优化最多4图5分析；失败回退输入，无自动重试。"
                )
            else:
                self._append_log(
                    f"[链路] 生图 → 重绘（{repaint_params.get('model')} @{repaint_params.get('resolution')}，"
                    f"每张 {repaint_params.get('repeat')} 次），最终产物为重绘结果。"
                )
            style_refs = repaint_params.get("extra_reference_paths", [])
            self._append_log(
                "[重绘分工] Image 1 = 本轮 GPT 首图（内容/构图）；Image 2 = "
                + str(style_refs[0]) + "（画法）；仅修主要结构碎线，保留笔触与软边。"
                if style_refs else "[重绘分工] 仅源图，画法与内容均以源图为准；不复用生图正文。"
            )
        if site == SITE_AUTODL:
            self._append_log("[提示] autodl 通道一次只出一张，且无法中途取消（请求返回后才结束）。")
        post_steps = self.post_pipeline_steps()
        active_post = [name for name, cfg in post_steps.items() if isinstance(cfg, dict) and cfg.get("enabled")]
        if active_post:
            labels = {"structure": "结构线叠加", "local": "局部重绘+羽化贴回（已停用）",
                      "wardrobe": "衣装重绘", "tone": "色调校准", "ink": "线条加墨"}
            self._append_log("[链路] 出图" + (" → 重绘" if chain_repaint else "")
                             + " → " + " → ".join(labels.get(n, n) for n in active_post)
                             + "，最终产物为最后一道工序的输出。")
        self._append_log("[状态] 已发出请求，等待服务器返回（high/max 画质单张可能需要 1~5 分钟）...")

        self.generate_btn.setEnabled(False)
        self.cancel_btn.setEnabled(site == SITE_AIGC2D)
        self.status_label.setText("生成中...(high 画质可能要几分钟)")
        self.preview_label.setText("请求中...")

        color_kwargs = {"color_record": color_record} if color_record else {}
        if self._prepared_wardrobe:
            color_kwargs["wardrobe_spec"] = self._prepared_wardrobe
        self._worker = GptImage2Worker(backend, params, self, repaint_params=repaint_params, **color_kwargs)
        self._worker.style_record = getattr(self, "_prepared_style", {})
        self._worker.log.connect(self._append_log)
        if color_record:
            self._worker.done.connect(lambda paths: self._on_theme_done(paths, True))
        else:
            recipe = self._freeze_post_recipe()
            self._worker.done.connect(lambda paths, recipe=recipe: self.on_done(paths, recipe))
        self._worker.raw_done.connect(self._on_raw_products)
        self._worker.error.connect(self.on_error)
        self._watch_generation_worker(self._worker)
        self._worker.start()

    def _on_raw_products(self, paths):
        """链式模式下先记录未重绘的原始产物（只写日志，不进结果列表）。"""
        self._refine_live_path = paths[0] if paths else None
        for path in paths or []:
            self._append_log(f"[原始产物] {path}")
        self._append_log(
            f"[原始产物] 共 {len(paths or [])} 张，内容检查通过才采用重绘图，否则保留原图；"
            "想对比可点「打开所在目录」。"
        )

    def cancel_generation(self):
        if self._worker and self._worker.isRunning():
            self._worker.requestInterruption()
            self.status_label.setText("已请求取消，等待当前请求返回...")

    def _pipeline_busy(self):
        # Keep the task busy until finished has been handled, including the gap
        # between a result signal and the actual end of run().
        return bool(getattr(self, '_shutdown_pending', False) or self._worker is not None
                    or getattr(self, '_post_worker', None) is not None
                    or (getattr(self, 'prompt_optimizer', None) and self.prompt_optimizer.busy))

    def _refresh_task_controls(self):
        busy = self._pipeline_busy()
        self.generate_btn.setEnabled(not busy)
        self.repaint_results_btn.setEnabled(not busy)
        self.post_retry_btn.setEnabled(not busy and self._post_retry_available)
        self.cancel_btn.setEnabled(bool(self._worker and getattr(self._worker, 'cancellable', True)
                                       and not getattr(self, '_shutdown_pending', False)))
        self.refresh_refine_buttons()
        if hasattr(self, "prompt_optimizer"):
            self.prompt_optimizer.refresh()

    def _watch_generation_worker(self, worker):
        worker.cancellable = getattr(worker, 'params', {}).get('api_type') != 'autodl'
        worker.finished.connect(lambda worker=worker: self._on_worker_finished(worker))
        self._refresh_task_controls()

    def _on_worker_finished(self, worker=None):
        worker = worker or self._worker
        if worker is self._worker:
            self._worker = None
            self._refine_live_path = None
        if worker is not None:
            worker.deleteLater()
        self._refresh_task_controls()
        self.refresh_refine_status()

    def _on_theme_done(self, paths, frozen_color):
        # UI 在收费调用期间可修改；本轮主题首图不能因此被追加新的后处理。
        if frozen_color:
            if paths:
                self._show_results(paths)
            else:
                self.status_label.setText("完成(无图片) —— 详见下方日志")
            return
        self.on_done(paths)

    def _freeze_post_recipe(self):
        steps = deepcopy(self.post_pipeline_steps())
        if steps.get('tone', {}).get('enabled'):
            steps['tone']['reference_path'] = self.tone_reference_path()
        return {'steps': steps, 'style_ref_path': self.current_style_block()[1]}

    def on_done(self, paths, recipe=None):
        paths = [p for p in (paths or []) if p]
        if not paths:
            self.status_label.setText("完成(无图片) —— 详见下方日志")
            self._append_log("[结果] 服务器没有返回可用图片。排查顺序：")
            self._append_log("       1) 上方『请求 URL / 请求数据』是否发到了预期端点与字段")
            self._append_log("       2) 上方『服务器原始返回信息』里的 error/message（审核拦截 moderation_blocked、余额不足、参数不支持等）")
            self._append_log("       3) 上方『服务器返回 JSON 已保存到: …』给出的文件，含完整原文")
            self._append_log("       4) 本机日志文件 log/<日期>.log，内容相同且含重试过程")
            return
        recipe = recipe if recipe is not None else self._freeze_post_recipe()
        steps = recipe['steps']
        if any(cfg.get("enabled") for cfg in steps.values()):
            self._start_post_process(paths, recipe)
            return
        self._show_results(paths)

    def _refresh_post_retry(self, paths):
        """根据 pipeline-steps 里的清单决定「重试失败步骤」是否可用。"""
        if not hasattr(self, "post_retry_btn"):
            return
        from utils.post_process import pipeline_failures
        work_dir = os.path.join(os.path.dirname(os.path.abspath(paths[0])), "pipeline-steps") if paths else ""
        failures = pipeline_failures(work_dir) if work_dir else []
        self._post_retry_available = bool(failures)
        self._refresh_task_controls()
        if failures:
            self.status_label.setText(f"部分完成：{len(failures)} 个后处理步骤失败（可点「重试失败步骤」）")

    def _show_results(self, paths):
        paths = [p for p in (paths or []) if p]
        if not paths:
            self.status_label.setText("完成(后处理无产物) —— 详见下方日志")
            return
        self.status_label.setText(f"完成, {len(paths)} 张")
        for path in paths:
            name = os.path.basename(path)
            size = ""
            saved_time = "时间未知"
            try:
                size = f"  ({os.path.getsize(path) / 1024:.0f} KB)"
                saved_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(path)))
            except OSError:
                pass
            # 时间置前；文件名超长自动省略，完整路径保留在悬浮提示中。
            item = QListWidgetItem(f"{saved_time}  |  {name}{size}")
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(f"文件时间：{saved_time}\n{path}")
            self.result_list.addItem(item)
            self._append_log(f"[结果] 已保存: {path}")
        self.result_list.setCurrentRow(self.result_list.count() - len(paths))
        self.show_preview(paths[0])
        self.preview_refine_stage()

    def load_refine_product(self):
        path, _ = QFileDialog.getOpenFileName(self, '载入 refine 记录或图片', 'data', 'Refine记录/图片 (*.json *.png *.jpg *.jpeg *.webp)')
        if not path:
            return
        try:
            from utils.refine_state import read_record, find_record
            found = (path, read_record(path)) if path.lower().endswith('-refine.json') else find_record(path)
            if not found:
                raise ValueError('找不到该产物的 refine 记录')
            self._show_results([found[1]['selected'] if path.lower().endswith('-refine.json') else path])
            self._refine_record_path = found[0]
            self.refresh_refine_status(record_path=found[0])
        except (OSError, ValueError, KeyError) as exc:
            self.status_label.setText(str(exc))

    def refresh_refine_status(self, record_path=None):
        if not hasattr(self, 'refine_status_view'):
            return
        from utils.refine_state import find_record, read_record, status_text, default_stage, stages_for_record, LABELS
        busy = self._worker is not None and self._worker.isRunning()
        item = self.result_list.currentItem()
        path = self._refine_live_path if busy and self._refine_live_path else (item.data(Qt.ItemDataRole.UserRole) if item else None)
        try:
            explicit = record_path or (item.data(Qt.ItemDataRole.UserRole + 1) if item and not busy else None)
            found = (explicit, read_record(explicit)) if explicit else find_record(path)
            if not found:
                self._refine_record_path = None
                self.refine_status_view.clear()
            else:
                changed = self._refine_record_path != found[0]
                state_changed = getattr(self, '_refine_last_state', None) != (found[0], found[1].get('status'))
                self._refine_last_state = (found[0], found[1].get('status'))
                self._refine_record_path = found[0]
                if item and record_path:
                    item.setData(Qt.ItemDataRole.UserRole + 1, record_path)
                if busy:
                    live = next((s for s in reversed(found[1].get('stages', []))
                                 if s.get('status') in ('requested', 'retrying')), None)
                    if live:
                        key = live.get('key', '')
                        self.status_label.setText('当前工序：' + LABELS.get(key.removesuffix('-audit'), key)
                                                  + ('审计' if key.endswith('-audit') else '修复')
                                                  + ('（接口重试中）' if live.get('status') == 'retrying' else '…'))
                self.refine_status_view.setPlainText(status_text(found[1]))
                self.refine_status_view.setToolTip(found[0])
                if not busy and (found[1].get('status') in ('fallback', 'stopped') or
                                 (found[1].get('workflow') not in ('whole', 'targeted_whole', 'hybrid') and
                                  any(s.get('status') == 'rejected' for s in found[1].get('stages', [])))):
                    self.status_label.setText('Refine 未完成，保留最近通过图；可重试或人工采用候选继续')
                expected = stages_for_record(found[1])
                if changed or tuple(self.refine_stage_combo.itemData(i) for i in range(self.refine_stage_combo.count())) != expected:
                    self.refine_stage_combo.blockSignals(True)
                    self.refine_stage_combo.clear()
                    for stage in stages_for_record(found[1]):
                        self.refine_stage_combo.addItem(LABELS[stage], stage)
                    self.refine_stage_combo.setCurrentIndex(self.refine_stage_combo.findData(default_stage(found[1])))
                    self.refine_stage_combo.blockSignals(False)
                elif state_changed and found[1].get('status') in ('fallback', 'stopped'):
                    self.refine_stage_combo.setCurrentIndex(self.refine_stage_combo.findData(default_stage(found[1])))
        except (OSError, ValueError, KeyError, TypeError):
            pass  # Atomic writer may still be publishing a live record.
        self.refresh_refine_buttons()

    def refresh_refine_buttons(self):
        if not hasattr(self, 'refine_retry_btn'):
            return
        from utils.refine_state import read_record, image_stage
        busy = self._pipeline_busy()
        from utils.gpt_workflow_settings import postprocess_enabled
        enabled = bool(self._refine_record_path) and not busy and postprocess_enabled()
        self.refine_retry_btn.setEnabled(enabled)
        self.refine_continue_btn.setEnabled(enabled)
        force = False
        if enabled:
            try:
                record = read_record(self._refine_record_path)
                finished = record.get('status') == 'finished'
                self.refine_continue_btn.setEnabled(not finished)
                entry = image_stage(record, self.refine_stage_combo.currentData())
                force = bool(not finished and entry and entry.get('outputs') and entry.get('status') != 'requested')
            except (OSError, ValueError, KeyError):
                pass
        self.refine_force_btn.setEnabled(force and enabled)
        self.refine_load_btn.setEnabled(not busy)
        self.refine_stage_combo.setEnabled(not busy)

    def preview_refine_stage(self):
        self.refresh_refine_buttons()
        if not self._refine_record_path:
            return
        from utils.refine_state import read_record, image_stage
        try:
            entry = image_stage(read_record(self._refine_record_path), self.refine_stage_combo.currentData())
            if entry and entry.get('outputs') and os.path.isfile(entry['outputs'][0]):
                self.show_preview(entry['outputs'][0])
                self.preview_label.setToolTip('当前 refine 步骤候选：' + entry['outputs'][0])
        except (OSError, ValueError, KeyError):
            pass

    def continue_refine(self):
        if not self._refine_record_path or self._pipeline_busy():
            return
        from utils.refine_state import read_record, default_stage, can_resume_audit
        try:
            record = read_record(self._refine_record_path)
            if record.get('status') == 'finished':
                self.refresh_refine_buttons()
                return
            stage = default_stage(record)
            self.refine_stage_combo.setCurrentIndex(self.refine_stage_combo.findData(stage))
            self.retry_refine(audit_only=can_resume_audit(record, stage))
        except (OSError, ValueError, KeyError) as exc:
            self.status_label.setText('断点不可用：' + str(exc))

    def retry_refine(self, force=False, audit_only=False):
        from utils.gpt_workflow_settings import postprocess_enabled
        if not postprocess_enabled():
            self._append_log("后续工序关闭，请先勾选「后续工序」再执行修复或审计。")
            return
        if not self._refine_record_path or self._pipeline_busy():
            return
        stage = self.refine_stage_combo.currentData()
        from utils.refine_state import resume_plan
        try:
            plan = resume_plan(self._refine_record_path, stage, force, audit_only=audit_only)
            if force and plan['record'].get('status') == 'finished':
                self.refresh_refine_buttons()
                return
        except (OSError, ValueError, KeyError) as exc:
            self.status_label.setText('断点不可用：' + str(exc))
            return
        worker = (RefineRetryWorker(self._refine_record_path, stage, force, self, audit_only=True)
                  if audit_only else RefineRetryWorker(self._refine_record_path, stage, force, self))
        from utils.refine_delivery import delivery_recipe
        item = self.result_list.currentItem()
        product = item.data(Qt.ItemDataRole.UserRole) if item else plan['source']
        worker.delivery_recipe = delivery_recipe(product, plan['record'])
        self._worker = worker
        self._refine_live_path = plan['source']
        self.generate_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.status_label.setText('复用候选，补跑审计并继续…' if audit_only else '人工采用候选并继续 refine…' if force else '重试 refine 工序…')
        worker.log.connect(self._append_log)
        worker.log.connect(self._on_post_progress)
        # Delivery is done in the worker from the saved downstream recipe, on the new candidate.
        worker.done.connect(self._show_results)
        worker.error.connect(self.on_error)
        self._watch_generation_worker(worker)
        worker.start()
        self.refresh_refine_buttons()

    def reload_styles(self):
        """从 conf/config-styles.json 加载画风列表（第一项 = 默认(无附加)）。"""
        if not hasattr(self, "style_combo"):
            return
        current = self.style_combo.currentText()
        self._styles_data = {}
        try:
            import json as _json
            with open(CONFIG_STYLES_FILE, encoding="utf-8") as f:
                self._styles_data = _json.load(f) or {}
        except Exception as exc:  # noqa: BLE001 - 画风表读不到不该影响生图
            self._append_log(f"[画风] 读取 {CONFIG_STYLES_FILE} 失败（忽略）: {exc}")
        self.style_combo.blockSignals(True)
        self.style_combo.clear()
        self.style_combo.addItem(STYLE_NONE)
        from utils.styles import enabled_style_names
        for name in enabled_style_names(self._styles_data):
            self.style_combo.addItem(str(name))
        idx = self.style_combo.findText(current)
        self.style_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.style_combo.blockSignals(False)
        self._refresh_style_info()
        self._refresh_reference_guide()

    def current_style_name(self) -> str:
        if not hasattr(self, "style_combo"):
            return ""
        text = self.style_combo.currentText().strip()
        return "" if text == STYLE_NONE else text

    def current_style_block(self) -> tuple:
        """返回 (画风短版文本, 画风参考图路径)。gpt-image 通道优先用 prompt_gpt。"""
        from utils.styles import ref_image_valid, style_prompt, style_prompt_gpt, style_ref_image
        name = self.current_style_name()
        if not name:
            return "", ""
        gpt_text = style_prompt_gpt(self._styles_data, name).strip()
        text = gpt_text or style_prompt(self._styles_data, name).strip()
        ref = style_ref_image(self._styles_data, name)
        return text, (ref if ref_image_valid(ref) else "")

    def _on_style_changed(self, _index=None):
        self._refresh_style_info()
        self._refresh_reference_guide()
        self._refresh_budget()

    def _refresh_style_info(self):
        if not hasattr(self, "style_info_label"):
            return
        name = self.current_style_name()
        if not name:
            self.style_info_label.setText("未附加画风说明（只用提示词框里的文字）")
            return
        text, ref = self.current_style_block()
        src = "prompt_gpt（gpt-image 专用短版）" if str(
            __import__("utils.styles", fromlist=["x"]).style_prompt_gpt(self._styles_data, name)).strip() \
            else "prompt（全量说明，未转换 prompt_gpt）"
        parts = [f"{len(text)} 字符 / {src}"]
        parts.append("画风参考图: " + (os.path.basename(ref) if ref else "无（该画风没配参考图）"))
        if not self._styles_data.get(name, {}).get("prompt_gpt"):
            parts.append("⚠ 缺 prompt_gpt，建议跑 tools/convert_styles_gpt.py --only " + name)
        self.style_info_label.setText(" ｜ ".join(parts))
        self.style_info_label.setStyleSheet("color: #b26a00;" if not ref else "")

    def _refresh_budget(self):
        """刷新提示词长度护栏 + 单张全工序成本估算（常驻显示）。"""
        if not hasattr(self, "budget_label"):
            return
        try:
            from utils.cost_estimate import (format_budget, format_pipeline_cost, estimate_pipeline,
                                             prompt_budget, cached_pricing)
        except Exception as exc:  # noqa: BLE001 - 估算不可用不该影响生图
            self.budget_label.setText(f"（长度/成本估算不可用: {exc}）")
            return
        text = self.prompt_edit.toPlainText() if hasattr(self, "prompt_edit") else ""
        style_text = self.current_style_block()[0] if hasattr(self, "style_combo") else ""
        if self.mode_combo.currentText() == MODE_GENERATE:
            from utils.style_gpt import gpt_generation_style_blocks
            style_text, rendering = gpt_generation_style_blocks(
                self._styles_data, self.current_style_name(), style_text)
            style_text += "\n\n" + rendering
        if hasattr(self, "wardrobe_selector") and self.mode_combo.currentText() != MODE_REPAINT:
            from utils.wardrobe import wardrobe_prompt
            style_text += wardrobe_prompt(self.wardrobe_selector.snapshot())
        if hasattr(self, "color_selector") and self.color_selector.is_active():
            try:
                style_text += self.color_selector.snapshot()["prompt"]
            except ValueError:
                pass  # 不完整落点在提交前报告，预算刷新不弹窗。
        budget = prompt_budget(len(text), style_chars=len(style_text))
        steps = self.post_pipeline_steps() if hasattr(self, "structure_check") else {}
        from utils.gpt_workflow_settings import postprocess_enabled
        chain_repaint = postprocess_enabled() and bool(self.repaint_check.isChecked()) if hasattr(self, "repaint_check") else False
        try:
            est = estimate_pipeline(
                max(1, len(text) + len(style_text)),
                pricing=cached_pricing(),
                size=str(self.resolve_request_size() if hasattr(self, "resolve_request_size") else
                         self.size_combo.currentData() or DEFAULT_SIZE_BY_SITE.get(self.current_site(),
                                                                                  GPT_IMAGE2_SIZE_SQUARE)),
                quality=str(self.quality_combo.currentData() or "medium"),
                gpt_model=self.current_model(),
                ref_images=len(self.image_paths or []),
                repaint_model=str(self.current_repaint_config()["model"]),
                refine_background_model=self.current_repaint_config()["refine_background_model"],
                refine_clothing_model=self.current_repaint_config()["refine_clothing_model"],
                local_model=str(load_repaint_config()["model"]),
                include_repaint=chain_repaint,
                include_content_guard=chain_repaint,
                include_refine=self.automatic_refine_enabled(),
                include_structure=bool(steps.get("structure", {}).get("enabled")),
                include_local=bool(steps.get("local", {}).get("enabled")),
                # 「衣装重绘」是真实的一次 Gemini 2K 重绘调用，估算不能漏
                include_wardrobe=bool(steps.get("wardrobe", {}).get("enabled")),
            )
        except Exception as exc:  # noqa: BLE001
            est = None
            self._append_log(f"[估算] 成本估算失败（忽略）: {exc}")

        uncalibrated_quality = self.quality_combo.currentData() in {"xhigh", "max"}
        if uncalibrated_quality:
            # Do not silently estimate these new tiers using medium's token count.
            est = None
        detail_lines = [format_budget(budget)]
        if uncalibrated_quality:
            detail_lines.append("xhigh/max 成本尚未校准，请以实际返回 token 用量和账单为准。")
        if est:
            detail_lines.extend(format_pipeline_cost(est).splitlines())
            detail_lines.append("逐工序：" + " + ".join(
                f"{s['label'].split(' ')[0]} ${s['usd']:.4f}" for s in est["steps"]))
        # 单行摘要：只留用户最需要在打字时看到的信息（还能写多少字符 / 会不会爆 / 花了多少钱）
        summary = f"长度 {budget['total_chars']:,} 字符"
        if budget["over_hard"]:
            summary += f" ｜ ⚠ 超硬上限 {budget['total_chars'] - budget['hard_limit']:,}，中转站会断连"
        elif budget["over_soft"]:
            summary += f" ｜ 超建议值 {budget['total_chars'] - budget['soft_limit']:,} 字符，参考效果可能减弱"
        else:
            summary += f" ｜ 还能输入约 {budget['remaining_soft']:,} 字符"
        if est:
            summary += f" ｜ 估算 ¥{est['total_cny']:.2f}"
        elif uncalibrated_quality:
            summary += " ｜ 成本待实际用量"
        # 超长时右边截断（左边是"超没超"的关键信息）；QLabel 不支持省略号，这里手工裁
        keep = max(24, self.budget_label.width() // 8)
        self.budget_label.setText(summary if len(summary) <= keep else summary[:keep - 1] + "…")
        self.budget_label.setToolTip(
            "\n".join(detail_lines) + "\n\n"
            "长度：软上限 2000 字符（超过它画风参考图基本失效）、硬上限 15000 字符"
            "（本中转站实测 15662 字符直接断连），官网上限 32000。\n"
            "自动重绘成本含最多2次内容审计和1次条件清除，属于上限估算；无需清除时只做初审。\n"
            "成本：按中转站公开价目 + 本项目实测 token 用量估算（new-api 口径），"
            "分组倍率取实测路由分组（gpt-image → Openai-Gpt-1，Gemini 图片 → Discounted-Banana-1）。"
        )
        if budget["over_hard"]:
            color = "#c62828"
        elif budget["over_soft"]:
            color = "#b26a00"
        else:
            color = "#3a6b35"
        self.budget_label.setStyleSheet(f"color: {color};")

    def _start_pricing_refresh(self):
        """后台拉一次价目表（首次显示用内置快照，拿到网络价目后再刷新一次）。"""
        if getattr(self, "_pricing_worker", None) is not None:
            return
        self._pricing_worker = PricingWorker(self)
        self._pricing_worker.done.connect(self._on_pricing_ready)
        self._pricing_worker.finished.connect(lambda worker=self._pricing_worker: self._on_pricing_finished(worker))
        self._pricing_worker.start()

    def _on_pricing_ready(self, ok):
        if ok:
            self._refresh_budget()

    def _on_pricing_finished(self, worker):
        if worker is getattr(self, '_pricing_worker', None):
            self._pricing_worker = None
        worker.deleteLater()

    def post_pipeline_steps(self):
        """按界面勾选框组装后处理流水线（未勾选的工序不会执行）。

        工序配置统一由 `utils.analysis_gen.pipeline_steps_from_flags` 生成 —— 与「图片分析」Tab 的
        gpt 通道同源，避免两边各写一份默认值后漂移。色调校准是**本地**工序（零 API 成本），
        但它必须有一个目标图：没有可用目标时这里直接不启用，免得白跑一遍还改掉产物名。
        """
        from utils.gpt_workflow_settings import postprocess_enabled
        if not postprocess_enabled():
            return {}
        from utils.analysis_gen import pipeline_steps_from_flags
        return pipeline_steps_from_flags(
            repaint=False,          # 重绘在本 Tab 是独立的「重绘模式 / 链式重绘」，不走这条流水线
            structure=bool(self.structure_check.isChecked()),
            structure_strength=float(self.structure_strength_spin.value()),
            # 「局部重绘 + 羽化贴回」已停用（用户 2026-10-07）：这里恒定 False，勾选框也摘掉了
            local=False,
            local_region=str(self.local_region_combo.currentData() or "hair"),
            local_feather=int(self.local_feather_spin.value()),
            resolution=str(self.repaint_resolution_combo.currentText() or "2K"),
            tone=bool(self.post_tone_check.isChecked()) and bool(self.tone_reference_path()),
            tone_target=str(self.post_tone_target.currentData() or "style"),
            ink=bool(self.post_ink_check.isChecked()),
            # 「衣装重绘」：最后一道 Gemini 重绘（专用固件），在本地色调/加墨之前
            wardrobe=bool(getattr(self, "post_wardrobe_check", None) is None
                          or self.post_wardrobe_check.isChecked()) and not self.automatic_refine_enabled(),
        )

    def tone_reference_path(self) -> str:
        """色调校准的目标图：目标=画风参考图 → 所绘画风的参考图；目标=输入照片 → 第一张参考图。"""
        target = str(self.post_tone_target.currentData() or "style")
        if target == "photo":
            return str(self.image_paths[0]) if self.image_paths else ""
        return str(self.current_style_block()[1] or "")

    def _last_post_outputs(self):
        """最近一次生成/重绘的产物路径（重试用）。"""
        paths = []
        for i in range(self.result_list.count()):
            item = self.result_list.item(i)
            p = item.data(Qt.ItemDataRole.UserRole)
            if p and os.path.isfile(p):
                paths.append(p)
        return paths

    def retry_failed_post_steps(self):
        from utils.gpt_workflow_settings import postprocess_enabled
        if not postprocess_enabled():
            self._append_log("后续工序关闭，请先勾选「后续工序」再重试。")
            return
        """从失败节点继续跑后处理（已成功的步骤会被跳过）。"""
        if self._pipeline_busy():
            return
        from utils.post_process import pipeline_failures
        sources = self._last_post_outputs()
        if not sources:
            QMessageBox.information(self, "提示", "结果列表里没有可用产物，先跑一次生成。")
            return
        work_dir = os.path.join(os.path.dirname(os.path.abspath(sources[0])), "pipeline-steps")
        failures = pipeline_failures(work_dir)
        if not failures:
            QMessageBox.information(self, "提示", "没有发现失败的后处理步骤。")
            return
        names = "、".join(sorted({str(f.get("step")) for f in failures}))
        self._append_log(f"[后处理] 重试失败步骤: {names}")
        self._start_post_process(sources)

    def _on_post_progress(self, message):
        """把后处理进度同步到状态栏（避免"生成返回就算完成"的错觉）。"""
        text = str(message or "")
        if "[工序]" in text or "[refine]" in text or "[refine审计]" in text:
            self.status_label.setText("后处理中… " + text.replace("[工序]", "").replace("[refine]", "").replace("[refine审计]", "审计：").strip()[:80])

    def _start_post_process(self, paths, recipe=None):
        """在后台线程跑勾选的后处理工序（局部重绘要走网络，不能卡 UI）。"""
        if self._post_worker is not None:
            return
        recipe = recipe if recipe is not None else self._freeze_post_recipe()
        steps = deepcopy(recipe['steps'])
        self.status_label.setText("后处理中...(联网工序可能要 1 分钟)")
        firmware = None
        # 局部重绘已停用：它以前是唯一需要「当前重绘固件文本」的本地工序。
        # 现在的联网工序是「衣装重绘」，固件由 steps["wardrobe"]["firmware"] 自带（专用固件）。
        self._post_worker = PostProcessWorker(paths, steps, firmware, self,
                                              style_ref_path=recipe['style_ref_path'])
        self._post_worker.log.connect(self._append_log)
        self._post_worker.log.connect(self._on_post_progress)
        self._post_worker.done.connect(self._on_post_done)
        self._post_worker.finished.connect(lambda worker=self._post_worker: self._on_post_finished(worker))
        self._refresh_task_controls()
        self._post_worker.start()

    def _on_post_done(self, paths):
        self._show_results(paths)

    def _on_post_finished(self, worker):
        if worker is self._post_worker:
            self._post_worker = None
        worker.deleteLater()
        self._refresh_task_controls()

    def closeEvent(self, event):
        from utils.gui_shutdown import defer_close_until_threads_finish
        if not defer_close_until_threads_finish(self, event):
            super().closeEvent(event)

    def on_error(self, message):
        self.status_label.setText("出错")
        self._append_log(f"[结果] 调用失败: {message}")
        self._append_log("       排查: 确认 conf/config.json 中该站点的 base_url / api_key / model；"
                         "网络异常与 429/5xx 会自动重试，4xx（参数/审核）直接把服务器原文落盘")
        QMessageBox.critical(self, "生成错误", str(message)[:600])

    def show_preview(self, path):
        self._preview_path = os.path.abspath(path) if path else ''
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.preview_label.setText("无法预览")
            return
        self.preview_label.setPixmap(pixmap)
        self.preview_label.setToolTip(self._preview_path + '\n点击查看大图')

    def open_product_image(self, path):
        if not path or not os.path.isfile(path):
            return
        if not hasattr(self, '_image_dialog'):
            self._image_dialog = ProductImageDialog(self)
        self._image_dialog.load_image(os.path.abspath(path))
        self._image_dialog.show()
        self._image_dialog.raise_()

    def open_containing_dir(self, path):
        if path and os.path.exists(path):
            os.startfile(os.path.dirname(path))  # noqa: S606 - 打开所在目录

    def open_item(self, item):
        self.open_containing_dir(item.data(Qt.ItemDataRole.UserRole))

    def _append_log(self, message):
        self.log_view.appendPlainText(str(message))
        scrollbar = self.log_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def copy_log(self):
        QApplication.clipboard().setText(self.log_view.toPlainText())
        self.status_label.setText("日志已复制到剪贴板")

    # ---------------- 生命周期 ----------------
    def showEvent(self, event):  # noqa: N802 - Qt 接口
        super().showEvent(event)
        self.refresh_api_hint()
