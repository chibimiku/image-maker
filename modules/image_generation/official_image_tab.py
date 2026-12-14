"""Qt settings and generation for the three direct image APIs."""

from pathlib import Path

from PyQt6.QtCore import QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QDesktopServices, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

from modules.image_generation.gpt_image2_tab import ResizableImagePreview
from modules.image_generation.ref_image_grid import RefImageGrid
from modules.others import official_image_api as official
from modules.others import seedream_gemini as hybrid
from utils.style_reference_widget import ReferenceCropDialog
from utils.style_ref_widget import StyleSampleCombo


FIELDS = {
    official.MINIMAX: {
        "model": ("模型", official.api.MINIMAX_H3_MODELS),
        "size": ("尺寸 · auto 或宽x高", str),
        "aspect_ratio": ("比例 · auto 或 X:Y（仅自动尺寸）", str),
        "area": ("分辨率（仅自动尺寸）", ("1K", "2K", "4K")),
        "n": ("张数", (1, 10)),
        "output_format": ("文件格式", ("png", "jpeg", "webp")),
        "response_format": ("响应格式", ("url", "b64_json")),
        "output_compression": ("压缩质量 · 0–100，留空用默认值", str),
        "disable_prompt_enhanced": ("关闭提示词增强（仅文生图）", bool),
        "aigc_watermark": ("添加水印", bool),
    },
    official.MOSS: {
        "model": ("模型", (*official.MOSS_MODELS, *(f"{model}-2026-10-09" for model in official.MOSS_MODELS))),
        "size": ("尺寸 · 宽x高", str),
        "negative_prompt": ("负向提示词", str),
        "seed": ("随机种子 · 留空随机", str),
        "num_inference_steps": ("推理步数 · 留空用默认值", str),
        "guidance_scale": ("引导系数 · 留空用默认值", str),
        "prompt_enhance": ("提示词增强（另计费）", bool),
        "watermark": ("添加可见水印（默认关闭）", bool),
    },
    official.SEEDREAM: {
        "model": ("模型 ID 或方舟接入点 ID", str),
        "size": ("尺寸 · 1K / 1.5K / 2K 或宽x高", str),
        "output_format": ("文件格式", ("png", "jpeg")),
        "response_format": ("响应格式", ("url", "b64_json")),
        "background": ("背景", ("auto", "opaque", "transparent")),
        "watermark": ("添加水印", bool),
    },
}

NOTES = {
    official.MINIMAX: "最多 16 张参考图。带图时启用编辑接口与提示词增强。压缩质量用于 JPEG / WebP。",
    official.MOSS: "支持文本提示词和布局 JSON，每次生成 1 张 PNG。",
    official.SEEDREAM: ("每次 1 张，最多 10 张参考图，透明背景使用 PNG。"
                        "选择画风会自动使用预设提示词和可用的画风参考图。"
                        "素材图用于人物或场景，编辑时请把完整底图放在第一张。"),
    hybrid.MODE: "先用 Seedream 生成首图，再框选头脸。Gemini 使用头脸裁片和原素材重新绘制整张画。",
}


class OfficialImageSettings(QTabWidget):
    def __init__(self, config_path, parent=None):
        super().__init__(parent)
        self.config_path = config_path
        self.pages = {}
        for provider, label in official.LABELS.items():
            self._add_provider(provider, label)

    def select_provider(self, provider):
        self.setCurrentWidget(self.pages[provider])

    def _add_provider(self, provider, label):
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel(NOTES[provider])
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        layout.addLayout(form)
        fields = {
            "base_url": ("官方地址", official.OFFICIAL_BASES[provider]),
            "api_key": (f"API Key · 可用 {official.KEY_NAMES[provider]}", str),
            "timeout": ("请求超时（秒）", (10, 3600)),
            **FIELDS[provider],
        }
        status = QLabel()
        try:
            values = official.load_official_settings(provider, self.config_path)
        except (OSError, ValueError) as exc:
            values = official.DEFAULTS[provider]
            status.setText(f"读取配置失败：{exc}")
        editors = {}
        for field, (title, kind) in fields.items():
            control = self._create_control(kind, values.get(field))
            editors[field] = control
            form.addRow(title, control)
        editors["api_key"].setEchoMode(QLineEdit.EchoMode.Password)
        editors["api_key"].setPlaceholderText("本机环境变量优先")
        save = QPushButton("保存本厂商配置")
        save.clicked.connect(lambda: self._save(provider, editors, status))
        layout.addWidget(save)
        layout.addWidget(status)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        self.pages[provider] = scroll
        self.addTab(scroll, label)

    @staticmethod
    def _create_control(kind, value):
        if kind is str:
            return QLineEdit(str(value) if value is not None else "")
        if kind is bool:
            control = QCheckBox()
            control.setChecked(value is True)
            return control
        if isinstance(kind[0], int):
            control = QSpinBox()
            control.setRange(*kind)
            try:
                control.setValue(int(value))
            except (ValueError, TypeError):
                pass
            return control
        control = QComboBox()
        control.addItems(kind)
        if value in kind:
            control.setCurrentText(value)
        return control

    def _save(self, provider, editors, status):
        changes = {}
        for name, control in editors.items():
            if isinstance(control, QLineEdit):
                changes[name] = control.text().strip()
            elif isinstance(control, QComboBox):
                changes[name] = control.currentText()
            elif isinstance(control, QCheckBox):
                changes[name] = control.isChecked()
            else:
                changes[name] = control.value()
        try:
            official.save_official_settings(provider, self.config_path, changes)
        except (OSError, ValueError) as exc:
            status.setText(f"保存失败：{exc}")
        else:
            status.setText("已保存。下一次生成会读取这份配置。")


class OfficialImageWorker(QThread):
    log = pyqtSignal(str)
    result = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, generate, parent):
        super().__init__(parent)
        self.generate = generate

    def run(self):
        try:
            self.result.emit(self.generate(self.log.emit))
        except Exception as exc:
            self.error.emit(str(exc))


class OfficialImageWidget(QWidget):
    settings_requested = pyqtSignal(str)

    def __init__(self, config_path, get_styles, parent=None):
        super().__init__(parent)
        self.config_path = config_path
        self.get_styles = get_styles
        self._worker = None
        self._pending_hybrid = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.provider = QComboBox()
        for key, label in official.LABELS.items():
            self.provider.addItem(label, key)
        self.provider.addItem(hybrid.LABEL, hybrid.MODE)
        row.addWidget(self.provider)
        self.moss_mode = QComboBox()
        self.moss_mode.setAccessibleName("MOSS-Image 输入模式")
        self.moss_mode.addItem("文本提示词", "text")
        self.moss_mode.addItem("布局 JSON", "layout")
        row.addWidget(self.moss_mode)
        settings = QPushButton("配置此接口")
        settings.clicked.connect(lambda: self.settings_requested.emit(self._settings_provider()))
        row.addWidget(settings)
        row.addStretch()
        layout.addLayout(row)
        self.capabilities = QLabel()
        self.capabilities.setWordWrap(True)
        layout.addWidget(self.capabilities)

        split = QSplitter()
        layout.addWidget(split, 1)
        editor = QWidget()
        inputs = QVBoxLayout(editor)
        self.style = QComboBox()
        self.style.setAccessibleName("艺术风格")
        inputs.addWidget(self.style)
        self.style_sample = StyleSampleCombo()
        inputs.addWidget(self.style_sample)
        self.style.currentIndexChanged.connect(self._sync_style_options)
        self.style_sample.setEnabled(False)
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("描述要生成的画面，或说明要如何修改第一张素材图。")
        inputs.addWidget(self.prompt, 1)

        self.layout_section = QWidget()
        layout_inputs = QVBoxLayout(self.layout_section)
        layout_inputs.setContentsMargins(0, 0, 0, 0)
        layout_actions = QHBoxLayout()
        import_layout = QPushButton("导入 JSON")
        import_layout.clicked.connect(self._import_layout)
        layout_actions.addWidget(import_layout)
        preview_layout = QPushButton("校验与预览")
        preview_layout.clicked.connect(self._preview_layout)
        layout_actions.addWidget(preview_layout)
        layout_actions.addStretch()
        layout_inputs.addLayout(layout_actions)
        layout_hint = QLabel("画布尺寸取自接口设置。在 summary.caption 中描述整体画风。布局模式关闭提示词增强。")
        layout_hint.setWordWrap(True)
        layout_inputs.addWidget(layout_hint)
        self.layout_prompt = QPlainTextEdit()
        self.layout_prompt.setAccessibleName("MOSS-Image 布局 JSON")
        self.layout_prompt.setPlaceholderText("粘贴包含 summary、items 和 bbox 的布局 JSON。")
        layout_inputs.addWidget(self.layout_prompt, 1)
        inputs.addWidget(self.layout_section, 1)

        self.image_section = QWidget()
        attachments = QVBoxLayout(self.image_section)
        attachments.setContentsMargins(0, 0, 0, 0)
        self.attach = QPushButton("添加素材图")
        self.attach.clicked.connect(self._add_references)
        attachments.addWidget(self.attach)
        self.references = RefImageGrid(max_images=16, compact_when_empty=True)
        attachments.addWidget(self.references)
        inputs.addWidget(self.image_section)
        self.preview_request = QPushButton("预览请求")
        self.preview_request.clicked.connect(self._preview_request)
        inputs.addWidget(self.preview_request)
        self.generate = QPushButton("开始生成")
        self.generate.clicked.connect(self._start)
        inputs.addWidget(self.generate)
        self.finish_hybrid = QPushButton("框选头脸并用 Gemini 重画")
        self.finish_hybrid.clicked.connect(self._continue_hybrid)
        inputs.addWidget(self.finish_hybrid)
        self.status = QLabel()
        self.status.setWordWrap(True)
        inputs.addWidget(self.status)
        split.addWidget(editor)

        output = QWidget()
        outputs = QVBoxLayout(output)
        self.preview = ResizableImagePreview()
        outputs.addWidget(self.preview, 1)
        self.files = QComboBox()
        self.files.currentIndexChanged.connect(self._show_image)
        outputs.addWidget(self.files)
        self.open_file = QPushButton("打开原图")
        self.open_file.setEnabled(False)
        self.open_file.clicked.connect(self._open_image)
        outputs.addWidget(self.open_file)
        split.addWidget(output)
        split.setSizes([450, 550])

        self.provider.currentIndexChanged.connect(self._provider_changed)
        self.moss_mode.currentIndexChanged.connect(self._provider_changed)
        self._provider_changed()

    def update_styles(self, names):
        current = self.style.currentData()
        self.style.clear()
        self.style.addItem("不附加画风", "")
        for name in names:
            self.style.addItem(name, name)
        self.style.setCurrentIndex(max(0, self.style.findData(current)))

    def _sync_style_options(self):
        name = self.style.currentData()
        entry = (self.get_styles() or {}).get(name)
        self.style_sample.set_style_options(name, entry)
        self.style_sample.setEnabled(bool(name) and not (
            isinstance(entry, dict) and (entry.get("seedream_generation") or {}).get("style_images_enabled") is False))

    def _provider_changed(self):
        provider = self.provider.currentData()
        layout_mode = self._is_layout_mode()
        self.capabilities.setText(NOTES[provider])
        self.image_section.setVisible(bool(official.REFERENCE_LIMITS[self._settings_provider()]))
        self.moss_mode.setVisible(provider == official.MOSS)
        self.style.setVisible(not layout_mode)
        self.style_sample.setVisible(provider in (official.SEEDREAM, hybrid.MODE))
        self.preview_request.setVisible(provider in (official.SEEDREAM, hybrid.MODE))
        self.prompt.setVisible(not layout_mode)
        self.layout_section.setVisible(layout_mode)
        self.finish_hybrid.setVisible(provider == hybrid.MODE and self._pending_hybrid is not None)
        self.generate.setText("生成 Seedream 首图" if provider == hybrid.MODE else "开始生成")

    def _settings_provider(self):
        provider = self.provider.currentData()
        return official.SEEDREAM if provider == hybrid.MODE else provider

    def _is_layout_mode(self):
        return self.provider.currentData() == official.MOSS and self.moss_mode.currentData() == "layout"

    def _import_layout(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入布局 JSON", "", "JSON (*.json)")
        if not path:
            return
        try:
            source = Path(path).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            QMessageBox.warning(self, "布局 JSON", f"无法读取布局文件：{exc}")
            return
        self.layout_prompt.setPlainText(source)

    def _preview_layout(self):
        try:
            config = official.load_official_settings(official.MOSS, self.config_path)
            width, height = official.moss_dimensions(config["size"])
            layout, _ = official.prepare_moss_layout(self.layout_prompt.toPlainText(), width, height)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "布局 JSON", str(exc))
            return

        dialog = QDialog(self)
        dialog.setWindowTitle(f"布局预览 · {width}×{height}")
        content = QVBoxLayout(dialog)
        content.addWidget(QLabel("蓝色框为文字，紫色框为人物，绿色框为物件。悬停查看描述。"))
        scale = min(480 / width, 400 / height)
        canvas_width, canvas_height = width * scale, height * scale
        scene = QGraphicsScene(0, 0, canvas_width, canvas_height, dialog)
        colors = {"text": "#2876c4", "character": "#8f53c7"}
        for item in layout["items"]:
            top, left, bottom, right = item["bbox"]
            color = QColor(colors.get(item["label"], "#238758"))
            fill = QColor(color)
            fill.setAlpha(28)
            box = scene.addRect((left + width / 2) * scale, (top + height / 2) * scale,
                                (right - left) * scale, (bottom - top) * scale,
                                QPen(color, 2), QBrush(fill))
            box.setToolTip("\n".join(filter(None, (item.get("text"), item["caption"]))))
        view = QGraphicsView(scene)
        view.setFixedSize(round(canvas_width) + 6, round(canvas_height) + 6)
        content.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        content.addWidget(buttons)
        dialog.exec()

    def _add_references(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择素材图", "", "图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tiff *.gif)")
        if paths:
            self.references.add_paths(paths)

    def _preview_request(self):
        from utils.style_preview import official_stages, show_preview
        from utils.style_generation import seedream_record
        paths, styles = self.references.paths(), self.get_styles() or {}
        style, sample = self.style.currentData(), self.style_sample.currentData()
        scene = self.prompt.toPlainText()
        try:
            if self.provider.currentData() == hybrid.MODE:
                plan = hybrid.prepare(self.config_path, scene, paths, styles, style,
                                      style_sample=sample, dry_run=True)
            else:
                config = official.load_official_settings(official.SEEDREAM, self.config_path, resolve_key=False)
                prompt, images = official.prepare_official_prompt(
                    official.SEEDREAM, scene, paths, styles, style, style_sample=sample)
                record = seedream_record(styles, style, sample, images, len(paths), prompt, config)
                plan = {"seedream": dict(prompt=prompt, images=images, settings=config, style_record=record)}
            show_preview(self, *official_stages(plan))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "预览请求", str(exc))

    def _start(self):
        if self._worker is not None:
            return
        provider = self.provider.currentData()
        if provider == hybrid.MODE:
            self._start_hybrid()
            return
        layout_mode = self._is_layout_mode()
        style = "" if layout_mode else self.style.currentData()
        try:
            config = official.load_official_settings(provider, self.config_path, resolve_key=True)
            record = {}
            if layout_mode:
                prompt, images = self.layout_prompt.toPlainText(), []
            else:
                paths = self.references.paths() if official.REFERENCE_LIMITS[provider] else []
                styles = self.get_styles() or {}
                sample = self.style_sample.currentData()
                prompt, images = official.prepare_official_prompt(
                    provider, self.prompt.toPlainText(), paths, styles, style, style_sample=sample)
                if provider == official.SEEDREAM:
                    from utils.style_generation import seedream_record
                    record = seedream_record(styles, style, sample, images, len(paths), prompt, config)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "官方接口", str(exc))
            return
        request_label = "布局 JSON" if layout_mode else f"{style or '不附加画风'} · {len(images)} 张参考图"
        self.status.setText(f"正在请求 {official.LABELS[provider]} · {request_label}")
        def generate(log):
            from utils.style_generation import save_style_records
            files = official.generate_official_image(provider, config, prompt, images, log=log, moss_layout=layout_mode)
            save_style_records(files, record)
            return files
        self._run(generate, self._show_results, request_label)

    def _start_hybrid(self):
        try:
            plan = hybrid.prepare(self.config_path, self.prompt.toPlainText(), self.references.paths(),
                                  self.get_styles() or {}, self.style.currentData(),
                                  style_sample=self.style_sample.currentData())
        except (OSError, ValueError) as exc:
            self._show_error(str(exc))
            return
        self.status.setText("正在生成 Seedream 首图…")

        def show_first(paths):
            self._pending_hybrid = (plan, paths[0])
            self._show_results(paths)
            self.finish_hybrid.setVisible(True)
            self.status.setText("Seedream 首图已保存。请框选头脸和发际线，再用 Gemini 重画。")

        self._run(lambda log: [hybrid.generate_seedream(plan, log=log)], show_first)

    def _continue_hybrid(self):
        if self._worker is not None or self._pending_hybrid is None:
            return
        plan, seedream_file = self._pending_hybrid
        try:
            dialog = ReferenceCropDialog(seedream_file, parent=self)
            dialog.setWindowTitle("选择 Gemini 的头脸参考 · 包含发冠、刘海和下巴")
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            box = dialog.specification()["box"]
            hybrid.inspect_head_box(seedream_file, box)
        except (OSError, ValueError) as exc:
            self._show_error(str(exc))
            return

        def show_final(paths):
            self._pending_hybrid = None
            self.finish_hybrid.setVisible(False)
            self._show_results(paths)

        self.status.setText("正在用 Gemini 重新绘制整张图…")
        self._run(lambda log: hybrid.generate_gemini(plan, seedream_file, box, log=log)["saved_files"], show_final)

    def _run(self, generate, on_result, request_label=""):
        self.generate.setEnabled(False)
        self.provider.setEnabled(False)
        self.moss_mode.setEnabled(False)
        self.finish_hybrid.setEnabled(False)
        self._worker = OfficialImageWorker(generate, self)
        self._worker.log.connect(lambda message: self.status.setText(
            f"{message} · {request_label}" if request_label else message))
        self._worker.error.connect(self._show_error)
        self._worker.result.connect(on_result)
        self._worker.finished.connect(self._finish)
        self._worker.start()

    def _show_results(self, paths):
        self.files.clear()
        for path in paths:
            self.files.addItem(Path(path).name, path)
        self.status.setText(f"已保存 {len(paths)} 张图片。")

    def _show_error(self, message):
        self.status.setText(message)

    def _finish(self):
        self.generate.setEnabled(True)
        self.provider.setEnabled(True)
        self.moss_mode.setEnabled(True)
        self.finish_hybrid.setEnabled(True)
        self._worker.deleteLater()
        self._worker = None

    def _show_image(self):
        path = self.files.currentData()
        self.open_file.setEnabled(bool(path))
        if path:
            self.preview.setPixmap(QPixmap(path))

    def _open_image(self):
        path = self.files.currentData()
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))
