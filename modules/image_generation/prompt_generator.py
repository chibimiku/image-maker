# prompt_generator.py
import json
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QPushButton, QTextEdit, QComboBox, 
                             QSpinBox, QLineEdit, QScrollArea, QGridLayout, QFrame, QMessageBox, QApplication, QCheckBox, QDoubleSpinBox)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap
from openai import OpenAI

# 复用 single_analyzer 中的生图线程
from modules.image_analysis.single_analyzer import ImageGenWorkerThread
from modules.others import novelai_api as nai
from utils.image_upscale_runtime import JpgAutoUpscaleThread, list_esrgan_models, normalize_upscale_options
from utils.prompt_loader import read_prompt_file, render_prompt_file, find_missing_prompt_files
from utils.styles import style_prompt, style_ref_image, ref_image_valid, build_ref_gen_params
from utils.style_ref_widget import StyleRefModeCombo


PROMPT_GENERATOR_SYSTEM_FILE = "prompt-generator-system.md"
PROMPT_GENERATOR_USER_FILE = "prompt-generator-user.md"
PROMPT_GENERATOR_NAI_FILE = "prompt-generator-nai.md"
PROMPT_GENERATOR_NAI_USER_FILE = "prompt-generator-nai-user.md"


def _generator_files(nai_tags):
    if nai_tags:
        return PROMPT_GENERATOR_NAI_FILE, PROMPT_GENERATOR_NAI_USER_FILE
    return PROMPT_GENERATOR_SYSTEM_FILE, PROMPT_GENERATOR_USER_FILE


def get_prompt_generator_missing_prompt_files(nai_tags=False):
    return find_missing_prompt_files(_generator_files(nai_tags))

class TextPromptGenThread(QThread):
    log_signal = pyqtSignal(str)
    finish_signal = pyqtSignal(list)

    def __init__(self, api_key, base_url, model_name, keywords, length_str, count, nai_tags=False, nai_model=None):
        super().__init__()
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name
        self.keywords = keywords
        self.length_str = length_str
        self.count = count
        self.nai_tags = nai_tags
        self.nai_model = nai_model or nai.DEFAULTS["model"]

    def run(self):
        self.log_signal.emit("开始生成提示词，请稍候...")
        try:
            from utils.net_proxy import openai_http_kwargs
            client = OpenAI(api_key=self.api_key, base_url=self.base_url, **openai_http_kwargs())
            system_file, user_file = _generator_files(self.nai_tags)
            system_prompt = read_prompt_file(system_file).strip()
            user_prompt = render_prompt_file(
                user_file,
                {
                    "nai_model": self.nai_model,
                    "count": self.count,
                    "keywords": self.keywords,
                    "length_str": self.length_str,
                }
            ).strip()
            
            response = client.chat.completions.create(
                model=self.model_name,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.8
            )
            result_json = json.loads(response.choices[0].message.content)
            prompts = result_json.get("prompts", [])
            if not isinstance(prompts, list):
                raise ValueError("prompts 应为数组")
            for item in prompts:
                if isinstance(item, str):
                    continue
                if not (self.nai_tags and isinstance(item, dict) and isinstance(item.get("prompt"), str)
                        and isinstance(item.get("negative_prompt"), str)):
                    raise ValueError("提示词条目格式错误")
            self.finish_signal.emit(prompts)
        except Exception as e:
            self.log_signal.emit(f"生成提示词失败: {e}")
            self.finish_signal.emit([])

class PromptCellWidget(QFrame):
    nai_requested = pyqtSignal(str, object)

    def __init__(self, prompt_text, style_getter_func, img_config_getter_func, save_img_cfg_callback, ar_policy_getter_func=None, upscale_options_getter_func=None, style_ref_getter_func=None, color_getter_func=None):
        super().__init__()
        self.get_style = style_getter_func
        self.get_style_ref = style_ref_getter_func
        self.get_color = color_getter_func
        self._color_record = {}
        self.get_img_config = img_config_getter_func
        self.save_img_cfg = save_img_cfg_callback
        self.img_thread = None
        self.get_ar_policy = ar_policy_getter_func
        self.get_upscale_options = upscale_options_getter_func
        self._post_threads = []
        self.initUI(prompt_text)

    def initUI(self, prompt_text):
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setLineWidth(1)
        self.setStyleSheet("QFrame { border: 1px solid #ccc; border-radius: 5px; background-color: #f9f9f9; }")
        
        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        
        # 提示词编辑框
        self.text_edit = QTextEdit()
        paired = isinstance(prompt_text, dict)
        self.text_edit.setPlainText(prompt_text["prompt"] if paired else prompt_text)
        self.text_edit.setMinimumHeight(80)
        self.text_edit.setMaximumHeight(120)
        self.text_edit.setStyleSheet("QTextEdit { border: 1px solid #ddd; background-color: white; }")
        layout.addWidget(self.text_edit)
        self.nai_negative = None
        if paired:
            self.nai_negative = QLineEdit(prompt_text["negative_prompt"])
            self.nai_negative.setPlaceholderText("NAI 负向词")
            self.nai_negative.setToolTip("NAI 负向词，角色顺序与上方正向词对应")
            layout.addWidget(self.nai_negative)
        
        # 按钮组
        btn_layout = QHBoxLayout()
        self.copy_btn = QPushButton("复制提示词")
        self.copy_btn.clicked.connect(self.copy_to_clipboard)
        self.gen_btn = QPushButton("用此提示词生图")
        self.gen_btn.clicked.connect(self.generate_image)
        btn_layout.addWidget(self.copy_btn)
        btn_layout.addWidget(self.gen_btn)
        layout.addLayout(btn_layout)
        self.nai_btn = QPushButton("送到 NAI 编辑")
        self.nai_btn.setToolTip("带入本卡的正负词，不发送请求，也不附带画风参考图。")
        self.nai_btn.clicked.connect(self._send_nai)
        self.gen_btn.setVisible(not paired)
        layout.addWidget(self.nai_btn)
        
        # 图像展示区
        self.img_label = QLabel("暂无图片")
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setMinimumHeight(200)
        self.img_label.setStyleSheet("QLabel { background-color: #eee; border: 1px dashed #aaa; border-radius: 0px; }")
        layout.addWidget(self.img_label)
        
        self.setLayout(layout)

    def _resolve_ar_for_second_stage(self, fallback_ar="1:1") -> str:
        if not self.get_ar_policy:
            return fallback_ar
        policy = self.get_ar_policy() or {}
        override_second = (policy.get("override_second") or "").strip()
        if override_second.startswith("不覆盖"):
            return fallback_ar
        # 【修改前】return default_ar
        # 【修改后】返回用户选择的覆盖比例
        return override_second


    def copy_to_clipboard(self):
        text = self.text_edit.toPlainText()
        if self.nai_negative is not None:
            text = json.dumps({"prompt": text, "negative_prompt": self.nai_negative.text()}, ensure_ascii=False)
        QApplication.clipboard().setText(text)

    def _send_nai(self):
        negative = self.nai_negative.text().strip() if self.nai_negative is not None else None
        self.nai_requested.emit(self.text_edit.toPlainText().strip(), negative)

    def generate_image(self):
        self.save_img_cfg()
        img_base_url, img_key, model_name, api_type = self.get_img_config()
        if api_type == nai.PROVIDER:
            self._send_nai()
            return
        if not img_key:
            QMessageBox.warning(self, "缺少配置", "生图 API Key 不能为空！")
            return
            
        current_prompt = self.text_edit.toPlainText().strip()
        if self.get_style_ref is not None:
            active_instructions, post_instructions, style_ref_paths = self.get_style_ref(api_type)
        else:
            active_instructions = self.get_style()
            post_instructions, style_ref_paths = "", []

        from utils.theme_color import apply_theme_color, theme_style, record_request
        try:
            color = self.get_color() if self.get_color else {}
            current_prompt = apply_theme_color(current_prompt, color, image_paths=style_ref_paths)
            active_instructions = theme_style(active_instructions, color)
            self._color_record = record_request(color, current_prompt,
                model=model_name, channel=api_type, context={"entry": "prompt_generator",
                "instructions": active_instructions, "post_instructions": post_instructions,
                "aspect_ratio": self._resolve_ar_for_second_stage("1:1")})
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "配色设置", str(exc))
            return
        
        self.gen_btn.setEnabled(False)
        self.gen_btn.setText("正在生成...")
        self.img_label.setText("正在请求生图，请稍候...")
        
        final_ar = self._resolve_ar_for_second_stage("1:1")
        self.img_thread = ImageGenWorkerThread(
            prompt=current_prompt,
            model_name=model_name,
            aspect_ratio=final_ar,
            instructions=active_instructions,
            api_type=api_type,
            image_paths=style_ref_paths,
            face_quality_boost=not bool(style_ref_paths),
            post_instructions=post_instructions
        )

        self.img_thread.finish_signal.connect(self.on_image_finished)
        self.img_thread.start()

    def on_image_finished(self, saved_files):
        self.gen_btn.setEnabled(True)
        self.gen_btn.setText("用此提示词生图")
        from utils.theme_color import record_outputs
        try:
            record_outputs(self._color_record, saved_files or [])
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "配色记录未保存", str(exc))
        
        if saved_files and len(saved_files) > 0:
            file_path = saved_files[0]
            pixmap = QPixmap(file_path)
            self.img_label.setPixmap(
                pixmap.scaled(
                    self.img_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self._start_jpg_postprocess(saved_files)
        else:
            self.img_label.setText("生成失败或超时")

    def _start_jpg_postprocess(self, saved_files):
        options = normalize_upscale_options(self.get_upscale_options() if self.get_upscale_options else {})
        if not options.get("enabled"):
            return
        jpg_files = [str(path) for path in (saved_files or []) if str(path).lower().endswith((".jpg", ".jpeg"))]
        if not jpg_files:
            return
        if not options.get("model_name"):
            return
        thread = JpgAutoUpscaleThread(
            image_paths=jpg_files,
            options=options,
            task_name="批量生图后处理",
        )
        self._post_threads.append(thread)
        thread.log_signal.connect(lambda msg: None)
        thread.finish_signal.connect(lambda _results: None)
        thread.finished.connect(lambda t=thread: self._cleanup_post_thread(t))
        thread.start()

    def _cleanup_post_thread(self, thread):
        if thread in self._post_threads:
            self._post_threads.remove(thread)

class PromptGeneratorWidget(QWidget):
    nai_requested = pyqtSignal(str, object)

    def __init__(self, config_getter_func, img_config_getter_func, styles_getter_func, save_img_cfg_callback, ar_policy_getter_func=None, upscale_options_getter_func=None, upscale_options_changed_callback=None, nai_model_getter=None):
        super().__init__()
        self.nai_model_getter = nai_model_getter
        self.get_text_config = config_getter_func
        self.get_img_config = img_config_getter_func
        self.get_styles = styles_getter_func
        self.save_img_cfg = save_img_cfg_callback
        self.get_ar_policy = ar_policy_getter_func
        self.get_upscale_options = upscale_options_getter_func
        self.on_upscale_options_changed = upscale_options_changed_callback
        
        self.initUI()
        
    def initUI(self):
        main_layout = QVBoxLayout()
        
        # 顶部控制面板
        control_layout = QHBoxLayout()
        
        control_layout.addWidget(QLabel("关键词要求:"))
        self.keyword_input = QLineEdit()
        self.keyword_input.setPlaceholderText("例如: 赛博朋克, 霓虹灯, 侧面半身像")
        control_layout.addWidget(self.keyword_input, stretch=2)
        
        control_layout.addWidget(QLabel("长度:"))
        self.length_combo = QComboBox()
        self.length_combo.addItems(["短 (约10-20词)", "中等 (约30-50词)", "长 (非常详细, 70词以上)"])
        control_layout.addWidget(self.length_combo)
        
        control_layout.addWidget(QLabel("生成个数:"))
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 16)
        self.count_spin.setValue(4)
        control_layout.addWidget(self.count_spin)
        self.nai_tags = QCheckBox("NAI 标签格式")
        self.nai_tags.setToolTip("用现有文本模型生成英文正负词，逐条送到 NovelAI 预览。复制为 CLI 可读的 JSON。")
        control_layout.addWidget(self.nai_tags)
        
        main_layout.addLayout(control_layout)

        # 样式选择面板
        style_layout = QHBoxLayout()
        style_layout.addWidget(QLabel("生图画风预设(全Tab通用):"))
        self.main_style_combo = QComboBox()
        style_layout.addWidget(self.main_style_combo, stretch=1)
        style_layout.addWidget(QLabel("参考模式:"))
        self.style_ref_mode_combo = StyleRefModeCombo(self)
        self.style_ref_mode_combo.setMaximumWidth(130)
        style_layout.addWidget(self.style_ref_mode_combo)
        from utils.theme_color_widget import ThemeColorSelector
        self.color_selector = ThemeColorSelector(self, scope="prompt_generator", context_getter=self.color_rule_context)
        style_layout.addWidget(self.color_selector)
        self.main_style_combo.currentTextChanged.connect(self._on_style_changed)
        
        self.gen_prompts_btn = QPushButton("🚀 开始批量生成提示词")
        self.gen_prompts_btn.clicked.connect(self.generate_prompts)
        style_layout.addWidget(self.gen_prompts_btn)
        main_layout.addLayout(style_layout)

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
        main_layout.addLayout(upscale_layout)

        # 状态提示
        self.status_label = QLabel("输入条件后点击上方按钮...")
        self.status_label.setStyleSheet("color: gray;")
        main_layout.addWidget(self.status_label)

        # 滚动显示区域
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_widget = QWidget()
        self.grid_layout = QGridLayout()
        self.grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll_widget.setLayout(self.grid_layout)
        self.scroll_area.setWidget(self.scroll_widget)
        
        main_layout.addWidget(self.scroll_area)
        self.setLayout(main_layout)
        self._reload_upscale_models()
        self.set_upscale_options_defaults(self.get_upscale_options() if self.get_upscale_options else {})

    def update_styles(self, style_keys):
        """同步画风列表"""
        curr_main = self.main_style_combo.currentText()
        self.main_style_combo.blockSignals(True)
        self.main_style_combo.clear()
        self.main_style_combo.addItems(style_keys)
        if curr_main in style_keys:
            self.main_style_combo.setCurrentText(curr_main)
        self.main_style_combo.blockSignals(False)
        self._refresh_style_ref_availability()

    def _refresh_style_ref_availability(self):
        """加载样式列表后按当前样式的参考图是否存在刷新参考模式可用性。"""
        styles_data = self.get_styles() or {}
        name = self.main_style_combo.currentText()
        has_ref = ref_image_valid(style_ref_image(styles_data, name))
        self.style_ref_mode_combo.set_modes_available(has_ref)
        return has_ref

    def _on_style_changed(self, _name=None):
        self._refresh_style_ref_availability()

    def generate_prompts(self):
        missing_prompt_files = get_prompt_generator_missing_prompt_files(self.nai_tags.isChecked())
        if missing_prompt_files:
            missing_text = "\n".join(missing_prompt_files)
            QMessageBox.warning(self, "缺少 Prompt 文件", f"以下 Prompt 文件不存在，请补齐后再执行：\n{missing_text}")
            return
        base_url, api_key, model_name = self.get_text_config()
        if not api_key:
            QMessageBox.warning(self, "错误", "请先在全局配置中填写文本分析 API Key")
            return
            
        keywords = self.keyword_input.text().strip()
        if not keywords:
            QMessageBox.warning(self, "提示", "请输入关键词要求！")
            return

        try:
            nai_model = self.nai_model_getter() if self.nai_tags.isChecked() and self.nai_model_getter else None
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "读取 NAI 模型失败", str(exc))
            return
        self.gen_prompts_btn.setEnabled(False)
        self.clear_grid()
        
        self.gen_thread = TextPromptGenThread(
            api_key=api_key, base_url=base_url, model_name=model_name,
            keywords=keywords, length_str=self.length_combo.currentText(), count=self.count_spin.value(),
            nai_tags=self.nai_tags.isChecked(), nai_model=nai_model,
        )
        self.gen_thread.log_signal.connect(self.status_label.setText)
        self.gen_thread.finish_signal.connect(self.on_prompts_generated)
        self.gen_thread.start()

    def on_prompts_generated(self, prompts):
        self.gen_prompts_btn.setEnabled(True)
        if not prompts:
            self.status_label.setText("生成失败，未能获取有效结果。")
            return
            
        self.status_label.setText(f"✅ 成功生成 {len(prompts)} 组提示词！可以修改文本或直接点击生图。")
        self.populate_grid(prompts)

    def clear_grid(self):
        for i in reversed(range(self.grid_layout.count())): 
            widget = self.grid_layout.itemAt(i).widget()
            if widget is not None: 
                widget.setParent(None)

    def get_current_style_instructions(self):
        style_name = self.main_style_combo.currentText()
        return style_prompt(self.get_styles(), style_name)

    def get_current_style_ref(self, api_type=""):
        """供提示词单元格生图使用：按当前模式返回 (head, post, ref_paths)。

        `api_type` 由调用方（生图那一刻拿到的图片 API 节点）传入：gpt-image 通道会自动
        改用画风条目里的 `prompt_gpt` 短版字段式说明（见 utils/style_gpt.py）。
        """
        styles_data = self.get_styles() or {}
        style_name = self.main_style_combo.currentText()
        has_ref = ref_image_valid(style_ref_image(styles_data, style_name))
        mode = self.style_ref_mode_combo.effective_mode(has_ref)
        return build_ref_gen_params(styles_data, style_name, mode, api_type=api_type)

    def _reload_upscale_models(self):
        current = self.upscale_model_combo.currentText().strip()
        models = list_esrgan_models()
        self.upscale_model_combo.blockSignals(True)
        self.upscale_model_combo.clear()
        self.upscale_model_combo.addItems(models)
        if current:
            self.upscale_model_combo.setCurrentText(current)
        self.upscale_model_combo.blockSignals(False)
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

    def color_rule_context(self):
        """Use a real editable generation prompt, not just the theme keyword."""
        for index in range(self.grid_layout.count()):
            cell = self.grid_layout.itemAt(index).widget()
            if isinstance(cell, PromptCellWidget):
                text = cell.text_edit.toPlainText().strip()
                if text:
                    return text
        return self.keyword_input.text().strip()

    def populate_grid(self, prompts):
        # 横向最多4个，纵向滚动
        cols = 4
        for idx, prompt_str in enumerate(prompts):
            row = idx // cols
            col = idx % cols
            cell = PromptCellWidget(
                prompt_text=prompt_str,
                style_getter_func=self.get_current_style_instructions,
                img_config_getter_func=self.get_img_config,
                save_img_cfg_callback=self.save_img_cfg,
                ar_policy_getter_func=self.get_ar_policy,
                upscale_options_getter_func=self._collect_upscale_options,
                style_ref_getter_func=self.get_current_style_ref,
                color_getter_func=self.color_selector.snapshot
            )

            cell.nai_requested.connect(self.nai_requested)
            self.grid_layout.addWidget(cell, row, col)
