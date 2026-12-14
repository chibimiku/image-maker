"""Seedream generation from analyzed prompts and the optional Gemini redraw."""

from math import sqrt
from threading import Event

from PyQt6.QtCore import QThread, pyqtSignal

from modules.others import official_image_api as official
from modules.others import seedream_gemini as hybrid
from utils.first_image_audit import promote_candidate
from utils.gpt_image_optimize import ASPECT_RATIO_OPTIONS


LABELS = {official.SEEDREAM: official.LABELS[official.SEEDREAM], hybrid.MODE: hybrid.LABEL}


def _analysis_size(size, aspect_ratio):
    canvas = {"1K": 1024, "1.5K": 1536, "2K": 2048}.get(str(size).strip().upper())
    if canvas is None or aspect_ratio not in ASPECT_RATIO_OPTIONS or aspect_ratio == "auto":
        return size
    width, height = map(int, aspect_ratio.split(":"))
    step = max(16, round(canvas / sqrt(width * height) / 16) * 16)
    return f"{width * step}x{height * step}"


def prepare_analysis_generation(channel, config_path, prompt, styles, style, aspect_ratio, *, style_sample="auto", dry_run=False):
    settings = official.load_official_settings(official.SEEDREAM, config_path, resolve_key=not dry_run)
    size = _analysis_size(settings["size"], aspect_ratio)
    style = "" if style == "默认(无附加)" else style
    if channel == hybrid.MODE:
        return hybrid.prepare(config_path, prompt, [], styles, style, seedream_size=size, style_sample=style_sample,
                              dry_run=dry_run)
    if not dry_run and not settings.get("api_key"):
        raise ValueError("请在「设置 → 官方接口 → Seedream」配置密钥。")
    prompt, images = official.prepare_official_prompt(official.SEEDREAM, prompt, [], styles, style,
                                                      style_sample=style_sample)
    settings["size"] = size
    from utils.style_generation import seedream_record
    record = seedream_record(styles, style, style_sample, images, 0, prompt, settings)
    return {"seedream": {"settings": settings, "prompt": prompt, "images": images, "style_record": record}}


class AnalysisOfficialImageWorker(QThread):
    log_signal = pyqtSignal(str)
    finish_signal = pyqtSignal(list)
    head_required = pyqtSignal(str)

    def __init__(self, plan, publish_dir, publish_name):
        super().__init__()
        self.plan = plan
        self.publish_dir = publish_dir
        self.publish_name = publish_name
        self.last_status = "idle"
        self.last_error = ""
        self.timeout_seconds = int(plan["seedream"]["settings"]["timeout"])
        if "gemini" in plan:
            self.timeout_seconds += int(plan["gemini"].get("timeout") or 180)
        self._head_ready = Event()
        self._head_box = None

    def choose_head(self, box):
        self._head_box = box
        self._head_ready.set()

    def request_cancel(self):
        self.requestInterruption()
        self.choose_head(None)

    def run(self):
        files = []
        self.last_status = "running"
        try:
            if self.isInterruptionRequested():
                return
            first = hybrid.generate_seedream(self.plan, log=self.log_signal.emit)
            if self.isInterruptionRequested():
                return
            if "gemini" in self.plan:
                self.head_required.emit(first)
                self._head_ready.wait()
                if self.isInterruptionRequested() or self._head_box is None:
                    self.last_status = "cancelled"
                    return
                results = hybrid.generate_gemini(self.plan, first, self._head_box,
                                                 log=self.log_signal.emit, cancel_check=self.isInterruptionRequested)
                first = results["saved_files"][0]
            if not self.isInterruptionRequested():
                result = promote_candidate(first, self.publish_dir, self.publish_name, self.log_signal.emit)
                files = [result] if result else []
                from utils.style_generation import save_style_records
                record = (self.plan.get("output_style_record") if "gemini" in self.plan
                          else self.plan["seedream"].get("style_record"))
                save_style_records(files, record)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.last_error = str(exc)
                self.log_signal.emit(f"生图失败：{exc}")
        finally:
            if self.isInterruptionRequested() or self.last_status == "cancelled":
                self.last_status = "cancelled"
            else:
                self.last_status = "success" if files else "error"
            self.finish_signal.emit(files)
