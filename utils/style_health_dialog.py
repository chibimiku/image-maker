"""Non-blocking audit of a saved preset snapshot. No API clients or credentials."""
from copy import deepcopy

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

from utils.styles import enabled_style_names
from tools.check_style_profiles import check_preset


class Audit(QThread):
    message = pyqtSignal(str)

    def __init__(self, styles, names, parent):
        super().__init__(parent)
        self.styles = deepcopy(styles)
        self.names = names

    def run(self):
        total = failures = checked = 0
        for name in self.names:
            if self.isInterruptionRequested():
                break
            try:
                rows, errors, notes = check_preset(self.styles, name)
            except Exception as exc:
                rows, errors, notes = [], [(name, "预设", str(exc))], []
            checked += 1
            failures += len(errors)
            total += len(rows)
            lines = [f"{name}    {len(rows)} 组通过"]
            lines.extend(f"  错误 · {stage}   {msg}" for _, stage, msg in errors)
            lines.extend(f"  提示 · {note}" for note in notes)
            self.message.emit("\n".join(lines) + "\n")
        self.message.emit(f"已检查 {checked} 个预设，{total} 组请求通过，{failures} 项错误。")


class HealthDialog(QDialog):
    def __init__(self, parent, styles, current):
        super().__init__(parent)
        self.setWindowTitle("画风健康检查")
        self.resize(720, 510)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("检查已保存的配置、图片、选区和四条生图通道。仅本地组装，不发送请求。"))
        actions = QHBoxLayout()
        self.single = QPushButton(f"检查当前 · {current}")
        self.all = QPushButton("检查全部启用预设")
        self.has_current = current in styles and current != "默认(无附加)"
        self.single.setEnabled(self.has_current)
        self.single.clicked.connect(lambda: self.start(styles, [current]))
        self.all.clicked.connect(lambda: self.start(styles, [n for n in enabled_style_names(styles)
                                                            if n not in ("", "默认(无附加)")]))
        for button in (self.single, self.all):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        layout.addWidget(self.output)
        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.reject)
        layout.addWidget(self.close_button)
        self.worker = None

    def start(self, styles, names):
        self.output.setPlainText(f"正在检查 {len(names)} 个预设…")
        self.single.setEnabled(False)
        self.all.setEnabled(False)
        self.close_button.setText("停止检查")
        self.worker = Audit(styles, names, self)
        self.worker.message.connect(self.output.appendPlainText)
        self.worker.finished.connect(self.finished_check)
        self.worker.start()

    def finished_check(self):
        self.single.setEnabled(self.has_current)
        self.all.setEnabled(True)
        self.close_button.setText("关闭")
        self.worker.deleteLater()
        self.worker = None

    def reject(self):
        if self.worker:
            self.worker.requestInterruption()
            self.close_button.setText("正在结束当前预设…")
            return
        super().reject()
