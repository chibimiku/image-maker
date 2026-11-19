"""启动 Loading 界面（启动画面）。

`app.py` 的启动分两段，两段都在这个无边框窗口后面跑：

1. 导入几十个模块（PyQt6 / openai / 各 Tab / 模型运行时）—— 放到后台线程里做，
   这样主线程能继续跑事件循环，画面不冻结；
2. 构建主窗口 `AppWindow` —— 必须在 GUI 线程里做，用 `boot_stage()` 逐步推进，
   每次推进都 `repaint()` 一次启动画面（只重画自己，不泵其它事件，避免重入）。

用法（引导流程在 `utils/startup_boot.py`）：

    splash = start()                      # 亮出 Loading 界面
    boot_stage("加载界面组件", 0.30)       # 推进阶段文字 / 进度条
    finish(splash)                         # 淡出关闭

没有启动画面时（测试、`import app`）`boot_stage()` 是空操作，直接返回 False。
"""
from __future__ import annotations

import time

from PyQt6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PyQt6.QtWidgets import QApplication, QWidget

DEFAULT_TITLE = "AI 图像辅助创作工具箱"
DEFAULT_SUBTITLE = "图片分析 · 生图 · 视频生成 · 资料速查"
DEFAULT_HINT = "首次启动要加载较多组件，请稍候"
DEFAULT_TIPS = (
    "「图片分析 → 单图内容分析」支持 Ctrl+V 直接粘贴剪贴板里的图片",
    "「图片分析 → 批量图片分析」可以整目录拖进来批量跑",
    "画风参考图、画风预设都在「设置 → 画风预设管理」里维护",
    "点关闭是收进托盘，跑着的分析和生成任务不会中断",
    "「资料 → tag速查」内置本地 booru 标签库，不用联网查",
    "冷启动要加载几十个组件，从第二次启动开始会明显变快",
)

ACCENT_A = QColor("#7c5cff")
ACCENT_B = QColor("#4ad6ff")
TEXT_MAIN = QColor("#eef1f8")
TEXT_DIM = QColor("#8b93a7")
TEXT_FAINT = QColor("#5d6478")


def _ui_font(pixel_size: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setFamilies(["Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "Noto Sans CJK SC"])
    font.setPixelSize(pixel_size)
    font.setWeight(weight)
    return font


class StartupSplash(QWidget):
    """无边框启动画面：渐变底 + 标题 + 阶段文字 + 进度条 + 旋转小圈 + 已用秒数。"""

    report_requested = pyqtSignal(str, float)  # (阶段文字, 进度 0~1；负数 = 不改进度)

    WIDTH = 580
    HEIGHT = 330
    MARGIN = 34

    def __init__(self, title: str = DEFAULT_TITLE, subtitle: str = DEFAULT_SUBTITLE,
                 hint: str = DEFAULT_HINT, tips: tuple[str, ...] = DEFAULT_TIPS):
        super().__init__(
            None,
            Qt.WindowType.SplashScreen
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle(title)
        self.resize(self.WIDTH, self.HEIGHT)

        self._title = title
        self._subtitle = subtitle
        self._hint = hint
        self._tips = tuple(tips) or DEFAULT_TIPS
        self._tip_index = 0
        self._tip_switched_at = time.perf_counter()
        self._message = "正在启动…"
        self._target = 0.03
        self._shown = 0.03
        self._phase = 0.0
        self._closing = False
        self._started_at = time.perf_counter()

        self.report_requested.connect(self._on_report_requested, Qt.ConnectionType.QueuedConnection)

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

        self._center_on_screen()

    # ---------------------------------------------------------------- 摆放 / 刷新
    def _center_on_screen(self):
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        self.move(area.center() - self.rect().center())

    def refresh_now(self):
        """同步重画自己（只画启动画面，不泵其它事件，主线程安全）。"""
        self.repaint()

    def apply_report(self, message: str | None, fraction: float | None, snap: bool = True):
        """更新阶段文字与进度；进度只前进不后退。"""
        if message:
            self._message = str(message)
        if fraction is not None:
            value = max(0.0, min(1.0, float(fraction)))
            self._target = max(self._target, value)
            if snap:
                self._shown = max(self._shown, value)
        self.update()

    def _on_report_requested(self, message: str, fraction: float):
        self.apply_report(message, None if fraction < 0 else fraction, snap=False)

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self._started_at

    # ------------------------------------------------------------------ 动画
    def _tick(self):
        self._phase += 0.055
        if not self._closing:
            # 平滑逼近目标；长时间没有新阶段时缓慢蠕动，避免看起来卡死
            gap = self._target - self._shown
            if gap > 0.004:
                self._shown += gap * 0.22
            else:
                self._shown = self._target
        now = time.perf_counter()
        if len(self._tips) > 1 and now - self._tip_switched_at >= 3.6:
            self._tip_index = (self._tip_index + 1) % len(self._tips)
            self._tip_switched_at = now
        self.update()

    def finish(self, min_visible_seconds: float = 0.0):
        """淡出并关闭；`min_visible_seconds` 用来避免一闪而过。"""
        wait_ms = 0
        if min_visible_seconds > 0:
            wait_ms = int(max(0.0, min_visible_seconds - self.elapsed_seconds()) * 1000)
        if wait_ms > 0:
            QTimer.singleShot(wait_ms, self._begin_fade)
        else:
            self._begin_fade()

    def _begin_fade(self):
        if self._closing:
            return
        self._closing = True
        self._fade_step = 0
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(16)
        self._fade_timer.timeout.connect(self._fade_tick)
        self._fade_timer.start()

    def _fade_tick(self):
        self._fade_step += 1
        opacity = max(0.0, 1.0 - self._fade_step / 12.0)
        self.setWindowOpacity(opacity)
        if opacity <= 0.0:
            self._fade_timer.stop()
            self.close()

    def closeEvent(self, event):  # noqa: N802 - Qt 命名
        global _ACTIVE
        try:
            self._timer.stop()
        except Exception:
            pass
        if _ACTIVE is self:
            _ACTIVE = None
        super().closeEvent(event)

    # ------------------------------------------------------------------ 绘制
    def paintEvent(self, event):  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        frame = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        outline = QPainterPath()
        outline.addRoundedRect(frame, 20, 20)
        painter.setClipPath(outline)

        # 底色 + 两团光晕
        base = QLinearGradient(frame.topLeft(), frame.bottomRight())
        base.setColorAt(0.0, QColor("#181b26"))
        base.setColorAt(0.55, QColor("#111319"))
        base.setColorAt(1.0, QColor("#1a1e2c"))
        painter.fillPath(outline, base)

        glow = QRadialGradient(QPointF(frame.left() + 130, frame.top() + 30), 360)
        glow.setColorAt(0.0, QColor(124, 92, 255, 92))
        glow.setColorAt(1.0, QColor(124, 92, 255, 0))
        painter.fillRect(frame, glow)

        glow2 = QRadialGradient(QPointF(frame.right() - 70, frame.bottom() - 40), 320)
        glow2.setColorAt(0.0, QColor(74, 214, 255, 58))
        glow2.setColorAt(1.0, QColor(74, 214, 255, 0))
        painter.fillRect(frame, glow2)

        margin = self.MARGIN
        width = frame.width()

        # 徽标：渐变圆角方块 + 光圈
        emblem = QRectF(margin, margin - 2, 52, 52)
        emblem_path = QPainterPath()
        emblem_path.addRoundedRect(emblem, 14, 14)
        emblem_fill = QLinearGradient(emblem.topLeft(), emblem.bottomRight())
        emblem_fill.setColorAt(0.0, ACCENT_A)
        emblem_fill.setColorAt(1.0, ACCENT_B)
        painter.fillPath(emblem_path, emblem_fill)
        painter.setPen(QPen(QColor(255, 255, 255, 210), 2.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        ring = emblem.adjusted(13, 13, -13, -13)
        painter.drawEllipse(ring)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 225))
        painter.drawEllipse(QPointF(ring.center().x(), ring.center().y()), 4.2, 4.2)

        # 标题 / 副标题
        painter.setPen(TEXT_MAIN)
        painter.setFont(_ui_font(24, QFont.Weight.DemiBold))
        painter.drawText(QRectF(margin + 70, margin + 2, width - margin * 2 - 70, 34),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         self._title)
        painter.setPen(TEXT_DIM)
        painter.setFont(_ui_font(13))
        painter.drawText(QRectF(margin + 72, margin + 34, width - margin * 2 - 72, 22),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         self._subtitle)

        # 分隔线
        painter.setPen(QPen(QColor(255, 255, 255, 22), 1))
        painter.drawLine(QPointF(margin, margin + 74), QPointF(width - margin, margin + 74))

        # 启动小提示（轮播，填补中段留白）
        tip_y = margin + 96
        chip = QRectF(margin, tip_y, 42, 21)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(124, 92, 255, 70))
        painter.drawRoundedRect(chip, 7, 7)
        painter.setPen(QColor("#cbbcff"))
        painter.setFont(_ui_font(11, QFont.Weight.DemiBold))
        painter.drawText(chip, int(Qt.AlignmentFlag.AlignCenter), "提示")
        painter.setPen(TEXT_DIM)
        painter.setFont(_ui_font(13))
        painter.drawText(QRectF(margin + 52, tip_y - 1, width - margin * 2 - 52, 23),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         self._tips[self._tip_index % len(self._tips)])

        # 阶段文字 + 旋转小圈
        spinner = QRectF(margin, frame.height() - 122, 20, 20)
        painter.setPen(QPen(QColor(255, 255, 255, 38), 2.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(spinner)
        arc_pen = QPen(ACCENT_B, 2.4)
        arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(arc_pen)
        angle = int((self._phase * 24) % 360)
        painter.drawArc(spinner, int(angle * 16), int(110 * 16))

        painter.setPen(TEXT_MAIN)
        painter.setFont(_ui_font(14))
        painter.drawText(QRectF(margin + 30, frame.height() - 122, width - margin * 2 - 30, 20),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         self._message)

        # 百分比
        percent = int(round(self._shown * 100))
        painter.setPen(TEXT_DIM)
        painter.setFont(_ui_font(13))
        painter.drawText(QRectF(width - margin - 90, frame.height() - 128, 90, 18),
                         int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                         f"{percent}%")

        # 进度条
        track = QRectF(margin, frame.height() - 86, width - margin * 2, 9)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 20))
        painter.drawRoundedRect(track, 4.5, 4.5)
        if self._shown > 0:
            fill = QRectF(track)
            fill.setWidth(max(9.0, track.width() * self._shown))
            bar_gradient = QLinearGradient(fill.topLeft(), fill.topRight())
            bar_gradient.setColorAt(0.0, ACCENT_A)
            bar_gradient.setColorAt(1.0, ACCENT_B)
            painter.setBrush(bar_gradient)
            painter.drawRoundedRect(fill, 4.5, 4.5)
            # 前端亮点
            painter.setBrush(QColor(255, 255, 255, 190))
            painter.drawEllipse(QPointF(fill.right() - 4.5, fill.center().y()), 3.0, 3.0)

        # 底部：已用时间 / 提示
        painter.setFont(_ui_font(12))
        painter.setPen(TEXT_FAINT)
        painter.drawText(QRectF(margin, frame.height() - 54, 160, 18),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         f"已用 {self.elapsed_seconds():.1f}s")
        painter.setPen(TEXT_FAINT)
        painter.drawText(QRectF(width - margin - 320, frame.height() - 54, 320, 18),
                         int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                         self._hint)

        # 描边
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 26), 1))
        painter.drawPath(outline)
        painter.end()


# --------------------------------------------------------------------------- #
# 全局单例：启动画面只在启动流程里存在
# --------------------------------------------------------------------------- #
_ACTIVE: StartupSplash | None = None


def is_active() -> bool:
    return _ACTIVE is not None


def active() -> StartupSplash | None:
    return _ACTIVE


def start(title: str = DEFAULT_TITLE, subtitle: str = DEFAULT_SUBTITLE,
          hint: str = DEFAULT_HINT, enabled: bool = True,
          tips: tuple[str, ...] = DEFAULT_TIPS) -> StartupSplash | None:
    """亮出启动画面；`enabled=False` 时不建窗口，后续 `boot_stage()` 全部空转。"""
    global _ACTIVE
    if not enabled:
        _ACTIVE = None
        return None
    try:
        splash = StartupSplash(title, subtitle, hint, tips)
        splash.show()
        application = QApplication.instance()
        if application is not None:
            application.processEvents()
        _ACTIVE = splash
        return splash
    except Exception:  # 启动画面永远不能挡住主程序
        _ACTIVE = None
        return None


def _on_main_thread(splash: StartupSplash) -> bool:
    try:
        return QThread.currentThread() is splash.thread()
    except Exception:
        return True


def boot_stage(message: str, fraction: float | None = None, pump: bool = True) -> bool:
    """推进启动阶段（线程安全）；没有启动画面时返回 False。

    主线程调用：直接更新并 `repaint()`（只画自己，不泵其它事件）；
    其它线程调用：走 Qt 队列信号，主线程事件循环里落地。
    """
    splash = _ACTIVE
    if splash is None:
        return False
    try:
        if _on_main_thread(splash):
            splash.apply_report(message, fraction)
            if pump:
                splash.refresh_now()
        else:
            splash.report_requested.emit(message, -1.0 if fraction is None else float(fraction))
        return True
    except Exception:
        return False


def finish(splash: StartupSplash | None = None, min_visible_seconds: float = 0.0):
    """淡出关闭启动画面。"""
    global _ACTIVE
    target = splash if splash is not None else _ACTIVE
    if target is None:
        return
    try:
        target.finish(min_visible_seconds=min_visible_seconds)
    except Exception:
        try:
            target.close()
        except Exception:
            pass
    finally:
        _ACTIVE = None
