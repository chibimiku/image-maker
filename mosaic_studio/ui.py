"""PyQt6 界面：图片查看、手动画框、撤销/重做、自动识别与安全保存。

注意：本模块故意先导入 detector（它会导入 onnxruntime），再导入 PyQt6。
本机环境里若先加载 PyQt6 再加载 onnxruntime，DLL 初始化可能失败。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

from .core import (
    BACKUP_DIR_NAME,
    SUPPORTED_OPEN_EXTENSIONS,
    SUPPORTED_SAVE_EXTENSIONS,
    MosaicDocument,
    Region,
    SaveResult,
    composite_checker,
)
from .detector import (
    Detection,
    SCOPE_CHOICES,
    SCOPE_GENITAL,
    classes_for_scope,
    get_detector,
    regions_from_detections,
)

from PyQt6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QThread, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

IMAGE_FILTER = (
    "图片 (*.png *.jpg *.jpeg *.jfif *.webp *.bmp *.tif *.tiff);;"
    "PNG 图片 (*.png);;"
    "JPEG 图片 (*.jpg *.jpeg *.jfif);;"
    "WebP 图片 (*.webp);;"
    "所有文件 (*)"
)
SAVE_FILTERS = (
    "PNG 图片 (*.png);;"
    "JPEG 图片 (*.jpg *.jpeg);;"
    "WebP 图片 (*.webp);;"
    "BMP 图片 (*.bmp);;"
    "TIFF 图片 (*.tif *.tiff)"
)

APP_STYLESHEET = """
QMainWindow { background: #f3f4f6; }
QToolBar {
    background: #ffffff;
    border: none;
    border-bottom: 1px solid #dfe3ea;
    spacing: 4px;
    padding: 5px 8px;
}
QToolBar QToolButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 8px;
}
QToolBar QToolButton:hover {
    background: #eef4ff;
    border-color: #bfdbfe;
}
QToolBar QToolButton:pressed { background: #dbeafe; }
QToolBar QToolButton:disabled { color: #9ca3af; }
QToolBar QToolButton:checked {
    background: #fef3c7;
    border-color: #fbbf24;
    color: #92400e;
}
QMenuBar { background: #ffffff; border-bottom: 1px solid #e5e7eb; }
QMenuBar::item { padding: 5px 10px; background: transparent; }
QMenuBar::item:selected { background: #eef2ff; border-radius: 4px; }
QMenu { background: #ffffff; border: 1px solid #d1d5db; padding: 5px; }
QMenu::item { padding: 6px 26px 6px 16px; border-radius: 4px; }
QMenu::item:selected { background: #dbeafe; color: #1e3a8a; }
QMenu::item:disabled { color: #9ca3af; }
QGroupBox {
    background: #ffffff;
    border: 1px solid #d9dee7;
    border-radius: 8px;
    margin-top: 10px;
    padding: 8px 9px 8px 9px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    color: #374151;
    font-weight: 600;
}
QPushButton {
    background: #ffffff;
    border: 1px solid #c7d0dc;
    border-radius: 6px;
    padding: 6px 10px;
}
QPushButton:hover { background: #eff6ff; border-color: #93c5fd; }
QPushButton:pressed { background: #dbeafe; }
QPushButton:disabled { color: #9ca3af; background: #f3f4f6; border-color: #e5e7eb; }
QPushButton#primaryButton {
    background: #2563eb;
    border: 1px solid #1d4ed8;
    color: #ffffff;
    font-weight: 600;
    padding: 8px 10px;
}
QPushButton#primaryButton:hover { background: #1d4ed8; }
QPushButton#primaryButton:pressed { background: #1e40af; }
QPushButton#primaryButton:disabled {
    background: #93c5fd;
    border-color: #93c5fd;
    color: #eff6ff;
}
QListWidget {
    background: #ffffff;
    border: 1px solid #d9dee7;
    border-radius: 6px;
    outline: none;
}
QListWidget::item { padding: 5px 6px; border-radius: 4px; }
QListWidget::item:selected { background: #dbeafe; color: #1e3a8a; }
QSpinBox, QDoubleSpinBox, QComboBox {
    background: #ffffff;
    border: 1px solid #c7d0dc;
    border-radius: 5px;
    padding: 3px 6px;
    min-height: 22px;
}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #60a5fa; }
QLabel#hintLabel { color: #6b7280; }
QLabel#valueLabel { color: #111827; }
QStatusBar {
    background: #ffffff;
    border-top: 1px solid #dfe3ea;
    color: #374151;
}
QStatusBar::item { border: none; }
QSplitter::handle { background: transparent; }
QScrollArea { background: transparent; border: none; }
"""


def rgb_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"rgb_to_qpixmap 需要 (H, W, 3) 数组，实际 {arr.shape}")
    height, width = arr.shape[:2]
    image = QImage(
        arr.data,
        width,
        height,
        int(arr.strides[0]),
        QImage.Format.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(image)


def _make_app_icon() -> QIcon:
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#0f172a"))
    painter.drawRoundedRect(QRectF(2, 2, 59, 59), 13, 13)
    colors = ("#60a5fa", "#93c5fd", "#3b82f6", "#bfdbfe", "#1d4ed8")
    for row in range(6):
        for col in range(6):
            painter.setBrush(QColor(colors[(col * 2 + row * 3) % len(colors)]))
            painter.drawRect(12 + col * 7, 12 + row * 7, 7, 7)
    painter.end()
    return QIcon(pixmap)


class MosaicCanvas(QWidget):
    """左侧画布：显示预览/原图、缩放平移、手动画框、选择区域。"""

    region_drawn = pyqtSignal(QRect)
    selection_requested = pyqtSignal(int)
    zoom_changed = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._original_pixmap: QPixmap | None = None
        self._preview_pixmap: QPixmap | None = None
        self._show_original = False
        self._image_width = 0
        self._image_height = 0
        self._regions: tuple[Region, ...] = ()
        self._selected = -1
        self._zoom = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._fit_mode = True
        self._draft: QRectF | None = None
        self._drawing = False
        self._press_pos: QPointF | None = None
        self._press_image: QPointF | None = None
        self._panning = False
        self._pan_start: QPointF | None = None
        self._offset_start = QPointF(0.0, 0.0)
        self._space_down = False

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 340)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)

    # ------------------------------------------------------------------ 数据接口
    def has_image(self) -> bool:
        return self._image_width > 0 and self._image_height > 0 and self._preview_pixmap is not None

    def set_image(self, original: QPixmap, preview: QPixmap, width: int, height: int) -> None:
        self._original_pixmap = original
        self._preview_pixmap = preview
        self._image_width = int(width)
        self._image_height = int(height)
        self._regions = ()
        self._selected = -1
        self._draft = None
        self._drawing = False
        self._panning = False
        self._press_pos = None
        self._press_image = None
        self._fit_mode = True
        self._update_cursor()
        self.fit_to_window()

    def set_preview(self, pixmap: QPixmap) -> None:
        self._preview_pixmap = pixmap
        self.update()

    def set_show_original(self, show: bool) -> None:
        self._show_original = bool(show)
        self.update()

    def set_regions(self, regions: Iterable[Region], selected: int = -1) -> None:
        self._regions = tuple(regions)
        self._selected = selected if 0 <= selected < len(self._regions) else -1
        self.update()

    def set_selected(self, index: int) -> None:
        index = index if 0 <= index < len(self._regions) else -1
        if index != self._selected:
            self._selected = index
            self.update()

    # ------------------------------------------------------------------ 视图变换
    def fit_to_window(self) -> None:
        if not self.has_image():
            self.update()
            return
        margin = 24.0
        available_w = max(80.0, float(self.width()) - margin * 2)
        available_h = max(80.0, float(self.height()) - margin * 2)
        fit = min(available_w / self._image_width, available_h / self._image_height)
        self._zoom = min(max(fit, 0.02), 8.0)
        self._offset = QPointF(
            (self.width() - self._image_width * self._zoom) / 2.0,
            (self.height() - self._image_height * self._zoom) / 2.0,
        )
        self._fit_mode = True
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_by(self, factor: float) -> None:
        if not self.has_image():
            return
        self._zoom_at(factor, QPointF(self.width() / 2.0, self.height() / 2.0))

    def _zoom_at(self, factor: float, anchor: QPointF) -> None:
        new_zoom = min(max(self._zoom * factor, 0.02), 32.0)
        if abs(new_zoom - self._zoom) < 1e-9:
            return
        image_point = self._widget_to_image(anchor)
        self._offset = QPointF(
            anchor.x() - image_point.x() * new_zoom,
            anchor.y() - image_point.y() * new_zoom,
        )
        self._zoom = new_zoom
        self._fit_mode = False
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _widget_to_image(self, point: QPointF) -> QPointF:
        return QPointF(
            (point.x() - self._offset.x()) / self._zoom,
            (point.y() - self._offset.y()) / self._zoom,
        )

    def _clamp_image_point(self, point: QPointF) -> QPointF:
        return QPointF(
            min(max(point.x(), 0.0), float(self._image_width)),
            min(max(point.y(), 0.0), float(self._image_height)),
        )

    def _image_rect_to_widget(self, rect: QRectF) -> QRectF:
        return QRectF(
            self._offset.x() + rect.x() * self._zoom,
            self._offset.y() + rect.y() * self._zoom,
            rect.width() * self._zoom,
            rect.height() * self._zoom,
        )

    def _region_to_widget(self, region: Region) -> QRectF:
        return QRectF(
            self._offset.x() + region.left * self._zoom,
            self._offset.y() + region.top * self._zoom,
            region.width * self._zoom,
            region.height * self._zoom,
        )

    def _region_at(self, point: QPointF) -> int:
        for index in range(len(self._regions) - 1, -1, -1):
            region = self._regions[index]
            if region.left <= point.x() < region.right and region.top <= point.y() < region.bottom:
                return index
        return -1

    def _update_cursor(self) -> None:
        if self._panning:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._space_down and self.has_image():
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self.has_image():
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    # ------------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#20242b"))

        if not self.has_image():
            painter.setPen(QColor("#9aa4b2"))
            font = QFont(painter.font())
            font.setPointSize(12)
            painter.setFont(font)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "打开一张图片开始打马赛克\n\n拖入图片到窗口，或按 Ctrl+O",
            )
            painter.end()
            return

        pixmap = self._original_pixmap if self._show_original else self._preview_pixmap
        if pixmap is None or pixmap.isNull():
            painter.end()
            return
        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            self._zoom < 1.0,
        )
        target = QRectF(
            self._offset.x(),
            self._offset.y(),
            self._image_width * self._zoom,
            self._image_height * self._zoom,
        )
        painter.drawPixmap(target, pixmap, QRectF(pixmap.rect()))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor("#0b0d12"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(target)

        # 区域边框
        for index, region in enumerate(self._regions):
            widget_rect = self._region_to_widget(region)
            if widget_rect.right() < 0 or widget_rect.bottom() < 0:
                continue
            if widget_rect.left() > self.width() or widget_rect.top() > self.height():
                continue
            selected = index == self._selected
            if selected:
                pen = QPen(QColor("#facc15"), 3.0)
                pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
            else:
                pen = QPen(QColor("#fb7185"), 2.0)
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(250, 204, 21, 24) if selected else Qt.BrushStyle.NoBrush)
            painter.drawRect(widget_rect)

            # 角点手柄（只做视觉提示）
            if selected:
                size = 8.0
                painter.setPen(QPen(QColor("#92400e"), 1.0))
                painter.setBrush(QColor("#fde047"))
                for corner in (
                    widget_rect.topLeft(),
                    widget_rect.topRight(),
                    widget_rect.bottomLeft(),
                    widget_rect.bottomRight(),
                ):
                    painter.drawRect(
                        QRectF(corner.x() - size / 2, corner.y() - size / 2, size, size)
                    )

        # 编号徽标
        font = QFont(painter.font())
        font.setPointSize(8)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        for index, region in enumerate(self._regions):
            widget_rect = self._region_to_widget(region)
            if widget_rect.right() < 0 or widget_rect.bottom() < 0:
                continue
            if widget_rect.left() > self.width() or widget_rect.top() > self.height():
                continue
            if index != self._selected and widget_rect.width() < 26:
                continue
            text = str(index + 1)
            badge_w = max(18, metrics.horizontalAdvance(text) + 10)
            badge_h = metrics.height() + 4
            x = widget_rect.left() + 3.0
            y = max(2.0, widget_rect.top() - badge_h if widget_rect.top() - badge_h > 2 else widget_rect.top() + 3.0)
            badge = QRectF(x, y, badge_w, badge_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 23, 42, 205))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

        # 正在拖出的新框
        if self._draft is not None and self._draft.width() > 0 and self._draft.height() > 0:
            draft = self._image_rect_to_widget(self._draft)
            painter.setPen(QPen(QColor("#38bdf8"), 2.0, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(56, 189, 248, 60))
            painter.drawRect(draft)
            label = f"{int(round(self._draft.width()))} × {int(round(self._draft.height()))} px"
            text_w = metrics.horizontalAdvance(label) + 12
            text_h = metrics.height() + 6
            label_x = draft.left()
            label_y = draft.top() - text_h - 4
            if label_y < 2:
                label_y = draft.top() + 4
            label_rect = QRectF(label_x, label_y, text_w, text_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 23, 42, 215))
            painter.drawRoundedRect(label_rect, 4, 4)
            painter.setPen(QColor("#e0f2fe"))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.end()

    # ------------------------------------------------------------------ 交互
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._fit_mode:
            self.fit_to_window()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._fit_mode:
            self.fit_to_window()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not self.has_image():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = math.pow(1.25, delta / 120.0)
        self._zoom_at(factor, event.position())
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if not self.has_image():
            return
        pos = event.position()
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._space_down
        ):
            self._panning = True
            self._pan_start = pos
            self._offset_start = QPointF(self._offset)
            self._update_cursor()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            image_point = self._widget_to_image(pos)
            if not (
                0.0 <= image_point.x() <= self._image_width
                and 0.0 <= image_point.y() <= self._image_height
            ):
                return
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._press_pos = pos
            self._press_image = image_point
            self._drawing = True
            self._draft = QRectF(image_point.x(), image_point.y(), 0.0, 0.0)
            self.update()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._panning and self._pan_start is not None:
            delta = pos - self._pan_start
            self._offset = QPointF(
                self._offset_start.x() + delta.x(),
                self._offset_start.y() + delta.y(),
            )
            self._fit_mode = False
            self.update()
            event.accept()
            return
        if self._drawing and self._press_image is not None:
            current = self._clamp_image_point(self._widget_to_image(pos))
            left = min(self._press_image.x(), current.x())
            top = min(self._press_image.y(), current.y())
            width = abs(current.x() - self._press_image.x())
            height = abs(current.y() - self._press_image.y())
            self._draft = QRectF(left, top, width, height)
            self.update()
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._panning and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
        ):
            self._panning = False
            self._pan_start = None
            self._update_cursor()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            press_pos = self._press_pos
            press_image = self._press_image
            draft = self._draft
            self._draft = None
            self._press_pos = None
            self._press_image = None

            moved = (event.position() - press_pos).manhattanLength() if press_pos else 999.0
            if moved < 4.0 and press_image is not None:
                self.selection_requested.emit(self._region_at(press_image))
            elif draft is not None:
                x0 = max(0, min(self._image_width, int(math.floor(draft.left()))))
                y0 = max(0, min(self._image_height, int(math.floor(draft.top()))))
                x1 = max(0, min(self._image_width, int(math.ceil(draft.right()))))
                y1 = max(0, min(self._image_height, int(math.ceil(draft.bottom()))))
                if x1 - x0 >= 2 and y1 - y0 >= 2:
                    self.region_drawn.emit(QRect(x0, y0, x1 - x0, y1 - y0))
            self.update()
            event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            self._update_cursor()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            self._update_cursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._space_down = False
        self._update_cursor()
        super().focusOutEvent(event)


class DetectWorker(QThread):
    succeeded = pyqtSignal(object, object)
    failed = pyqtSignal(object, str)

    def __init__(
        self,
        token: object,
        rgb: np.ndarray,
        score_threshold: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._token = token
        self._rgb = rgb
        self._score_threshold = float(score_threshold)

    def run(self) -> None:  # noqa: D401
        try:
            detector = get_detector()
            detections = detector.detect(self._rgb, score_threshold=self._score_threshold)
            self.succeeded.emit(self._token, detections)
        except Exception as exc:  # 线程内异常必须转成信号，避免静默退出
            self.failed.emit(self._token, f"{type(exc).__name__}: {exc}")


class MosaicWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.doc: MosaicDocument | None = None
        self._selected_index = -1
        self._saved_strength: int | None = None
        self._detect_thread: DetectWorker | None = None
        self._detect_token: object | None = None
        self._syncing_region_list = False

        self.setWindowTitle("马赛克打码工具")
        self.setWindowIcon(_make_app_icon())
        self.setMinimumSize(1040, 690)
        self.resize(1320, 900)
        self.setAcceptDrops(True)

        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_central()
        self._build_status_bar()
        self.setStyleSheet(APP_STYLESHEET)
        self._update_controls()
        self._update_title()

        application = QApplication.instance()
        if application is not None:
            application.installEventFilter(self)

    # ------------------------------------------------------------------ 界面搭建
    def _build_actions(self) -> None:
        self.act_open = QAction("打开图片…", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.triggered.connect(self.open_image_dialog)

        self.act_save = QAction("保存", self)
        self.act_save.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save.setToolTip("保存当前图片（覆盖前自动备份原文件）  Ctrl+S")
        self.act_save.triggered.connect(self.save)

        self.act_save_as = QAction("另存为…", self)
        self.act_save_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.act_save_as.triggered.connect(self.save_as)

        self.act_exit = QAction("退出", self)
        self.act_exit.setShortcut(QKeySequence("Ctrl+Q"))
        self.act_exit.triggered.connect(self.close)

        self.act_undo = QAction("撤销", self)
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_undo.setToolTip("撤销上一步区域操作  Ctrl+Z")
        self.act_undo.triggered.connect(self.undo)

        self.act_redo = QAction("重做", self)
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.act_redo.setToolTip("重做  Ctrl+Y / Ctrl+Shift+Z")
        self.act_redo.triggered.connect(self.redo)

        self.act_delete = QAction("删除所选区域", self)
        self.act_delete.setShortcut(QKeySequence.StandardKey.Delete)
        self.act_delete.triggered.connect(self.delete_selected_region)

        self.act_clear = QAction("清空全部区域", self)
        self.act_clear.triggered.connect(self.clear_regions)

        self.act_fit = QAction("适应窗口", self)
        self.act_fit.setShortcut(QKeySequence("Ctrl+0"))
        self.act_fit.triggered.connect(lambda: self.canvas.fit_to_window())

        self.act_zoom_in = QAction("放大", self)
        self.act_zoom_in.setShortcuts([QKeySequence("Ctrl+="), QKeySequence("Ctrl++")])
        self.act_zoom_in.triggered.connect(lambda: self.canvas.zoom_by(1.25))

        self.act_zoom_out = QAction("缩小", self)
        self.act_zoom_out.setShortcut(QKeySequence("Ctrl+-"))
        self.act_zoom_out.triggered.connect(lambda: self.canvas.zoom_by(0.8))

        self.act_original = QAction("原图对比", self)
        self.act_original.setCheckable(True)
        self.act_original.setToolTip("切换查看未打码原图，仅影响预览，不影响保存结果")
        self.act_original.toggled.connect(self._on_original_toggled)

        self.act_about = QAction("使用说明与关于", self)
        self.act_about.triggered.connect(self._show_about)

    def _build_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("文件(&F)")
        file_menu.addAction(self.act_open)
        file_menu.addAction(self.act_save)
        file_menu.addAction(self.act_save_as)
        file_menu.addSeparator()
        file_menu.addAction(self.act_exit)

        edit_menu = bar.addMenu("编辑(&E)")
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_delete)
        edit_menu.addAction(self.act_clear)

        view_menu = bar.addMenu("视图(&V)")
        view_menu.addAction(self.act_fit)
        view_menu.addAction(self.act_zoom_in)
        view_menu.addAction(self.act_zoom_out)
        view_menu.addSeparator()
        view_menu.addAction(self.act_original)

        help_menu = bar.addMenu("帮助(&H)")
        help_menu.addAction(self.act_about)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("主工具栏", self)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

        toolbar.addAction(self.act_open)
        toolbar.addAction(self.act_save)
        toolbar.addAction(self.act_save_as)
        toolbar.addSeparator()
        toolbar.addAction(self.act_undo)
        toolbar.addAction(self.act_redo)
        toolbar.addSeparator()
        toolbar.addAction(self.act_fit)
        toolbar.addAction(self.act_original)
        toolbar.addSeparator()

        strength_label = QLabel("马赛克块大小：", self)
        toolbar.addWidget(strength_label)
        self.block_spin = QSpinBox(self)
        self.block_spin.setRange(4, 128)
        self.block_spin.setValue(24)
        self.block_spin.setSuffix(" px")
        self.block_spin.setKeyboardTracking(False)
        self.block_spin.setToolTip("像素块越大，遮挡越强；对所有区域实时生效")
        self.block_spin.setMinimumWidth(86)
        self.block_spin.valueChanged.connect(self._on_strength_changed)
        toolbar.addWidget(self.block_spin)

        spacer = QWidget(self)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)

        hint = QLabel("左键拖拽画框 · 滚轮缩放 · 空格/中键平移", self)
        hint.setObjectName("hintLabel")
        toolbar.addWidget(hint)

    def _group(self, title: str) -> tuple[QGroupBox, QVBoxLayout]:
        group = QGroupBox(title, self)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 9, 8, 7)
        layout.setSpacing(5)
        return group, layout

    def _build_central(self) -> None:
        self.canvas = MosaicCanvas(self)
        self.canvas.region_drawn.connect(self._on_canvas_region_drawn)
        self.canvas.selection_requested.connect(self._on_canvas_selection_requested)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)

        panel = QWidget(self)
        panel.setMinimumWidth(320)
        panel.setMaximumWidth(380)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 2, 0)
        panel_layout.setSpacing(8)

        # 图片信息
        info_group, info_layout = self._group("图片")
        self.file_label = QLabel("尚未打开图片", self)
        self.file_label.setObjectName("valueLabel")
        self.file_label.setWordWrap(True)
        self.size_label = QLabel("—", self)
        self.size_label.setObjectName("hintLabel")
        self.path_label = QLabel("", self)
        self.path_label.setObjectName("hintLabel")
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        info_layout.addWidget(self.file_label)
        info_layout.addWidget(self.size_label)
        info_layout.addWidget(self.path_label)
        panel_layout.addWidget(info_group)

        # 区域列表
        regions_group, regions_layout = self._group("打码区域")
        self.region_list = QListWidget(self)
        self.region_list.setMinimumHeight(105)
        self.region_list.setWordWrap(True)
        self.region_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.region_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.region_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.region_list.currentRowChanged.connect(self._on_region_list_row_changed)
        regions_layout.addWidget(self.region_list)
        region_buttons = QHBoxLayout()
        self.delete_button = QPushButton("删除所选", self)
        self.delete_button.clicked.connect(self.delete_selected_region)
        self.clear_button = QPushButton("清空全部", self)
        self.clear_button.clicked.connect(self.clear_regions)
        region_buttons.addWidget(self.delete_button)
        region_buttons.addWidget(self.clear_button)
        regions_layout.addLayout(region_buttons)
        region_hint = QLabel(
            "左键拖框打码；单击区域选中后按 Delete 删除；Ctrl+Z 撤销每一步。",
            self,
        )
        region_hint.setObjectName("hintLabel")
        region_hint.setWordWrap(True)
        regions_layout.addWidget(region_hint)
        panel_layout.addWidget(regions_group)

        # 自动识别
        auto_group, auto_layout = self._group("自动识别性器官")
        scope_label = QLabel("识别范围", self)
        auto_layout.addWidget(scope_label)
        self.scope_combo = QComboBox(self)
        for scope, label in SCOPE_CHOICES:
            self.scope_combo.addItem(label, scope)
        self.scope_combo.setCurrentIndex(0)
        auto_layout.addWidget(self.scope_combo)

        threshold_row = QHBoxLayout()
        threshold_label = QLabel("置信度阈值", self)
        self.threshold_spin = QDoubleSpinBox(self)
        self.threshold_spin.setRange(0.05, 0.95)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(0.35)
        self.threshold_spin.setToolTip("越高越严格、越少误报；越低越容易漏检。动漫图可适当降低。")
        threshold_row.addWidget(threshold_label)
        threshold_row.addStretch(1)
        threshold_row.addWidget(self.threshold_spin)
        auto_layout.addLayout(threshold_row)

        margin_row = QHBoxLayout()
        margin_label = QLabel("识别框外扩", self)
        self.margin_spin = QSpinBox(self)
        self.margin_spin.setRange(0, 30)
        self.margin_spin.setValue(8)
        self.margin_spin.setSuffix(" %")
        self.margin_spin.setToolTip("在检测框四周再扩一圈，避免边缘漏出。")
        margin_row.addWidget(margin_label)
        margin_row.addStretch(1)
        margin_row.addWidget(self.margin_spin)
        auto_layout.addLayout(margin_row)

        self.auto_button = QPushButton("自动识别性器官并打码", self)
        self.auto_button.setObjectName("primaryButton")
        self.auto_button.clicked.connect(self.start_auto_detect)
        auto_layout.addWidget(self.auto_button)

        self.auto_status_label = QLabel("尚未运行自动识别。识别在本机完成，不上传图片。", self)
        self.auto_status_label.setObjectName("hintLabel")
        self.auto_status_label.setWordWrap(True)
        auto_layout.addWidget(self.auto_status_label)
        auto_hint = QLabel("自动识别仅作辅助，请保存前复核；漏检可手动画框补足。", self)
        auto_hint.setObjectName("hintLabel")
        auto_hint.setWordWrap(True)
        auto_layout.addWidget(auto_hint)
        panel_layout.addWidget(auto_group)

        # 保存与备份
        save_group, save_layout = self._group("保存与备份")
        save_hint = QLabel(
            f"Ctrl+S 覆盖前先把目标文件备份到同目录 {BACKUP_DIR_NAME} 并校验，"
            "再原子替换；失败不会改动原文件。",
            self,
        )
        save_hint.setObjectName("hintLabel")
        save_hint.setWordWrap(True)
        save_layout.addWidget(save_hint)
        self.last_backup_label = QLabel("最近备份：无", self)
        self.last_backup_label.setObjectName("hintLabel")
        self.last_backup_label.setWordWrap(True)
        self.last_backup_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        save_layout.addWidget(self.last_backup_label)
        panel_layout.addWidget(save_group)
        panel_layout.addStretch(1)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(330)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.canvas)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setSizes([920, 350])

        central = QWidget(self)
        central_layout = QHBoxLayout(central)
        central_layout.setContentsMargins(8, 8, 8, 8)
        central_layout.addWidget(splitter)
        self.setCentralWidget(central)
        self._splitter = splitter
        self._scroll_panel = scroll

    def _build_status_bar(self) -> None:
        self.statusBar().showMessage("就绪")
        self.zoom_label = QLabel("缩放 —", self)
        self.zoom_label.setMinimumWidth(86)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.statusBar().addPermanentWidget(self.zoom_label)

    # ------------------------------------------------------------------ 状态刷新
    def _has_unsaved_changes(self) -> bool:
        if self.doc is None:
            return False
        if self.doc.is_dirty:
            return True
        # 块大小会改变已有区域的成图结果，因此也算“未保存的修改”。
        return bool(
            self.doc.regions
            and self._saved_strength is not None
            and int(self.block_spin.value()) != self._saved_strength
        )

    def _update_title(self) -> None:
        if self.doc is None or self.doc.path is None:
            self.setWindowTitle("马赛克打码工具")
            return
        marker = " *" if self._has_unsaved_changes() else ""
        self.setWindowTitle(f"{self.doc.path.name}{marker} - 马赛克打码工具")

    def _update_controls(self) -> None:
        has_doc = self.doc is not None
        region_count = len(self.doc.regions) if self.doc is not None else 0
        selected_valid = 0 <= self._selected_index < region_count
        detecting = self._detect_thread is not None

        self.act_save.setEnabled(has_doc)
        self.act_save_as.setEnabled(has_doc)
        self.act_undo.setEnabled(has_doc and self.doc is not None and self.doc.can_undo)
        self.act_redo.setEnabled(has_doc and self.doc is not None and self.doc.can_redo)
        self.act_delete.setEnabled(has_doc and selected_valid)
        self.act_clear.setEnabled(has_doc and region_count > 0)
        self.act_fit.setEnabled(has_doc)
        self.act_zoom_in.setEnabled(has_doc)
        self.act_zoom_out.setEnabled(has_doc)
        self.act_original.setEnabled(has_doc)
        self.block_spin.setEnabled(has_doc)
        self.delete_button.setEnabled(has_doc and selected_valid)
        self.clear_button.setEnabled(has_doc and region_count > 0)
        self.scope_combo.setEnabled(has_doc and not detecting)
        self.threshold_spin.setEnabled(has_doc and not detecting)
        self.margin_spin.setEnabled(has_doc and not detecting)
        self.auto_button.setEnabled(has_doc and not detecting)
        self.auto_button.setText("正在识别，请稍候…" if detecting else "自动识别性器官并打码")

    def _region_item_text(self, index: int, region: Region) -> str:
        if region.source == "auto":
            score = f" · {region.score:.0%}" if region.score is not None else ""
            first = f"#{index + 1} 自动 · {region.label}{score}"
        else:
            first = f"#{index + 1} 手动"
        return f"{first}\n{region.width}×{region.height} @ ({region.left}, {region.top})"

    def _rebuild_region_list(self) -> None:
        self._syncing_region_list = True
        try:
            self.region_list.clear()
            if self.doc is not None:
                for index, region in enumerate(self.doc.regions):
                    item = QListWidgetItem(self._region_item_text(index, region))
                    item.setData(Qt.ItemDataRole.UserRole, index)
                    item.setSizeHint(QSize(0, 44))
                    item.setToolTip(
                        f"{region.label} · x={region.left}, y={region.top}, "
                        f"宽={region.width}, 高={region.height}"
                    )
                    self.region_list.addItem(item)
                if 0 <= self._selected_index < self.region_list.count():
                    self.region_list.setCurrentRow(self._selected_index)
                else:
                    self.region_list.setCurrentRow(-1)
        finally:
            self._syncing_region_list = False

    def _update_info(self) -> None:
        if self.doc is None:
            self.file_label.setText("尚未打开图片")
            self.size_label.setText("—")
            self.path_label.setText("")
            return
        if self.doc.path is not None:
            self.file_label.setText(self.doc.path.name)
            self.file_label.setToolTip(str(self.doc.path))
            self.path_label.setText(str(self.doc.path.parent))
        else:
            self.file_label.setText("未保存的图片")
            self.path_label.setText("")
        size_text = f"{self.doc.width} × {self.doc.height} 像素"
        if self.doc.has_alpha:
            size_text += " · 含透明通道"
        self.size_label.setText(size_text)

    def _refresh_all(self, render_preview: bool = True) -> None:
        if self.doc is None:
            self.canvas.set_regions((), -1)
            self._rebuild_region_list()
            self._update_info()
            self._update_controls()
            self._update_title()
            return

        count = len(self.doc.regions)
        if self._selected_index >= count:
            self._selected_index = count - 1
        if self._selected_index < -1:
            self._selected_index = -1

        if render_preview:
            preview = self.doc.preview_rgb(int(self.block_spin.value()))
            self.canvas.set_preview(rgb_to_qpixmap(preview))
            del preview
        self.canvas.set_regions(self.doc.regions, self._selected_index)
        self._rebuild_region_list()
        self._update_info()
        self._update_controls()
        self._update_title()

    def _render_preview_only(self) -> None:
        if self.doc is None:
            return
        preview = self.doc.preview_rgb(int(self.block_spin.value()))
        self.canvas.set_preview(rgb_to_qpixmap(preview))
        del preview

    def _sync_selection_controls(self) -> None:
        self._syncing_region_list = True
        try:
            if 0 <= self._selected_index < self.region_list.count():
                self.region_list.setCurrentRow(self._selected_index)
            else:
                self.region_list.setCurrentRow(-1)
                self.region_list.clearSelection()
        finally:
            self._syncing_region_list = False
        self.canvas.set_selected(self._selected_index)
        self._update_controls()

    # ------------------------------------------------------------------ 打开/拖放
    def _maybe_save_changes(self) -> bool:
        if not self._has_unsaved_changes():
            return True
        name = self.doc.path.name if self.doc.path is not None else "未保存的图片"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("未保存的修改")
        box.setText(f"“{name}”有未保存的打码修改。")
        box.setInformativeText("是否先保存？保存覆盖前会自动备份当前文件。")
        box.setStandardButtons(
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        save_button = box.button(QMessageBox.StandardButton.Save)
        discard_button = box.button(QMessageBox.StandardButton.Discard)
        cancel_button = box.button(QMessageBox.StandardButton.Cancel)
        if save_button is not None:
            save_button.setText("保存")
        if discard_button is not None:
            discard_button.setText("不保存")
        if cancel_button is not None:
            cancel_button.setText("取消")
        result = box.exec()
        if result == QMessageBox.StandardButton.Save:
            return self.save()
        if result == QMessageBox.StandardButton.Discard:
            return True
        return False

    def open_image_dialog(self) -> None:
        if not self._maybe_save_changes():
            return
        start_dir = str(self.doc.path.parent) if self.doc is not None and self.doc.path else ""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "打开图片",
            start_dir,
            IMAGE_FILTER,
        )
        if filename:
            self.open_path(Path(filename))

    def open_path(self, path: str | Path, *, skip_confirm: bool = False) -> bool:
        path = Path(path)
        if not path.is_file():
            QMessageBox.warning(self, "无法打开", f"找不到图片文件：\n{path}")
            return False
        if path.suffix.lower() not in SUPPORTED_OPEN_EXTENSIONS:
            QMessageBox.warning(
                self,
                "不支持的格式",
                f"不支持 “{path.suffix or '无扩展名'}” 格式。\n"
                f"支持：{', '.join(sorted(SUPPORTED_OPEN_EXTENSIONS))}",
            )
            return False
        if not skip_confirm and not self._maybe_save_changes():
            return False
        try:
            document = MosaicDocument.load(path)
        except Exception as exc:  # 打开失败不能破坏当前文档
            QMessageBox.critical(
                self,
                "打开失败",
                f"无法读取图片：\n{path}\n\n{type(exc).__name__}: {exc}",
            )
            return False

        self.doc = document
        self._selected_index = -1
        self._saved_strength = int(self.block_spin.value())
        self._detect_token = None  # 让仍在运行的旧识别结果失效
        self.auto_status_label.setText("尚未运行自动识别。识别在本机完成，不上传图片。")
        self.last_backup_label.setText("最近备份：无")
        self.auto_status_label.setToolTip("")

        # 加载新图片时始终退出“原图对比”状态
        if self.act_original.isChecked():
            self.act_original.setChecked(False)
        else:
            self.canvas.set_show_original(False)

        strength = int(self.block_spin.value())
        original_view = composite_checker(self.doc.original_rgb, self.doc.alpha)
        preview = self.doc.preview_rgb(strength)
        self.canvas.set_image(
            rgb_to_qpixmap(original_view),
            rgb_to_qpixmap(preview),
            self.doc.width,
            self.doc.height,
        )
        del original_view, preview
        self._refresh_all(render_preview=False)
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self.statusBar().showMessage(
            f"已打开：{path.name}（{self.doc.width} × {self.doc.height}）",
            5000,
        )
        return True

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_OPEN_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.suffix.lower() in SUPPORTED_OPEN_EXTENSIONS and path.is_file():
                event.acceptProposedAction()
                self.open_path(path)
                return
        event.ignore()

    # ------------------------------------------------------------------ 编辑
    def _on_canvas_region_drawn(self, rect: QRect) -> None:
        if self.doc is None:
            return
        region = Region(
            left=int(rect.x()),
            top=int(rect.y()),
            right=int(rect.x() + rect.width()),
            bottom=int(rect.y() + rect.height()),
            label="手动",
            source="manual",
        )
        if not self.doc.add_region(region):
            return
        self._selected_index = len(self.doc.regions) - 1
        self._refresh_all(render_preview=True)
        self.statusBar().showMessage(
            f"已添加手动画框 #{self._selected_index + 1}，共 {len(self.doc.regions)} 个区域。",
            4000,
        )

    def _on_canvas_selection_requested(self, index: int) -> None:
        if self.doc is None:
            return
        self._selected_index = index if 0 <= index < len(self.doc.regions) else -1
        self._sync_selection_controls()

    def _on_region_list_row_changed(self, row: int) -> None:
        if self._syncing_region_list or self.doc is None:
            return
        self._selected_index = row if 0 <= row < len(self.doc.regions) else -1
        self.canvas.set_selected(self._selected_index)
        self._update_controls()

    def _on_strength_changed(self, value: int) -> None:
        if self.doc is None:
            return
        self._render_preview_only()
        self._update_title()
        self.statusBar().showMessage(f"马赛克块大小：{value} px（对所有区域生效）", 2000)

    def _on_original_toggled(self, checked: bool) -> None:
        self.canvas.set_show_original(bool(checked))
        if self.doc is not None:
            self.statusBar().showMessage(
                "正在查看未打码原图（仅预览，不影响保存）" if checked else "已切回马赛克预览",
                2500,
            )

    def undo(self) -> None:
        if self.doc is None or not self.doc.can_undo:
            self.statusBar().showMessage("没有可撤销的操作", 2000)
            return
        self.doc.undo()
        if self._selected_index >= len(self.doc.regions):
            self._selected_index = len(self.doc.regions) - 1
        self._refresh_all(render_preview=True)
        self.statusBar().showMessage("已撤销", 2200)

    def redo(self) -> None:
        if self.doc is None or not self.doc.can_redo:
            self.statusBar().showMessage("没有可重做的操作", 2000)
            return
        self.doc.redo()
        self._refresh_all(render_preview=True)
        self.statusBar().showMessage("已重做", 2200)

    def delete_selected_region(self) -> None:
        if self.doc is None:
            return
        index = self._selected_index
        if not 0 <= index < len(self.doc.regions):
            self.statusBar().showMessage("请先单击选中一个区域", 2200)
            return
        if not self.doc.remove_region(index):
            return
        self._selected_index = min(index, len(self.doc.regions) - 1)
        self._refresh_all(render_preview=True)
        self.statusBar().showMessage("已删除所选区域（Ctrl+Z 可撤销）", 3000)

    def clear_regions(self) -> None:
        if self.doc is None or not self.doc.regions:
            return
        self.doc.clear_regions()
        self._selected_index = -1
        self._refresh_all(render_preview=True)
        self.statusBar().showMessage("已清空全部区域（Ctrl+Z 可撤销）", 3000)

    # ------------------------------------------------------------------ 自动识别
    def start_auto_detect(self) -> None:
        if self.doc is None:
            self.statusBar().showMessage("请先打开一张图片", 2000)
            return
        if self._detect_thread is not None:
            return
        token = object()
        self._detect_token = token
        worker = DetectWorker(
            token,
            self.doc.original_rgb,
            float(self.threshold_spin.value()),
            self,
        )
        worker.succeeded.connect(self._on_detect_succeeded)
        worker.failed.connect(self._on_detect_failed)
        worker.finished.connect(self._on_detect_finished)
        self._detect_thread = worker
        self.auto_status_label.setText("正在本地识别，请稍候…")
        self._update_controls()
        self.statusBar().showMessage("正在自动识别性器官区域…")
        worker.start()

    def _on_detect_succeeded(self, token: object, detections: object) -> None:
        if token is not self._detect_token or self.doc is None:
            return
        detections_list: list[Detection] = list(detections) if detections else []
        scope = str(self.scope_combo.currentData() or SCOPE_GENITAL)
        regions, matched, skipped = regions_from_detections(
            detections_list,
            image_width=self.doc.width,
            image_height=self.doc.height,
            classes=classes_for_scope(scope),
            margin_ratio=float(self.margin_spin.value()) / 100.0,
            min_size=16,
            existing=self.doc.regions,
        )
        if regions:
            self.doc.add_regions(regions)
            self._selected_index = len(self.doc.regions) - 1
            self._refresh_all(render_preview=True)
            message = (
                f"自动识别完成：命中 {matched} 个目标，新增 {len(regions)} 个打码区域"
                + (f"（{skipped} 个与已有区域重叠或越界，已跳过）" if skipped else "")
                + "。可随时 Ctrl+Z 撤销整批。"
            )
        elif matched:
            message = (
                f"自动识别命中 {matched} 个目标，但 {skipped} 个与已有区域重叠或越界，未新增区域。"
            )
        else:
            message = (
                "未识别到目标。可尝试降低置信度阈值、扩大识别范围，或手动补框；"
                "自动识别不能保证 100% 检出。"
            )
        self.auto_status_label.setText(message)
        self.statusBar().showMessage(message, 8000)

    def _on_detect_failed(self, token: object, message: str) -> None:
        if token is not self._detect_token:
            return
        text = f"自动识别失败：{message}"
        self.auto_status_label.setText(text)
        self.statusBar().showMessage("自动识别失败，可先使用手动画框", 6000)
        QMessageBox.warning(
            self,
            "自动识别失败",
            text
            + "\n\n请确认 models/nudenet/320n.onnx 存在且 onnxruntime 可用；"
            "也可以继续使用手动画框完成打码。",
        )

    def _on_detect_finished(self) -> None:
        worker = self.sender()
        if worker is not self._detect_thread:
            return
        self._detect_thread = None
        self._update_controls()
        if worker is not None:
            worker.deleteLater()

    # ------------------------------------------------------------------ 保存
    def _save_to_path(self, path: Path) -> bool:
        if self.doc is None:
            return False
        if path.suffix.lower() not in SUPPORTED_SAVE_EXTENSIONS:
            QMessageBox.warning(
                self,
                "不支持的保存格式",
                f"无法按 “{path.suffix or '无扩展名'}” 保存。请使用 png / jpg / webp / bmp / tif。",
            )
            return False

        cursor = QCursor(Qt.CursorShape.WaitCursor)
        QApplication.setOverrideCursor(cursor)
        result: SaveResult | None = None
        error: Exception | None = None
        try:
            QApplication.processEvents()
            result = self.doc.save(path, int(self.block_spin.value()))
        except Exception as exc:
            error = exc
        finally:
            QApplication.restoreOverrideCursor()

        if error is not None or result is None:
            QMessageBox.critical(
                self,
                "保存失败",
                f"保存没有完成，原文件未被修改。\n\n{path}\n\n"
                f"{type(error).__name__}: {error}",
            )
            self.statusBar().showMessage("保存失败，原文件未被修改", 6000)
            return False

        if result.backup_path is not None:
            backup_text = str(result.backup_path)
            self.last_backup_label.setText(f"最近备份：{result.backup_path.name}\n{result.backup_path.parent}")
            self.last_backup_label.setToolTip(backup_text)
            self.statusBar().showMessage(f"已保存，并已备份到 {result.backup_path}", 7000)
        else:
            self.last_backup_label.setText("最近备份：本次为新文件，无需备份")
            self.last_backup_label.setToolTip("")
            self.statusBar().showMessage(f"已保存：{result.path}", 6000)

        self._saved_strength = int(self.block_spin.value())
        self._refresh_all(render_preview=False)
        return True

    def save(self) -> bool:
        if self.doc is None:
            return False
        if self.doc.path is None:
            return self.save_as()
        if self.doc.path.suffix.lower() not in SUPPORTED_SAVE_EXTENSIONS:
            return self.save_as()
        return self._save_to_path(self.doc.path)

    def save_as(self) -> bool:
        if self.doc is None:
            return False
        if self.doc.path is not None:
            start_dir = self.doc.path.parent
            suffix = self.doc.path.suffix.lower()
            if suffix not in SUPPORTED_SAVE_EXTENSIONS:
                suffix = ".png"
            suggested_name = f"{self.doc.path.stem}_mosaic{suffix}"
        else:
            start_dir = Path.cwd()
            suggested_name = "mosaic.png"
        filename, selected_filter = QFileDialog.getSaveFileName(
            self,
            "另存为",
            str(start_dir / suggested_name),
            SAVE_FILTERS,
        )
        if not filename:
            return False
        target = Path(filename)
        if not target.suffix:
            target = target.with_suffix(self._suffix_from_filter(selected_filter))
        return self._save_to_path(target)

    @staticmethod
    def _suffix_from_filter(selected_filter: str) -> str:
        for ext in (".png", ".jpg", ".webp", ".bmp", ".tif"):
            if f"*{ext}" in selected_filter:
                return ext
        return ".png"

    # ------------------------------------------------------------------ 其它
    def _on_zoom_changed(self, zoom: float) -> None:
        self.zoom_label.setText(f"缩放 {zoom * 100:.0f}%")

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "马赛克打码工具",
            "<h3>马赛克打码工具</h3>"
            "<p>本地 Windows 图片打码小工具：手动画框、自动识别性器官、"
            "多步撤销/重做、保存前自动备份。</p>"
            "<p><b>快捷键</b><br>"
            "Ctrl+O 打开 · Ctrl+S 保存 · Ctrl+Shift+S 另存为<br>"
            "Ctrl+Z 撤销 · Ctrl+Y / Ctrl+Shift+Z 重做<br>"
            "Delete 删除所选区域 · Ctrl+0 适应窗口<br>"
            "滚轮缩放 · 按住空格或中键拖动平移</p>"
            "<p><b>保存安全</b><br>"
            f"覆盖保存前，会把现有目标文件复制到同目录的 {BACKUP_DIR_NAME} 文件夹，"
            "SHA-256 校验后再原子替换；任何一步失败都不会改动原文件。</p>"
            "<p><b>自动识别</b><br>"
            "NudeNet 320n（本地 ONNX，不上传图片）。自动识别仅为辅助，"
            "动漫图可能漏检或误检，保存前请人工复核。</p>",
        )

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        # 让 Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z 在焦点位于右侧数字输入框时也始终
        # 作用于区域撤销栈，而不是去撤销 SpinBox 的文字。
        if (
            event.type() == QEvent.Type.KeyPress
            and QApplication.activeModalWidget() is None
            and isinstance(obj, QWidget)
            and self.isAncestorOf(obj)
            and self.doc is not None
        ):
            modifiers = event.modifiers()
            ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
            shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
            alt = bool(modifiers & Qt.KeyboardModifier.AltModifier)
            meta = bool(modifiers & Qt.KeyboardModifier.MetaModifier)
            key = event.key()
            if ctrl and not alt and not meta:
                if key == Qt.Key.Key_Z and not shift:
                    self.undo()
                    return True
                if (key == Qt.Key.Key_Y and not shift) or (
                    key == Qt.Key.Key_Z and shift
                ):
                    self.redo()
                    return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event) -> None:  # noqa: N802
        worker = self._detect_thread
        if worker is not None and worker.isRunning():
            if not worker.wait(15000):
                QMessageBox.information(
                    self,
                    "识别仍在运行",
                    "自动识别仍在运行，请等它完成后再关闭窗口。",
                )
                event.ignore()
                return
        if not self._maybe_save_changes():
            event.ignore()
            return
        application = QApplication.instance()
        if application is not None:
            application.removeEventFilter(self)
        event.accept()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    app = QApplication(args)
    app.setApplicationName("MosaicStudio")
    app.setOrganizationName("ImageMaker")
    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei UI")
    font.setPointSize(9)
    app.setFont(font)

    window = MosaicWindow()
    window.show()

    if len(args) > 1:
        candidate = Path(args[1])
        if candidate.is_file():
            # 等窗口完成首次显示和布局后再打开，确保图片能正确适应窗口
            from PyQt6.QtCore import QTimer

            QTimer.singleShot(0, lambda: window.open_path(candidate, skip_confirm=True))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
