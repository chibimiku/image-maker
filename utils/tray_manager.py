"""系统托盘集成：点关闭隐藏到托盘（任务继续），双击/左键恢复窗口，右键菜单完全退出。

由 app.py 与 publish_server.py 的 main 入口挂载（`attach_tray`）。
真正的退出必须走托盘菜单：quit() 置退出标记后调用 window.close()，
窗口原有 closeEvent 逻辑（等待线程 / 停 Flask）照常执行。
"""
from PyQt6.QtCore import QObject, Qt
from PyQt6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon


def _default_icon(letter: str, color: str) -> QIcon:
    """没有图标资源时程序化画一个圆形字母图标。"""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(4, 4, 56, 56)
    painter.setPen(QColor("white"))
    font = QFont()
    font.setBold(True)
    font.setPixelSize(30)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, letter)
    painter.end()
    return QIcon(pixmap)


class TrayManager(QObject):
    def __init__(self, window, *, title, letter, color):
        super().__init__(window)
        self.window = window
        self.title = title
        self._really_quitting = False
        self._hint_shown = False
        self._tray = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return  # 无托盘环境（如 offscreen 测试）保持原有行为
        self._tray = QSystemTrayIcon(_default_icon(letter, color), self)
        menu = QMenu()
        act_show = QAction("显示主界面", menu)
        act_show.triggered.connect(self.show_window)
        act_quit = QAction("完全退出", menu)
        act_quit.triggered.connect(self.quit)
        menu.addAction(act_show)
        menu.addSeparator()
        menu.addAction(act_quit)
        self._tray.setContextMenu(menu)
        self._tray.setToolTip(title)
        self._tray.activated.connect(self._on_activated)
        self._tray.show()

    @property
    def active(self) -> bool:
        return self._tray is not None

    def _on_activated(self, reason):
        # Windows 下左键单击是 Trigger、双击是 DoubleClick，两种都恢复窗口
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            self.show_window()

    def show_window(self):
        window = self.window
        window.showNormal()
        window.raise_()
        window.activateWindow()

    def handle_close_event(self, event) -> bool:
        """窗口关闭事件拦截：返回 True 表示已隐藏到托盘，调用方直接 return。"""
        if not self.active or self._really_quitting:
            return False
        event.ignore()
        self.window.hide()
        if not self._hint_shown:
            self._hint_shown = True
            if self._tray.supportsMessages():
                self._tray.showMessage(
                    self.title,
                    "已最小化到托盘，后台任务继续运行。\n双击图标恢复窗口，右键图标可完全退出。",
                    QSystemTrayIcon.MessageIcon.Information, 3000)
        return True

    def quit(self):
        self._really_quitting = True
        if self._tray is not None:
            self._tray.hide()
        self.window.close()


def attach_tray(window, *, title, letter, color) -> TrayManager:
    """挂到窗口上，供 closeEvent 与单实例唤起共用；失败或无托盘时返回 inactive 管理器。"""
    manager = TrayManager(window, title=title, letter=letter, color=color)
    window._tray = manager
    return manager
