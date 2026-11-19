"""启动引导：先把 Loading 界面亮出来，再把「导入模块 + 构建主窗口」放到它后面。

`app.py` 顶部只做一件事：

    if __name__ == "__main__":
        sys.exit(bootstrap_main())

真正的重活（几十个模块的导入）由本模块在**后台线程**里 `import app` 完成，
主线程 meanwhile 跑事件循环，所以启动画面一直在动、进度条按阶段推进；
导入结束后再回到主线程构建 `AppWindow`（Qt 控件只能在 GUI 线程建）。
"""
from __future__ import annotations

import importlib
import os
import sys
import threading
import traceback

AUTO_QUIT_FLAG = "--auto-quit"
SPLASH_OFF_ENV = "IMAGE_MAKER_NO_SPLASH"
APP_TITLE = "AI 图像辅助创作工具箱"
APP_MODULE = "app"

# 必须在导入任何 PyQt6 之前预热的 native 包（顺序即预热顺序）。
NATIVE_PRELOAD_MODULES = ("onnxruntime",)
ONNXRUNTIME_SKIP_ENV = "IMAGE_MAKER_SKIP_ONNXRUNTIME_PRELOAD"


def preload_native_modules(modules=None, log=None) -> dict:
    """在 Qt6 进进程之前预热 native 依赖，否则它们之后再也没法初始化。

    实测（2026-11-14，Python 3.10.11 + PyQt6 6.6.1 + onnxruntime-directml 1.23.0 +
    torch 2.10.0+cu128 + numpy 2.2.6）：

    | 顺序 | 结果 |
    | --- | --- |
    | `import onnxruntime`（0.17s） | OK |
    | **PyQt6 → onnxruntime** | **FAIL `DLL load failed while importing
      onnxruntime_pybind11_state: 动态链接库(DLL)初始化例程失败`（WinError 1114）** |
    | PyQt6.QtCore → onnxruntime | FAIL |
    | PyQt6 → torch | FAIL（`c10.dll` 同样 1114） |
    | onnxruntime → torch → PyQt6 | OK |
    | onnxruntime → PyQt6 → torch / cv2 | OK |
    | torch（1.68s） → PyQt6 → cv2 → onnxruntime | OK |

    即：Qt6 一旦先加载 native DLL，onnxruntime 与 torch 都无法再起来；反过来先预热
    onnxruntime（比 torch 便宜 1.5 秒）就能兜住后面所有组合。失败不影响启动，只是本地
    booru tagger 用不了，所以这里吞异常、只回报结果。
    """
    from utils.gui_entry import warm_up_optional_module

    results: dict[str, bool] = {}
    for name in (modules or NATIVE_PRELOAD_MODULES):
        skip_env = ONNXRUNTIME_SKIP_ENV if name == "onnxruntime" else None
        ok = warm_up_optional_module(name, skip_env_var=skip_env)
        results[name] = ok
        if not ok and log:
            try:
                log(f"native 预热未成功：{name}")
            except Exception:
                pass
    return results


def _splash_enabled() -> bool:
    value = str(os.environ.get(SPLASH_OFF_ENV, "")).strip().lower()
    return value not in {"1", "true", "yes", "on"}


def _parse_auto_quit(argv: list[str]) -> tuple[int, list[str] | None]:
    """解析 `--auto-quit N`，返回 (秒数, 清理后的参数)；没命中返回 (0, None)。"""
    if len(argv) >= 2 and argv[0] == AUTO_QUIT_FLAG:
        try:
            seconds = int(argv[1])
        except ValueError:
            seconds = 0
        return max(0, seconds), argv[2:]
    return 0, None


def _import_app_module_async(module_name: str = APP_MODULE):
    """后台线程导入主模块，主线程跑事件循环等它；返回 (module, error)。"""
    from PyQt6.QtCore import QEventLoop, QTimer

    box: dict[str, object] = {}

    def worker():
        try:
            box["module"] = importlib.import_module(module_name)
        except BaseException as exc:  # noqa: BLE001 - 任何导入失败都要报到界面上
            box["error"] = exc
            box["traceback"] = traceback.format_exc()

    thread = threading.Thread(target=worker, name="startup-import", daemon=True)
    thread.start()

    loop = QEventLoop()
    ticker = QTimer()
    ticker.setInterval(25)
    ticker.timeout.connect(lambda: loop.quit() if not thread.is_alive() else None)
    ticker.start()
    loop.exec()
    ticker.stop()
    thread.join()
    return box.get("module"), box.get("error"), box.get("traceback")


def _report_fatal(message: str, detail: str = "", show_dialog: bool = True):
    """导入 / 建窗失败时把原因摆到用户面前，别让窗口静默不出现。

    `show_dialog=False`（`--auto-quit` 测试模式）只写 stderr，不弹模态框卡住脚本。
    """
    text = message if not detail else f"{message}\n\n{detail.strip().splitlines()[-1] if detail.strip() else ''}"
    try:
        print(text, file=sys.stderr, flush=True)
    except Exception:
        pass
    if not show_dialog:
        return
    try:
        from PyQt6.QtWidgets import QMessageBox

        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(APP_TITLE)
        box.setText(message)
        if detail:
            box.setDetailedText(detail)
        box.exec()
    except Exception:
        pass


def bootstrap_main(argv: list[str] | None = None) -> int:
    """完整启动流程；返回值就是进程退出码。"""
    # ① 先预热 native 依赖：这一步必须在任何 PyQt6 导入之前完成，
    #    否则 Qt6 的 DLL 一旦进进程，onnxruntime / torch 就会 WinError 1114 起不来
    #    （本地 booru tagger 直接降级成「仅使用大模型」）。见 preload_native_modules 注释。
    preload_native_modules()

    from utils.gui_entry import redirect_stdio_for_windows_gui_entry
    from utils import startup_splash

    redirect_stdio_for_windows_gui_entry()

    args = list(sys.argv[1:] if argv is None else argv)
    auto_quit_seconds, cleaned_args = _parse_auto_quit(args)
    if cleaned_args is not None:
        sys.argv = [sys.argv[0]] + cleaned_args  # 清掉自定义参数，避免 Qt 解析报错

    from PyQt6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication(sys.argv)

    # 单实例守卫：已有实例在跑时先唤起它，再问是否仍要开新窗口（--auto-quit 测试模式跳过）
    listen_single_instance = None
    if auto_quit_seconds <= 0:
        from PyQt6.QtWidgets import QMessageBox
        from utils.single_instance import already_running, notify_running_instance, start_listen

        if already_running("app"):
            notify_running_instance("app")
            answer = QMessageBox.question(
                None, APP_TITLE,
                "检测到程序已在运行，已尝试唤起已有窗口。\n是否仍要启动新实例？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return 0
        else:
            listen_single_instance = start_listen

    splash = startup_splash.start(enabled=_splash_enabled())
    startup_splash.boot_stage("准备运行环境", 0.03)

    module, error, detail = _import_app_module_async()
    if error is not None or module is None:
        startup_splash.boot_stage("加载失败", 1.0)
        startup_splash.finish(splash, min_visible_seconds=0.0)
        _report_fatal(f"启动失败：无法加载程序模块。\n\n{error}", detail or "",
                      show_dialog=auto_quit_seconds <= 0)
        return 1

    startup_splash.boot_stage("构建主界面", 0.86)
    try:
        window = module.AppWindow()
    except BaseException as exc:  # noqa: BLE001
        startup_splash.boot_stage("界面构建失败", 1.0)
        startup_splash.finish(splash, min_visible_seconds=0.0)
        _report_fatal(f"启动失败：主界面构建出错。\n\n{exc}", traceback.format_exc(),
                      show_dialog=auto_quit_seconds <= 0)
        return 1

    window.show()
    startup_splash.boot_stage("就绪", 1.0)

    if auto_quit_seconds <= 0:
        from utils.tray_manager import attach_tray

        tray = attach_tray(window, title=APP_TITLE, letter="IM", color="#7c5cff")
        if listen_single_instance is not None:
            listen_single_instance("app", tray.show_window)

    startup_splash.finish(splash, min_visible_seconds=0.45)

    if auto_quit_seconds > 0:
        from PyQt6.QtCore import QTimer

        QTimer.singleShot(int(auto_quit_seconds * 1000), application.quit)

    return application.exec()


if __name__ == "__main__":  # pragma: no cover - 手动执行引导用
    raise SystemExit(bootstrap_main())
