"""启动 Loading 界面 / 启动引导的回归用例。

覆盖点：
1. 没有启动画面时 `boot_stage()` 是空操作（`import app` 与测试环境行为不变）；
2. 启动画面的阶段文字 / 进度只前进不后退，`finish()` 之后单例清空；
3. 后台线程上报走队列信号，主线程泵事后能落地；
4. `--auto-quit` 参数解析；
5. `app.py` 的 `__main__` 分支只把控制权交给 `utils/startup_boot.bootstrap_main`，
   重型导入与 `AppWindow` 定义留到被导入时（这正是「先亮 Loading 界面」的前提）。
"""
import importlib.util
import pathlib
import threading
import time

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture()
def splash_module(qapp):
    import utils.startup_splash as module

    original = module._ACTIVE
    module._ACTIVE = None
    yield module
    module._ACTIVE = original


@pytest.fixture()
def splash(splash_module, monkeypatch):
    """不 show() 的启动画面，直接挂成活动单例（避免测试期间弹窗）。"""
    widget = splash_module.StartupSplash()
    monkeypatch.setattr(splash_module, "_ACTIVE", widget)
    yield widget
    widget.close()


def _pump(qapp, seconds=0.2):
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        qapp.processEvents()
        time.sleep(0.01)


# --------------------------------------------------------------- boot_stage 空转
def test_boot_stage_is_noop_without_splash(splash_module):
    assert splash_module.boot_stage("加载界面组件", 0.5) is False
    assert splash_module.is_active() is False


# --------------------------------------------------------------- 阶段推进
def test_apply_report_advances_message_and_keeps_progress_monotonic(splash):
    splash.apply_report("加载界面组件", 0.30)
    assert splash._message == "加载界面组件"
    assert splash._target == pytest.approx(0.30)

    splash.apply_report("构建界面：图片生成页", 0.90)
    assert splash._target == pytest.approx(0.90)

    # 进度只前进不后退（阶段报告乱序 / 重复都不该把进度拉回去）
    splash.apply_report("旧阶段", 0.10)
    assert splash._target == pytest.approx(0.90)
    assert splash._message == "旧阶段"


def test_boot_stage_updates_active_splash_on_main_thread(splash, splash_module):
    assert splash_module.boot_stage("构建主界面", 0.86) is True
    assert splash._message == "构建主界面"
    assert splash._target == pytest.approx(0.86)


def test_boot_stage_from_worker_thread_lands_on_main_thread(splash, splash_module, qapp):
    def worker():
        splash_module.boot_stage("加载图片分析模块", 0.34)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    _pump(qapp, 0.3)
    assert splash._message == "加载图片分析模块"
    assert splash._target == pytest.approx(0.34)


def test_elapsed_seconds_grows(splash):
    first = splash.elapsed_seconds()
    time.sleep(0.02)
    assert splash.elapsed_seconds() > first


def test_finish_clears_active_splash(splash, splash_module, qapp):
    splash_module.boot_stage("就绪", 1.0)
    splash_module.finish(splash, min_visible_seconds=0.0)
    _pump(qapp, 0.4)
    assert splash_module.is_active() is False
    assert splash.isVisible() is False


def test_start_disabled_builds_nothing(splash_module):
    assert splash_module.start(enabled=False) is None
    assert splash_module.is_active() is False


# --------------------------------------------------------------- 引导流程工具函数
def test_parse_auto_quit_reads_and_cleans_args():
    from utils.startup_boot import _parse_auto_quit

    assert _parse_auto_quit(["--auto-quit", "5", "--flag"]) == (5, ["--flag"])
    assert _parse_auto_quit(["--auto-quit", "oops"]) == (0, [])
    assert _parse_auto_quit([]) == (0, None)
    assert _parse_auto_quit(["--other", "5"]) == (0, None)


def test_splash_can_be_disabled_by_env(monkeypatch):
    from utils.startup_boot import SPLASH_OFF_ENV, _splash_enabled

    monkeypatch.delenv(SPLASH_OFF_ENV, raising=False)
    assert _splash_enabled() is True
    monkeypatch.setenv(SPLASH_OFF_ENV, "1")
    assert _splash_enabled() is False


# --------------------------------------------------------------- 入口分流
def test_app_main_branch_hands_control_to_bootstrap(monkeypatch):
    """`python app.py` 时先跑引导流程，重型导入不在这条路径上。"""
    import utils.startup_boot as boot

    calls = []

    def fake_bootstrap_main():
        calls.append("bootstrap")
        return 7

    monkeypatch.setattr(boot, "bootstrap_main", fake_bootstrap_main)
    spec = importlib.util.spec_from_file_location("__main__", REPO_ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)

    with pytest.raises(SystemExit) as excinfo:
        spec.loader.exec_module(module)

    assert calls == ["bootstrap"]
    assert excinfo.value.code == 7
    assert "AppWindow" not in module.__dict__, "入口分支不该顺手把主界面模块全导进来"


# --------------------------------------------------------------- native 预加载顺序
def test_native_preload_runs_before_any_pyqt_import():
    """Qt6 一旦先加载，onnxruntime/torch 的 DLL 就 WinError 1114 起不来，所以顺序是硬约束。"""
    source = (REPO_ROOT / "utils" / "startup_boot.py").read_text(encoding="utf-8")
    body = source.split("def bootstrap_main(")[1]
    lines = body.splitlines()
    preload_at = next(i for i, line in enumerate(lines) if "preload_native_modules()" in line)
    pyqt_at = next(
        i for i, line in enumerate(lines)
        if line.strip().startswith(("from PyQt6", "import PyQt6"))
    )
    splash_at = next(i for i, line in enumerate(lines) if "import startup_splash" in line)
    assert preload_at < pyqt_at, "预加载必须排在第一个 PyQt6 导入之前"
    assert preload_at < splash_at, "startup_splash 本身就会导入 PyQt6，预加载必须在它之前"


def test_preload_native_modules_warms_onnxruntime_before_qt(monkeypatch):
    import utils.startup_boot as boot

    calls = []

    def fake_warm(name, skip_env_var=None):
        calls.append((name, skip_env_var))
        return True

    monkeypatch.setattr("utils.gui_entry.warm_up_optional_module", fake_warm)
    assert boot.preload_native_modules() == {"onnxruntime": True}
    assert calls == [("onnxruntime", boot.ONNXRUNTIME_SKIP_ENV)]


def test_preload_native_modules_honours_skip_env(monkeypatch):
    import utils.startup_boot as boot

    monkeypatch.setenv(boot.ONNXRUNTIME_SKIP_ENV, "1")
    assert boot.preload_native_modules() == {"onnxruntime": False}


def test_preload_native_modules_never_raises(monkeypatch):
    import utils.startup_boot as boot

    def boom(name, skip_env_var=None):
        raise RuntimeError("warm up exploded")

    monkeypatch.setattr("utils.gui_entry.warm_up_optional_module", boom)
    with pytest.raises(RuntimeError):
        # 只有 warm_up_optional_module 自己的契约是「吞异常」；换掉它之后异常照原样冒出来，
        # 说明这里没有额外包裹一层假成功。
        boot.preload_native_modules()
