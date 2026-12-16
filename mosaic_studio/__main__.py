"""支持 ``python -m mosaic_studio`` 启动。"""

from __future__ import annotations

try:
    # 先于 PyQt6 预加载 onnxruntime，规避本机 Qt → onnxruntime 的 DLL 初始化问题。
    import onnxruntime as _onnxruntime  # noqa: F401
except Exception:
    pass

from .ui import main

if __name__ == "__main__":
    raise SystemExit(main())
