"""马赛克打码工具的启动入口。

用法：
    .venv\\Scripts\\python.exe tools\\mosaic_studio.py [图片路径]
    .venv\\Scripts\\pythonw.exe tools\\mosaic_studio.py [图片路径]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 重要：在本机环境里必须先加载 onnxruntime 再加载 PyQt6，
# 否则可能出现 "DLL load failed while importing onnxruntime_pybind11_state"。
try:
    import onnxruntime as _onnxruntime  # noqa: F401
    import cv2 as _cv2  # noqa: F401
except Exception:
    # 依赖缺失时让 ui/detector 给出可读的错误，不在这里静默退出。
    pass

from mosaic_studio.ui import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
