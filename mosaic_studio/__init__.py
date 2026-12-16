"""马赛克打码工具（Windows 桌面小工具）。

模块拆分：
    core      图像加载、像素化渲染、撤销栈、原子保存与自动备份
    detector  NudeNet 320n 本地自动识别（ONNX）
    ui        PyQt6 界面
"""

__all__ = ["__version__"]
__version__ = "1.0.0"
