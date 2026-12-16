@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "tools\mosaic_studio.py" %*
    exit /b 0
)

where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw "tools\mosaic_studio.py" %*
    exit /b 0
)

echo 未找到 Python 环境（.venv\Scripts\pythonw.exe 或 pythonw）。
echo 请先在项目根目录安装 requirements.txt 中的依赖。
pause
exit /b 1
