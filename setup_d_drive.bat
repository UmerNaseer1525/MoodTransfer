@echo off
cd /d "%~dp0"
set TEMP=%~dp0.tmp
set TMP=%~dp0.tmp
set PIP_CACHE_DIR=%~dp0.pip-cache
set PIP_NO_CACHE_DIR=1
set TORCH_HOME=%~dp0.torch
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
)
".venv\Scripts\python.exe" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision
".venv\Scripts\python.exe" -m pip install --no-cache-dir pillow numpy reportlab
echo.
echo Installed into %~dp0.venv
echo VGG weights, when downloaded, go to %~dp0.torch
pause
