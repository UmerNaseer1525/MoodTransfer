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
".venv\Scripts\python.exe" -m pip install --no-cache-dir --timeout 120 --retries 10 torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
  echo PyTorch installation failed.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --no-cache-dir --timeout 120 --retries 10 pillow numpy reportlab
if errorlevel 1 (
  echo Dependency installation failed.
  pause
  exit /b 1
)
echo.
echo Installed into %~dp0.venv
echo VGG weights, when downloaded, go to %~dp0.torch
pause
