@echo off
cd /d "%~dp0"
set TEMP=%~dp0.tmp
set TMP=%~dp0.tmp
set TORCH_HOME=%~dp0.torch
".venv\Scripts\python.exe" demo.py
if errorlevel 1 (
  echo.
  echo Mood Transfer could not start. Review the error above.
  pause
  exit /b 1
)
