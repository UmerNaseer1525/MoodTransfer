@echo off
cd /d "%~dp0"
set TEMP=%~dp0.tmp
set TMP=%~dp0.tmp
set TORCH_HOME=%~dp0.torch
".venv\Scripts\python.exe" train.py %*
