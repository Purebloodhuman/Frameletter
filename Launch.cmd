@echo off
setlocal
cd /d "%~dp0"
set "STUDIO_PYTHON=python"
if exist ".runtime\python-path.txt" set /p STUDIO_PYTHON=<".runtime\python-path.txt"
if exist ".venv\Scripts\python.exe" set "STUDIO_PYTHON=.venv\Scripts\python.exe"
"%STUDIO_PYTHON%" app.py
if errorlevel 1 pause

