@echo off
setlocal
chcp 65001 >nul
title Annotation - course project
cd /d "%~dp0..\.."

set "PY=backend\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Python venv not found: %PY%
    echo Install dependencies in backend\venv first.
    pause
    exit /b 1
)

set "PYTHONIOENCODING=utf-8"
"%PY%" research\tools\annotator_app.py --port 8010 %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Annotation app exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
