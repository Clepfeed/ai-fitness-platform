@echo off
setlocal
chcp 65001 >nul
title AI Fitness launcher
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_site.ps1"
if errorlevel 1 (
    echo.
    pause
)
endlocal
