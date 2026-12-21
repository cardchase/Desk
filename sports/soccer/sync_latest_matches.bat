@echo off
title Soccer Latest-Matches - Daily Rolling Sync Control Center
chcp 65001 >nul
set "ROOT=%~dp0"
if exist "%~dp0sports\soccer\scripts\sync_latest_soccer_historical.py" set "ROOT=%~dp0"
if exist "%~dp0scripts\sync_latest_soccer_historical.py" set "ROOT=%~dp0..\.."
if exist "%~dp0sync_latest_soccer_historical.py" set "ROOT=%~dp0..\..\.."
cd /d "%ROOT%"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" sports\soccer\scripts\sync_latest_soccer_historical.py --menu %*
) else (
    python sports\soccer\scripts\sync_latest_soccer_historical.py --menu %*
)
pause
