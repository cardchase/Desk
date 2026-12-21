@echo off
title Soccer Latest-Matches & Daily Rolling Sync Control Center
chcp 65001 >nul
cd /d "%~dp0..\.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" sports\soccer\scripts\sync_latest_soccer_historical.py --menu %*
) else (
    python sports\soccer\scripts\sync_latest_soccer_historical.py --menu %*
)
pause
