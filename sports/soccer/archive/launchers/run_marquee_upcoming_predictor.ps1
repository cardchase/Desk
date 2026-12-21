$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location "$ScriptDir\..\.."

Write-Host "===============================================================================" -ForegroundColor Cyan
Write-Host "🏆 RUNNING MARQUEE UPCOMING MATCHWEEK PREDICTOR (EPL, BUNDESLIGA, LIGUE 1)" -ForegroundColor Yellow
Write-Host "===============================================================================" -ForegroundColor Cyan

& ".\.venv\Scripts\python.exe" "sports\soccer\scripts\predict_marquee_upcoming_master.py" $args

Write-Host "`n✅ Execution Complete. Output dossier saved to sports\soccer\reports\" -ForegroundColor Green
