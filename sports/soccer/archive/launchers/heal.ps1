# Soccer Odds Healing & Audit Interactive Launcher
$RootDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RootDir

$PythonExe = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Clear-Host
Write-Host "===============================================================================" -ForegroundColor Cyan
Write-Host "⚽ SOCCER ODDS AUDIT & HEALING CONTROL CENTER" -ForegroundColor Yellow
Write-Host "===============================================================================" -ForegroundColor Cyan
Write-Host " [1] Quick Dataset Audit       - Inspect missing/fallback odds (Year >= 2020)"
Write-Host " [2] Full History Audit        - Inspect all historical matches (1998-2026)"
Write-Host " [3] Heal Missing 1X2 Lines    - Recover matches with zero odds"
Write-Host " [4] Check Landing Fallbacks   - Verify sub-pages for matches with 1X2 only"
Write-Host " [5] Enrich Deeper Markets     - Recover missing Over/Under & BTTS lines"
Write-Host " [6] Merge Healed Patches      - Apply recovered patches to master CSV"
Write-Host " [7] View Cheatsheet           - Open ODDS_HEALING_CHEATSHEET.md"
Write-Host "===============================================================================" -ForegroundColor Cyan

$choice = Read-Host "Select an action [1-7]"

switch ($choice) {
    "1" { & $PythonExe sports\soccer\scripts\rescrape_missing_odds.py --audit }
    "2" { & $PythonExe sports\soccer\scripts\rescrape_missing_odds.py --audit --all }
    "3" { & $PythonExe sports\soccer\scripts\rescrape_missing_odds.py --mode missing-1x2 --min-year 2020 --workers 8 }
    "4" { & $PythonExe sports\soccer\scripts\rescrape_missing_odds.py --fallback-only --min-year 2020 --workers 8 }
    "5" { & $PythonExe sports\soccer\scripts\rescrape_missing_odds.py --deep --min-year 2022 --workers 8 }
    "6" { & $PythonExe sports\soccer\scripts\rescrape_missing_odds.py --merge }
    "7" { Get-Content sports\soccer\ODDS_HEALING_CHEATSHEET.md }
    Default { Write-Host "Invalid option selected." -ForegroundColor Red }
}

