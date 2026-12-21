# France Ligue 1 Odds Healing Runner
$rootDir = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
Set-Location $rootDir

Write-Host "===============================================================================" -ForegroundColor Cyan
Write-Host "⚽ FRANCE LIGUE 1: ODDS AUDIT, HEALING & CALIBRATION CONTROL CENTER" -ForegroundColor Yellow
Write-Host "===============================================================================" -ForegroundColor Cyan
Write-Host " [1] 📊 Quick Dataset Audit       - Inspect missing odds (Modern: Year >= 2020)" -ForegroundColor Green
Write-Host " [2] 🌐 Full History Audit        - Inspect all historical matches (1998-2026)" -ForegroundColor White
Write-Host " [3] 📦 Ingest Archive Data First - Hydrate 1,769 matches (25,350 cells) from archive" -ForegroundColor Cyan
Write-Host " [4] 🎯 Heal Missing 1X2 Lines    - Recover matches with zero odds (All Years)" -ForegroundColor White
Write-Host " [5] ⚠️  Check Landing Fallbacks   - Verify sub-pages for matches with 1X2 only (All Years)" -ForegroundColor White
Write-Host " [6] 🚀 Enrich Deeper Markets     - REHYDRATE ALL GAMES & ALL YEARS (1998-2026)" -ForegroundColor Yellow
Write-Host " [7] ⚡ Enrich Modern Era Only     - Recover missing lines for Modern Era (Year >= 2020)" -ForegroundColor White
Write-Host " [8] 💾 Merge Healed Patches      - Atomically flush central patches -> master CSV" -ForegroundColor Green
Write-Host " [9] 🌟 Full End-to-End Turnkey   - Ingest Archive -> Scrape ALL YEARS -> Merge -> Rebuild" -ForegroundColor Magenta
Write-Host " [10] 🔄 Rebuild Deliverables Only - Re-extract, feature cache & 6-sheet audit workbook" -ForegroundColor White
Write-Host "===============================================================================" -ForegroundColor Cyan

$choice = Read-Host "Select an action [1-10]"

switch ($choice) {
    "1" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action audit }
    "2" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action audit-all }
    "3" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action ingest-archive }
    "4" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action missing-1x2 --all --workers 6 }
    "5" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action fallback-only --all --workers 6 }
    "6" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action deep --all --workers 6 }
    "7" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action deep --min-year 2020 --workers 6 }
    "8" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action merge }
    "9" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action turnkey --all --workers 6 }
    "10" { & .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action rebuild }
    Default { Write-Host "Invalid choice." -ForegroundColor Red }
}
