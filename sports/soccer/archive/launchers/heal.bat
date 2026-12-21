@echo off
setlocal
cd /d "%~dp0\..\.."

echo ===============================================================================
echo ⚽ SOCCER ODDS AUDIT ^& HEALING CONTROL CENTER
echo ===============================================================================
echo  [1] Quick Dataset Audit       - Inspect missing/fallback odds (Year >= 2020)
echo  [2] Full History Audit        - Inspect all historical matches (1998-2026)
echo  [3] Heal Missing 1X2 Lines    - Recover matches with zero odds
echo  [4] Check Landing Fallbacks   - Verify sub-pages for matches with 1X2 only
echo  [5] Enrich Deeper Markets     - Recover missing Over/Under ^& BTTS lines
echo  [6] Merge Healed Patches      - Apply recovered patches to master CSV
echo  [7] View Command Cheatsheet   - Open 03_ODDS_HEALING_CHEATSHEET.md
echo ===============================================================================
set /p choice="Select an action [1-7]: "

if "%choice%"=="1" (
    .\.venv\Scripts\python.exe sports\soccer\scripts\rescrape_missing_odds.py --audit
) else if "%choice%"=="2" (
    .\.venv\Scripts\python.exe sports\soccer\scripts\rescrape_missing_odds.py --audit --all
) else if "%choice%"=="3" (
    .\.venv\Scripts\python.exe sports\soccer\scripts\rescrape_missing_odds.py --mode missing-1x2 --min-year 2020 --workers 8
) else if "%choice%"=="4" (
    .\.venv\Scripts\python.exe sports\soccer\scripts\rescrape_missing_odds.py --fallback-only --min-year 2020 --workers 8
) else if "%choice%"=="5" (
    .\.venv\Scripts\python.exe sports\soccer\scripts\rescrape_missing_odds.py --deep --min-year 2022 --workers 8
) else if "%choice%"=="6" (
    .\.venv\Scripts\python.exe sports\soccer\scripts\rescrape_missing_odds.py --merge
) else if "%choice%"=="7" (
    type sports\soccer\03_ODDS_HEALING_CHEATSHEET.md
) else (
    echo Invalid choice.
)

pause

