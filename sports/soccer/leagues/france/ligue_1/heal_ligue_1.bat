@echo off
setlocal
cd /d "%~dp0\..\..\..\.."

echo ===============================================================================
echo ⚽ FRANCE LIGUE 1: ODDS AUDIT, HEALING ^& CALIBRATION CONTROL CENTER
echo ===============================================================================
echo  [1] Quick Dataset Audit       - Inspect missing odds (Modern: Year >= 2020)
echo  [2] Full History Audit        - Inspect all historical matches (1998-2026)
echo  [3] Ingest Archive Data First - Hydrate 1,769 matches (25,350 cells) from archive
echo  [4] Heal Missing 1X2 Lines    - Recover matches with zero odds (All Years)
echo  [5] Check Landing Fallbacks   - Verify sub-pages for matches with 1X2 only (All Years)
echo  [6] Enrich Deeper Markets     - REHYDRATE ALL GAMES ^& ALL YEARS (1998-2026)
echo  [7] Enrich Modern Era Only    - Recover missing lines for Modern Era (Year >= 2020)
echo  [8] Merge Healed Patches      - Atomically flush central patches -^> master CSV
echo  [9] Full End-to-End Turnkey   - Ingest Archive -^> Scrape ALL YEARS -^> Merge -^> Rebuild
echo  [10] Rebuild Deliverables Only- Re-extract, feature cache ^& 6-sheet audit workbook
echo ===============================================================================
set /p choice="Select an action [1-10]: "

if "%choice%"=="1" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action audit
) else if "%choice%"=="2" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action audit-all
) else if "%choice%"=="3" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action ingest-archive
) else if "%choice%"=="4" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action missing-1x2 --all --workers 6
) else if "%choice%"=="5" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action fallback-only --all --workers 6
) else if "%choice%"=="6" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action deep --all --workers 6
) else if "%choice%"=="7" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action deep --min-year 2020 --workers 6
) else if "%choice%"=="8" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action merge
) else if "%choice%"=="9" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action turnkey --all --workers 6
) else if "%choice%"=="10" (
    .\.venv\Scripts\python.exe sports\soccer\leagues\france\ligue_1\scripts\heal_ligue_1_odds.py --action rebuild
) else (
    echo Invalid choice.
)

pause
