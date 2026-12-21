"""
inspect_script_paths.py
========================================================================================
Audits marquee scripts and scraper utilities for file path dependencies.
========================================================================================
"""

import os
import re
from pathlib import Path

WORKSPACE_ROOT = Path("d:/Project/Desk")
SCRIPTS_DIR = WORKSPACE_ROOT / "sports/soccer/scripts"

scripts = [
    "audit_marquee_yesterday_slate.py",
    "harvest_marquee_yesterday_slate.py",
    "build_marquee_yesterday_excel.py",
    "scrape_yesterday_slate.py",
    "evaluate_blind_slate.py",
    "build_marquee_upcoming_excel.py",
    "predict_marquee_upcoming_master.py",
    "heal_all_european_competitions.py",
    "rescrape_missing_odds.py",
    "productionize_all_leagues.py",
    "update_all_leagues_ipfp_and_gates.py",
    "soccer_upcoming.py",
    "soccer_historical.py"
]

pattern = re.compile(r'["\']([^"\']+\.(?:csv|json|xlsx|html|npz|joblib))["\']')

for s in scripts:
    sp = SCRIPTS_DIR / s
    if not sp.exists():
        continue
    with open(sp, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    matches = set(pattern.findall(text))
    print(f"=== {s} ===")
    for m in sorted(matches):
        if not m.startswith("http") and not "*" in m and not "{" in m:
            # Check existence
            candidates = [
                WORKSPACE_ROOT / m,
                WORKSPACE_ROOT / "sports/soccer" / m,
                WORKSPACE_ROOT / "sports/soccer/data" / m,
                WORKSPACE_ROOT / "sports/soccer/reports" / m,
                WORKSPACE_ROOT / "sports/soccer/research" / m,
                WORKSPACE_ROOT / "sports/soccer/data/archive" / Path(m).name,
                WORKSPACE_ROOT / "sports/soccer/reports/archive" / Path(m).name,
                WORKSPACE_ROOT / "sports/soccer/research/archive" / Path(m).name,
            ]
            exists_active = any(c.exists() and "archive" not in c.parts for c in candidates)
            exists_archive = any(c.exists() and "archive" in c.parts for c in candidates)
            
            status = "EXISTS_ACTIVE" if exists_active else ("IN_ARCHIVE" if exists_archive else "MISSING")
            print(f"  {m:50s} -> {status}")
