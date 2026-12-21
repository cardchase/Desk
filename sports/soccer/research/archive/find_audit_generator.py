"""
find_audit_generator.py
"""
import os
from pathlib import Path

root = Path("sports/soccer")
found = []
for p in root.rglob("*.py"):
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "premier_league_season_audit_300_matches.xlsx" in txt:
            found.append(p)
    except Exception:
        pass

print("Found in scripts:")
for f in found:
    print("  -", f)
