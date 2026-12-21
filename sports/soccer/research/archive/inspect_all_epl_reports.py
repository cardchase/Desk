"""
inspect_all_epl_reports.py
"""
import os
from pathlib import Path
import openpyxl

rep_dir = Path("sports/soccer/leagues/england/premier_league/reports")
print("Files in EPL reports directory:")
for f in sorted(rep_dir.glob("*")):
    print(f"  - {f.name} ({f.stat().st_size:,} bytes)")

# Let's inspect premier_league_full_300_matches_dossier.xlsx
dossier_xl = rep_dir / "premier_league_full_300_matches_dossier.xlsx"
if dossier_xl.exists():
    wb = openpyxl.load_workbook(dossier_xl, read_only=True)
    print("\nSheets in premier_league_full_300_matches_dossier.xlsx:")
    print(" ", wb.sheetnames)

# Inspect premier_league_matchweek_dossier.xlsx
mw_xl = rep_dir / "premier_league_matchweek_dossier.xlsx"
if mw_xl.exists():
    wb = openpyxl.load_workbook(mw_xl, read_only=True)
    print("\nSheets in premier_league_matchweek_dossier.xlsx:")
    print(" ", wb.sheetnames)
