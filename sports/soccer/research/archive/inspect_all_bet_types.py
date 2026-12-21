"""
inspect_all_bet_types.py
"""
import pandas as pd
import re

dossier_xl = "sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx"
df = pd.read_excel(dossier_xl, sheet_name="Executive Overview")

all_bets = set()
for col in ['Option A (Sniper)', 'Option B (Balanced)', 'Option C (Maximizer)']:
    for val in df[col].dropna():
        if val != 'PASS':
            all_bets.add(val)

print(f"Found {len(all_bets)} distinct non-PASS bet strings:")
for b in sorted(list(all_bets))[:25]:
    print("  -", b)
