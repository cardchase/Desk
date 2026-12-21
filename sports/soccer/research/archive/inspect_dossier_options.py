"""
inspect_dossier_options.py
"""
import pandas as pd

dossier_xl = "sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx"
df = pd.read_excel(dossier_xl, sheet_name="Executive Overview")

print(df[['Idx', 'Date', 'Match', 'FT Exp (H - A)', 'Actual FT', 'HT Exp (H - A)', 'Actual HT', 'Option A (Sniper)', 'Option B (Balanced)', 'Option C (Maximizer)']].head(10).to_string())
