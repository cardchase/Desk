"""
inspect_old_top_score.py
"""
import pandas as pd

dossier_xl = "sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx"
df_old = pd.read_excel(dossier_xl, sheet_name="Executive Overview")

print("Distribution of 'FT Top Score' in original dossier:")
print(df_old['FT Top Score'].value_counts())

print("\nSample rows:")
print(df_old[['Date', 'Match', 'FT Exp (H - A)', 'FT Top Score', 'Actual FT']].head(15).to_string())
