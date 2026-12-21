"""
test_epl_score_modes.py
"""
import pandas as pd
import numpy as np

# Load the quad synthesis breakdown for EPL
epl_break = "sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv"
df_b = pd.read_csv(epl_break)

print(f"Loaded {len(df_b)} matches from EPL breakdown.")
print("Columns in breakdown:", list(df_b.columns))

# Let's inspect what Top_Score was in the old dossier
dossier_xl = "sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx"
df_old = pd.read_excel(dossier_xl, sheet_name="Executive Overview")
print("\nOld Dossier Top_Score distribution:")
if 'Most Likely Score' in df_old.columns:
    print(df_old['Most Likely Score'].value_counts())
elif 'Top Score' in df_old.columns:
    print(df_old['Top Score'].value_counts())
else:
    print("Columns in old dossier:", list(df_old.columns))
