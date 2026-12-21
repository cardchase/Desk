"""
simulate_patch_merge.py
"""
import pandas as pd
import numpy as np

patch_file = "sports/soccer/data/soccer_historical_healed_patches.csv"
clean_csv = "sports/soccer/leagues/europe/europa_league/data/europa_league_clean.csv"

df_p = pd.read_csv(patch_file, low_memory=False)
df_clean = pd.read_csv(clean_csv, low_memory=False)

print("Before merge null counts in clean dataset:")
cols_to_check = ['FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds', 'OU25_Over', 'OU25_Under', 'BTTS_Yes', 'BTTS_No', 'DC_FT_1X', 'DC_FT_X2']
for c in cols_to_check:
    print(f"  {c}: {df_clean[c].isnull().sum()}")

# Perform update on URL
patch_dict = df_p.set_index('URL')

# Update columns where clean is null and patch has values
df_updated = df_clean.copy()
df_updated = df_updated.set_index('URL')

cols_in_common = [c for c in df_p.columns if c in df_clean.columns and c != 'URL']

healed_counts = {}
for col in cols_in_common:
    before_null = df_updated[col].isnull().sum()
    # combine_first fills nulls in df_updated with values from patch_dict
    df_updated[col] = df_updated[col].combine_first(patch_dict[col])
    after_null = df_updated[col].isnull().sum()
    healed = before_null - after_null
    if healed > 0:
        healed_counts[col] = healed

df_updated = df_updated.reset_index()

print("\nAfter merge null counts in clean dataset:")
for c in cols_to_check:
    print(f"  {c}: {df_updated[c].isnull().sum()}")

print("\nTotal fields healed by column:")
for k, v in healed_counts.items():
    print(f"  - {k}: {v:,} values healed")
