"""
inspect_patch_healing_impact.py
"""
import pandas as pd
import numpy as np

patch_file = "sports/soccer/data/soccer_historical_healed_patches.csv"
clean_csv = "sports/soccer/leagues/europe/europa_league/data/europa_league_clean.csv"
test_csv = "sports/soccer/leagues/europe/europa_league/data/test_slate_300.csv"

df_p = pd.read_csv(patch_file, low_memory=False)
df_clean = pd.read_csv(clean_csv, low_memory=False)
df_test = pd.read_csv(test_csv, low_memory=False)

print("--- BEFORE HEALING MERGE (CLEAN DATASET) ---")
print(f"Total rows: {len(df_clean)}")
print(f"Null FT_HomeOdds: {df_clean['FT_HomeOdds'].isnull().sum()}")
print(f"Null OU25_Over:   {df_clean['OU25_Over'].isnull().sum()}")
print(f"Null BTTS_Yes:    {df_clean['BTTS_Yes'].isnull().sum()}")

# Inspect the 8 test slate matches missing OU25 in patches
missing_ou_urls = df_test[df_test['OU25_Over'].isnull()]['URL'].values
patches_for_missing_ou = df_p[df_p['URL'].isin(missing_ou_urls)]
print(f"\nPatches found for test slate missing OU25: {len(patches_for_missing_ou)}")
print(patches_for_missing_ou[['HomeTeam', 'AwayTeam', 'OU25_Over', 'OU25_Under', 'BTTS_Yes', 'BTTS_No']].to_string())

# Inspect the 4 test slate matches missing BTTS in patches
missing_btts_urls = df_test[df_test['BTTS_Yes'].isnull()]['URL'].values
patches_for_missing_btts = df_p[df_p['URL'].isin(missing_btts_urls)]
print(f"\nPatches found for test slate missing BTTS: {len(patches_for_missing_btts)}")
print(patches_for_missing_btts[['HomeTeam', 'AwayTeam', 'BTTS_Yes', 'BTTS_No', 'OU25_Over', 'OU25_Under']].to_string())
