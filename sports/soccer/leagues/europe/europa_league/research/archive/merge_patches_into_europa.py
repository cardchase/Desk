"""
merge_patches_into_europa.py
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("sports/soccer/leagues/europe/europa_league/data")
clean_csv = DATA_DIR / "europa_league_clean.csv"
patch_csv = Path("sports/soccer/data/soccer_historical_healed_patches.csv")

df_clean = pd.read_csv(clean_csv, low_memory=False)
df_patch = pd.read_csv(patch_csv, low_memory=False)

print(f"Clean rows: {len(df_clean):,}")
print(f"Patch rows: {len(df_patch):,}")

# Filter patches to those matching clean URLs
patch_sub = df_patch[df_patch['URL'].isin(df_clean['URL'])].copy()
print(f"Matching patch URLs: {len(patch_sub):,}")

# Index by URL
clean_idx = df_clean.set_index('URL')
patch_idx = patch_sub.set_index('URL')

cols_to_heal = [c for c in patch_idx.columns if c in clean_idx.columns]

healed_stats = {}
for col in cols_to_heal:
    b_null = clean_idx[col].isnull().sum()
    clean_idx[col] = clean_idx[col].combine_first(patch_idx[col])
    a_null = clean_idx[col].isnull().sum()
    diff = b_null - a_null
    if diff > 0:
        healed_stats[col] = diff

# Ensure Double Chance is synthesized where 1X2 is present
mask_heal_1x = clean_idx['DC_FT_1X'].isnull() & clean_idx['FT_HomeOdds'].notnull() & clean_idx['FT_DrawOdds'].notnull()
mask_heal_x2 = clean_idx['DC_FT_X2'].isnull() & clean_idx['FT_AwayOdds'].notnull() & clean_idx['FT_DrawOdds'].notnull()
mask_heal_12 = clean_idx['DC_FT_12'].isnull() & clean_idx['FT_HomeOdds'].notnull() & clean_idx['FT_AwayOdds'].notnull()

clean_idx.loc[mask_heal_1x, 'DC_FT_1X'] = np.round(1.0 / (1.0 / clean_idx.loc[mask_heal_1x, 'FT_HomeOdds'] + 1.0 / clean_idx.loc[mask_heal_1x, 'FT_DrawOdds']), 2)
clean_idx.loc[mask_heal_x2, 'DC_FT_X2'] = np.round(1.0 / (1.0 / clean_idx.loc[mask_heal_x2, 'FT_AwayOdds'] + 1.0 / clean_idx.loc[mask_heal_x2, 'FT_DrawOdds']), 2)
clean_idx.loc[mask_heal_12, 'DC_FT_12'] = np.round(1.0 / (1.0 / clean_idx.loc[mask_heal_12, 'FT_HomeOdds'] + 1.0 / clean_idx.loc[mask_heal_12, 'FT_AwayOdds']), 2)

df_healed = clean_idx.reset_index()

# Re-save clean master
df_healed.to_csv(clean_csv, index=False)
print("Saved healed clean master to", clean_csv)

# Re-partition completed matches
df_comp = df_healed[df_healed['FT_HomeScore'].notnull() & df_healed['FT_AwayScore'].notnull()].copy()
df_comp['HG'] = df_comp['FT_HomeScore'].astype(int)
df_comp['AG'] = df_comp['FT_AwayScore'].astype(int)

df_comp['Date_Clean'] = pd.to_datetime(df_comp['Date'], format='%d %b %Y', errors='coerce')
if df_comp['Date_Clean'].isnull().sum() > 0:
    df_comp['Date_Clean'] = df_comp['Date_Clean'].fillna(pd.to_datetime(df_comp['Date'], errors='coerce'))

df_comp = df_comp.sort_values(['Date_Clean', 'Time']).reset_index(drop=True)

test_300 = df_comp.tail(300).copy().reset_index(drop=True)
train_slate = df_comp.iloc[:-300].copy().reset_index(drop=True)

test_path = DATA_DIR / "test_slate_300.csv"
train_path = DATA_DIR / "train_slate.csv"

test_300.to_csv(test_path, index=False)
train_slate.to_csv(train_path, index=False)

print(f"Re-partitioned and saved: {test_path} (300 matches) and {train_path} ({len(train_slate)} matches)")
print("\nHealed Fields Summary:")
for k, v in healed_stats.items():
    print(f"  - {k}: {v} values healed")
