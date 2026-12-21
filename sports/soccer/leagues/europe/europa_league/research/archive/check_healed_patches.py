"""
check_healed_patches.py
"""
import os
import pandas as pd

patch_file = "sports/soccer/data/soccer_historical_healed_patches.csv"
if os.path.exists(patch_file):
    df_p = pd.read_csv(patch_file, low_memory=False)
    print(f"Patches file exists with {len(df_p)} rows!")
    print("Columns:", list(df_p.columns))
    # Check if any europa league matches in patches
    if 'Competition' in df_p.columns:
        uel_patches = df_p[df_p['Competition'].str.lower().str.contains('europa', na=False)]
        print(f"Europa League patches in file: {len(uel_patches)}")
else:
    print(f"Patches file does not exist at {patch_file}")
