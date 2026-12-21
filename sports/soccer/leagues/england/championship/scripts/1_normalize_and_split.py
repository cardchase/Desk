"""
ENGLAND CHAMPIONSHIP NORMALIZATION & SPLITTING PIPELINE
======================================================
Prepares the Championship master dataset, derives ground-truth target variables,
and strictly partitions into chronological Train (8,523 matches) and Out-of-Sample Test (latest 300 matches).
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_HEALED_CSV = DATA_DIR / "championship_healed_master.csv"
if not RAW_HEALED_CSV.exists():
    RAW_HEALED_CSV = BASE_DIR / "championship_healed_master.csv"

def run_normalization():
    print("=" * 80)
    print("🏴󠁧󠁢󠁥󠁮󠁧󠁿 NORMALIZING ENGLAND CHAMPIONSHIP DATASET")
    print("=" * 80)

    if not RAW_HEALED_CSV.exists():
        raise FileNotFoundError(f"Source CSV not found: {RAW_HEALED_CSV}")

    df = pd.read_csv(RAW_HEALED_CSV, low_memory=False)
    print(f"Loaded {len(df):,} raw records from {RAW_HEALED_CSV.name}")

    # Parse and validate dates
    df['Date_Clean'] = pd.to_datetime(df['Date'], format='%d %b %Y', errors='coerce')
    df = df.dropna(subset=['Date_Clean', 'HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore'])
    df['FT_HomeScore'] = df['FT_HomeScore'].astype(int)
    df['FT_AwayScore'] = df['FT_AwayScore'].astype(int)

    # Chronological sort
    df['Time_Str'] = df['Time'].fillna('00:00').astype(str)
    df = df.sort_values(by=['Date_Clean', 'Time_Str']).reset_index(drop=True)
    print(f"Verified {len(df):,} completed matches spanning {df['Date_Clean'].min().strftime('%Y-%m-%d')} to {df['Date_Clean'].max().strftime('%Y-%m-%d')}")

    # Derive Ground Truth Targets
    df['FT_TotalGoals'] = df['FT_HomeScore'] + df['FT_AwayScore']
    df['Actual_1X2'] = np.where(
        df['FT_HomeScore'] > df['FT_AwayScore'], '1',
        np.where(df['FT_HomeScore'] == df['FT_AwayScore'], 'X', '2')
    )
    df['Actual_OU05'] = np.where(df['FT_TotalGoals'] > 0.5, 'Over', 'Under')
    df['Actual_OU15'] = np.where(df['FT_TotalGoals'] > 1.5, 'Over', 'Under')
    df['Actual_OU25'] = np.where(df['FT_TotalGoals'] > 2.5, 'Over', 'Under')
    df['Actual_OU35'] = np.where(df['FT_TotalGoals'] > 3.5, 'Over', 'Under')
    df['Actual_OU45'] = np.where(df['FT_TotalGoals'] > 4.5, 'Over', 'Under')
    df['Actual_BTTS'] = np.where((df['FT_HomeScore'] > 0) & (df['FT_AwayScore'] > 0), 'Yes', 'No')
    df['Actual_DC_1X'] = df['Actual_1X2'].isin(['1', 'X'])
    df['Actual_DC_12'] = df['Actual_1X2'].isin(['1', '2'])
    df['Actual_DC_X2'] = df['Actual_1X2'].isin(['X', '2'])
    df['Actual_DNB'] = np.where(df['Actual_1X2'] == '1', '1', np.where(df['Actual_1X2'] == '2', '2', 'Push'))

    # Save clean master
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean_out = DATA_DIR / "championship_clean.csv"
    df.to_csv(clean_out, index=False)
    print(f"✅ Saved clean master to: {clean_out.name}")

    # Partition into Train and Test (Latest 300 matches as out-of-sample forward test set)
    TEST_SIZE = 300
    train_slate = df.iloc[:-TEST_SIZE].copy()
    test_slate = df.iloc[-TEST_SIZE:].copy()

    train_out = DATA_DIR / "train_slate.csv"
    test_out = DATA_DIR / "test_slate_300.csv"
    train_slate.to_csv(train_out, index=False)
    test_slate.to_csv(test_out, index=False)

    print(f"\nChronological Split Configuration:")
    print(f"  * Training Slate   : {len(train_slate):,} matches ({train_slate['Date_Clean'].min().strftime('%Y-%m-%d')} to {train_slate['Date_Clean'].max().strftime('%Y-%m-%d')})")
    print(f"  * Test Slate (OOS) : {len(test_slate):,} matches ({test_slate['Date_Clean'].min().strftime('%Y-%m-%d')} to {test_slate['Date_Clean'].max().strftime('%Y-%m-%d')})")

    # Generate MASKED Test Slate (simulating blind future matches)
    masked_cols = [
        'FT_HomeScore', 'FT_AwayScore', 'HT_HomeScore', 'HT_AwayScore', 'SH_HomeScore', 'SH_AwayScore',
        'FT_TotalGoals', 'Actual_1X2', 'Actual_OU05', 'Actual_OU15', 'Actual_OU25', 'Actual_OU35', 'Actual_OU45',
        'Actual_BTTS', 'Actual_DC_1X', 'Actual_DC_12', 'Actual_DC_X2', 'Actual_DNB', 'Match_Winner_Final'
    ]
    test_masked = test_slate.copy()
    for col in masked_cols:
        if col in test_masked.columns:
            test_masked[col] = None

    masked_out = DATA_DIR / "test_slate_masked.csv"
    test_masked.to_csv(masked_out, index=False)
    print(f"  * Masked Test Slate: {len(test_masked):,} matches with ground truth masked saved to {masked_out.name}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_normalization()

