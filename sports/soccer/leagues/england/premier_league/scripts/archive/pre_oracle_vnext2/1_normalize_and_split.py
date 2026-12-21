"""
ENGLAND PREMIER LEAGUE NORMALIZATION & SPLITTING PIPELINE
=========================================================
Loads the 100% verified premier_league_clean.csv (5,282 matches),
ensures all ground-truth target columns are derived, and partitions
strictly chronologically into:
- train_slate.csv (first 4,982 matches: 2012-11-29 to 2025-12-29)
- test_slate_300.csv (latest 300 matches: 2025-12-31 to 2026-11-09)
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CLEAN_CSV = DATA_DIR / "premier_league_clean.csv"

def run_split():
    print("=" * 80)
    print("🏴󠁧󠁢󠁥󠁮󠁧󠁿 ENGLAND PREMIER LEAGUE CHRONOLOGICAL SPLIT PIPELINE")
    print("=" * 80)

    if not CLEAN_CSV.exists():
        raise FileNotFoundError(f"Source clean CSV not found: {CLEAN_CSV}")

    df = pd.read_csv(CLEAN_CSV, low_memory=False)
    print(f"Loaded {len(df):,} verified records from {CLEAN_CSV.name}")

    # Ensure Date_Clean is parsed
    if 'Date_Clean' not in df.columns or df['Date_Clean'].isna().any():
        df['Date_Clean'] = pd.to_datetime(df['Date'], format='%d %b %Y', errors='coerce').dt.strftime('%Y-%m-%d')
    
    if 'Time_Str' not in df.columns:
        df['Time_Str'] = df['Time'].fillna('15:00').astype(str)

    # Sort strictly chronologically
    df = df.sort_values(by=['Date_Clean', 'Time_Str']).reset_index(drop=True)
    print(f"Verified {len(df):,} completed matches spanning {df['Date_Clean'].min()} to {df['Date_Clean'].max()}")

    # Ensure all target market indicators exist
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
    df['Actual_OU55'] = np.where(df['FT_TotalGoals'] > 5.5, 'Over', 'Under')
    df['Actual_BTTS'] = np.where((df['FT_HomeScore'] > 0) & (df['FT_AwayScore'] > 0), 'Yes', 'No')
    df['Actual_DC_1X'] = df['Actual_1X2'].isin(['1', 'X'])
    df['Actual_DC_12'] = df['Actual_1X2'].isin(['1', '2'])
    df['Actual_DC_X2'] = df['Actual_1X2'].isin(['X', '2'])
    df['Actual_DNB'] = np.where(df['Actual_1X2'] == '1', '1', np.where(df['Actual_1X2'] == '2', '2', 'Push'))

    # Re-save premier_league_clean.csv with full targets
    df.to_csv(CLEAN_CSV, index=False)
    print(f"Clean master updated with all market targets: {CLEAN_CSV} ({len(df):,} rows, {len(df.columns)} cols)")

    # Chronological Split: Latest 300 matches for Out-of-Sample Test
    test_size = 300
    if len(df) <= test_size:
        raise ValueError(f"Dataset has {len(df)} rows, cannot split {test_size} test matches.")

    train_df = df.iloc[:-test_size].copy().reset_index(drop=True)
    test_df = df.iloc[-test_size:].copy().reset_index(drop=True)

    train_out = DATA_DIR / "train_slate.csv"
    test_out = DATA_DIR / "test_slate_300.csv"
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)

    print("\n" + "=" * 80)
    print("SPLIT SUMMARY:")
    print("=" * 80)
    print(f"Train Slate : {len(train_df):,} matches")
    print(f"  Date range: {train_df['Date_Clean'].min()} ({train_df.iloc[0]['Date']}) to {train_df['Date_Clean'].max()} ({train_df.iloc[-1]['Date']})")
    print(f"  Seasons   : {dict(train_df['Season'].value_counts().sort_index())}")
    print(f"  Output    : {train_out}")

    print(f"\nTest Slate  : {len(test_df):,} matches")
    print(f"  Date range: {test_df['Date_Clean'].min()} ({test_df.iloc[0]['Date']}) to {test_df['Date_Clean'].max()} ({test_df.iloc[-1]['Date']})")
    print(f"  Seasons   : {dict(test_df['Season'].value_counts().sort_index())}")
    print(f"  Output    : {test_out}")

    # Integrity verification
    assert len(train_df) + len(test_df) == len(df), "Row count mismatch!"
    assert train_df['Date_Clean'].max() <= test_df['Date_Clean'].min(), "Temporal leakage detected!"
    print("\n✅ Verification Passed: Zero temporal leakage, clean chronological boundary.")

if __name__ == '__main__':
    run_split()
