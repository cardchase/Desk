"""
BRAZIL SOCCER DATA NORMALIZATION & SPLITTING PIPELINE
======================================================
Normalizes competition names for Brazilian football, isolates Serie A + Serie B,
cleans dates/scores/odds, and generates leak-free chronological Train & Test slates.
"""

import os
import sys
import re
import json

# Configure Windows terminal encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import polars as pl
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_CSV = Path(__file__).resolve().parents[4] / "data" / "soccer_historical.csv"

def clean_competition_name(name: str) -> str:
    """Canonicalizes Brazilian league titles and strips sponsor/season artifacts."""
    c = str(name).strip()
    c = c.replace('Srie', 'Serie').replace('Série', 'Serie')
    c_lower = c.lower()
    if 'serie a' in c_lower:
        return 'Serie A'
    if 'serie b' in c_lower:
        return 'Serie B'
    if 'serie c' in c_lower:
        return 'Serie C'
    if 'serie d' in c_lower:
        return 'Serie D'
    # Strip year spans or standalone years
    c = re.sub(r'\s*\b(19|20)\d{2}[-/](19|20)?\d{2}\b', '', c)
    c = re.sub(r'\s*\b(19|20)\d{2}\b', '', c)
    c = re.sub(r'[\s\-/]+$', '', c)
    return c.strip()

def run_normalization():
    print("=" * 80)
    print("🇧🇷 NORMALIZING BRAZILIAN SOCCER DATASET (SERIE A + SERIE B)")
    print("=" * 80)
    
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Source historical CSV not found at: {RAW_CSV}")

    cols_to_load = [
        'Date', 'Time', 'Country', 'Competition', 'Season', 'HomeTeam', 'AwayTeam', 
        'Match_Status', 'URL', 'FT_HomeScore', 'FT_AwayScore', 'HT_HomeScore', 'HT_AwayScore',
        'FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds',
        'OU05_Over', 'OU05_Under', 'OU15_Over', 'OU15_Under', 'OU25_Over', 'OU25_Under',
        'OU35_Over', 'OU35_Under', 'OU45_Over', 'OU45_Under',
        'BTTS_Yes', 'BTTS_No', 'DNB_Home', 'DNB_Away',
        'DC_FT_1X', 'DC_FT_12', 'DC_FT_X2'
    ]

    print(f"Reading Brazil records from {RAW_CSV.name}...")
    df_raw = pl.read_csv(RAW_CSV, columns=cols_to_load, ignore_errors=True)
    df_br = df_raw.filter(pl.col('Country') == 'Brazil').to_pandas()
    print(f"Loaded {len(df_br):,} raw Brazilian match records.")

    # Apply canonical competition naming
    df_br['Canonical_Competition'] = df_br['Competition'].apply(clean_competition_name)

    # Filter strictly for Serie A and Serie B (Interconnected professional tiers)
    df_ab = df_br[df_br['Canonical_Competition'].isin(['Serie A', 'Serie B'])].copy()
    print(f"Filtered for Serie A + Serie B: {len(df_ab):,} matches.")

    # Clean and parse date
    df_ab['Date_Clean'] = pd.to_datetime(df_ab['Date'], format='mixed', dayfirst=True, errors='coerce')
    df_ab = df_ab.dropna(subset=['Date_Clean', 'HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore'])
    df_ab['FT_HomeScore'] = df_ab['FT_HomeScore'].astype(int)
    df_ab['FT_AwayScore'] = df_ab['FT_AwayScore'].astype(int)

    # Deduplicate matches chronologically
    df_ab = df_ab.sort_values(by=['Date_Clean', 'Time']).drop_duplicates(
        subset=['Date_Clean', 'HomeTeam', 'AwayTeam'], keep='last'
    )
    print(f"Verified distinct completed matches: {len(df_ab):,}")

    # Derive Ground Truth Outcome Variables
    df_ab['FT_TotalGoals'] = df_ab['FT_HomeScore'] + df_ab['FT_AwayScore']
    df_ab['Actual_1X2'] = df_ab.apply(
        lambda r: '1' if r['FT_HomeScore'] > r['FT_AwayScore'] else ('X' if r['FT_HomeScore'] == r['FT_AwayScore'] else '2'),
        axis=1
    )
    df_ab['Actual_OU05'] = df_ab['FT_TotalGoals'].apply(lambda g: 'Over' if g > 0.5 else 'Under')
    df_ab['Actual_OU15'] = df_ab['FT_TotalGoals'].apply(lambda g: 'Over' if g > 1.5 else 'Under')
    df_ab['Actual_OU25'] = df_ab['FT_TotalGoals'].apply(lambda g: 'Over' if g > 2.5 else 'Under')
    df_ab['Actual_OU35'] = df_ab['FT_TotalGoals'].apply(lambda g: 'Over' if g > 3.5 else 'Under')
    df_ab['Actual_OU45'] = df_ab['FT_TotalGoals'].apply(lambda g: 'Over' if g > 4.5 else 'Under')
    df_ab['Actual_BTTS'] = df_ab.apply(lambda r: 'Yes' if (r['FT_HomeScore'] > 0 and r['FT_AwayScore'] > 0) else 'No', axis=1)
    df_ab['Actual_DC_1X'] = df_ab['Actual_1X2'].isin(['1', 'X'])
    df_ab['Actual_DC_12'] = df_ab['Actual_1X2'].isin(['1', '2'])
    df_ab['Actual_DC_X2'] = df_ab['Actual_1X2'].isin(['X', '2'])
    df_ab['Actual_DNB'] = df_ab.apply(lambda r: '1' if r['Actual_1X2'] == '1' else ('2' if r['Actual_1X2'] == '2' else 'Push'), axis=1)

    # Save master cleaned Brazil dataset
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    master_out = DATA_DIR / "brazil_serie_a_b.csv"
    df_ab.to_csv(master_out, index=False, encoding='utf-8')
    print(f"✅ Saved clean master dataset to: {master_out}")

    # Establish Strict Chronological Walk-Forward Boundary
    latest_date = df_ab['Date_Clean'].max()
    cutoff_2m = latest_date - pd.DateOffset(months=2)
    print(f"\nChronological Split Configuration:")
    print(f"  * Total Span       : {df_ab['Date_Clean'].min().strftime('%Y-%m-%d')} to {latest_date.strftime('%Y-%m-%d')}")
    print(f"  * 2-Month Cutoff   : {cutoff_2m.strftime('%Y-%m-%d')}")

    train_slate = df_ab[df_ab['Date_Clean'] < cutoff_2m].copy()
    test_slate = df_ab[df_ab['Date_Clean'] >= cutoff_2m].copy()

    train_out = DATA_DIR / "train_slate.csv"
    test_out = DATA_DIR / "test_slate_2months.csv"
    train_slate.to_csv(train_out, index=False, encoding='utf-8')
    test_slate.to_csv(test_out, index=False, encoding='utf-8')
    print(f"  * Train Slate      : {len(train_slate):,} matches saved to {train_out.name}")
    print(f"  * Test Slate (OOS) : {len(test_slate):,} matches saved to {test_out.name} ({test_slate['Canonical_Competition'].value_counts().to_dict()})")

    # Generate MASKED Test Slate for simulation (mask all ground-truth score & outcome columns)
    masked_cols = [
        'FT_HomeScore', 'FT_AwayScore', 'HT_HomeScore', 'HT_AwayScore', 'FT_TotalGoals',
        'Actual_1X2', 'Actual_OU05', 'Actual_OU15', 'Actual_OU25', 'Actual_OU35', 'Actual_OU45',
        'Actual_BTTS', 'Actual_DC_1X', 'Actual_DC_12', 'Actual_DC_X2', 'Actual_DNB'
    ]
    test_masked = test_slate.copy()
    for col in masked_cols:
        test_masked[col] = None

    masked_out = DATA_DIR / "test_slate_masked.csv"
    test_masked.to_csv(masked_out, index=False, encoding='utf-8')
    print(f"  * Masked Test Slate: {len(test_masked):,} matches with masked scores saved to {masked_out.name}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_normalization()
