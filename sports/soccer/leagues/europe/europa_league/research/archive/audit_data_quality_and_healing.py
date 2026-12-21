"""
audit_data_quality_and_healing.py
========================================================================================
Comprehensive Stage -1 & Stage 0 Data Quality, Missingness & Odds Healing Audit
for UEFA Europa League.
========================================================================================
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

LEAGUE_DIR = Path("sports/soccer/leagues/europe/europa_league")
DATA_DIR = LEAGUE_DIR / "data"

raw_csv = DATA_DIR / "europa_league_raw.csv"
clean_csv = DATA_DIR / "europa_league_clean.csv"
train_csv = DATA_DIR / "train_slate.csv"
test_csv = DATA_DIR / "test_slate_300.csv"
hist_csv = Path("sports/soccer/data/soccer_historical.csv")
state_json = Path("sports/soccer/data/soccer_historical_state.json")

print("=" * 105)
print("🔍 STAGE -1 & 0: UEFA EUROPA LEAGUE DATA QUALITY, NULLS & HEALING AUDIT")
print("=" * 105)

df_raw = pd.read_csv(raw_csv, low_memory=False)
df_clean = pd.read_csv(clean_csv, low_memory=False)
df_test = pd.read_csv(test_csv, low_memory=False)
df_train = pd.read_csv(train_csv, low_memory=False)

print(f"\n1. DATASET VOLUMES & SHAPES:")
print(f"   - Raw Scraped Dataset:   {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")
print(f"   - Clean Master Dataset:  {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")
print(f"   - Train Slate (History): {df_train.shape[0]:,} rows × {df_train.shape[1]} columns")
print(f"   - Test Slate (OOS 300):  {df_test.shape[0]:,} rows × {df_test.shape[1]} columns")

# Inspect soccer_historical_state.json
print("\n" + "=" * 105)
print("2. HISTORICAL STATE & SCRAPE STATUS IN soccer_historical_state.json")
print("=" * 105)
if state_json.exists():
    with open(state_json, 'r', encoding='utf-8') as f:
        state_data = json.load(f)
    uel_entries = {k: v for k, v in state_data.items() if 'europa' in k.lower()}
    print(f"Found {len(uel_entries)} Europa League season state entries:")
    for k, v in list(uel_entries.items())[:10]:
        print(f"   - {k}: {v}")
    if len(uel_entries) > 10:
        print(f"   ... and {len(uel_entries) - 10} more seasons.")

print("\n" + "=" * 105)
print("3. MISSING VALUES & NULLS BREAKDOWN (TEST SLATE - 300 INDEPENDENT OOS FIXTURES)")
print("=" * 105)
test_cols_interest = [
    'Date', 'Time', 'HomeTeam', 'AwayTeam', 
    'FT_HomeScore', 'FT_AwayScore', 'HT_HomeScore', 'HT_AwayScore',
    'FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds',
    'OU25_Over', 'OU25_Under',
    'BTTS_Yes', 'BTTS_No',
    'DC_FT_1X', 'DC_FT_X2', 'DC_FT_12'
]
existing_test_cols = [c for c in test_cols_interest if c in df_test.columns]
test_null_df = pd.DataFrame({
    'Feature': existing_test_cols,
    'DataType': [str(df_test[c].dtype) for c in existing_test_cols],
    'Non-Null Count': [df_test[c].notnull().sum() for c in existing_test_cols],
    'Null Count': [df_test[c].isnull().sum() for c in existing_test_cols],
    'Null %': [(df_test[c].isnull().sum() / len(df_test)) * 100.0 for c in existing_test_cols]
})
print(test_null_df.to_string(index=False))

print("\n" + "=" * 105)
print("4. FULL DF.DESCRIBE() STATISTICAL PROFILE - TEST SLATE (300 MATCHES)")
print("=" * 105)
numeric_cols_test = [
    'FT_HomeScore', 'FT_AwayScore', 'HT_HomeScore', 'HT_AwayScore',
    'FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds',
    'OU25_Over', 'OU25_Under',
    'BTTS_Yes', 'BTTS_No',
    'DC_FT_1X', 'DC_FT_X2', 'DC_FT_12'
]
existing_num_test = [c for c in numeric_cols_test if c in df_test.columns]
desc_test = df_test[existing_num_test].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
print(desc_test.round(4).to_string())

print("\n" + "=" * 105)
print("5. FULL DF.DESCRIBE() STATISTICAL PROFILE - CLEAN MASTER DATASET (6,663 COMPLETED MATCHES)")
print("=" * 105)
existing_num_clean = [c for c in numeric_cols_test if c in df_clean.columns]
desc_clean = df_clean[existing_num_clean].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
print(desc_clean.round(4).to_string())

print("\n" + "=" * 105)
print("6. ODDS HEALING & MARKET COMPLETENESS AUDIT")
print("=" * 105)

# Audit 1X2 in Test Slate
h_odds = df_test['FT_HomeOdds'].dropna()
d_odds = df_test['FT_DrawOdds'].dropna()
a_odds = df_test['FT_AwayOdds'].dropna()

print(f"A. 1X2 Primary Match Odds (Test Slate):")
print(f"   - Home Win Odds: {len(h_odds)}/300 ({len(h_odds)/300*100:.1f}%) | Mean: {h_odds.mean():.2f} | Range: [{h_odds.min():.2f}, {h_odds.max():.2f}]")
print(f"   - Draw Odds:     {len(d_odds)}/300 ({len(d_odds)/300*100:.1f}%) | Mean: {d_odds.mean():.2f} | Range: [{d_odds.min():.2f}, {d_odds.max():.2f}]")
print(f"   - Away Win Odds: {len(a_odds)}/300 ({len(a_odds)/300*100:.1f}%) | Mean: {a_odds.mean():.2f} | Range: [{a_odds.min():.2f}, {a_odds.max():.2f}]")
print(f"   - Vig / Overround Mean: {((1/h_odds + 1/d_odds + 1/a_odds - 1)*100).mean():.2f}%")

# Audit Totals in Test Slate
o25 = df_test['OU25_Over'].dropna()
u25 = df_test['OU25_Under'].dropna()
print(f"\nB. Totals (Over/Under 2.5) Market Odds (Test Slate):")
print(f"   - Over 2.5 Odds:  {len(o25)}/300 ({len(o25)/300*100:.1f}%) | Mean: {o25.mean():.2f} | Range: [{o25.min():.2f}, {o25.max():.2f}]")
print(f"   - Under 2.5 Odds: {len(u25)}/300 ({len(u25)/300*100:.1f}%) | Mean: {u25.mean():.2f} | Range: [{u25.min():.2f}, {u25.max():.2f}]")
print(f"   - Missing OU25:   {300 - len(o25)} matches")

# Audit BTTS in Test Slate
btts_y = df_test['BTTS_Yes'].dropna()
btts_n = df_test['BTTS_No'].dropna()
print(f"\nC. Both Teams To Score (BTTS) Market Odds (Test Slate):")
print(f"   - BTTS Yes Odds: {len(btts_y)}/300 ({len(btts_y)/300*100:.1f}%) | Mean: {btts_y.mean():.2f} | Range: [{btts_y.min():.2f}, {btts_y.max():.2f}]")
print(f"   - BTTS No Odds:  {len(btts_n)}/300 ({len(btts_n)/300*100:.1f}%) | Mean: {btts_n.mean():.2f} | Range: [{btts_n.min():.2f}, {btts_n.max():.2f}]")
print(f"   - Missing BTTS:  {300 - len(btts_y)} matches")

# Audit Double Chance
dc_1x = df_test['DC_FT_1X'].dropna()
dc_x2 = df_test['DC_FT_X2'].dropna()
print(f"\nD. Double Chance Odds (Test Slate):")
print(f"   - DC 1X Odds: {len(dc_1x)}/300 ({len(dc_1x)/300*100:.1f}%) | Mean: {dc_1x.mean():.2f} | Range: [{dc_1x.min():.2f}, {dc_1x.max():.2f}]")
print(f"   - DC X2 Odds: {len(dc_x2)}/300 ({len(dc_x2)/300*100:.1f}%) | Mean: {dc_x2.mean():.2f} | Range: [{dc_x2.min():.2f}, {dc_x2.max():.2f}]")

# Check Raw vs Clean Missingness across all 6,688 rows
print("\n" + "=" * 105)
print("7. HISTORICAL MISSINGNESS AUDIT ACROSS ALL SEASONS (RAW vs CLEAN)")
print("=" * 105)
print(f"Total Rows in Raw Scrape:   {len(df_raw):,}")
print(f"Total Rows in Clean Master: {len(df_clean):,}")
print(f"Raw Null FT_HomeOdds:   {df_raw['FT_HomeOdds'].isnull().sum():,} ({df_raw['FT_HomeOdds'].isnull().sum()/len(df_raw)*100:.2f}%)")
print(f"Clean Null FT_HomeOdds: {df_clean['FT_HomeOdds'].isnull().sum():,} ({df_clean['FT_HomeOdds'].isnull().sum()/len(df_clean)*100:.2f}%)")
print(f"Raw Null OU25_Over:     {df_raw['OU25_Over'].isnull().sum():,} ({df_raw['OU25_Over'].isnull().sum()/len(df_raw)*100:.2f}%)")
print(f"Clean Null OU25_Over:   {df_clean['OU25_Over'].isnull().sum():,} ({df_clean['OU25_Over'].isnull().sum()/len(df_clean)*100:.2f}%)")
print(f"Raw Null BTTS_Yes:      {df_raw['BTTS_Yes'].isnull().sum():,} ({df_raw['BTTS_Yes'].isnull().sum()/len(df_raw)*100:.2f}%)")
print(f"Clean Null BTTS_Yes:    {df_clean['BTTS_Yes'].isnull().sum():,} ({df_clean['BTTS_Yes'].isnull().sum()/len(df_clean)*100:.2f}%)")
