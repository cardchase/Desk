"""
profile_and_extract_bundesliga.py
========================================================================================
Comprehensive Data Extraction, Deduplication, Cross-Hydration, Synthetic Odds Generation,
and df.describe() Profiling Suite for German Bundesliga.
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
import pandas as pd
import numpy as np

def extract_hash(url_series):
    url_str = url_series.astype(str)
    h_h2h = url_str.str.extract(r'#([a-zA-Z0-9]{8})$')[0]
    h_direct = url_str.str.extract(r'-([a-zA-Z0-9]{8})/?$')[0]
    return h_direct.combine_first(h_h2h)

BASE_DIR = Path('sports/soccer')
ARCH_PATH = BASE_DIR / 'archive' / 'leagues' / 'ger_bundesliga.csv'
HIST_PATH = BASE_DIR / 'data' / 'soccer_historical.csv'
PATCH_PATH = BASE_DIR / 'data' / 'soccer_historical_healed_patches.csv'
TARGET_DIR = BASE_DIR / 'leagues' / 'germany' / 'bundesliga' / 'data'
REPORT_DIR = BASE_DIR / 'leagues' / 'germany' / 'bundesliga' / 'reports'
TARGET_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 95)
print("🇩🇪 GERMAN BUNDESLIGA: COMPREHENSIVE DATA EXTRACTION & PROFILING ENGINE")
print("=" * 95)

# 1. Load Archive CSV
print(f"Loading Archive CSV: {ARCH_PATH}...")
df_arch_raw = pd.read_csv(ARCH_PATH, low_memory=False)
print(f"Archive raw loaded: {len(df_arch_raw):,} rows, {len(df_arch_raw.columns)} cols")

# Filter archive to German Bundesliga Tier-1 only
is_bld_arch = (
    df_arch_raw['Competition'].astype(str).str.contains('Bundesliga', case=False) &
    ~df_arch_raw['Competition'].astype(str).str.contains(r'2\.\s*Bundesliga|Women|Junioren|Play Off|3\.\s*Liga', case=False, regex=True)
)
df_arch = df_arch_raw[is_bld_arch].copy()
df_arch['hash'] = extract_hash(df_arch['URL'])
print(f"Archive filtered Tier-1 Bundesliga: {len(df_arch):,} rows, {df_arch['hash'].nunique():,} unique hashes")

# 2. Extract from soccer_historical.csv
print(f"\nExtracting from Master Historical CSV: {HIST_PATH}...")
chunks = []
for chunk in pd.read_csv(HIST_PATH, chunksize=50000, low_memory=False):
    sub = chunk[
        (chunk['Country'].astype(str).str.lower() == 'germany') & 
        (chunk['Competition'] == 'Bundesliga')
    ]
    if len(sub) > 0:
        chunks.append(sub)

df_hist = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
if len(df_hist) > 0:
    df_hist['hash'] = extract_hash(df_hist['URL'])
print(f"Historical extract loaded: {len(df_hist):,} rows, {df_hist['hash'].nunique() if len(df_hist) > 0 else 0:,} unique hashes")

# 2b. Extract from soccer_historical_healed_patches.csv if present
df_patches = pd.DataFrame()
if PATCH_PATH.exists():
    print(f"\nChecking Healed Patches CSV: {PATCH_PATH}...")
    p_chunks = []
    for chunk in pd.read_csv(PATCH_PATH, chunksize=50000, low_memory=False):
        sub = chunk[
            (chunk['Country'].astype(str).str.lower() == 'germany') & 
            (chunk['Competition'] == 'Bundesliga')
        ]
        if len(sub) > 0:
            p_chunks.append(sub)
    if p_chunks:
        df_patches = pd.concat(p_chunks, ignore_index=True)
        df_patches['hash'] = extract_hash(df_patches['URL'])
    print(f"Patches extract loaded: {len(df_patches):,} rows, {df_patches['hash'].nunique() if len(df_patches) > 0 else 0:,} unique hashes")

# 3. Build Unified & Cross-Hydrated Dataset
hist_indexed = df_hist.dropna(subset=['hash']).drop_duplicates(subset=['hash']).set_index('hash') if len(df_hist) > 0 else pd.DataFrame()
patches_indexed = df_patches.dropna(subset=['hash']).drop_duplicates(subset=['hash']).set_index('hash') if len(df_patches) > 0 else pd.DataFrame()
arch_indexed = df_arch.dropna(subset=['hash']).drop_duplicates(subset=['hash']).set_index('hash') if len(df_arch) > 0 else pd.DataFrame()

all_hashes = list(dict.fromkeys(
    (list(df_hist['hash'].dropna()) if len(df_hist) > 0 else []) + 
    (list(df_patches['hash'].dropna()) if len(df_patches) > 0 else []) + 
    list(df_arch['hash'].dropna())
))
print(f"\nTotal unique match hashes identified across all sources: {len(all_hashes):,}")

# Determine column union, prioritizing canonical order from df_hist or df_arch
cols = list(df_hist.columns) if len(df_hist) > 0 else list(df_arch.columns)
if 'hash' in cols:
    cols.remove('hash')

merged_rows = []
hydration_repairs = 0

for h in all_hashes:
    r_hist = hist_indexed.loc[h].to_dict() if len(hist_indexed) > 0 and h in hist_indexed.index else {}
    r_patch = patches_indexed.loc[h].to_dict() if len(patches_indexed) > 0 and h in patches_indexed.index else {}
    r_arch = arch_indexed.loc[h].to_dict() if len(arch_indexed) > 0 and h in arch_indexed.index else {}
    
    # Priority: historical -> patch -> archive
    combined_row = r_hist.copy() if r_hist else (r_patch.copy() if r_patch else r_arch.copy())
    for col in cols:
        val = combined_row.get(col)
        # Check patch overlay
        if pd.isna(val) or str(val).strip() in ['', 'nan', 'None']:
            val_p = r_patch.get(col)
            if pd.notna(val_p) and str(val_p).strip() not in ['', 'nan', 'None']:
                val = val_p
                hydration_repairs += 1
        # Check archive overlay
        if pd.isna(val) or str(val).strip() in ['', 'nan', 'None']:
            val_a = r_arch.get(col)
            if pd.notna(val_a) and str(val_a).strip() not in ['', 'nan', 'None']:
                val = val_a
                hydration_repairs += 1
        combined_row[col] = val
        
    combined_row['hash'] = h
    merged_rows.append(combined_row)

df_unified = pd.DataFrame(merged_rows)
print(f"Hydration repairs executed: {hydration_repairs:,} missing fields filled via cross-source rehydration.")

# Standardize Country and Competition
df_unified['Country'] = 'Germany'
df_unified['Competition'] = 'Bundesliga'

# Standardize Date
df_unified['Date_Clean'] = pd.to_datetime(df_unified['Date'], format='%d %b %Y', errors='coerce')
df_unified['Time_Clean'] = df_unified['Time'].fillna('15:30').astype(str)

# Sort chronologically
df_unified = df_unified.sort_values(by=['Date_Clean', 'Time_Clean']).reset_index(drop=True)

# 4. Synthetic Double Chance Odds Generation (SSOT Operating System Step 3)
# O_1X = 1 / (1/O_1 + 1/O_X), O_X2 = 1 / (1/O_2 + 1/O_X), O_12 = 1 / (1/O_1 + 1/O_2)
for dc_col in ['DC_FT_1X', 'DC_FT_12', 'DC_FT_X2']:
    if dc_col not in df_unified.columns:
        df_unified[dc_col] = np.nan

h_odds = pd.to_numeric(df_unified['FT_HomeOdds'], errors='coerce')
d_odds = pd.to_numeric(df_unified['FT_DrawOdds'], errors='coerce')
a_odds = pd.to_numeric(df_unified['FT_AwayOdds'], errors='coerce')

valid_1x2 = (h_odds > 1.0) & (d_odds > 1.0) & (a_odds > 1.0)

# Fill 1X
synth_1x = 1.0 / ((1.0 / h_odds) + (1.0 / d_odds))
df_unified['DC_FT_1X'] = df_unified['DC_FT_1X'].combine_first(synth_1x.where(valid_1x2)).round(2)

# Fill X2
synth_x2 = 1.0 / ((1.0 / a_odds) + (1.0 / d_odds))
df_unified['DC_FT_X2'] = df_unified['DC_FT_X2'].combine_first(synth_x2.where(valid_1x2)).round(2)

# Fill 12
synth_12 = 1.0 / ((1.0 / h_odds) + (1.0 / a_odds))
df_unified['DC_FT_12'] = df_unified['DC_FT_12'].combine_first(synth_12.where(valid_1x2)).round(2)

print(f"Double Chance Coverage: 1X={df_unified['DC_FT_1X'].notna().sum():,}, X2={df_unified['DC_FT_X2'].notna().sum():,}, 12={df_unified['DC_FT_12'].notna().sum():,}")

# Save Raw Consolidated
raw_out = TARGET_DIR / "bundesliga_raw.csv"
df_unified.to_csv(raw_out, index=False)
print(f"Saved raw unified dataset ({len(df_unified):,} rows) to: {raw_out}")

# 5. Filter to Completed Matches
df_completed = df_unified[
    (df_unified['Match_Status'].astype(str).str.contains('Finished|FT', case=False, na=False)) & 
    (df_unified['FT_HomeScore'].notna()) & 
    (df_unified['FT_AwayScore'].notna())
].copy()

clean_out = TARGET_DIR / "bundesliga_clean.csv"
df_completed.to_csv(clean_out, index=False)
print(f"Saved completed matches dataset ({len(df_completed):,} rows) to: {clean_out}")

# --------------------------------------------------------------------------------------
# 6. DETAILED DATA PROFILING (NULLS, BLANKS, DATA TYPES)
# --------------------------------------------------------------------------------------
print("\n" + "=" * 95)
print(f"📊 DETAILED COLUMN-BY-COLUMN COMPLETENESS AUDIT (COMPLETED MATCHES SLATE: N = {len(df_completed):,})")
print("=" * 95)

total_rows = len(df_completed)
profile_records = []

for col in df_completed.columns:
    col_series = df_completed[col]
    dtype = str(col_series.dtype)
    null_count = col_series.isna().sum()
    
    blank_count = 0
    if col_series.dtype == 'object' or col_series.dtype.name == 'string':
        blank_count = (col_series.astype(str).str.strip().isin(['', 'nan', 'None'])).sum()
    
    total_missing = null_count + blank_count
    non_null_count = total_rows - total_missing
    completeness_pct = (non_null_count / total_rows) * 100.0
    missing_pct = (total_missing / total_rows) * 100.0
    
    profile_records.append({
        'Column': col,
        'Dtype': dtype,
        'Total_Rows': total_rows,
        'Valid_Count': non_null_count,
        'Null_Count': null_count,
        'Blank_Count': blank_count,
        'Total_Incomplete': total_missing,
        'Completeness_%': round(completeness_pct, 2),
        'Missing_%': round(missing_pct, 2)
    })

df_profile = pd.DataFrame(profile_records)
df_profile.to_csv(REPORT_DIR / 'bundesliga_data_completeness_profile.csv', index=False)
print(df_profile.to_string(index=False))

# --------------------------------------------------------------------------------------
# 7. DF.DESCRIBE() FOR NUMERICAL FEATURES
# --------------------------------------------------------------------------------------
print("\n" + "=" * 95)
print("📈 NUMERICAL FEATURES: DF.DESCRIBE()")
print("=" * 95)

# Convert numeric candidates to numeric
ignore_cols = ['Date', 'Time', 'Country', 'Competition', 'Season', 'HomeTeam', 'AwayTeam', 'Match_Status', 'URL', 'hash', 'Date_Clean', 'Time_Clean', 'Is_Knockout', 'Went_To_ET', 'Match_Winner_Final']
for col in df_completed.columns:
    if col not in ignore_cols:
        df_completed[col] = pd.to_numeric(df_completed[col], errors='coerce')

num_cols = df_completed.select_dtypes(include=[np.number]).columns.tolist()
desc_num = df_completed[num_cols].describe().T
desc_num['missing_count'] = df_completed[num_cols].isna().sum()
desc_num['missing_%'] = (desc_num['missing_count'] / total_rows * 100.0).round(2)
desc_num = desc_num.round(3)
desc_num.to_csv(REPORT_DIR / 'bundesliga_numerical_df_describe.csv')

print(desc_num[['count', 'missing_count', 'missing_%', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].to_string())

# --------------------------------------------------------------------------------------
# 8. DF.DESCRIBE() FOR CATEGORICAL / OBJECT FEATURES
# --------------------------------------------------------------------------------------
print("\n" + "=" * 95)
print("📋 CATEGORICAL FEATURES: DF.DESCRIBE(INCLUDE=['OBJECT'])")
print("=" * 95)

cat_cols = df_completed.select_dtypes(include=['object']).columns.tolist()
desc_cat = df_completed[cat_cols].describe().T
desc_cat['missing_count'] = df_completed[cat_cols].isna().sum()
desc_cat['missing_%'] = (desc_cat['missing_count'] / total_rows * 100.0).round(2)
desc_cat.to_csv(REPORT_DIR / 'bundesliga_categorical_df_describe.csv')

print(desc_cat.to_string())

# --------------------------------------------------------------------------------------
# 9. TEMPORAL & COMPETITIVE STRUCTURE
# --------------------------------------------------------------------------------------
print("\n" + "=" * 95)
print("📅 TEMPORAL & COMPETITIVE STRUCTURE")
print("=" * 95)
print(f"Earliest Match Date: {df_completed['Date_Clean'].min().strftime('%Y-%m-%d')}")
print(f"Latest Match Date:   {df_completed['Date_Clean'].max().strftime('%Y-%m-%d')}")
print(f"Total Unique Seasons: {df_completed['Season'].nunique()}")
print(f"Total Unique Clubs:   {len(set(df_completed['HomeTeam'].dropna()) | set(df_completed['AwayTeam'].dropna()))}")
print("\nSeason Distribution (Completed Matches):")
print(df_completed['Season'].value_counts().sort_index())

# Check Latest 300 Matches for Odds Completeness (Crucial for Law 1 Test Slate)
print("\n" + "=" * 95)
print("🎯 LATEST 300 MATCHES (LAW 1 OUT-OF-SAMPLE TEST SLATE) ODDS INTEGRITY AUDIT")
print("=" * 95)
test_300 = df_completed.tail(300)
print(f"Test Slate Date Range: {test_300['Date_Clean'].min().strftime('%Y-%m-%d')} to {test_300['Date_Clean'].max().strftime('%Y-%m-%d')}")
print(f"Test 300 1X2 Completeness:      {test_300['FT_HomeOdds'].notna().sum()}/300 ({(test_300['FT_HomeOdds'].notna().sum()/300)*100:.1f}%)")
print(f"Test 300 Double Chance 1X:      {test_300['DC_FT_1X'].notna().sum()}/300 ({(test_300['DC_FT_1X'].notna().sum()/300)*100:.1f}%)")
print(f"Test 300 Double Chance X2:      {test_300['DC_FT_X2'].notna().sum()}/300 ({(test_300['DC_FT_X2'].notna().sum()/300)*100:.1f}%)")
print(f"Test 300 Over/Under 2.5:        {test_300['OU25_Over'].notna().sum()}/300 ({(test_300['OU25_Over'].notna().sum()/300)*100:.1f}%)")
print(f"Test 300 Both Teams to Score:   {test_300['BTTS_Yes'].notna().sum()}/300 ({(test_300['BTTS_Yes'].notna().sum()/300)*100:.1f}%)")
print(f"Test 300 Half-Time Scores:      {test_300['HT_HomeScore'].notna().sum()}/300 ({(test_300['HT_HomeScore'].notna().sum()/300)*100:.1f}%)")

print("\n" + "=" * 95)
print("✅ EXTRACTION & PROFILING EXECUTION COMPLETED")
print("=" * 95)
