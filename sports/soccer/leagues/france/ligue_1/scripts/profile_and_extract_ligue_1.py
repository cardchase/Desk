"""
profile_and_extract_ligue_1.py
========================================================================================
Comprehensive Data Extraction, Deduplication, Cross-Hydration, and df.describe()
Profiling Suite for France Ligue 1.
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import re
from pathlib import Path
import pandas as pd
import numpy as np

def extract_hash(url_series):
    h_h2h = url_series.str.extract(r'#([a-zA-Z0-9]{8})$')[0]
    h_direct = url_series.str.extract(r'-([a-zA-Z0-9]{8})/?$')[0]
    return h_direct.combine_first(h_h2h)

BASE_DIR = Path('sports/soccer')
ARCH_PATH = BASE_DIR / 'archive' / 'leagues' / 'fra_ligue-1.csv'
HIST_PATH = BASE_DIR / 'data' / 'soccer_historical.csv'
TARGET_DIR = BASE_DIR / 'leagues' / 'france' / 'ligue_1' / 'data'
TARGET_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 95)
print("🇫🇷 FRANCE LIGUE 1: COMPREHENSIVE DATA EXTRACTION & PROFILING ENGINE")
print("=" * 95)

# 1. Load Archive
print(f"Loading Archive CSV: {ARCH_PATH}...")
df_arch = pd.read_csv(ARCH_PATH, low_memory=False)
df_arch['hash'] = extract_hash(df_arch['URL'])
print(f"Archive loaded: {len(df_arch):,} rows, {len(df_arch.columns)} cols, {df_arch['hash'].nunique():,} unique hashes")

# 2. Extract from soccer_historical.csv
print(f"\nExtracting from Master Historical CSV: {HIST_PATH}...")
chunks = []
for chunk in pd.read_csv(HIST_PATH, chunksize=50000, low_memory=False):
    sub = chunk[(chunk['Country'].astype(str).str.lower() == 'france') & (chunk['Competition'].astype(str).str.lower() == 'ligue 1')]
    if len(sub) > 0:
        chunks.append(sub)
df_hist = pd.concat(chunks, ignore_index=True)
df_hist['hash'] = extract_hash(df_hist['URL'])
print(f"Historical extract loaded: {len(df_hist):,} rows, {len(df_hist.columns)} cols, {df_hist['hash'].nunique():,} unique hashes")

# 2b. Extract from soccer_historical_healed_patches.csv
PATCH_PATH = BASE_DIR / 'data' / 'soccer_historical_healed_patches.csv'
df_patches = pd.DataFrame()
if PATCH_PATH.exists():
    print(f"\nExtracting from Healed Patches CSV: {PATCH_PATH}...")
    p_chunks = []
    for chunk in pd.read_csv(PATCH_PATH, chunksize=50000, low_memory=False):
        sub = chunk[(chunk['Country'].astype(str).str.lower() == 'france') & (chunk['Competition'].astype(str).str.lower() == 'ligue 1')]
        if len(sub) > 0:
            p_chunks.append(sub)
    if p_chunks:
        df_patches = pd.concat(p_chunks, ignore_index=True)
        df_patches['hash'] = extract_hash(df_patches['URL'])
    print(f"Patches extract loaded: {len(df_patches):,} rows, {df_patches['hash'].nunique() if len(df_patches) > 0 else 0:,} unique hashes")

# 3. Build Unified & Cross-Hydrated Dataset
hist_indexed = df_hist.dropna(subset=['hash']).drop_duplicates(subset=['hash']).set_index('hash')
patches_indexed = df_patches.dropna(subset=['hash']).drop_duplicates(subset=['hash']).set_index('hash') if len(df_patches) > 0 else pd.DataFrame()
arch_indexed = df_arch.dropna(subset=['hash']).drop_duplicates(subset=['hash']).set_index('hash')

all_hashes = list(dict.fromkeys(
    list(df_hist['hash'].dropna()) + 
    (list(df_patches['hash'].dropna()) if len(df_patches) > 0 else []) + 
    list(df_arch['hash'].dropna())
))
print(f"\nTotal unique match hashes identified across all sources: {len(all_hashes):,}")

merged_rows = []
hydration_repairs = 0
cols = list(df_hist.columns)

for h in all_hashes:
    r_hist = hist_indexed.loc[h].to_dict() if h in hist_indexed.index else {}
    r_patch = patches_indexed.loc[h].to_dict() if (len(patches_indexed) > 0 and h in patches_indexed.index) else {}
    r_arch = arch_indexed.loc[h].to_dict() if h in arch_indexed.index else {}
    
    # Base row priority: hist -> patch -> arch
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
print(f"Hydration repairs executed: {hydration_repairs:,} cells filled from cross-referencing.")

# 4. Standardize Dates and Sort Chronologically
df_unified['Date_Clean'] = pd.to_datetime(df_unified['Date'], format='%d %b %Y', errors='coerce')
df_unified['Time_Clean'] = df_unified['Time'].fillna('20:00').astype(str)

# Sort chronologically
df_unified = df_unified.sort_values(by=['Date_Clean', 'Time_Clean']).reset_index(drop=True)

# Save Raw Consolidated
raw_out = TARGET_DIR / "ligue_1_raw.csv"
df_unified.to_csv(raw_out, index=False)
print(f"Saved raw unified dataset ({len(df_unified):,} rows) to: {raw_out}")

# Filter to Completed Matches for Modeling
df_completed = df_unified[
    (df_unified['Match_Status'] == 'Finished') & 
    (df_unified['FT_HomeScore'].notna()) & 
    (df_unified['FT_AwayScore'].notna())
].copy()
clean_out = TARGET_DIR / "ligue_1_clean.csv"
df_completed.to_csv(clean_out, index=False)
print(f"Saved completed matches dataset ({len(df_completed):,} rows) to: {clean_out}")

# --------------------------------------------------------------------------------------
# 5. DETAILED DATA PROFILING (NULLS, BLANKS, DATA TYPES, DF.DESCRIBE)
# --------------------------------------------------------------------------------------
print("\n" + "=" * 95)
print("📊 DETAILED COLUMN-BY-COLUMN COMPLETENESS AUDIT (COMPLETED MATCHES SLATE: N = 7,998)")
print("=" * 95)

profile_records = []
total_rows = len(df_completed)

for col in df_completed.columns:
    col_series = df_completed[col]
    dtype = str(col_series.dtype)
    null_count = col_series.isna().sum()
    
    # Check for empty strings or whitespace
    blank_count = 0
    if col_series.dtype == 'object' or col_series.dtype.name == 'string':
        blank_count = (col_series.astype(str).str.strip() == '').sum()
    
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

# Save Profile Report CSV
report_dir = BASE_DIR / 'leagues' / 'france' / 'ligue_1' / 'reports'
report_dir.mkdir(parents=True, exist_ok=True)
df_profile.to_csv(report_dir / 'ligue_1_data_completeness_profile.csv', index=False)

# Print Summary of Critical Features
print(df_profile.to_string(index=False))

# --------------------------------------------------------------------------------------
# 6. DF.DESCRIBE() FOR NUMERICAL FEATURES
# --------------------------------------------------------------------------------------
print("\n" + "=" * 95)
print("📈 NUMERICAL FEATURES: DF.DESCRIBE()")
print("=" * 95)

num_cols = df_completed.select_dtypes(include=[np.number]).columns.tolist()
desc_num = df_completed[num_cols].describe().T
desc_num['missing_count'] = df_completed[num_cols].isna().sum()
desc_num['missing_%'] = (desc_num['missing_count'] / total_rows * 100.0).round(2)
desc_num = desc_num.round(3)
desc_num.to_csv(report_dir / 'ligue_1_numerical_df_describe.csv')

print(desc_num[['count', 'missing_count', 'missing_%', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].to_string())

# --------------------------------------------------------------------------------------
# 7. DF.DESCRIBE() FOR CATEGORICAL / OBJECT FEATURES
# --------------------------------------------------------------------------------------
print("\n" + "=" * 95)
print("📋 CATEGORICAL FEATURES: DF.DESCRIBE(INCLUDE=['OBJECT'])")
print("=" * 95)

cat_cols = df_completed.select_dtypes(include=['object']).columns.tolist()
desc_cat = df_completed[cat_cols].describe().T
desc_cat['missing_count'] = df_completed[cat_cols].isna().sum()
desc_cat['missing_%'] = (desc_cat['missing_count'] / total_rows * 100.0).round(2)
desc_cat.to_csv(report_dir / 'ligue_1_categorical_df_describe.csv')

print(desc_cat.to_string())

# --------------------------------------------------------------------------------------
# 8. DATE & SEASON HORIZON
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
