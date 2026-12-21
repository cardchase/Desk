"""
PATCH MASTER WHEN IDLE (PREMIER LEAGUE)
=======================================
Safely merges the healed cells and verified matches from 
premier_league_healed_master.csv into sports/soccer/data/soccer_historical.csv 
once the live scraper is idle.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd
import numpy as np
from pathlib import Path
import shutil
import time

BASE_DIR = Path(__file__).resolve().parents[3]
MASTER_CSV = BASE_DIR / "data" / "soccer_historical.csv"
PREM_MASTER_CSV = Path(__file__).resolve().parent.parent / "data" / "premier_league_healed_master.csv"
if not PREM_MASTER_CSV.exists():
    PREM_MASTER_CSV = Path(__file__).resolve().parent / "premier_league_healed_master.csv"
BACKUP_CSV = BASE_DIR / "data" / f"soccer_historical_pre_prem_patch_{int(time.time())}.csv.bak"

def main():
    if not MASTER_CSV.exists():
        print(f"Error: {MASTER_CSV} does not exist.")
        return
    if not PREM_MASTER_CSV.exists():
        print(f"Error: {PREM_MASTER_CSV} does not exist.")
        return

    print("=" * 80)
    print("🔄 PROPAGATING PREMIER LEAGUE HEALED DATA TO MASTER DATABASE")
    print("=" * 80)

    print("Step 1: Creating safety backup of soccer_historical.csv...")
    shutil.copyfile(MASTER_CSV, BACKUP_CSV)
    print(f"Safety backup created at: {BACKUP_CSV}")

    print("\nStep 2: Loading datasets into memory...")
    df_master = pd.read_csv(MASTER_CSV, low_memory=False)
    df_prem = pd.read_csv(PREM_MASTER_CSV, low_memory=False)
    print(f"Master CSV total rows: {len(df_master):,}")
    print(f"Premier League validated rows: {len(df_prem):,}")

    team_map = {
        'Newcastle Utd': 'Newcastle',
        'Sheffield Utd': 'Sheffield Utd',
        'West Brom': 'West Brom',
        'Manchester Utd': 'Manchester Utd',
        'Manchester City': 'Manchester City'
    }

    # Normalize teams and dates for matching
    df_master['HT_norm'] = df_master['HomeTeam'].replace(team_map).str.strip().str.lower()
    df_master['AT_norm'] = df_master['AwayTeam'].replace(team_map).str.strip().str.lower()
    df_prem['HT_norm'] = df_prem['HomeTeam'].replace(team_map).str.strip().str.lower()
    df_prem['AT_norm'] = df_prem['AwayTeam'].replace(team_map).str.strip().str.lower()

    df_master['Date_dt'] = pd.to_datetime(df_master['Date'], format='%d %b %Y', errors='coerce')
    df_prem['Date_dt'] = pd.to_datetime(df_prem['Date'], format='%d %b %Y', errors='coerce')

    df_master['key_exact'] = df_master['Date_dt'].dt.strftime('%Y-%m-%d') + '_' + df_master['HT_norm'] + '_' + df_master['AT_norm']
    df_prem['key_exact'] = df_prem['Date_dt'].dt.strftime('%Y-%m-%d') + '_' + df_prem['HT_norm'] + '_' + df_prem['AT_norm']

    df_master['key_season'] = df_master['Season'].fillna('') + '_' + df_master['HT_norm'] + '_' + df_master['AT_norm']
    df_prem['key_season'] = df_prem['Season'].fillna('') + '_' + df_prem['HT_norm'] + '_' + df_prem['AT_norm']

    # Lookup dictionaries for master
    master_exact_map = {}
    for idx, row in df_master.iterrows():
        k = row['key_exact']
        if pd.notna(k) and k not in master_exact_map:
            master_exact_map[k] = idx

    master_season_map = {}
    for idx, row in df_master.iterrows():
        k = row['key_season']
        if pd.notna(k) and k not in master_season_map:
            master_season_map[k] = idx

    master_url_map = {}
    for idx, row in df_master.iterrows():
        u = row['URL']
        if pd.notna(u) and u not in master_url_map:
            master_url_map[u] = idx

    core_cols = [c for c in df_prem.columns if c in df_master.columns and c not in ['HT_norm', 'AT_norm', 'Date_dt', 'key_exact', 'key_season']]

    print("\nStep 3: Applying cell patches & correcting competitions...")
    applied_cells = 0
    competition_corrected = 0
    matched_prem_indices = set()
    appended_rows = []

    for prem_idx, prem_row in df_prem.iterrows():
        # Match strategy: URL -> Exact Date+HT+AT -> Season+HT+AT
        target_idx = None
        if prem_row['URL'] in master_url_map:
            target_idx = master_url_map[prem_row['URL']]
        elif prem_row['key_exact'] in master_exact_map:
            target_idx = master_exact_map[prem_row['key_exact']]
        elif prem_row['key_season'] in master_season_map:
            target_idx = master_season_map[prem_row['key_season']]

        if target_idx is not None:
            matched_prem_indices.add(prem_idx)
            # Correct misclassified competition
            if df_master.at[target_idx, 'Competition'] != 'Premier League':
                df_master.at[target_idx, 'Competition'] = 'Premier League'
                df_master.at[target_idx, 'Country'] = 'England'
                competition_corrected += 1

            # Populate empty cells
            for col in core_cols:
                if col in ['Date', 'HomeTeam', 'AwayTeam', 'Country', 'Competition', 'URL']:
                    continue
                m_val = df_master.at[target_idx, col]
                p_val = prem_row[col]
                if (pd.isna(m_val) or str(m_val).strip() == '') and (pd.notna(p_val) and str(p_val).strip() != ''):
                    df_master.at[target_idx, col] = p_val
                    applied_cells += 1
        else:
            # Completely missing fixture, append to master
            row_dict = {}
            for col in core_cols:
                row_dict[col] = prem_row[col]
            row_dict['Country'] = 'England'
            row_dict['Competition'] = 'Premier League'
            appended_rows.append(row_dict)

    # Step 4: Fix Coventry leaked fixtures in master
    coventry_mask = (df_master['Country'] == 'England') & (df_master['Competition'] == 'Premier League') & ((df_master['HomeTeam'] == 'Coventry') | (df_master['AwayTeam'] == 'Coventry'))
    coventry_fixed = coventry_mask.sum()
    df_master.loc[coventry_mask, 'Competition'] = 'Championship'

    print(f"Cell patches applied: {applied_cells:,}")
    print(f"Competitions corrected to 'Premier League': {competition_corrected:,}")
    print(f"Coventry matches retagged from Premier League to Championship: {coventry_fixed:,}")
    print(f"New Premier League fixtures to append: {len(appended_rows):,}")

    if appended_rows:
        df_appended = pd.DataFrame(appended_rows)
        df_master = pd.concat([df_master, df_appended], ignore_index=True)

    # Clean temporary helper columns
    drop_helpers = ['HT_norm', 'AT_norm', 'Date_dt', 'key_exact', 'key_season']
    df_master = df_master.drop(columns=[c for c in drop_helpers if c in df_master.columns])

    print("\nStep 5: Writing updated database to disk...")
    tmp_path = MASTER_CSV.parent / f"soccer_historical_tmp_{int(time.time())}.csv"
    df_master.to_csv(tmp_path, index=False)
    shutil.move(tmp_path, MASTER_CSV)
    print(f"✅ Successfully updated {MASTER_CSV}! Final rows: {len(df_master):,}")

if __name__ == '__main__':
    main()
