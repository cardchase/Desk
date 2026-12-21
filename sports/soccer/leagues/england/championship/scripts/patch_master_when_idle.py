"""
PATCH MASTER WHEN IDLE
======================
Safely merges the 8,330 healed cells from championship_patch_ledger.csv into 
sports/soccer/data/soccer_historical.csv once the live scraper is no longer active.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
from pathlib import Path
import shutil
import time

BASE_DIR = Path(__file__).resolve().parents[3]
MASTER_CSV = BASE_DIR / "data" / "soccer_historical.csv"
LEDGER_CSV = Path(__file__).resolve().parent.parent / "data" / "championship_patch_ledger.csv"
if not LEDGER_CSV.exists():
    LEDGER_CSV = Path(__file__).resolve().parent / "championship_patch_ledger.csv"
BACKUP_CSV = BASE_DIR / "data" / f"soccer_historical_pre_champ_patch_{int(time.time())}.csv.bak"

def main():
    if not MASTER_CSV.exists():
        print(f"Error: {MASTER_CSV} does not exist.")
        return
    if not LEDGER_CSV.exists():
        print(f"Error: {LEDGER_CSV} does not exist.")
        return

    print("Step 1: Reading patch ledger...")
    patches = pd.read_csv(LEDGER_CSV)
    print(f"Loaded {len(patches)} cell patches.")

    print("Step 2: Creating safety backup of soccer_historical.csv...")
    shutil.copyfile(MASTER_CSV, BACKUP_CSV)
    print(f"Safety backup created at: {BACKUP_CSV}")

    print("Step 3: Loading soccer_historical.csv into memory...")
    df_master = pd.read_csv(MASTER_CSV, low_memory=False)

    print("Step 4: Applying patches...")
    applied = 0
    skipped = 0
    for _, p in patches.iterrows():
        # Match by URL or (Date, HomeTeam, AwayTeam)
        date = p['Date']
        ht = p['HomeTeam']
        at = p['AwayTeam']
        col = p['Column_Healed']
        val = p['Healed_Value']

        mask = (df_master['Date'] == date) & (df_master['HomeTeam'] == ht) & (df_master['AwayTeam'] == at)
        matches = df_master[mask].index.tolist()
        if matches:
            idx = matches[0]
            # Only update if current value is NaN
            if pd.isnull(df_master.at[idx, col]) or str(df_master.at[idx, col]).strip() == '':
                df_master.at[idx, col] = val
                applied += 1
            else:
                skipped += 1
        else:
            skipped += 1

    print(f"Applied: {applied} patches | Skipped/Already Populated: {skipped}")

    print("Step 5: Writing updated database...")
    df_master.to_csv(MASTER_CSV, index=False)
    print(f"Successfully updated {MASTER_CSV}!")

if __name__ == '__main__':
    main()

