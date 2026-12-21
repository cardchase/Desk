import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT_DIR / 'leagues' / 'europe'

leagues = [
    {
        'id': 'champions_league',
        'name': 'UEFA Champions League',
        'raw_file': BASE_DIR / 'champions_league' / 'data' / 'champions_league_raw.csv',
        'clean_file': BASE_DIR / 'champions_league' / 'data' / 'champions_league_clean.csv'
    },
    {
        'id': 'europa_league',
        'name': 'UEFA Europa League',
        'raw_file': BASE_DIR / 'europa_league' / 'data' / 'europa_league_raw.csv',
        'clean_file': BASE_DIR / 'europa_league' / 'data' / 'europa_league_clean.csv'
    },
    {
        'id': 'conference_league',
        'name': 'UEFA Conference League',
        'raw_file': BASE_DIR / 'conference_league' / 'data' / 'conference_league_raw.csv',
        'clean_file': BASE_DIR / 'conference_league' / 'data' / 'conference_league_clean.csv'
    }
]

for l in leagues:
    df = pd.read_csv(l['raw_file'])
    print(f"\nProcessing clean version for {l['name']} ({len(df)} rows)...")
    
    # 1. Ensure Date_Parsed
    df['Date_Parsed'] = pd.to_datetime(df['Date'], format='%d %b %Y', errors='coerce')
    
    # 2. Flag completed matches (having valid scores)
    df['Is_Completed'] = df['FT_HomeScore'].notnull() & df['FT_AwayScore'].notnull()
    
    # 3. Heal Double Chance Odds from 1X2 Odds where missing
    mask_heal_1x = df['DC_FT_1X'].isnull() & df['FT_HomeOdds'].notnull() & df['FT_DrawOdds'].notnull()
    mask_heal_x2 = df['DC_FT_X2'].isnull() & df['FT_AwayOdds'].notnull() & df['FT_DrawOdds'].notnull()
    mask_heal_12 = df['DC_FT_12'].isnull() & df['FT_HomeOdds'].notnull() & df['FT_AwayOdds'].notnull()
    
    df.loc[mask_heal_1x, 'DC_FT_1X'] = np.round(1.0 / (1.0 / df.loc[mask_heal_1x, 'FT_HomeOdds'] + 1.0 / df.loc[mask_heal_1x, 'FT_DrawOdds']), 2)
    df.loc[mask_heal_x2, 'DC_FT_X2'] = np.round(1.0 / (1.0 / df.loc[mask_heal_x2, 'FT_AwayOdds'] + 1.0 / df.loc[mask_heal_x2, 'FT_DrawOdds']), 2)
    df.loc[mask_heal_12, 'DC_FT_12'] = np.round(1.0 / (1.0 / df.loc[mask_heal_12, 'FT_HomeOdds'] + 1.0 / df.loc[mask_heal_12, 'FT_AwayOdds']), 2)
    
    df['DC_Healed'] = mask_heal_1x | mask_heal_x2
    
    # Sort chronologically, putting unparseable dates at the end
    df = df.sort_values(['Date_Parsed', 'Time'], ascending=[True, True], na_position='last').reset_index(drop=True)
    
    # Save clean master
    df.to_csv(l['clean_file'], index=False)
    print(f"✅ Saved clean master: {l['clean_file']} ({len(df)} rows)")
    print(f"   - Completed Matches: {df['Is_Completed'].sum()} ({df['Is_Completed'].mean()*100:.2f}%)")
    print(f"   - Healed Double Chance rows: {df['DC_Healed'].sum()}")
    print(f"   - Remaining DC_1X missing: {df['DC_FT_1X'].isnull().sum()}")
