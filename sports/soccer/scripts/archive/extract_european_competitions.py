import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT_DIR / 'leagues' / 'europe'
HIST_CSV = ROOT_DIR / 'data' / 'soccer_historical.csv'
ARCH_DIR = ROOT_DIR / 'archive' / 'leagues'

print(f"Reading master database: {HIST_CSV} ...")
hist = pd.read_csv(HIST_CSV)

leagues_config = [
    {
        'id': 'champions_league',
        'name': 'UEFA Champions League',
        'comps': ['Champions League'],
        'arch_file': 'eur_champions-league.csv',
        'target_dir': BASE_DIR / 'champions_league' / 'data'
    },
    {
        'id': 'europa_league',
        'name': 'UEFA Europa League',
        'comps': ['Europa League'],
        'arch_file': 'eur_europa-league.csv',
        'target_dir': BASE_DIR / 'europa_league' / 'data'
    },
    {
        'id': 'conference_league',
        'name': 'UEFA Conference League',
        'comps': ['Conference League', 'Europa Conference League'],
        'arch_file': 'eur_conference-league.csv',
        'target_dir': BASE_DIR / 'conference_league' / 'data'
    }
]

results = {}

for cfg in leagues_config:
    print("\n" + "=" * 90)
    print(f"🏆 PROCESSING LEAGUE: {cfg['name']}")
    print("=" * 90)
    
    # 1. Extract from historical
    h_sub = hist[(hist['Country'] == 'Europe') & (hist['Competition'].isin(cfg['comps']))].copy()
    
    # 2. Merge with archive if exists
    arch_path = ARCH_DIR / cfg['arch_file']
    if arch_path.exists():
        a_sub = pd.read_csv(arch_path)
        # Drop rows from archive that already exist in hist (prefer hist)
        arch_only = a_sub[~a_sub['URL'].isin(h_sub['URL'])].copy()
        print(f"Found in soccer_historical.csv: {len(h_sub)} | Extra from archive: {len(arch_only)}")
        combined = pd.concat([h_sub, arch_only], ignore_index=True)
    else:
        combined = h_sub.copy()
        print(f"Found in soccer_historical.csv: {len(h_sub)} (No archive file)")

    # 3. Standardize Date
    combined['Date_Parsed'] = pd.to_datetime(combined['Date'], format='%d %b %Y', errors='coerce')
    combined = combined.sort_values('Date_Parsed', ascending=True).reset_index(drop=True)
    
    # 4. Save extracted dataset
    cfg['target_dir'].mkdir(parents=True, exist_ok=True)
    out_file = cfg['target_dir'] / f"{cfg['id']}_raw.csv"
    combined.to_csv(out_file, index=False)
    print(f"✅ Saved {len(combined)} rows to: {out_file}")
    
    # 5. Completeness Analysis
    total_rows = len(combined)
    unique_teams = len(set(combined['HomeTeam'].dropna()) | set(combined['AwayTeam'].dropna()))
    date_min = combined['Date_Parsed'].min().strftime('%Y-%m-%d') if pd.notnull(combined['Date_Parsed'].min()) else "N/A"
    date_max = combined['Date_Parsed'].max().strftime('%Y-%m-%d') if pd.notnull(combined['Date_Parsed'].max()) else "N/A"
    seasons = sorted([str(s) for s in combined['Season'].dropna().unique()])
    
    # Key columns null checks
    score_nulls = combined['FT_HomeScore'].isnull().sum()
    odds_1x2_nulls = combined[['FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds']].isnull().any(axis=1).sum()
    dc_nulls = combined[['DC_FT_1X', 'DC_FT_X2']].isnull().any(axis=1).sum()
    btts_nulls = combined['BTTS_Yes'].isnull().sum()
    ou25_nulls = combined['OU25_Over'].isnull().sum()
    date_nulls = combined['Date_Parsed'].isnull().sum()

    print(f"\n📊 COMPLETENESS REPORT FOR {cfg['name']}:")
    print(f"  • Total Matches Extracted: {total_rows:,}")
    print(f"  • Date Horizon: {date_min} to {date_max}")
    print(f"  • Unique Clubs: {unique_teams}")
    print(f"  • Seasons Covered: {len(seasons)} ({seasons[0]} to {seasons[-1]})")
    print(f"  • Missing Final Scores (FT_HomeScore): {score_nulls} ({score_nulls/total_rows*100:.2f}%)")
    print(f"  • Missing 1X2 Match Odds: {odds_1x2_nulls} ({odds_1x2_nulls/total_rows*100:.2f}%)")
    print(f"  • Missing Double Chance Odds: {dc_nulls} ({dc_nulls/total_rows*100:.2f}%)")
    print(f"  • Missing BTTS (Both Teams to Score) Odds: {btts_nulls} ({btts_nulls/total_rows*100:.2f}%)")
    print(f"  • Missing Over/Under 2.5 Odds: {ou25_nulls} ({ou25_nulls/total_rows*100:.2f}%)")
    print(f"  • Unparseable Dates: {date_nulls}")

    # Describe Numerical Fields
    key_num_cols = ['FT_HomeScore', 'FT_AwayScore', 'FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds', 'DC_FT_1X', 'DC_FT_X2', 'OU25_Over', 'OU25_Under', 'BTTS_Yes']
    desc = combined[key_num_cols].describe().round(3)
    print(f"\n📈 DF.DESCRIBE() FOR {cfg['name']}:")
    print(desc.to_string())

    results[cfg['id']] = {
        'total': total_rows,
        'date_min': date_min,
        'date_max': date_max,
        'unique_teams': unique_teams,
        'seasons': len(seasons),
        'score_nulls': score_nulls,
        'odds_1x2_nulls': odds_1x2_nulls,
        'dc_nulls': dc_nulls,
        'desc': desc
    }
