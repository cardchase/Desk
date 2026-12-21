import sys
from pathlib import Path
import pandas as pd
import numpy as np

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.data_sanitizer import sanitize_league_dataset

chunks = []
row_idx = 0
for chunk in pd.read_csv('sports/soccer/data/soccer_historical.csv', chunksize=100000, low_memory=False):
    chunk['_row_num'] = np.arange(row_idx + 1, row_idx + len(chunk) + 1)
    row_idx += len(chunk)
    m = (
        chunk['Country'].astype(str).str.strip().str.lower().eq('japan')
        & chunk['Competition'].astype(str).str.strip().str.lower().eq('j1 league')
    )
    if m.any():
        chunks.append(chunk[m])

df = pd.concat(chunks, ignore_index=True)
print('=== J1 LEAGUE INTEGRITY AUDIT ===')
print(f'Total raw rows: {len(df)}')
print(f'Rows <= cutoff (580395): {(df["_row_num"] <= 580395).sum()}, Rows > cutoff: {(df["_row_num"] > 580395).sum()}')
print('Sample rows <= cutoff:')
print(df[df['_row_num'] <= 580395][['_row_num', 'Date', 'Season', 'HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore', 'OU25_Over', 'OU25_Under', 'BTTS_Yes', 'BTTS_No']].to_string())

df['Date_dt'] = pd.to_datetime(df['Date'], errors='coerce')
dups = df.duplicated(subset=['Date', 'HomeTeam', 'AwayTeam']).sum()
print(f'\nExact (Date, HomeTeam, AwayTeam) duplicates: {dups}')
print(f'Match_Status counts:\n{df["Match_Status"].value_counts(dropna=False).to_string()}')
print(f'Is_Knockout counts:\n{df["Is_Knockout"].value_counts(dropna=False).to_string()}')

df['FTHG_n'] = pd.to_numeric(df['FT_HomeScore'], errors='coerce')
df['FTAG_n'] = pd.to_numeric(df['FT_AwayScore'], errors='coerce')
print(f'Missing/Non-numeric FT_HomeScore/FT_AwayScore: {df["FTHG_n"].isna().sum()} / {df["FTAG_n"].isna().sum()}')

def audit_2way(c1, c2, name, max_ov=1.22):
    a = pd.to_numeric(df[c1], errors='coerce')
    b = pd.to_numeric(df[c2], errors='coerce')
    valid = a.notna() & b.notna() & (a > 1.0) & (b > 1.0)
    ov = (1.0/a + 1.0/b)[valid]
    low = (ov < 1.01).sum()
    high = (ov > max_ov).sum()
    print(f'  {name:8s}: present={valid.sum():4d}/{len(df)} ({100*valid.mean():.1f}%), ov<1.01={low}, ov>{max_ov}={high}, med_ov={ov.median():.4f}')

def audit_3way(c1, c2, c3, name, max_ov=1.18):
    a = pd.to_numeric(df[c1], errors='coerce')
    b = pd.to_numeric(df[c2], errors='coerce')
    c = pd.to_numeric(df[c3], errors='coerce')
    valid = a.notna() & b.notna() & c.notna() & (a > 1.0) & (b > 1.0) & (c > 1.0)
    ov = (1.0/a + 1.0/b + 1.0/c)[valid]
    low = (ov < 1.01).sum()
    high = (ov > max_ov).sum()
    print(f'  {name:8s}: present={valid.sum():4d}/{len(df)} ({100*valid.mean():.1f}%), ov<1.01={low}, ov>{max_ov}={high}, med_ov={ov.median():.4f}')

print('\nMarket Integrity Audit (ALL ROWS):')
audit_3way('FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds', '1X2', 1.18)
audit_2way('OU25_Over', 'OU25_Under', 'OU2.5', 1.22)
audit_2way('BTTS_Yes', 'BTTS_No', 'BTTS', 1.22)
audit_2way('DNB_Home', 'DNB_Away', 'DNB', 1.22)

by = pd.to_numeric(df['BTTS_Yes'], errors='coerce')
bn = pd.to_numeric(df['BTTS_No'], errors='coerce')
d1 = pd.to_numeric(df['DNB_Home'], errors='coerce')
d2 = pd.to_numeric(df['DNB_Away'], errors='coerce')
o1 = pd.to_numeric(df['FT_HomeOdds'], errors='coerce')
o2 = pd.to_numeric(df['FT_AwayOdds'], errors='coerce')
print(f'  BTTS==DNB: {((by==d1) & (bn==d2) & by.notna()).sum()}')
print(f'  BTTS==1X2: {((by==o1) & (bn==o2) & by.notna()).sum()}')
print(f'  BTTS>6.50: {((by>6.50) | (bn>6.50)).sum()}')

# Run canonical data_sanitizer
clean_df, stats = sanitize_league_dataset(df.drop(columns=['_row_num', 'Date_dt', 'FTHG_n', 'FTAG_n']), league_key='j1_league')
print('\nCanonical data_sanitizer stats:')
print(stats)

val900 = clean_df.iloc[-1200:-300]
test300 = clean_df.tail(300)
print('\n=== SPLIT & COVERAGE CHECK (900-Val + 300-Test) ===')
print(f'Clean completed matches: {len(clean_df)}')
print(f'Train ({len(clean_df)-1200}): {clean_df.iloc[0]["Date_Clean"]} -> {clean_df.iloc[-1201]["Date_Clean"]}')
print(f'Val900 (900):  {val900.iloc[0]["Date_Clean"]} -> {val900.iloc[-1]["Date_Clean"]}')
print(f'Test300 (300): {test300.iloc[0]["Date_Clean"]} -> {test300.iloc[-1]["Date_Clean"]}')

for col in ['FT_HomeOdds', 'OU25_Over', 'BTTS_Yes', 'DC_FT_1X', 'HT_HomeScore']:
    v9 = pd.to_numeric(val900[col], errors='coerce').notna().sum()
    vt = pd.to_numeric(test300[col], errors='coerce').notna().sum()
    print(f'  {col:15s}: Val900={v9}/900 ({100*v9/900:.1f}%), Test300={vt}/300 ({100*vt/300:.1f}%)')

print('\n=== J1 LEAGUE PHYSICS (BY ERA — NO TEST PEEKING) ===')
for label, s in [('TRAIN', clean_df.iloc[:-1200]), ('VAL-900', val900)]:
    h = s['FT_HomeScore'].astype(float)
    a = s['FT_AwayScore'].astype(float)
    t = h + a
    print(
        f'  {label:8s} (n={len(s):4d}): AvgG={t.mean():.3f} (H={h.mean():.3f}, A={a.mean():.3f}) | '
        f'H={100*(h>a).mean():.1f}% D={100*(h==a).mean():.1f}% A={100*(h<a).mean():.1f}% | '
        f'O2.5={100*(t>2.5).mean():.1f}% | BTTS={100*((h>0)&(a>0)).mean():.1f}% | '
        f'Var/Mean(Tot)={t.var()/t.mean():.3f}'
    )

# Check month distribution on train+val (exclude test300!)
tv = clean_df.iloc[:-300].copy()
tv['yr'] = pd.to_datetime(tv['Date_Clean']).dt.year
tv['mo'] = pd.to_datetime(tv['Date_Clean']).dt.month
print('\nMonth distribution (Train+Val):')
print(tv['mo'].value_counts().sort_index().to_string())

print('\nAnnual J1 Physics (2015 -> last full Val year):')
for yr, g in tv[tv['yr'] >= 2015].groupby('yr'):
    teams = set(g['HomeTeam']).union(set(g['AwayTeam']))
    h, a = g['FT_HomeScore'].astype(float), g['FT_AwayScore'].astype(float)
    print(f'  {yr}: {len(g):3d} matches, {len(teams):2d} teams | AvgG={(h+a).mean():.2f}, O2.5={100*((h+a)>2.5).mean():.1f}%, BTTS={100*((h>0)&(a>0)).mean():.1f}%, Draw={100*(h==a).mean():.1f}%, HWin={100*(h>a).mean():.1f}%')
