import pandas as pd
import numpy as np

chunks = []
for chunk in pd.read_csv('sports/soccer/data/soccer_historical.csv', chunksize=100000, low_memory=False):
    m = (
        chunk['Country'].astype(str).str.strip().str.lower().eq('japan')
        & chunk['Competition'].astype(str).str.strip().str.lower().eq('j1 league')
    )
    if m.any():
        chunks.append(chunk[m])

df = pd.concat(chunks, ignore_index=True)
df['Date_dt'] = pd.to_datetime(df['Date'], errors='coerce')

print('=== UNIQUE TEAMS IN 2024, 2025, 2026 ===')
for yr in [2024, 2025, 2026]:
    sub = df[df['Date_dt'].dt.year == yr]
    teams = sorted(set(sub['HomeTeam']).union(set(sub['AwayTeam'])))
    print(f'\n{yr} ({len(teams)} unique teams, {len(sub)} matches):')
    print(teams)

print('\n=== SAMPLE 2026 ROWS (FIRST 15) ===')
sub26 = df[df['Date_dt'].dt.year == 2026].sort_values('Date_dt')
cols = ['Date', 'Season', 'HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore', 'HT_HomeScore', 'HT_AwayScore', 'Penalties_HomeScore', 'Penalties_AwayScore', 'Is_Knockout', 'Went_To_ET', 'FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds']
print(sub26[cols].head(15).to_string())

print('\n=== CHECK PENALTIES / ET IN 2026 ===')
print('2026 total:', len(sub26), 'Draws:', (sub26['FT_HomeScore']==sub26['FT_AwayScore']).sum(), 'Has Pen:', sub26['Penalties_HomeScore'].notna().sum(), 'Is_KO=Yes:', (sub26['Is_Knockout']=='Yes').sum())
print('2026 by month:')
for mo, g in sub26.groupby(sub26['Date_dt'].dt.month):
    dr = (g['FT_HomeScore'] == g['FT_AwayScore']).sum()
    av = (g['FT_HomeScore'] + g['FT_AwayScore']).mean()
    pn = g['Penalties_HomeScore'].notna().sum()
    ko = (g['Is_Knockout'] == 'Yes').sum()
    print(f'  2026-{mo:02d}: n={len(g):3d}, Draws={dr:2d}, AvgG={av:.2f}, Pen={pn:2d}, KO={ko:2d}')

print('\n=== CHECK ALL-TIME TEAM NAME COUNTS (TOP 50) ===')
all_teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).value_counts()
print(f'Total unique team strings across all years: {len(all_teams)}')
print(all_teams.to_string())
