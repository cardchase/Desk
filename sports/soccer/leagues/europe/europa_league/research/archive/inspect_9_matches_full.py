"""
inspect_9_matches_full.py
"""
import pandas as pd

test_csv = "sports/soccer/leagues/europe/europa_league/data/test_slate_300.csv"
df_test = pd.read_csv(test_csv)
missing_ou_urls = df_test[df_test['OU25_Over'].isnull()]['URL'].tolist()

hist_csv = "sports/soccer/data/soccer_historical.csv"
df_h = pd.read_csv(hist_csv, low_memory=False)

sub = df_h[df_h['URL'].isin(missing_ou_urls)]
print(f"Matched {len(sub)} matches in soccer_historical.csv")
for idx, r in sub.iterrows():
    print("=" * 80)
    print(f"Match: {r['Date']} | {r['HomeTeam']} vs {r['AwayTeam']} | Score: {r['FT_HomeScore']}-{r['FT_AwayScore']}")
    print(f"1X2: {r['FT_HomeOdds']} / {r['FT_DrawOdds']} / {r['FT_AwayOdds']}")
    print(f"OU25: {r['OU25_Over']} / {r['OU25_Under']}")
    print(f"BTTS: {r['BTTS_Yes']} / {r['BTTS_No']}")
    print(f"1H 1X2: {r.get('1H_HomeOdds')} / {r.get('1H_DrawOdds')} / {r.get('1H_AwayOdds')}")
    print(f"DC: {r.get('DC_FT_1X')} / {r.get('DC_FT_X2')}")
