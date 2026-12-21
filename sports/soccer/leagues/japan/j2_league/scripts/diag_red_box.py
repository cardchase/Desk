import numpy as np, pandas as pd
df = pd.read_csv("sports/soccer/leagues/japan/j2_league/data/j2_league_clean.csv")
cnt = {}
min_g = np.zeros(len(df), dtype=int)
for i, r in df.iterrows():
    h, a = str(r["HomeTeam"]), str(r["AwayTeam"])
    min_g[i] = min(cnt.get(h, 0), cnt.get(a, 0))
    cnt[h] = cnt.get(h, 0) + 1
    cnt[a] = cnt.get(a, 0) + 1

te = df.iloc[-300:].copy().reset_index(drop=True)
te["min_prior_j2_games"] = min_g[-300:]
bets = pd.read_csv("sports/soccer/leagues/japan/j2_league/reports/j2_league_actionable_bets.csv")
print("=== ALL 11 CHAMPION v3 HOLDOUT BETS (WITH PRIOR J2 HISTORY & ACTUAL SCORE) ===")
for _, b in bets.iterrows():
    m = (te["Date_Clean"].astype(str).str[:10] == str(b["Date"])[:10]) & ((te["HomeTeam"] + " vs " + te["AwayTeam"]) == b["Match"])
    if m.any():
        row = te.loc[m].iloc[0]
        mg = int(row["min_prior_j2_games"])
        sc = f"{int(row['FT_HomeScore'])}-{int(row['FT_AwayScore'])}"
    else:
        mg, sc = -1, "?"
    print(f"  {b['Date']} | {b['Match']:<42} | {b['Market']:6s} | {b['Result']:4s} ({b['PnL']:+5.2f}u) | Score={sc} | min_J2_games={mg}")
