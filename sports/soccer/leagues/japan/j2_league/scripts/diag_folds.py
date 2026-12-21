import pandas as pd, numpy as np
df = pd.read_csv("sports/soccer/leagues/japan/j2_league/data/j2_league_clean.csv")
n = len(df)
for fi, (fs, fe) in enumerate([(n-1200, n-900), (n-900, n-600), (n-600, n-300)]):
    sl = df.iloc[fs:fe]
    h, a = sl["FT_HomeScore"], sl["FT_AwayScore"]
    ov = ((h + a) >= 3).mean() * 100
    bt = ((h >= 1) & (a >= 1)).mean() * 100
    oo = pd.to_numeric(sl["OU25_Over"], errors="coerce")
    ou = pd.to_numeric(sl["OU25_Under"], errors="coerce")
    by = pd.to_numeric(sl["BTTS_Yes"], errors="coerce")
    bn = pd.to_numeric(sl["BTTS_No"], errors="coerce")
    ov_mkt = (1.0 / oo) / (1.0 / oo + 1.0 / ou)
    bt_mkt = (1.0 / by) / (1.0 / by + 1.0 / bn)
    print(f"Fold {fi+1} [{fs}:{fe}] {sl['Date_Clean'].min()[:10]} -> {sl['Date_Clean'].max()[:10]}")
    print(f"  Actual: O2.5={ov:4.1f}% (Mkt={ov_mkt.mean()*100:4.1f}%) | BTTS={bt:4.1f}% (Mkt={bt_mkt.mean()*100:4.1f}%) | OU_n={oo.notna().sum()} BT_n={by.notna().sum()}")
    print(f"  Med Odds: O2.5={oo.median():.2f} U2.5={ou.median():.2f} | BY={by.median():.2f} BN={bn.median():.2f}")
