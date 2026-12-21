"""
recompute_pure_tournaments.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier
from lightgbm import LGBMClassifier
from scipy.stats import poisson

def frank_copula(u, v, theta=-0.78):
    if abs(theta) < 1e-6:
        return u * v
    num = (np.exp(-theta * u) - 1.0) * (np.exp(-theta * v) - 1.0)
    den = np.exp(-theta) - 1.0
    val = - (1.0 / theta) * np.log(1.0 + num / den)
    return min(max(val, 0.0), 1.0)

cache = np.load("sports/soccer/leagues/europe/europa_league/data/domain_features_cache.npz")
df_break = pd.read_csv("sports/soccer/leagues/europe/europa_league/research/uel_quad_synthesis_breakdown.csv")
df_test = pd.read_csv("sports/soccer/leagues/europe/europa_league/data/test_slate_300.csv")

X_train = cache['X_train_scaled']
X_test = cache['X_test_scaled']
y_h_train = cache['y_h_train']
y_a_train = cache['y_a_train']
y_h_test = cache['y_h_test']
y_a_test = cache['y_a_test']

y_ou_train = ((y_h_train + y_a_train) > 2.5).astype(int)
y_ou_test = ((y_h_test + y_a_test) > 2.5).astype(int)
y_btts_train = ((y_h_train > 0) & (y_a_train > 0)).astype(int)
y_btts_test = ((y_h_test > 0) & (y_a_test > 0)).astype(int)

# Real raw closing odds (NO IMPUTATION)
o_over_raw = df_test['OU25_Over'].values
o_under_raw = df_test['OU25_Under'].values
o_btts_y_raw = df_test['BTTS_Yes'].values
o_btts_n_raw = df_test['BTTS_No'].values

lh_arr = df_break['ExpGoals_Home'].values
la_arr = df_break['ExpGoals_Away'].values

# Reconstruct copula p_h, p_d, p_a
p_h_arr = []
p_d_arr = []
p_a_arr = []

for i in range(300):
    lh, la = lh_arr[i], la_arr[i]
    fx = [poisson.cdf(k, lh) for k in range(9)]
    fy = [poisson.cdf(k, la) for k in range(9)]
    mat = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
    mat /= mat.sum()
    p_h_arr.append(float(np.sum(np.tril(mat, -1))))
    p_d_arr.append(float(np.sum(np.diag(mat))))
    p_a_arr.append(float(np.sum(np.triu(mat, 1))))

p_h_arr = np.array(p_h_arr)
p_d_arr = np.array(p_d_arr)
p_a_arr = np.array(p_a_arr)

# Train Totals classifier
clf_hgb_ou = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
clf_hgb_ou.fit(X_train, y_ou_train)
p_dir_ou = clf_hgb_ou.predict_proba(X_test)[:, 1]

# Market-augmented totals
train_mkt_ou = np.full(len(X_train), 0.52)
test_mkt_ou = np.where(np.isnan(o_over_raw), 0.52, 1.0 / np.nan_to_num(o_over_raw, nan=1.92))
X_train_mkt = np.column_stack([cache['X_train_scaled'], train_mkt_ou])
X_test_mkt = np.column_stack([cache['X_test_scaled'], test_mkt_ou])

clf_mkt_ou = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
clf_mkt_ou.fit(X_train_mkt, y_ou_train)
p_mkt_ou = clf_mkt_ou.predict_proba(X_test_mkt)[:, 1]

# Simulate Totals Strat 4 strictly requiring non-null bookmaker odds
bets_ou, wins_ou, pnl_ou = 0, 0, 0.0
for i in range(300):
    if np.isnan(o_over_raw[i]) or np.isnan(o_under_raw[i]):
        continue
    p_o = p_mkt_ou[i]; p_u = 1.0 - p_o
    oodd = o_over_raw[i]; uodd = o_under_raw[i]
    act_o = (y_ou_test[i] == 1)

    pick = "PASS"; odd = 0.0; won = False
    if p_o * oodd >= 1.05 and oodd >= 1.45:
        pick = "Over 2.5"; odd = oodd; won = act_o
    elif p_u * uodd >= 1.05 and uodd >= 1.45:
        pick = "Under 2.5"; odd = uodd; won = (not act_o)

    if pick != "PASS":
        bets_ou += 1
        if won:
            wins_ou += 1
            pnl_ou += (odd - 1.0)
        else:
            pnl_ou -= 1.0

# BTTS Strat 2: Direct Binary Classifier
clf_hgb_btts = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
clf_lgb_btts = LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.03, n_estimators=150, random_state=42, verbose=-1)
clf_hgb_btts.fit(X_train, y_btts_train)
clf_lgb_btts.fit(X_train, y_btts_train)
p_dir_btts = (clf_hgb_btts.predict_proba(X_test)[:, 1] + clf_lgb_btts.predict_proba(X_test)[:, 1]) / 2.0

bets_btts, wins_btts, pnl_btts = 0, 0, 0.0
for i in range(300):
    if np.isnan(o_btts_y_raw[i]) or np.isnan(o_btts_n_raw[i]):
        continue
    p_y = p_dir_btts[i]; p_n = 1.0 - p_y
    yodd = o_btts_y_raw[i]; nodd = o_btts_n_raw[i]
    act_y = (y_btts_test[i] == 1)

    pick = "PASS"; odd = 0.0; won = False
    if p_y * yodd >= 1.05 and yodd >= 1.45:
        pick = "BTTS Yes"; odd = yodd; won = act_y
    elif p_n * nodd >= 1.05 and nodd >= 1.45:
        pick = "BTTS No"; odd = nodd; won = (not act_y)

    if pick != "PASS":
        bets_btts += 1
        if won:
            wins_btts += 1
            pnl_btts += (odd - 1.0)
        else:
            pnl_btts -= 1.0

# Stream 1: Direct 1X2 Outright (All 300 matches have 1X2 odds, 0 nulls)
h_odds = df_test['FT_HomeOdds'].values
a_odds = df_test['FT_AwayOdds'].values

bets_1x2, wins_1x2, pnl_1x2 = 0, 0, 0.0
for i in range(300):
    # Home
    if p_h_arr[i] * h_odds[i] >= 1.05 and h_odds[i] >= 1.40:
        bets_1x2 += 1
        if y_h_test[i] > y_a_test[i]:
            wins_1x2 += 1; pnl_1x2 += (h_odds[i] - 1.0)
        else:
            pnl_1x2 -= 1.0
    # Away
    if p_a_arr[i] * a_odds[i] >= 1.05 and a_odds[i] >= 1.40:
        bets_1x2 += 1
        if y_a_test[i] > y_h_test[i]:
            wins_1x2 += 1; pnl_1x2 += (a_odds[i] - 1.0)
        else:
            pnl_1x2 -= 1.0

print("=" * 80)
print("STRICT 100% AUTHENTIC BOOKMAKER LINES RESULTS (ZERO IMPUTED BETS):")
print("=" * 80)
print(f"Stream 1 (1X2 Outright):  {bets_1x2} bets | {wins_1x2} wins ({wins_1x2/bets_1x2*100:.2f}%) | Net: {pnl_1x2:+.2f}u | ROI: {pnl_1x2/bets_1x2*100:+.2f}%")
print(f"Stream 2 (Totals Strat4): {bets_ou} bets | {wins_ou} wins ({wins_ou/bets_ou*100:.2f}%) | Net: {pnl_ou:+.2f}u | ROI: {pnl_ou/bets_ou*100:+.2f}%")
print(f"Stream 3 (BTTS Strat2):   {bets_btts} bets | {wins_btts} wins ({wins_btts/bets_btts*100:.2f}%) | Net: {pnl_btts:+.2f}u | ROI: {pnl_btts/bets_btts*100:+.2f}%")
tot_bets = bets_1x2 + bets_ou + bets_btts
tot_wins = wins_1x2 + wins_ou + wins_btts
tot_pnl = pnl_1x2 + pnl_ou + pnl_btts
print(f"\nGRAND MASTER PORTFOLIO: {tot_bets} bets | {tot_wins} wins ({tot_wins/tot_bets*100:.2f}%) | Net: {tot_pnl:+.2f}u | ROI: {tot_pnl/tot_bets*100:+.2f}%")
