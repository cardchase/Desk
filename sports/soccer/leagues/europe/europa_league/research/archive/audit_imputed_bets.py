"""
audit_imputed_bets.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier
from lightgbm import LGBMClassifier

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

# Real raw odds
o_over_raw = df_test['OU25_Over'].values
o_under_raw = df_test['OU25_Under'].values
o_btts_y_raw = df_test['BTTS_Yes'].values
o_btts_n_raw = df_test['BTTS_No'].values

missing_ou_indices = np.where(np.isnan(o_over_raw))[0]
missing_btts_indices = np.where(np.isnan(o_btts_y_raw))[0]

print("Missing OU indices:", missing_ou_indices.tolist())
print("Missing BTTS indices:", missing_btts_indices.tolist())

# Totals Strat 4: Market Augmented HistGB
lh_synth = df_break['ExpGoals_Home'].values
la_synth = df_break['ExpGoals_Away'].values
p_raw_ou_train = np.load("sports/soccer/leagues/europe/europa_league/data/domain_features_cache.npz")

# Train Totals classifier
clf_hgb_ou = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
clf_hgb_ou.fit(X_train, y_ou_train)
p_dir_ou = clf_hgb_ou.predict_proba(X_test)[:, 1]

# Market implied prob where present
mkt_ou_test = np.nan_to_num(1.0 / o_over_raw, nan=0.53)
X_test_mkt = np.column_stack([p_dir_ou, mkt_ou_test])

# Let's see what happens if we simulate Strategy 4 with:
# A) Mean imputed odds (current reported)
# B) Strict Pure Bookmaker Odds (PASS when odds are missing)
o_over_imp = np.nan_to_num(o_over_raw, nan=np.nanmean(o_over_raw))
o_under_imp = np.nan_to_num(o_under_raw, nan=np.nanmean(o_under_raw))

# For BTTS Strategy 2: Direct Binary Classifier
clf_hgb_btts = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
clf_lgb_btts = LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.03, n_estimators=150, random_state=42, verbose=-1)
clf_hgb_btts.fit(X_train, y_btts_train)
clf_lgb_btts.fit(X_train, y_btts_train)
p_dir_btts = (clf_hgb_btts.predict_proba(X_test)[:, 1] + clf_lgb_btts.predict_proba(X_test)[:, 1]) / 2.0

o_by_imp = np.nan_to_num(o_btts_y_raw, nan=np.nanmean(o_btts_y_raw))
o_bn_imp = np.nan_to_num(o_btts_n_raw, nan=np.nanmean(o_btts_n_raw))

print("\n--- CHECKING TOTALS STRATEGY 4 ON THE 9 MISSING MATCHES ---")
for idx in missing_ou_indices:
    p_o = p_dir_ou[idx]; p_u = 1.0 - p_o
    oodd = o_over_imp[idx]; uodd = o_under_imp[idx]
    edge_o = p_o * oodd; edge_u = p_u * uodd
    bet = "PASS"
    if edge_o >= 1.05 and oodd >= 1.45: bet = f"Over 2.5 (p={p_o:.3f}, imp_odd={oodd:.2f})"
    elif edge_u >= 1.05 and uodd >= 1.45: bet = f"Under 2.5 (p={p_u:.3f}, imp_odd={uodd:.2f})"
    print(f"Match #{idx}: {df_test.loc[idx, 'HomeTeam']} vs {df_test.loc[idx, 'AwayTeam']} -> Bet: {bet}")

print("\n--- CHECKING BTTS STRATEGY 2 ON THE 4 MISSING MATCHES ---")
for idx in missing_btts_indices:
    p_y = p_dir_btts[idx]; p_n = 1.0 - p_y
    yodd = o_by_imp[idx]; nodd = o_bn_imp[idx]
    edge_y = p_y * yodd; edge_n = p_n * nodd
    bet = "PASS"
    if edge_y >= 1.05 and yodd >= 1.45: bet = f"BTTS Yes (p={p_y:.3f}, imp_odd={yodd:.2f})"
    elif edge_n >= 1.05 and nodd >= 1.45: bet = f"BTTS No (p={p_n:.3f}, imp_odd={nodd:.2f})"
    print(f"Match #{idx}: {df_test.loc[idx, 'HomeTeam']} vs {df_test.loc[idx, 'AwayTeam']} -> Bet: {bet}")
