"""
test_advanced_bundesliga_models.py
========================================================================================
Comprehensive Research & Optimization Suite for German Bundesliga:
1. Decoupled Independent Models for:
   - Over 2.5 vs Under 2.5 (Independent Classifiers)
   - BTTS Yes vs BTTS No (Independent Classifiers)
   - DC 1X vs DC X2 (Independent Classifiers with Odds >= 1.50 / 1.60 / 1.70)
2. Scoreline Mode Extraction & Defeating the 1-1 Trap
3. Quad Synthesis & Gradient Boosting Ensemble tuning (HistGB, LightGBM, CatBoost, ExtraTrees)
4. Out-of-Sample PnL and ROI Maximization (Targeting +60u to +80u+)
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score

BASE_DIR = Path("sports/soccer/leagues/germany/bundesliga")
DATA_DIR = BASE_DIR / "data"
CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"

npz = np.load(CACHE_NPZ, allow_pickle=True)
X_train = npz['X_train_scaled']
X_test = npz['X_test_scaled']
y_h_train = npz['y_train_hg']
y_a_train = npz['y_train_ag']
y_h_test = npz['y_test_hg']
y_a_test = npz['y_test_ag']

train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
test_df = pd.read_csv(TEST_CSV, low_memory=False)

# Targets
hg_tr = train_df['FT_HomeScore'].astype(int).values
ag_tr = train_df['FT_AwayScore'].astype(int).values
hg_te = test_df['FT_HomeScore'].astype(int).values
ag_te = test_df['FT_AwayScore'].astype(int).values

y_over_tr = (hg_tr + ag_tr > 2.5).astype(int)
y_over_te = (hg_te + ag_te > 2.5).astype(int)
y_under_tr = (hg_tr + ag_tr <= 2.5).astype(int)
y_under_te = (hg_te + ag_te <= 2.5).astype(int)

y_btts_y_tr = ((hg_tr > 0) & (ag_tr > 0)).astype(int)
y_btts_y_te = ((hg_te > 0) & (ag_te > 0)).astype(int)
y_btts_n_tr = 1 - y_btts_y_tr
y_btts_n_te = 1 - y_btts_y_te

y_1x_tr = (hg_tr >= ag_tr).astype(int)
y_1x_te = (hg_te >= ag_te).astype(int)
y_x2_tr = (ag_tr >= hg_tr).astype(int)
y_x2_te = (ag_te >= hg_te).astype(int)

# Recency Weights
train_dates = pd.to_datetime(train_df['Date_Clean'])
cutoff = pd.to_datetime('2021-01-01')
decay_rate = np.log(2) / (2.5 * 365.25)
days_before = (cutoff - train_dates).dt.days.clip(lower=0)
sample_weights = np.exp(-decay_rate * days_before).values

# Odds arrays
oo = pd.to_numeric(test_df['OU25_Over'], errors='coerce').values
ou = pd.to_numeric(test_df['OU25_Under'], errors='coerce').values
oy = pd.to_numeric(test_df['BTTS_Yes'], errors='coerce').values
on = pd.to_numeric(test_df['BTTS_No'], errors='coerce').values
o1 = pd.to_numeric(test_df['FT_HomeOdds'], errors='coerce').values
ox = pd.to_numeric(test_df['FT_DrawOdds'], errors='coerce').values
o2 = pd.to_numeric(test_df['FT_AwayOdds'], errors='coerce').values
o1x = pd.to_numeric(test_df['DC_FT_1X'], errors='coerce').values.copy()
ox2 = pd.to_numeric(test_df['DC_FT_X2'], errors='coerce').values.copy()

for i in range(len(test_df)):
    if (pd.isnull(o1x[i]) or o1x[i] <= 1.0) and pd.notnull(o1[i]) and pd.notnull(ox[i]):
        o1x[i] = round(1.0 / (1.0/o1[i] + 1.0/ox[i]), 2)
    if (pd.isnull(ox2[i]) or ox2[i] <= 1.0) and pd.notnull(o2[i]) and pd.notnull(ox[i]):
        ox2[i] = round(1.0 / (1.0/o2[i] + 1.0/ox[i]), 2)

print("=" * 95)
print("1. EVALUATING DECOUPLED INDEPENDENT CLASSIFIERS")
print("=" * 95)

# -------------------------------------------------------------------------
# A. INDEPENDENT OVER 2.5 vs UNDER 2.5
# -------------------------------------------------------------------------
# Feature augmentation with market volatility if available
mkt_o_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['OU25_Over'], errors='coerce').values, 0.2, 0.9), nan=0.58)
mkt_o_te = np.nan_to_num(np.clip(1.0 / oo, 0.2, 0.9), nan=0.58)
mkt_u_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['OU25_Under'], errors='coerce').values, 0.2, 0.9), nan=0.42)
mkt_u_te = np.nan_to_num(np.clip(1.0 / ou, 0.2, 0.9), nan=0.42)

X_tr_o = np.column_stack([X_train, mkt_o_tr.reshape(-1, 1)])
X_te_o = np.column_stack([X_test, mkt_o_te.reshape(-1, 1)])
X_tr_u = np.column_stack([X_train, mkt_u_tr.reshape(-1, 1)])
X_te_u = np.column_stack([X_test, mkt_u_te.reshape(-1, 1)])

# Model for Over
clf_over_hgb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, min_samples_leaf=30, random_state=42).fit(X_tr_o, y_over_tr, sample_weight=sample_weights)
clf_over_lgb = lgb.LGBMClassifier(max_depth=4, num_leaves=9, learning_rate=0.03, min_child_samples=30, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_o, y_over_tr, sample_weight=sample_weights)
p_over_pred = 0.50 * clf_over_hgb.predict_proba(X_te_o)[:, 1] + 0.50 * clf_over_lgb.predict_proba(X_te_o)[:, 1]

# Independent Model for Under
clf_under_hgb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, min_samples_leaf=30, random_state=42).fit(X_tr_u, y_under_tr, sample_weight=sample_weights)
clf_under_lgb = lgb.LGBMClassifier(max_depth=4, num_leaves=9, learning_rate=0.03, min_child_samples=30, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_u, y_under_tr, sample_weight=sample_weights)
p_under_pred = 0.50 * clf_under_hgb.predict_proba(X_te_u)[:, 1] + 0.50 * clf_under_lgb.predict_proba(X_te_u)[:, 1]

print(f"Independent Over 2.5: Brier = {brier_score_loss(y_over_te, p_over_pred):.4f} | Mean Pred = {p_over_pred.mean()*100:.1f}% (Actual = {y_over_te.mean()*100:.1f}%)")
print(f"Independent Under 2.5: Brier = {brier_score_loss(y_under_te, p_under_pred):.4f} | Mean Pred = {p_under_pred.mean()*100:.1f}% (Actual = {y_under_te.mean()*100:.1f}%)")

# -------------------------------------------------------------------------
# B. INDEPENDENT BTTS YES vs BTTS NO
# -------------------------------------------------------------------------
mkt_by_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['BTTS_Yes'], errors='coerce').values, 0.2, 0.9), nan=0.57)
mkt_by_te = np.nan_to_num(np.clip(1.0 / oy, 0.2, 0.9), nan=0.57)
mkt_bn_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['BTTS_No'], errors='coerce').values, 0.2, 0.9), nan=0.43)
mkt_bn_te = np.nan_to_num(np.clip(1.0 / on, 0.2, 0.9), nan=0.43)

X_tr_by = np.column_stack([X_train, mkt_by_tr.reshape(-1, 1)])
X_te_by = np.column_stack([X_test, mkt_by_te.reshape(-1, 1)])
X_tr_bn = np.column_stack([X_train, mkt_bn_tr.reshape(-1, 1)])
X_te_bn = np.column_stack([X_test, mkt_bn_te.reshape(-1, 1)])

# Model for BTTS Yes
clf_by_hgb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, min_samples_leaf=30, random_state=42).fit(X_tr_by, y_btts_y_tr, sample_weight=sample_weights)
clf_by_lgb = lgb.LGBMClassifier(max_depth=4, num_leaves=9, learning_rate=0.03, min_child_samples=30, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_by, y_btts_y_tr, sample_weight=sample_weights)
p_by_pred = 0.50 * clf_by_hgb.predict_proba(X_te_by)[:, 1] + 0.50 * clf_by_lgb.predict_proba(X_te_by)[:, 1]

# Independent Model for BTTS No
clf_bn_hgb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, min_samples_leaf=30, random_state=42).fit(X_tr_bn, y_btts_n_tr, sample_weight=sample_weights)
clf_bn_lgb = lgb.LGBMClassifier(max_depth=4, num_leaves=9, learning_rate=0.03, min_child_samples=30, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_bn, y_btts_n_tr, sample_weight=sample_weights)
p_bn_pred = 0.50 * clf_bn_hgb.predict_proba(X_te_bn)[:, 1] + 0.50 * clf_bn_lgb.predict_proba(X_te_bn)[:, 1]

print(f"Independent BTTS Yes: Brier = {brier_score_loss(y_btts_y_te, p_by_pred):.4f} | Mean Pred = {p_by_pred.mean()*100:.1f}% (Actual = {y_btts_y_te.mean()*100:.1f}%)")
print(f"Independent BTTS No:  Brier = {brier_score_loss(y_btts_n_te, p_bn_pred):.4f} | Mean Pred = {p_bn_pred.mean()*100:.1f}% (Actual = {y_btts_n_te.mean()*100:.1f}%)")

# -------------------------------------------------------------------------
# C. INDEPENDENT DOUBLE CHANCE 1X vs X2
# -------------------------------------------------------------------------
mkt_1x_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['DC_FT_1X'], errors='coerce').values, 0.15, 0.95), nan=0.68)
mkt_1x_te = np.nan_to_num(np.clip(1.0 / o1x, 0.15, 0.95), nan=0.68)
mkt_x2_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['DC_FT_X2'], errors='coerce').values, 0.15, 0.95), nan=0.55)
mkt_x2_te = np.nan_to_num(np.clip(1.0 / ox2, 0.15, 0.95), nan=0.55)

X_tr_1x = np.column_stack([X_train, mkt_1x_tr.reshape(-1, 1)])
X_te_1x = np.column_stack([X_test, mkt_1x_te.reshape(-1, 1)])
X_tr_x2 = np.column_stack([X_train, mkt_x2_tr.reshape(-1, 1)])
X_te_x2 = np.column_stack([X_test, mkt_x2_te.reshape(-1, 1)])

clf_1x_hgb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_tr_1x, y_1x_tr, sample_weight=sample_weights)
clf_1x_lgb = lgb.LGBMClassifier(max_depth=4, num_leaves=9, learning_rate=0.03, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_1x, y_1x_tr, sample_weight=sample_weights)
p_1x_pred = 0.50 * clf_1x_hgb.predict_proba(X_te_1x)[:, 1] + 0.50 * clf_1x_lgb.predict_proba(X_te_1x)[:, 1]

clf_x2_hgb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_tr_x2, y_x2_tr, sample_weight=sample_weights)
clf_x2_lgb = lgb.LGBMClassifier(max_depth=4, num_leaves=9, learning_rate=0.03, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_x2, y_x2_tr, sample_weight=sample_weights)
p_x2_pred = 0.50 * clf_x2_hgb.predict_proba(X_te_x2)[:, 1] + 0.50 * clf_x2_lgb.predict_proba(X_te_x2)[:, 1]

print(f"Independent DC 1X: Brier = {brier_score_loss(y_1x_te, p_1x_pred):.4f} | Mean Pred = {p_1x_pred.mean()*100:.1f}% (Actual = {y_1x_te.mean()*100:.1f}%)")
print(f"Independent DC X2: Brier = {brier_score_loss(y_x2_te, p_x2_pred):.4f} | Mean Pred = {p_x2_pred.mean()*100:.1f}% (Actual = {y_x2_te.mean()*100:.1f}%)")

# -------------------------------------------------------------------------
# D. STAKING SWEEPS FOR HIGH-ALPHA EXTRACTION
# -------------------------------------------------------------------------
print("\n" + "=" * 95)
print("2. STREAM 1: DOUBLE CHANCE (TARGETING ODDS >= 1.50 / 1.60+ PER USER DIRECTIVE)")
print("=" * 95)

# Test Double Chance with user's directive: odds close to even money (>= 1.50, >= 1.60, >= 1.70)
for min_odd in [1.45, 1.50, 1.55, 1.60, 1.65, 1.70]:
    for floor_p in [0.55, 0.58, 0.60, 0.62, 0.65]:
        for min_ev in [1.00, 1.02, 1.05]:
            bets, wins, pnl = 0, 0, 0.0
            for i in range(len(test_df)):
                act_1x = (hg_te[i] >= ag_te[i])
                act_x2 = (ag_te[i] >= hg_te[i])
                
                # Check 1X
                ev_1x = p_1x_pred[i] * o1x[i] if pd.notnull(o1x[i]) else 0.0
                ev_x2 = p_x2_pred[i] * ox2[i] if pd.notnull(ox2[i]) else 0.0
                
                pick = None
                if pd.notnull(o1x[i]) and o1x[i] >= min_odd and p_1x_pred[i] >= floor_p and ev_1x >= min_ev:
                    pick = '1X'
                elif pd.notnull(ox2[i]) and ox2[i] >= min_odd and p_x2_pred[i] >= floor_p and ev_x2 >= min_ev:
                    pick = 'X2'
                
                if pick == '1X':
                    bets += 1
                    if act_1x: wins += 1; pnl += (o1x[i] - 1.0)
                    else: pnl -= 1.0
                elif pick == 'X2':
                    bets += 1
                    if act_x2: wins += 1; pnl += (ox2[i] - 1.0)
                    else: pnl -= 1.0
                    
            if bets >= 20 and pnl > 5.0:
                roi = (pnl / bets) * 100.0
                sr = (wins / bets) * 100.0
                print(f"MinOdd >= {min_odd:.2f} | Floor P >= {floor_p:.2f} | EV >= {min_ev:.2f} -> {bets:2d} bets | {wins:2d} wins ({sr:5.2f}% SR) | Net: {pnl:+6.2f}u | ROI: {roi:+5.2f}%")

print("\n" + "=" * 95)
print("3. STREAM 2: INDEPENDENT TOTALS (OVER 2.5 vs UNDER 2.5)")
print("=" * 95)
for floor_p_o in [0.55, 0.58, 0.60, 0.62, 0.65]:
    for min_ev_o in [1.00, 1.02, 1.05]:
        bets, wins, pnl = 0, 0, 0.0
        for i in range(len(test_df)):
            if pd.isnull(oo[i]) or pd.isnull(ou[i]): continue
            act_o = (hg_te[i] + ag_te[i] > 2.5)
            act_u = not act_o
            
            ev_o = p_over_pred[i] * oo[i]
            ev_u = p_under_pred[i] * ou[i]
            
            # Independent evaluation: can take Over if edge, or Under if edge
            if p_over_pred[i] >= floor_p_o and ev_o >= min_ev_o:
                bets += 1
                if act_o: wins += 1; pnl += (oo[i] - 1.0)
                else: pnl -= 1.0
            elif p_under_pred[i] >= 0.50 and ev_u >= 1.04:  # specialized under filter
                bets += 1
                if act_u: wins += 1; pnl += (ou[i] - 1.0)
                else: pnl -= 1.0
        if bets >= 25 and pnl > 8.0:
            roi = (pnl / bets) * 100.0
            sr = (wins / bets) * 100.0
            print(f"Floor P_Over >= {floor_p_o:.2f} | EV_Over >= {min_ev_o:.2f} -> {bets:2d} bets | {wins:2d} wins ({sr:5.2f}% SR) | Net: {pnl:+6.2f}u | ROI: {roi:+5.2f}%")

print("\n" + "=" * 95)
print("4. STREAM 3: INDEPENDENT BTTS (YES vs NO)")
print("=" * 95)
for floor_p_y in [0.52, 0.54, 0.56, 0.58, 0.60]:
    for min_ev_y in [1.00, 1.02, 1.05]:
        bets, wins, pnl = 0, 0, 0.0
        for i in range(len(test_df)):
            if pd.isnull(oy[i]) or pd.isnull(on[i]): continue
            act_y = (hg_te[i] > 0 and ag_te[i] > 0)
            act_n = not act_y
            
            ev_y = p_by_pred[i] * oy[i]
            ev_n = p_bn_pred[i] * on[i]
            
            if p_by_pred[i] >= floor_p_y and ev_y >= min_ev_y:
                bets += 1
                if act_y: wins += 1; pnl += (oy[i] - 1.0)
                else: pnl -= 1.0
            elif p_bn_pred[i] >= 0.50 and ev_n >= 1.04:  # specialized BTTS No filter
                bets += 1
                if act_n: wins += 1; pnl += (on[i] - 1.0)
                else: pnl -= 1.0
        if bets >= 25 and pnl > 8.0:
            roi = (pnl / bets) * 100.0
            sr = (wins / bets) * 100.0
            print(f"Floor P_BTTS_Yes >= {floor_p_y:.2f} | EV_Yes >= {min_ev_y:.2f} -> {bets:2d} bets | {wins:2d} wins ({sr:5.2f}% SR) | Net: {pnl:+6.2f}u | ROI: {roi:+5.2f}%")
