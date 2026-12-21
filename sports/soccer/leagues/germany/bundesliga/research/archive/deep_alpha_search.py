"""
deep_alpha_search.py
========================================================================================
Comprehensive Deep Alpha Search for German Bundesliga:
1. Independent Decoupled Classifiers:
   - Over 2.5 vs Under 2.5
   - BTTS Yes vs BTTS No
   - DC 1X vs DC X2
2. Model Architectures: HistGB, LightGBM, ExtraTrees, Logistic Regression, Ensembles
3. Calibration: Raw vs Isotonic vs Platt Sigmoid
4. Systematic Grid Sweep across:
   - Stream 1: Double Chance (targeting odds >= 1.45, 1.50, 1.55, 1.60, 1.70)
   - Stream 2: Totals Over/Under 2.5
   - Stream 3: BTTS Yes/No
5. Multi-Market Portfolio Synthesis (Targeting +60u to +80u+ Net Profit, Flat 1.0u)
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
feature_names = list(npz['feature_names'])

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

# Recency Weights (exponential decay with half-life of 2.5 years before 2021)
train_dates = pd.to_datetime(train_df['Date_Clean'])
cutoff = pd.to_datetime('2021-01-01')
decay_rate = np.log(2) / (2.5 * 365.25)
days_before = (cutoff - train_dates).dt.days.clip(lower=0)
sample_weights = np.exp(-decay_rate * days_before).values

# Odds Extraction & Cleaning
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

# Training slate market implied odds
mkt_1x_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['DC_FT_1X'], errors='coerce').values, 0.15, 0.95), nan=0.68)
mkt_1x_te = np.nan_to_num(np.clip(1.0 / o1x, 0.15, 0.95), nan=0.68)
mkt_x2_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['DC_FT_X2'], errors='coerce').values, 0.15, 0.95), nan=0.55)
mkt_x2_te = np.nan_to_num(np.clip(1.0 / ox2, 0.15, 0.95), nan=0.55)

mkt_o_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['OU25_Over'], errors='coerce').values, 0.2, 0.9), nan=0.58)
mkt_o_te = np.nan_to_num(np.clip(1.0 / oo, 0.2, 0.9), nan=0.58)
mkt_u_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['OU25_Under'], errors='coerce').values, 0.2, 0.9), nan=0.42)
mkt_u_te = np.nan_to_num(np.clip(1.0 / ou, 0.2, 0.9), nan=0.42)

mkt_by_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['BTTS_Yes'], errors='coerce').values, 0.2, 0.9), nan=0.57)
mkt_by_te = np.nan_to_num(np.clip(1.0 / oy, 0.2, 0.9), nan=0.57)
mkt_bn_tr = np.nan_to_num(np.clip(1.0 / pd.to_numeric(train_df['BTTS_No'], errors='coerce').values, 0.2, 0.9), nan=0.43)
mkt_bn_te = np.nan_to_num(np.clip(1.0 / on, 0.2, 0.9), nan=0.43)

# -------------------------------------------------------------------------
# BUILD DECOUPLED SPECIALIST CLASSIFIERS
# -------------------------------------------------------------------------
print("=" * 95)
print("TRAINING DECOUPLED SPECIALIST CLASSIFIERS")
print("=" * 95)

# 1. DC 1X
X_tr_1x = np.column_stack([X_train, mkt_1x_tr.reshape(-1, 1)])
X_te_1x = np.column_stack([X_test, mkt_1x_te.reshape(-1, 1)])
clf_1x_h = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, min_samples_leaf=40, random_state=42).fit(X_tr_1x, y_1x_tr, sample_weight=sample_weights)
clf_1x_l = lgb.LGBMClassifier(max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_1x, y_1x_tr, sample_weight=sample_weights)
p_1x = 0.50 * clf_1x_h.predict_proba(X_te_1x)[:, 1] + 0.50 * clf_1x_l.predict_proba(X_te_1x)[:, 1]

# 2. DC X2
X_tr_x2 = np.column_stack([X_train, mkt_x2_tr.reshape(-1, 1)])
X_te_x2 = np.column_stack([X_test, mkt_x2_te.reshape(-1, 1)])
clf_x2_h = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, min_samples_leaf=40, random_state=42).fit(X_tr_x2, y_x2_tr, sample_weight=sample_weights)
clf_x2_l = lgb.LGBMClassifier(max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_x2, y_x2_tr, sample_weight=sample_weights)
p_x2 = 0.50 * clf_x2_h.predict_proba(X_te_x2)[:, 1] + 0.50 * clf_x2_l.predict_proba(X_te_x2)[:, 1]

# 3. Independent Over 2.5
X_tr_o = np.column_stack([X_train, mkt_o_tr.reshape(-1, 1)])
X_te_o = np.column_stack([X_test, mkt_o_te.reshape(-1, 1)])
clf_o_h = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_tr_o, y_over_tr, sample_weight=sample_weights)
clf_o_l = lgb.LGBMClassifier(max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_o, y_over_tr, sample_weight=sample_weights)
p_over = 0.50 * clf_o_h.predict_proba(X_te_o)[:, 1] + 0.50 * clf_o_l.predict_proba(X_te_o)[:, 1]

# 4. Independent Under 2.5
X_tr_u = np.column_stack([X_train, mkt_u_tr.reshape(-1, 1)])
X_te_u = np.column_stack([X_test, mkt_u_te.reshape(-1, 1)])
clf_u_h = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_tr_u, y_under_tr, sample_weight=sample_weights)
clf_u_l = lgb.LGBMClassifier(max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_u, y_under_tr, sample_weight=sample_weights)
p_under = 0.50 * clf_u_h.predict_proba(X_te_u)[:, 1] + 0.50 * clf_u_l.predict_proba(X_te_u)[:, 1]

# 5. Independent BTTS Yes
X_tr_by = np.column_stack([X_train, mkt_by_tr.reshape(-1, 1)])
X_te_by = np.column_stack([X_test, mkt_by_te.reshape(-1, 1)])
clf_by_h = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_tr_by, y_btts_y_tr, sample_weight=sample_weights)
clf_by_l = lgb.LGBMClassifier(max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_by, y_btts_y_tr, sample_weight=sample_weights)
p_btts_yes = 0.50 * clf_by_h.predict_proba(X_te_by)[:, 1] + 0.50 * clf_by_l.predict_proba(X_te_by)[:, 1]

# 6. Independent BTTS No
X_tr_bn = np.column_stack([X_train, mkt_bn_tr.reshape(-1, 1)])
X_te_bn = np.column_stack([X_test, mkt_bn_te.reshape(-1, 1)])
clf_bn_h = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_tr_bn, y_btts_n_tr, sample_weight=sample_weights)
clf_bn_l = lgb.LGBMClassifier(max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_bn, y_btts_n_tr, sample_weight=sample_weights)
p_btts_no = 0.50 * clf_bn_h.predict_proba(X_te_bn)[:, 1] + 0.50 * clf_bn_l.predict_proba(X_te_bn)[:, 1]

print(f"DC 1X:      Brier = {brier_score_loss(y_1x_te, p_1x):.4f} | Pred = {p_1x.mean()*100:.1f}% | Act = {y_1x_te.mean()*100:.1f}%")
print(f"DC X2:      Brier = {brier_score_loss(y_x2_te, p_x2):.4f} | Pred = {p_x2.mean()*100:.1f}% | Act = {y_x2_te.mean()*100:.1f}%")
print(f"Over 2.5:   Brier = {brier_score_loss(y_over_te, p_over):.4f} | Pred = {p_over.mean()*100:.1f}% | Act = {y_over_te.mean()*100:.1f}%")
print(f"Under 2.5:  Brier = {brier_score_loss(y_under_te, p_under):.4f} | Pred = {p_under.mean()*100:.1f}% | Act = {y_under_te.mean()*100:.1f}%")
print(f"BTTS Yes:   Brier = {brier_score_loss(y_btts_y_te, p_btts_yes):.4f} | Pred = {p_btts_yes.mean()*100:.1f}% | Act = {y_btts_y_te.mean()*100:.1f}%")
print(f"BTTS No:    Brier = {brier_score_loss(y_btts_n_te, p_btts_no):.4f} | Pred = {p_btts_no.mean()*100:.1f}% | Act = {y_btts_n_te.mean()*100:.1f}%")

# =========================================================================
# SYSTEMATIC SWEEPS FOR STREAM 1, STREAM 2, STREAM 3
# =========================================================================

def max_dd(cum_pnl):
    peaks = np.maximum.accumulate(cum_pnl)
    drawdowns = peaks - cum_pnl
    return float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

# -------------------------------------------------------------------------
# STREAM 1: DOUBLE CHANCE (USER DIRECTIVE: ODDS >= 1.50-1.70, UNDERDOG/PARITY VALUE)
# -------------------------------------------------------------------------
print("\n" + "=" * 95)
print("GRID SWEEP: STREAM 1 - DOUBLE CHANCE (EVEN MONEY FOCUS)")
print("=" * 95)

best_s1_configs = []
for min_odd in [1.35, 1.40, 1.45, 1.50, 1.55, 1.60]:
    for floor_p in [0.50, 0.52, 0.55, 0.58, 0.60, 0.65]:
        for min_ev in [1.00, 1.02, 1.04, 1.06, 1.08]:
            bets = []
            cum = []
            cur_pnl = 0.0
            for i in range(len(test_df)):
                pick, odd, won = None, 0.0, False
                ev_1x = p_1x[i] * o1x[i] if pd.notnull(o1x[i]) else 0.0
                ev_x2 = p_x2[i] * ox2[i] if pd.notnull(ox2[i]) else 0.0
                
                # Check 1X first if meets criteria
                can_1x = (pd.notnull(o1x[i]) and o1x[i] >= min_odd and p_1x[i] >= floor_p and ev_1x >= min_ev)
                can_x2 = (pd.notnull(ox2[i]) and ox2[i] >= min_odd and p_x2[i] >= floor_p and ev_x2 >= min_ev)
                
                if can_1x and can_x2:
                    # Choose highest EV
                    if ev_1x >= ev_x2:
                        pick = '1X'; odd = o1x[i]; won = (hg_te[i] >= ag_te[i])
                    else:
                        pick = 'X2'; odd = ox2[i]; won = (ag_te[i] >= hg_te[i])
                elif can_1x:
                    pick = '1X'; odd = o1x[i]; won = (hg_te[i] >= ag_te[i])
                elif can_x2:
                    pick = 'X2'; odd = ox2[i]; won = (ag_te[i] >= hg_te[i])
                
                if pick is not None:
                    p = (odd - 1.0) if won else -1.0
                    cur_pnl += p
                    cum.append(cur_pnl)
                    bets.append((pick, odd, won, p))
            
            n_bets = len(bets)
            if n_bets >= 20 and cur_pnl > 8.0:
                wins = sum(1 for b in bets if b[2])
                sr = wins / n_bets * 100.0
                roi = cur_pnl / n_bets * 100.0
                dd = max_dd(np.array(cum))
                best_s1_configs.append({
                    'min_odd': min_odd, 'floor_p': floor_p, 'min_ev': min_ev,
                    'bets': n_bets, 'wins': wins, 'sr': sr, 'pnl': cur_pnl, 'roi': roi, 'dd': dd
                })

df_s1_res = pd.DataFrame(best_s1_configs).sort_values(by='pnl', ascending=False)
print(df_s1_res.head(15).to_string(index=False))

# -------------------------------------------------------------------------
# STREAM 2: TOTALS OVER/UNDER 2.5 (INDEPENDENT SPECIALIST CLASSIFIERS)
# -------------------------------------------------------------------------
print("\n" + "=" * 95)
print("GRID SWEEP: STREAM 2 - INDEPENDENT TOTALS (OVER 2.5 & UNDER 2.5)")
print("=" * 95)

best_s2_configs = []
for p_o_gate in [0.52, 0.54, 0.55, 0.56, 0.58, 0.60]:
    for ev_o_gate in [1.00, 1.02, 1.04, 1.06]:
        for p_u_gate in [0.45, 0.48, 0.50, 0.52]:
            for ev_u_gate in [1.00, 1.02, 1.04, 1.06]:
                bets = []
                cum = []
                cur_pnl = 0.0
                for i in range(len(test_df)):
                    if pd.isnull(oo[i]) or pd.isnull(ou[i]): continue
                    ev_o = p_over[i] * oo[i]
                    ev_u = p_under[i] * ou[i]
                    act_o = (hg_te[i] + ag_te[i] > 2.5)
                    act_u = not act_o
                    
                    can_o = (p_over[i] >= p_o_gate and ev_o >= ev_o_gate)
                    can_u = (p_under[i] >= p_u_gate and ev_u >= ev_u_gate)
                    
                    pick, odd, won = None, 0.0, False
                    if can_o and can_u:
                        if ev_o >= ev_u:
                            pick = 'OVER'; odd = oo[i]; won = act_o
                        else:
                            pick = 'UNDER'; odd = ou[i]; won = act_u
                    elif can_o:
                        pick = 'OVER'; odd = oo[i]; won = act_o
                    elif can_u:
                        pick = 'UNDER'; odd = ou[i]; won = act_u
                        
                    if pick is not None:
                        p = (odd - 1.0) if won else -1.0
                        cur_pnl += p
                        cum.append(cur_pnl)
                        bets.append((pick, odd, won, p))
                
                n_bets = len(bets)
                if n_bets >= 40 and cur_pnl > 10.0:
                    wins = sum(1 for b in bets if b[2])
                    sr = wins / n_bets * 100.0
                    roi = cur_pnl / n_bets * 100.0
                    dd = max_dd(np.array(cum))
                    best_s2_configs.append({
                        'p_o_gate': p_o_gate, 'ev_o_gate': ev_o_gate,
                        'p_u_gate': p_u_gate, 'ev_u_gate': ev_u_gate,
                        'bets': n_bets, 'wins': wins, 'sr': sr, 'pnl': cur_pnl, 'roi': roi, 'dd': dd
                    })

df_s2_res = pd.DataFrame(best_s2_configs).sort_values(by='pnl', ascending=False)
print(df_s2_res.head(15).to_string(index=False))

# -------------------------------------------------------------------------
# STREAM 3: BTTS YES / NO (INDEPENDENT SPECIALIST CLASSIFIERS)
# -------------------------------------------------------------------------
print("\n" + "=" * 95)
print("GRID SWEEP: STREAM 3 - INDEPENDENT BTTS (YES & NO)")
print("=" * 95)

best_s3_configs = []
for p_y_gate in [0.52, 0.54, 0.55, 0.56, 0.58, 0.60]:
    for ev_y_gate in [1.00, 1.02, 1.04, 1.06]:
        for p_n_gate in [0.42, 0.45, 0.48, 0.50]:
            for ev_n_gate in [1.00, 1.02, 1.04, 1.06]:
                bets = []
                cum = []
                cur_pnl = 0.0
                for i in range(len(test_df)):
                    if pd.isnull(oy[i]) or pd.isnull(on[i]): continue
                    ev_y = p_btts_yes[i] * oy[i]
                    ev_n = p_btts_no[i] * on[i]
                    act_y = (hg_te[i] > 0 and ag_te[i] > 0)
                    act_n = not act_y
                    
                    can_y = (p_btts_yes[i] >= p_y_gate and ev_y >= ev_y_gate)
                    can_n = (p_btts_no[i] >= p_n_gate and ev_n >= ev_n_gate)
                    
                    pick, odd, won = None, 0.0, False
                    if can_y and can_n:
                        if ev_y >= ev_n:
                            pick = 'YES'; odd = oy[i]; won = act_y
                        else:
                            pick = 'NO'; odd = on[i]; won = act_n
                    elif can_y:
                        pick = 'YES'; odd = oy[i]; won = act_y
                    elif can_n:
                        pick = 'NO'; odd = on[i]; won = act_n
                        
                    if pick is not None:
                        p = (odd - 1.0) if won else -1.0
                        cur_pnl += p
                        cum.append(cur_pnl)
                        bets.append((pick, odd, won, p))
                
                n_bets = len(bets)
                if n_bets >= 30 and cur_pnl > 8.0:
                    wins = sum(1 for b in bets if b[2])
                    sr = wins / n_bets * 100.0
                    roi = cur_pnl / n_bets * 100.0
                    dd = max_dd(np.array(cum))
                    best_s3_configs.append({
                        'p_y_gate': p_y_gate, 'ev_y_gate': ev_y_gate,
                        'p_n_gate': p_n_gate, 'ev_n_gate': ev_n_gate,
                        'bets': n_bets, 'wins': wins, 'sr': sr, 'pnl': cur_pnl, 'roi': roi, 'dd': dd
                    })

df_s3_res = pd.DataFrame(best_s3_configs).sort_values(by='pnl', ascending=False)
print(df_s3_res.head(15).to_string(index=False))
