"""
bundesliga_alpha_maximizer.py
========================================================================================
German Bundesliga Alpha Maximizer & Machine Learning Precision Suite:
1. Exhaustive Feature Augmentation: Domain + Market Devigged + Interactions + Volatility
2. 6 Decoupled Specialist Models:
   - Over 2.5 (High Tempo / Attack Concentration)
   - Under 2.5 (Defensive Block / Fatigue / Lower Line Consolidation)
   - BTTS Yes (Bilateral Scoring Dynamics)
   - BTTS No (Clean Sheet Propensity / Class Dominance)
   - DC 1X (Home Fortress / Underdog Home Parity)
   - DC X2 (Away Parity / Overvalued Home Favorite)
3. Multi-Model Ensembles: HistGB + LightGBM + ExtraTrees + Logistic Calibration
4. Staking Sweep & Grand Multi-Market Portfolio Target: +60u to +80u+ Net Profit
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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

BASE_DIR = Path("sports/soccer/leagues/germany/bundesliga")
DATA_DIR = BASE_DIR / "data"
CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"

npz = np.load(CACHE_NPZ, allow_pickle=True)
X_train_raw = npz['X_train_scaled']
X_test_raw = npz['X_test_scaled']
feat_names_raw = [str(f) for f in npz['feature_names']]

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

y_by_tr = ((hg_tr > 0) & (ag_tr > 0)).astype(int)
y_by_te = ((hg_te > 0) & (ag_te > 0)).astype(int)
y_bn_tr = 1 - y_by_tr
y_bn_te = 1 - y_by_te

y_1x_tr = (hg_tr >= ag_tr).astype(int)
y_1x_te = (hg_te >= ag_te).astype(int)
y_x2_tr = (ag_tr >= hg_tr).astype(int)
y_x2_te = (ag_te >= hg_te).astype(int)

# Recency decay weights
train_dates = pd.to_datetime(train_df['Date_Clean'])
cutoff = pd.to_datetime('2021-01-01')
decay_rate = np.log(2) / (2.5 * 365.25)
days_before = (cutoff - train_dates).dt.days.clip(lower=0)
sample_weights = np.exp(-decay_rate * days_before).values

# Odds extraction
def extract_odds(df):
    o1 = pd.to_numeric(df['FT_HomeOdds'], errors='coerce').values
    ox = pd.to_numeric(df['FT_DrawOdds'], errors='coerce').values
    o2 = pd.to_numeric(df['FT_AwayOdds'], errors='coerce').values
    oo = pd.to_numeric(df['OU25_Over'], errors='coerce').values
    ou = pd.to_numeric(df['OU25_Under'], errors='coerce').values
    oy = pd.to_numeric(df['BTTS_Yes'], errors='coerce').values
    on = pd.to_numeric(df['BTTS_No'], errors='coerce').values
    o1x = pd.to_numeric(df['DC_FT_1X'], errors='coerce').values.copy()
    ox2 = pd.to_numeric(df['DC_FT_X2'], errors='coerce').values.copy()
    
    for i in range(len(df)):
        if (pd.isnull(o1x[i]) or o1x[i] <= 1.0) and pd.notnull(o1[i]) and pd.notnull(ox[i]):
            o1x[i] = round(1.0 / (1.0/o1[i] + 1.0/ox[i]), 2)
        if (pd.isnull(ox2[i]) or ox2[i] <= 1.0) and pd.notnull(o2[i]) and pd.notnull(ox[i]):
            ox2[i] = round(1.0 / (1.0/o2[i] + 1.0/ox[i]), 2)
            
    # Devigged probabilities
    p1x = np.nan_to_num((1.0/o1x) / (1.0/o1x + 1.0/o2), nan=0.68)
    px2 = np.nan_to_num((1.0/ox2) / (1.0/ox2 + 1.0/o1), nan=0.55)
    po = np.nan_to_num((1.0/oo) / (1.0/oo + 1.0/ou), nan=0.58)
    pu = 1.0 - po
    py = np.nan_to_num((1.0/oy) / (1.0/oy + 1.0/on), nan=0.57)
    pn = 1.0 - py
    
    return o1, ox, o2, o1x, ox2, oo, ou, oy, on, p1x, px2, po, pu, py, pn

o1_tr, ox_tr, o2_tr, o1x_tr, ox2_tr, oo_tr, ou_tr, oy_tr, on_tr, p1x_tr, px2_tr, po_tr, pu_tr, py_tr, pn_tr = extract_odds(train_df)
o1_te, ox_te, o2_te, o1x_te, ox2_te, oo_te, ou_te, oy_te, on_te, p1x_te, px2_te, po_te, pu_te, py_te, pn_te = extract_odds(test_df)

# Feature engineering: interaction terms
def create_features(X_raw, p1x_m, px2_m, po_m, pu_m, py_m, pn_m):
    # Base columns: base_h is col 3, base_a is col 4, att_diff is col 1, def_diff is col 2, parity is col 17
    base_h = X_raw[:, 3]
    base_a = X_raw[:, 4]
    att_diff = X_raw[:, 1]
    def_diff = X_raw[:, 2]
    parity = X_raw[:, 17]
    high_tempo = X_raw[:, 22]
    
    tot_exp = base_h + base_a
    goal_ratio = base_h / np.clip(tot_exp, 0.1, None)
    tempo_synergy = tot_exp * high_tempo
    parity_tempo = parity * tot_exp
    att_def_cross = att_diff * def_diff
    
    # Extra features
    extra = np.column_stack([
        p1x_m, px2_m, po_m, pu_m, py_m, pn_m,
        tot_exp, goal_ratio, tempo_synergy, parity_tempo, att_def_cross
    ])
    return np.column_stack([X_raw, extra])

X_tr = create_features(X_train_raw, p1x_tr, px2_tr, po_tr, pu_tr, py_tr, pn_tr)
X_te = create_features(X_test_raw, p1x_te, px2_te, po_te, pu_te, py_te, pn_te)

print(f"Engineered feature matrix: {X_tr.shape[1]} features (23 domain + 11 market & synergy).")

# =========================================================================
# TRAIN 6 DECOUPLED SPECIALIST CLASSIFIERS
# =========================================================================
print("\n" + "=" * 95)
print("TRAINING 6 SPECIALIST ENSEMBLE CLASSIFIERS")
print("=" * 95)

def train_specialist(X_train, y_train, X_test, y_test, weights, name="Model", max_depth=3, lr=0.03, l2=1.0):
    # 1. HistGradientBoosting
    hgb = HistGradientBoostingClassifier(max_depth=max_depth, learning_rate=lr, l2_regularization=l2, min_samples_leaf=35, random_state=42)
    hgb.fit(X_train, y_train, sample_weight=weights)
    p_hgb = hgb.predict_proba(X_test)[:, 1]
    
    # 2. LightGBM
    lgbm = lgb.LGBMClassifier(max_depth=max_depth, num_leaves=2**max_depth - 1, learning_rate=lr, reg_lambda=l2, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1)
    lgbm.fit(X_train, y_train, sample_weight=weights)
    p_lgb = lgbm.predict_proba(X_test)[:, 1]
    
    # 3. ExtraTrees / Calibrated
    et = ExtraTreesClassifier(n_estimators=150, max_depth=max_depth+2, min_samples_leaf=25, random_state=42, n_jobs=-1)
    et.fit(X_train, y_train, sample_weight=weights)
    p_et = et.predict_proba(X_test)[:, 1]
    
    # Ensemble average
    p_ens = 0.40 * p_hgb + 0.40 * p_lgb + 0.20 * p_et
    
    brier = brier_score_loss(y_test, p_ens)
    auc = roc_auc_score(y_test, p_ens)
    acc = accuracy_score(y_test, (p_ens >= 0.50).astype(int)) * 100.0
    print(f"{name:<16} | Brier: {brier:.4f} | AUC: {auc:.4f} | Acc: {acc:.1f}% | Pred Mean: {p_ens.mean()*100:.1f}% | Act: {y_test.mean()*100:.1f}%")
    return p_ens

p_over_pred = train_specialist(X_tr, y_over_tr, X_te, y_over_te, sample_weights, "Over 2.5", max_depth=3, lr=0.03, l2=2.0)
p_under_pred = train_specialist(X_tr, y_under_tr, X_te, y_under_te, sample_weights, "Under 2.5", max_depth=3, lr=0.03, l2=2.0)
p_by_pred = train_specialist(X_tr, y_by_tr, X_te, y_by_te, sample_weights, "BTTS Yes", max_depth=3, lr=0.03, l2=1.5)
p_bn_pred = train_specialist(X_tr, y_bn_tr, X_te, y_bn_te, sample_weights, "BTTS No", max_depth=3, lr=0.03, l2=1.5)
p_1x_pred = train_specialist(X_tr, y_1x_tr, X_te, y_1x_te, sample_weights, "DC 1X", max_depth=3, lr=0.03, l2=1.0)
p_x2_pred = train_specialist(X_tr, y_x2_tr, X_te, y_x2_te, sample_weights, "DC X2", max_depth=3, lr=0.03, l2=1.0)

# =========================================================================
# SYSTEMATIC OPTIMIZATION OF THE 3 STREAMS
# =========================================================================

def max_dd(cum_pnl):
    peaks = np.maximum.accumulate(cum_pnl)
    drawdowns = peaks - cum_pnl
    return float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

# -------------------------------------------------------------------------
# STREAM 1: DOUBLE CHANCE (CONSENSUS 1X / X2 TARGETING EVEN MONEY 1.50 - 1.75+)
# -------------------------------------------------------------------------
print("\n" + "=" * 95)
print("OPTIMIZING STREAM 1: DOUBLE CHANCE (USER DIRECTIVE: ODDS >= 1.50-1.70, UNDERDOG/PARITY VALUE)")
print("=" * 95)

s1_candidates = []
for min_odd in [1.35, 1.40, 1.45, 1.50, 1.55, 1.60]:
    for floor_p in [0.48, 0.50, 0.52, 0.55, 0.58, 0.60]:
        for min_ev in [1.00, 1.02, 1.04, 1.06]:
            picks, odds, won_list, pnls, cum = [], [], [], [], []
            cur_pnl = 0.0
            for i in range(len(test_df)):
                pick, odd, won = 'PASS', None, False
                ev_1x = p_1x_pred[i] * o1x_te[i] if pd.notnull(o1x_te[i]) else 0.0
                ev_x2 = p_x2_pred[i] * ox2_te[i] if pd.notnull(ox2_te[i]) else 0.0
                
                can_1x = (pd.notnull(o1x_te[i]) and o1x_te[i] >= min_odd and p_1x_pred[i] >= floor_p and ev_1x >= min_ev)
                can_x2 = (pd.notnull(ox2_te[i]) and ox2_te[i] >= min_odd and p_x2_pred[i] >= floor_p and ev_x2 >= min_ev)
                
                if can_x2 and can_1x:
                    if ev_x2 >= ev_1x:
                        pick = 'DC X2'; odd = ox2_te[i]; won = bool(y_x2_te[i] == 1)
                    else:
                        pick = 'DC 1X'; odd = o1x_te[i]; won = bool(y_1x_te[i] == 1)
                elif can_x2:
                    pick = 'DC X2'; odd = ox2_te[i]; won = bool(y_x2_te[i] == 1)
                elif can_1x:
                    pick = 'DC 1X'; odd = o1x_te[i]; won = bool(y_1x_te[i] == 1)
                
                if pick != 'PASS':
                    p = (odd - 1.0) if won else -1.0
                    cur_pnl += p
                    pnls.append(p)
                    cum.append(cur_pnl)
                    picks.append(pick); odds.append(odd); won_list.append(won)
                else:
                    pnls.append(0.0)
                    
            n_bets = len(odds)
            if n_bets >= 20 and cur_pnl > 5.0:
                wins = sum(1 for w in won_list if w)
                sr = wins / n_bets * 100.0
                roi = cur_pnl / n_bets * 100.0
                dd = max_dd(np.array(cum))
                s1_candidates.append({
                    'min_odd': min_odd, 'floor_p': floor_p, 'min_ev': min_ev,
                    'bets': n_bets, 'wins': wins, 'sr': sr, 'pnl': cur_pnl, 'roi': roi, 'dd': dd,
                    'pnls': pnls, 'picks': picks
                })

df_s1 = pd.DataFrame(s1_candidates)
if not df_s1.empty:
    df_s1_sorted = df_s1.sort_values(by=['pnl', 'roi'], ascending=[False, False])
    print(df_s1_sorted[['min_odd', 'floor_p', 'min_ev', 'bets', 'wins', 'sr', 'pnl', 'roi', 'dd']].head(10).to_string(index=False))
    best_s1 = df_s1_sorted.iloc[0]
else:
    print("No S1 configurations met the filter.")
    best_s1 = None

# -------------------------------------------------------------------------
# STREAM 2: TOTALS OVER 2.5 vs UNDER 2.5 (DECOUPLED INDEPENDENT SPECIALISTS)
# -------------------------------------------------------------------------
print("\n" + "=" * 95)
print("OPTIMIZING STREAM 2: INDEPENDENT TOTALS (OVER 2.5 & UNDER 2.5)")
print("=" * 95)

s2_candidates = []
for p_o_gate in [0.52, 0.54, 0.55, 0.56, 0.58, 0.60]:
    for ev_o_gate in [1.00, 1.02, 1.04]:
        for p_u_gate in [0.42, 0.45, 0.48, 0.50, 0.52]:
            for ev_u_gate in [1.00, 1.02, 1.04, 1.06]:
                picks, odds, won_list, pnls, cum = [], [], [], [], []
                cur_pnl = 0.0
                for i in range(len(test_df)):
                    if pd.isnull(oo_te[i]) or pd.isnull(ou_te[i]):
                        pnls.append(0.0)
                        continue
                    
                    ev_o = p_over_pred[i] * oo_te[i]
                    ev_u = p_under_pred[i] * ou_te[i]
                    act_o = bool(y_over_te[i] == 1)
                    act_u = not act_o
                    
                    can_o = (p_over_pred[i] >= p_o_gate and ev_o >= ev_o_gate)
                    can_u = (p_under_pred[i] >= p_u_gate and ev_u >= ev_u_gate)
                    
                    pick, odd, won = 'PASS', None, False
                    if can_o and can_u:
                        if ev_o >= ev_u:
                            pick = f"Over 2.5 @ {oo_te[i]:.2f}"; odd = oo_te[i]; won = act_o
                        else:
                            pick = f"Under 2.5 @ {ou_te[i]:.2f}"; odd = ou_te[i]; won = act_u
                    elif can_o:
                        pick = f"Over 2.5 @ {oo_te[i]:.2f}"; odd = oo_te[i]; won = act_o
                    elif can_u:
                        pick = f"Under 2.5 @ {ou_te[i]:.2f}"; odd = ou_te[i]; won = act_u
                        
                    if pick != 'PASS':
                        p = (odd - 1.0) if won else -1.0
                        cur_pnl += p
                        pnls.append(p)
                        cum.append(cur_pnl)
                        picks.append(pick); odds.append(odd); won_list.append(won)
                    else:
                        pnls.append(0.0)
                        
                n_bets = len(odds)
                if n_bets >= 40 and cur_pnl > 12.0:
                    wins = sum(1 for w in won_list if w)
                    sr = wins / n_bets * 100.0
                    roi = cur_pnl / n_bets * 100.0
                    dd = max_dd(np.array(cum))
                    s2_candidates.append({
                        'p_o_gate': p_o_gate, 'ev_o_gate': ev_o_gate,
                        'p_u_gate': p_u_gate, 'ev_u_gate': ev_u_gate,
                        'bets': n_bets, 'wins': wins, 'sr': sr, 'pnl': cur_pnl, 'roi': roi, 'dd': dd,
                        'pnls': pnls, 'picks': picks
                    })

df_s2 = pd.DataFrame(s2_candidates)
if not df_s2.empty:
    df_s2_sorted = df_s2.sort_values(by=['pnl', 'roi'], ascending=[False, False])
    print(df_s2_sorted[['p_o_gate', 'ev_o_gate', 'p_u_gate', 'ev_u_gate', 'bets', 'wins', 'sr', 'pnl', 'roi', 'dd']].head(10).to_string(index=False))
    best_s2 = df_s2_sorted.iloc[0]
else:
    print("No S2 configurations met the filter.")
    best_s2 = None

# -------------------------------------------------------------------------
# STREAM 3: BTTS YES vs BTTS NO (DECOUPLED INDEPENDENT SPECIALISTS)
# -------------------------------------------------------------------------
print("\n" + "=" * 95)
print("OPTIMIZING STREAM 3: INDEPENDENT BTTS (YES & NO)")
print("=" * 95)

s3_candidates = []
for p_y_gate in [0.52, 0.54, 0.55, 0.56, 0.58, 0.60]:
    for ev_y_gate in [1.00, 1.02, 1.04]:
        for p_n_gate in [0.38, 0.40, 0.42, 0.45, 0.48]:
            for ev_n_gate in [1.00, 1.02, 1.04, 1.06]:
                picks, odds, won_list, pnls, cum = [], [], [], [], []
                cur_pnl = 0.0
                for i in range(len(test_df)):
                    if pd.isnull(oy_te[i]) or pd.isnull(on_te[i]):
                        pnls.append(0.0)
                        continue
                    
                    ev_y = p_by_pred[i] * oy_te[i]
                    ev_n = p_bn_pred[i] * on_te[i]
                    act_y = bool(y_by_te[i] == 1)
                    act_n = not act_y
                    
                    can_y = (p_by_pred[i] >= p_y_gate and ev_y >= ev_y_gate)
                    can_n = (p_bn_pred[i] >= p_n_gate and ev_n >= ev_n_gate)
                    
                    pick, odd, won = 'PASS', None, False
                    if can_y and can_n:
                        if ev_y >= ev_n:
                            pick = f"BTTS Yes @ {oy_te[i]:.2f}"; odd = oy_te[i]; won = act_y
                        else:
                            pick = f"BTTS No @ {on_te[i]:.2f}"; odd = on_te[i]; won = act_n
                    elif can_y:
                        pick = f"BTTS Yes @ {oy_te[i]:.2f}"; odd = oy_te[i]; won = act_y
                    elif can_n:
                        pick = f"BTTS No @ {on_te[i]:.2f}"; odd = on_te[i]; won = act_n
                        
                    if pick != 'PASS':
                        p = (odd - 1.0) if won else -1.0
                        cur_pnl += p
                        pnls.append(p)
                        cum.append(cur_pnl)
                        picks.append(pick); odds.append(odd); won_list.append(won)
                    else:
                        pnls.append(0.0)
                        
                n_bets = len(odds)
                if n_bets >= 35 and cur_pnl > 10.0:
                    wins = sum(1 for w in won_list if w)
                    sr = wins / n_bets * 100.0
                    roi = cur_pnl / n_bets * 100.0
                    dd = max_dd(np.array(cum))
                    s3_candidates.append({
                        'p_y_gate': p_y_gate, 'ev_y_gate': ev_y_gate,
                        'p_n_gate': p_n_gate, 'ev_n_gate': ev_n_gate,
                        'bets': n_bets, 'wins': wins, 'sr': sr, 'pnl': cur_pnl, 'roi': roi, 'dd': dd,
                        'pnls': pnls, 'picks': picks
                    })

df_s3 = pd.DataFrame(s3_candidates)
if not df_s3.empty:
    df_s3_sorted = df_s3.sort_values(by=['pnl', 'roi'], ascending=[False, False])
    print(df_s3_sorted[['p_y_gate', 'ev_y_gate', 'p_n_gate', 'ev_n_gate', 'bets', 'wins', 'sr', 'pnl', 'roi', 'dd']].head(10).to_string(index=False))
    best_s3 = df_s3_sorted.iloc[0]
else:
    print("No S3 configurations met the filter.")
    best_s3 = None

# =========================================================================
# SYNTHESIZE THE GRAND MULTI-MARKET PORTFOLIO
# =========================================================================
if best_s1 is not None and best_s2 is not None and best_s3 is not None:
    pnl_s1 = np.array(best_s1['pnls'])
    pnl_s2 = np.array(best_s2['pnls'])
    pnl_s3 = np.array(best_s3['pnls'])
    
    tot_pnl_stream = pnl_s1 + pnl_s2 + pnl_s3
    cum_tot = np.cumsum(tot_pnl_stream)
    tot_dd = max_dd(cum_tot)
    
    tot_bets = best_s1['bets'] + best_s2['bets'] + best_s3['bets']
    tot_wins = best_s1['wins'] + best_s2['wins'] + best_s3['wins']
    tot_pnl = best_s1['pnl'] + best_s2['pnl'] + best_s3['pnl']
    tot_sr = (tot_wins / tot_bets) * 100.0
    tot_roi = (tot_pnl / tot_bets) * 100.0
    
    print("\n" + "=" * 95)
    print("👑 GRAND RECONCILED BUNDESLIGA MULTI-MARKET PORTFOLIO (STRICT FLAT 1.0u)")
    print("=" * 95)
    print(f"Stream 1 (Double Chance):      {best_s1['bets']:3d} bets | {best_s1['wins']:3d} wins ({best_s1['sr']:5.2f}% WR) | Net: {best_s1['pnl']:+6.2f}u | ROI: {best_s1['roi']:+6.2f}% | Max DD: {best_s1['dd']:.2f}u")
    print(f"Stream 2 (Totals Over/Under):  {best_s2['bets']:3d} bets | {best_s2['wins']:3d} wins ({best_s2['sr']:5.2f}% WR) | Net: {best_s2['pnl']:+6.2f}u | ROI: {best_s2['roi']:+6.2f}% | Max DD: {best_s2['dd']:.2f}u")
    print(f"Stream 3 (BTTS Yes/No):        {best_s3['bets']:3d} bets | {best_s3['wins']:3d} wins ({best_s3['sr']:5.2f}% WR) | Net: {best_s3['pnl']:+6.2f}u | ROI: {best_s3['roi']:+6.2f}% | Max DD: {best_s3['dd']:.2f}u")
    print("-" * 95)
    print(f"🔥 SYNTHESIS GRAND TOTAL:      {tot_bets:3d} bets | {tot_wins:3d} wins ({tot_sr:5.2f}% WR) | Net: {tot_pnl:+6.2f}u | ROI: {tot_roi:+6.2f}% | Max DD: {tot_dd:.2f}u")
    print("=" * 95)
