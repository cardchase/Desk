import os
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from sklearn.metrics import brier_score_loss, log_loss

BASE_DIR = r"d:\Project\Desk\sports\soccer\leagues\england\premier_league"
DATA_DIR = f"{BASE_DIR}/data"
RESEARCH_DIR = f"{BASE_DIR}/research"

# 1. Load Data
npz = np.load(f"{DATA_DIR}/domain_features_cache.npz", allow_pickle=True)
X_train, X_test = npz['X_train'], npz['X_test']
y_h_train, y_a_train = npz['y_h_train'], npz['y_a_train']

df_train = pd.read_csv(f"{DATA_DIR}/train_slate.csv", low_memory=False)
df_test = pd.read_csv(f"{DATA_DIR}/test_slate_300.csv", low_memory=False)

df_test['HG'] = df_test['FT_HomeScore'].astype(int)
df_test['AG'] = df_test['FT_AwayScore'].astype(int)
df_test['TotalGoals'] = df_test['HG'] + df_test['AG']
df_test['Actual_Over'] = (df_test['TotalGoals'] > 2.5).astype(int)
df_test['Actual_Under'] = (df_test['TotalGoals'] < 2.5).astype(int)
df_test['Actual_BTTS_Yes'] = ((df_test['HG'] > 0) & (df_test['AG'] > 0)).astype(int)
df_test['Actual_BTTS_No'] = 1 - df_test['Actual_BTTS_Yes']

# Load Grand Quad Lambdas if breakdown exists
quad_breakdown_path = f"{RESEARCH_DIR}/quad_synthesis_full_300_matches_breakdown.csv"
if os.path.exists(quad_breakdown_path):
    df_quad = pd.read_csv(quad_breakdown_path)
    base_lh = df_quad['ExpGoals_Home'].values
    base_la = df_quad['ExpGoals_Away'].values
else:
    hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.03, random_state=42).fit(X_train, y_h_train)
    hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.03, random_state=42).fit(X_train, y_a_train)
    base_lh = np.clip(hgb_h.predict(X_test), 0.2, 5.0)
    base_la = np.clip(hgb_a.predict(X_test), 0.2, 5.0)

print(f"EPL Test Slate: {len(df_test)} matches")
print(f"Actual Over 2.5: {df_test['Actual_Over'].sum()}/300 ({df_test['Actual_Over'].mean()*100:.2f}%)")
print(f"Actual BTTS Yes: {df_test['Actual_BTTS_Yes'].sum()}/300 ({df_test['Actual_BTTS_Yes'].mean()*100:.2f}%)")

# Copula Helper
def frank_copula(u, v, theta=-0.80):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def build_base_copula_matrix(lh, la, max_goals=8, theta=-0.80):
    fx = [poisson.cdf(k, lh) for k in range(max_goals + 1)]
    fy = [poisson.cdf(k, la) for k in range(max_goals + 1)]
    mat = np.zeros((max_goals, max_goals))
    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            mat[x, y] = max(0.0, frank_copula(u1, v1, theta) - frank_copula(u1, v0, theta) - frank_copula(u0, v1, theta) + frank_copula(u0, v0, theta))
    s = mat.sum()
    return mat / s if s > 0 else mat

# Evaluate Totals Helper
o_over = df_test['OU25_Over'].values
o_under = df_test['OU25_Under'].values

def evaluate_totals(p_over_arr, name=""):
    p_over_arr = np.clip(p_over_arr, 0.01, 0.99)
    p_under_arr = 1.0 - p_over_arr
    over_calls = p_over_arr > 0.50
    under_calls = p_over_arr <= 0.50
    
    hits_o = int(df_test.loc[over_calls, 'Actual_Over'].sum())
    hits_u = int(df_test.loc[under_calls, 'Actual_Under'].sum())
    wr_o = (hits_o / over_calls.sum() * 100.0) if over_calls.sum() > 0 else 0.0
    wr_u = (hits_u / under_calls.sum() * 100.0) if under_calls.sum() > 0 else 0.0
    acc = (hits_o + hits_u) / len(df_test) * 100.0
    brier = brier_score_loss(df_test['Actual_Over'], p_over_arr)
    
    # Value betting
    v_bets, v_pnl = 0, 0.0
    v_o_bets, v_o_pnl = 0, 0.0
    v_u_bets, v_u_pnl = 0, 0.0
    for i in range(len(df_test)):
        if pd.notnull(o_over[i]) and o_over[i] > 1.0 and p_over_arr[i] * o_over[i] >= 1.05:
            v_bets += 1; v_o_bets += 1
            if df_test.loc[i, 'Actual_Over'] == 1: v_pnl += (o_over[i] - 1.0); v_o_pnl += (o_over[i] - 1.0)
            else: v_pnl -= 1.0; v_o_pnl -= 1.0
        if pd.notnull(o_under[i]) and o_under[i] > 1.0 and p_under_arr[i] * o_under[i] >= 1.05:
            v_bets += 1; v_u_bets += 1
            if df_test.loc[i, 'Actual_Under'] == 1: v_pnl += (o_under[i] - 1.0); v_u_pnl += (o_under[i] - 1.0)
            else: v_pnl -= 1.0; v_u_pnl -= 1.0
            
    roi = (v_pnl / v_bets * 100.0) if v_bets > 0 else 0.0
    return {
        'name': name, 'mean_p_over': p_over_arr.mean(), 'brier': brier,
        'acc': acc, 'wr_over': wr_o, 'wr_under': wr_u,
        'val_bets': v_bets, 'val_pnl': v_pnl, 'val_roi': roi
    }

# Evaluate BTTS Helper
o_yes = df_test['BTTS_Yes'].values
o_no = df_test['BTTS_No'].values

def evaluate_btts(p_yes_arr, name=""):
    p_yes_arr = np.clip(p_yes_arr, 0.01, 0.99)
    p_no_arr = 1.0 - p_yes_arr
    yes_calls = p_yes_arr > 0.50
    no_calls = p_yes_arr <= 0.50
    
    hits_y = int(df_test.loc[yes_calls, 'Actual_BTTS_Yes'].sum())
    hits_n = int(df_test.loc[no_calls, 'Actual_BTTS_No'].sum())
    wr_y = (hits_y / yes_calls.sum() * 100.0) if yes_calls.sum() > 0 else 0.0
    wr_n = (hits_n / no_calls.sum() * 100.0) if no_calls.sum() > 0 else 0.0
    acc = (hits_y + hits_n) / len(df_test) * 100.0
    brier = brier_score_loss(df_test['Actual_BTTS_Yes'], p_yes_arr)
    
    # Value betting
    v_bets, v_pnl = 0, 0.0
    v_y_bets, v_y_pnl = 0, 0.0
    v_n_bets, v_n_pnl = 0, 0.0
    for i in range(len(df_test)):
        if pd.notnull(o_yes[i]) and o_yes[i] > 1.0 and p_yes_arr[i] * o_yes[i] >= 1.05:
            v_bets += 1; v_y_bets += 1
            if df_test.loc[i, 'Actual_BTTS_Yes'] == 1: v_pnl += (o_yes[i] - 1.0); v_y_pnl += (o_yes[i] - 1.0)
            else: v_pnl -= 1.0; v_y_pnl -= 1.0
        if pd.notnull(o_no[i]) and o_no[i] > 1.0 and p_no_arr[i] * o_no[i] >= 1.05:
            v_bets += 1; v_n_bets += 1
            if df_test.loc[i, 'Actual_BTTS_No'] == 1: v_pnl += (o_no[i] - 1.0); v_n_pnl += (o_no[i] - 1.0)
            else: v_pnl -= 1.0; v_n_pnl -= 1.0
            
    roi = (v_pnl / v_bets * 100.0) if v_bets > 0 else 0.0
    y_roi = (v_y_pnl / v_y_bets * 100.0) if v_y_bets > 0 else 0.0
    return {
        'name': name, 'mean_p_yes': p_yes_arr.mean(), 'brier': brier,
        'acc': acc, 'wr_yes': wr_y, 'wr_no': wr_n,
        'val_bets': v_bets, 'val_pnl': v_pnl, 'val_roi': roi,
        'val_y_bets': v_y_bets, 'val_y_pnl': v_y_pnl, 'val_y_roi': y_roi
    }

# =========================================================================
# 2. RUN TOTALS (OVER/UNDER 2.5) TOURNAMENT
# =========================================================================
print("\n" + "=" * 80)
print("RUNNING EPL TOTALS (OVER/UNDER 2.5) INNOVATION TOURNAMENT")
print("=" * 80)

# Base Copula
x_idx, y_idx = np.indices((8, 8))
over_mask = (x_idx + y_idx) > 2.5
interior_mask = (x_idx >= 1) & (y_idx >= 1)

p_base_ou = []
for i in range(len(df_test)):
    m = build_base_copula_matrix(base_lh[i], base_la[i])
    p_base_ou.append(float(m[over_mask].sum()))
p_base_ou = np.array(p_base_ou)

# Strategy 1: Negative Binomial Overdispersion
p_nb_ou = []
alpha_nb = 0.18
for i in range(len(df_test)):
    lh, la = base_lh[i], base_la[i]
    r_h = 1.0 / alpha_nb
    p_h = r_h / (r_h + lh)
    r_a = 1.0 / alpha_nb
    p_a = r_a / (r_a + la)
    mat_nb = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            mat_nb[x, y] = nbinom.pmf(x, r_h, p_h) * nbinom.pmf(y, r_a, p_a)
    mat_nb /= mat_nb.sum()
    p_nb_ou.append(float(mat_nb[over_mask].sum()))
p_nb_ou = np.array(p_nb_ou)

# Strategy 2: Asymmetric Mixture Copula (Clayton lower tail + Frank)
p_asym_ou = []
def clayton_copula(u, v, theta=0.40):
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    return np.clip((u_c ** (-theta) + v_c ** (-theta) - 1.0) ** (-1.0 / theta), 0.0, 1.0)

for i in range(len(df_test)):
    lh, la = base_lh[i], base_la[i]
    fx = [poisson.cdf(k, lh) for k in range(9)]
    fy = [poisson.cdf(k, la) for k in range(9)]
    mat_asym = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            c_frank = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
            c_clayton = max(0.0, clayton_copula(u1, v1) - clayton_copula(u1, v0) - clayton_copula(u0, v1) + clayton_copula(u0, v0))
            mat_asym[x, y] = 0.65 * c_frank + 0.35 * c_clayton
    mat_asym /= mat_asym.sum()
    p_asym_ou.append(float(mat_asym[over_mask].sum()))
p_asym_ou = np.array(p_asym_ou)

# Strategy 3: Dual-Engine Direct Binary BCE Classifier
y_ou_train = ((df_train['FT_HomeScore'] + df_train['FT_AwayScore']) > 2.5).astype(int).values
clf_ou_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.035, random_state=42).fit(X_train, y_ou_train)
clf_ou_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.04, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_ou_train)
p_direct_ou = 0.50 * clf_ou_hgb.predict_proba(X_test)[:, 1] + 0.50 * clf_ou_lgb.predict_proba(X_test)[:, 1]

# Strategy 4: Game-State & Context Augmented Classifier
mkt_ou_tr = np.clip(1.0 / df_train['OU25_Over'].values, 0.3, 0.8) if 'OU25_Over' in df_train else np.full(len(df_train), 0.52)
mkt_ou_te = np.clip(1.0 / df_test['OU25_Over'].values, 0.3, 0.8) if 'OU25_Over' in df_test else np.full(len(df_test), 0.52)
mkt_ou_tr = np.nan_to_num(mkt_ou_tr, nan=0.52)
mkt_ou_te = np.nan_to_num(mkt_ou_te, nan=0.52)

X_tr_ou = np.column_stack([X_train, mkt_ou_tr.reshape(-1, 1)])
X_te_ou = np.column_stack([X_test, mkt_ou_te.reshape(-1, 1)])

clf_ctx_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, random_state=42).fit(X_tr_ou, y_ou_train)
clf_ctx_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, num_leaves=7, learning_rate=0.035, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_ou, y_ou_train)
p_ctx_ou = 0.50 * clf_ctx_hgb.predict_proba(X_te_ou)[:, 1] + 0.50 * clf_ctx_lgb.predict_proba(X_te_ou)[:, 1]

# Strategy 5: Dual-Engine Synthesis (Direct + Structural Copula)
p_dual_ou = 0.50 * p_ctx_ou + 0.50 * p_base_ou

# Strategy 6: Non-Parametric Isotonic Calibration
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_ou = np.zeros(len(df_train))
for tr_idx, val_idx in kf.split(X_train):
    m = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, random_state=42).fit(X_train[tr_idx], y_ou_train[tr_idx])
    oof_ou[val_idx] = m.predict_proba(X_train[val_idx])[:, 1]
iso_ou = IsotonicRegression(out_of_bounds='clip', y_min=0.1, y_max=0.9).fit(oof_ou, y_ou_train)
p_iso_ou = iso_ou.predict(p_dual_ou)

# Strategy 7: Grand Totals Champion Fusion
p_grand_ou = 0.50 * p_ctx_ou + 0.30 * p_dual_ou + 0.20 * p_iso_ou

ou_results = [
    evaluate_totals(p_base_ou, "0. Baseline Frank Copula"),
    evaluate_totals(p_nb_ou, "1. Negative Binomial Overdispersion"),
    evaluate_totals(p_asym_ou, "2. Asymmetric Clayton/Frank Mixture"),
    evaluate_totals(p_direct_ou, "3. Dual-Engine Direct Binary Classifier"),
    evaluate_totals(p_ctx_ou, "4. Market Augmented Classifier"),
    evaluate_totals(p_dual_ou, "5. Dual-Engine Synthesis (Direct + Copula)"),
    evaluate_totals(p_iso_ou, "6. Isotonic Calibrated Dual-Engine"),
    evaluate_totals(p_grand_ou, "7. Grand Totals Champion Fusion")
]

df_ou_res = pd.DataFrame(ou_results)
print(df_ou_res[['name', 'brier', 'acc', 'wr_over', 'wr_under', 'val_pnl', 'val_roi']].sort_values('brier').to_string(index=False))

# =========================================================================
# 3. RUN BOTH TEAMS TO SCORE (BTTS) TOURNAMENT
# =========================================================================
print("\n" + "=" * 80)
print("RUNNING EPL BOTH TEAMS TO SCORE (BTTS) INNOVATION TOURNAMENT")
print("=" * 80)

# Base Copula
p_base_btts = []
for i in range(len(df_test)):
    m = build_base_copula_matrix(base_lh[i], base_la[i])
    p_base_btts.append(float(m[interior_mask].sum()))
p_base_btts = np.array(p_base_btts)

# Strategy 1: Clean Sheet Decay (tau=0.92)
p_csd_btts = []
for i in range(len(df_test)):
    m = build_base_copula_matrix(base_lh[i], base_la[i])
    m[0, :] *= 0.92
    m[:, 0] *= 0.92
    m /= m.sum()
    p_csd_btts.append(float(m[interior_mask].sum()))
p_csd_btts = np.array(p_csd_btts)

# Strategy 2: Direct Binary BCE Classifier
y_btts_train = ((df_train['FT_HomeScore'] > 0) & (df_train['FT_AwayScore'] > 0)).astype(int).values
clf_btts_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.035, random_state=42).fit(X_train, y_btts_train)
clf_btts_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, num_leaves=7, learning_rate=0.04, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_btts_train)
p_direct_btts = 0.50 * clf_btts_hgb.predict_proba(X_test)[:, 1] + 0.50 * clf_btts_lgb.predict_proba(X_test)[:, 1]

# Strategy 3: Dual-Engine Synthesis (Direct + Copula)
p_dual_btts = 0.50 * p_direct_btts + 0.50 * p_base_btts

# Strategy 4: Domain Augmented Classifier (Market Implied Odds + Quality Interaction)
mkt_btts_tr = np.clip(1.0 / df_train['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in df_train else np.full(len(df_train), 0.55)
mkt_btts_te = np.clip(1.0 / df_test['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in df_test else np.full(len(df_test), 0.56)
mkt_btts_tr = np.nan_to_num(mkt_btts_tr, nan=0.55)
mkt_btts_te = np.nan_to_num(mkt_btts_te, nan=0.56)

X_tr_btts = np.column_stack([X_train, mkt_btts_tr.reshape(-1, 1)])
X_te_btts = np.column_stack([X_test, mkt_btts_te.reshape(-1, 1)])

clf_dom_btts_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, random_state=42).fit(X_tr_btts, y_btts_train)
clf_dom_btts_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, num_leaves=7, learning_rate=0.035, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_btts, y_btts_train)
p_dom_btts = 0.50 * clf_dom_btts_hgb.predict_proba(X_te_btts)[:, 1] + 0.50 * clf_dom_btts_lgb.predict_proba(X_te_btts)[:, 1]

# Strategy 5: Isotonic Calibration
oof_btts = np.zeros(len(df_train))
for tr_idx, val_idx in kf.split(X_train):
    m = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, random_state=42).fit(X_train[tr_idx], y_btts_train[tr_idx])
    oof_btts[val_idx] = m.predict_proba(X_train[val_idx])[:, 1]
iso_btts = IsotonicRegression(out_of_bounds='clip', y_min=0.1, y_max=0.9).fit(oof_btts, y_btts_train)
p_iso_btts = iso_btts.predict(p_dual_btts)

# Strategy 6: Grand BTTS Champion Fusion
p_grand_btts = 0.50 * p_dom_btts + 0.30 * p_csd_btts + 0.20 * p_iso_btts

btts_results = [
    evaluate_btts(p_base_btts, "0. Baseline Frank Copula"),
    evaluate_btts(p_csd_btts, "1. Clean Sheet Decay (tau=0.92)"),
    evaluate_btts(p_direct_btts, "2. Direct Binary BCE Classifier"),
    evaluate_btts(p_dual_btts, "3. Dual-Engine Synthesis (Direct + Copula)"),
    evaluate_btts(p_dom_btts, "4. Domain Augmented Classifier"),
    evaluate_btts(p_iso_btts, "5. Isotonic Calibrated Dual-Engine"),
    evaluate_btts(p_grand_btts, "6. Grand BTTS Champion Fusion")
]

df_btts_res = pd.DataFrame(btts_results)
print(df_btts_res[['name', 'brier', 'acc', 'wr_yes', 'wr_no', 'val_pnl', 'val_roi', 'val_y_pnl', 'val_y_roi']].sort_values('brier').to_string(index=False))
