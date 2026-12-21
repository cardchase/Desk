import sys
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

BASE_DIR = r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league"
DATA_DIR = f"{BASE_DIR}/data"

# Load data
npz = np.load(f"{DATA_DIR}/domain_features_cache.npz", allow_pickle=True)
X_train, X_test = npz['X_train'], npz['X_test']
y_h_train, y_a_train = npz['y_h_train'], npz['y_a_train']

df_train = pd.read_csv(f"{DATA_DIR}/train_slate.csv", low_memory=False)
df_test = pd.read_csv(f"{DATA_DIR}/test_slate_300.csv", low_memory=False)
df_train['Date_Parsed'] = pd.to_datetime(df_train['Date_Parsed'])

df_test['HG'] = df_test['FT_HomeScore'].astype(int)
df_test['AG'] = df_test['FT_AwayScore'].astype(int)
df_test['TotalGoals'] = df_test['HG'] + df_test['AG']
df_test['Actual_BTTS_Yes'] = ((df_test['HG'] > 0) & (df_test['AG'] > 0)).astype(int)
df_test['Actual_BTTS_No'] = 1 - df_test['Actual_BTTS_Yes']

# Modern Era Recency Weights
cutoff = pd.to_datetime('2021-01-01')
decay_rate = np.log(2) / (2.5 * 365.25)
days_before = (cutoff - df_train['Date_Parsed']).dt.days.clip(lower=0)
w_train = np.exp(-decay_rate * days_before).values

# Base Regressors
hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.03, random_state=42).fit(X_train, y_h_train, sample_weight=w_train)
hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.03, random_state=42).fit(X_train, y_a_train, sample_weight=w_train)
p_h = np.clip(hgb_h.predict(X_test), 0.2, 5.0)
p_a = np.clip(hgb_a.predict(X_test), 0.2, 5.0)

# Copula Helper
def frank_copula(u, v, theta=-1.20):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def build_matrix(lh, la, max_goals=8, theta=-1.20):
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

# Evaluate function
o_yes = df_test['BTTS_Yes'].values
o_no = df_test['BTTS_No'].values

def evaluate_btts(p_yes_arr, name=""):
    p_yes_arr = np.clip(p_yes_arr, 0.01, 0.99)
    p_no_arr = 1.0 - p_yes_arr
    
    yes_calls = p_yes_arr > 0.50
    no_calls = p_yes_arr <= 0.50
    
    hits_yes = int(df_test.loc[yes_calls, 'Actual_BTTS_Yes'].sum())
    hits_no = int(df_test.loc[no_calls, 'Actual_BTTS_No'].sum())
    
    wr_yes = (hits_yes / yes_calls.sum() * 100.0) if yes_calls.sum() > 0 else 0.0
    wr_no = (hits_no / no_calls.sum() * 100.0) if no_calls.sum() > 0 else 0.0
    
    acc = (hits_yes + hits_no) / len(df_test) * 100.0
    brier = brier_score_loss(df_test['Actual_BTTS_Yes'], p_yes_arr)
    
    # Value betting
    v_yes_bets, v_yes_pnl = 0, 0.0
    v_no_bets, v_no_pnl = 0, 0.0
    for i in range(len(df_test)):
        if pd.notnull(o_yes[i]) and o_yes[i] > 1.0:
            if p_yes_arr[i] * o_yes[i] >= 1.05:
                v_yes_bets += 1
                v_yes_pnl += (o_yes[i] - 1.0) if df_test.loc[i, 'Actual_BTTS_Yes'] == 1 else -1.0
        if pd.notnull(o_no[i]) and o_no[i] > 1.0:
            if p_no_arr[i] * o_no[i] >= 1.05:
                v_no_bets += 1
                v_no_pnl += (o_no[i] - 1.0) if df_test.loc[i, 'Actual_BTTS_No'] == 1 else -1.0
                
    v_yes_roi = (v_yes_pnl / v_yes_bets * 100.0) if v_yes_bets > 0 else 0.0
    v_no_roi = (v_no_pnl / v_no_bets * 100.0) if v_no_bets > 0 else 0.0
    total_val_pnl = v_yes_pnl + v_no_pnl
    total_val_bets = v_yes_bets + v_no_bets
    total_val_roi = (total_val_pnl / total_val_bets * 100.0) if total_val_bets > 0 else 0.0

    print(f"\n{'='*75}")
    print(f"STRATEGY: {name}")
    print(f"{'='*75}")
    print(f"Mean Pred P(BTTS Yes): {p_yes_arr.mean()*100:.2f}% (Actual: {df_test['Actual_BTTS_Yes'].mean()*100:.2f}%)")
    print(f"BTTS Yes Predicted (>50%): {yes_calls.sum():3d} | Hits: {hits_yes:3d} ({wr_yes:.2f}%)")
    print(f"BTTS No  Predicted (<=50%):{no_calls.sum():3d} | Hits: {hits_no:3d} ({wr_no:.2f}%)")
    print(f"Overall Decision Accuracy: {hits_yes+hits_no}/300 ({acc:.2f}%)")
    print(f"Brier Score: {brier:.4f}")
    print(f"Value Betting Net Profit: {total_val_pnl:+.2f}u across {total_val_bets} bets (ROI: {total_val_roi:+.2f}%)")
    print(f"  --> BTTS Yes Value: {v_yes_pnl:+.2f}u ({v_yes_bets} bets, ROI: {v_yes_roi:+.2f}%)")
    print(f"  --> BTTS No Value:  {v_no_pnl:+.2f}u ({v_no_bets} bets, ROI: {v_no_roi:+.2f}%)")
    
    return {
        'name': name,
        'mean_p_yes': p_yes_arr.mean(),
        'yes_calls': yes_calls.sum(),
        'hits_yes': hits_yes,
        'wr_yes': wr_yes,
        'no_calls': no_calls.sum(),
        'hits_no': hits_no,
        'wr_no': wr_no,
        'acc': acc,
        'brier': brier,
        'val_pnl': total_val_pnl,
        'val_roi': total_val_roi
    }

results = []

# 0. Baseline Copula
p_base_btts = []
for i in range(len(df_test)):
    mat = build_matrix(p_h[i], p_a[i])
    p_base_btts.append(float(mat[1:, 1:].sum()))
p_base_btts = np.array(p_base_btts)
results.append(evaluate_btts(p_base_btts, "0. Baseline Copula BTTS"))

# 1. Zero-Inflation Deflation (Clean Sheet Correction)
# In UCL, clean sheets are rare. Deflate (x=0) and (y=0) by factor tau=0.88 and push to interior
p_zid_btts = []
for i in range(len(df_test)):
    mat = build_matrix(p_h[i], p_a[i])
    mat[0, :] *= 0.88
    mat[:, 0] *= 0.88
    mat = mat / mat.sum()
    p_zid_btts.append(float(mat[1:, 1:].sum()))
results.append(evaluate_btts(np.array(p_zid_btts), "1. Zero-Inflation Deflation (Clean Sheet Decay)"))

# 2. Direct Binary BCE Classifier for BTTS
y_btts_train = ((df_train['FT_HomeScore'] > 0) & (df_train['FT_AwayScore'] > 0)).astype(int).values
clf_btts_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, max_leaf_nodes=7, learning_rate=0.035, min_samples_leaf=35, random_state=42).fit(X_train, y_btts_train, sample_weight=w_train)
clf_btts_lgb = lgb.LGBMClassifier(objective='binary', metric='binary_logloss', max_depth=3, num_leaves=7, learning_rate=0.04, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_btts_train, sample_weight=w_train)
p_direct_btts = 0.50 * clf_btts_hgb.predict_proba(X_test)[:, 1] + 0.50 * clf_btts_lgb.predict_proba(X_test)[:, 1]
results.append(evaluate_btts(p_direct_btts, "2. Direct Binary BCE Classifier"))

# 3. Dual-Engine Synthesis (50% Direct Classifier + 50% Structural Copula)
p_dual_btts = 0.50 * p_direct_btts + 0.50 * p_base_btts
results.append(evaluate_btts(p_dual_btts, "3. Dual-Engine Synthesis (Direct + Structural)"))

# 4. Domain Feature Augmentation (Market Implied + Quality Asymmetry)
mkt_btts_tr = np.clip(1.0 / df_train['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in df_train else np.full(len(df_train), 0.55)
mkt_btts_te = np.clip(1.0 / df_test['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in df_test else np.full(len(df_test), 0.57)
mkt_btts_tr = np.nan_to_num(mkt_btts_tr, nan=0.55)
mkt_btts_te = np.nan_to_num(mkt_btts_te, nan=0.57)

X_tr_btts = np.column_stack([X_train, mkt_btts_tr.reshape(-1, 1)])
X_te_btts = np.column_stack([X_test, mkt_btts_te.reshape(-1, 1)])

clf_dom_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, random_state=42).fit(X_tr_btts, y_btts_train, sample_weight=w_train)
clf_dom_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, num_leaves=7, learning_rate=0.035, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_btts, y_btts_train, sample_weight=w_train)
p_dom_btts = 0.50 * clf_dom_hgb.predict_proba(X_te_btts)[:, 1] + 0.50 * clf_dom_lgb.predict_proba(X_te_btts)[:, 1]
results.append(evaluate_btts(p_dom_btts, "4. Domain Augmented Classifier (Market Implied + Alpha)"))

# 5. Non-Parametric Isotonic Calibration on BTTS
from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_btts = np.zeros(len(df_train))
for tr_idx, val_idx in kf.split(X_train):
    m = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, random_state=42).fit(X_train[tr_idx], y_btts_train[tr_idx], sample_weight=w_train[tr_idx])
    oof_btts[val_idx] = m.predict_proba(X_train[val_idx])[:, 1]
iso_btts = IsotonicRegression(out_of_bounds='clip', y_min=0.1, y_max=0.9).fit(oof_btts, y_btts_train, sample_weight=w_train)
p_iso_btts = iso_btts.predict(p_dual_btts)
results.append(evaluate_btts(p_iso_btts, "5. Isotonic Calibrated Dual-Engine"))

# 6. Grand BTTS Super-Ensemble (Fusion of Domain Classifier + Clean-Sheet Decay + Isotonic)
p_grand_btts = 0.50 * p_dom_btts + 0.30 * np.array(p_zid_btts) + 0.20 * p_iso_btts
results.append(evaluate_btts(p_grand_btts, "6. Grand BTTS Champion Fusion"))

res_df = pd.DataFrame(results)
print("\n" + "=" * 95)
print("BTTS INNOVATION TOURNAMENT LEADERBOARD")
print("=" * 95)
print(res_df[['name', 'brier', 'acc', 'wr_yes', 'wr_no', 'val_pnl', 'val_roi']].sort_values('brier').to_string(index=False))
