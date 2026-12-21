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
df_test['Actual_Over'] = (df_test['TotalGoals'] > 2.5).astype(int)
df_test['Actual_Under'] = (df_test['TotalGoals'] < 2.5).astype(int)
df_test['Actual_BTTS_Yes'] = ((df_test['HG'] > 0) & (df_test['AG'] > 0)).astype(int)
df_test['Actual_BTTS_No'] = 1 - df_test['Actual_BTTS_Yes']
df_test['Actual_DC_1X'] = (df_test['HG'] >= df_test['AG']).astype(int)
df_test['Actual_DC_X2'] = (df_test['HG'] <= df_test['AG']).astype(int)

# Recency Weights
cutoff = pd.to_datetime('2021-01-01')
decay_rate = np.log(2) / (2.5 * 365.25)
days_before = (cutoff - df_train['Date_Parsed']).dt.days.clip(lower=0)
w_train = np.exp(-decay_rate * days_before).values

print("Training Unified Production Models...")
# 1. Regressors (HistGB + LightGBM Poisson)
hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.0306, random_state=42).fit(X_train, y_h_train, sample_weight=w_train)
hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.0306, random_state=42).fit(X_train, y_a_train, sample_weight=w_train)
p_hgb_h = np.clip(hgb_h.predict(X_test), 0.2, 5.0)
p_hgb_a = np.clip(hgb_a.predict(X_test), 0.2, 5.0)

lgb_h = lgb.LGBMRegressor(objective='poisson', n_estimators=200, max_depth=3, num_leaves=6, learning_rate=0.0619, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_h_train, sample_weight=w_train)
lgb_a = lgb.LGBMRegressor(objective='poisson', n_estimators=200, max_depth=3, num_leaves=6, learning_rate=0.0619, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_a_train, sample_weight=w_train)
p_lgb_h = np.clip(lgb_h.predict(X_test), 0.2, 5.0)
p_lgb_a = np.clip(lgb_a.predict(X_test), 0.2, 5.0)

base_lh = 0.50 * p_hgb_h + 0.50 * p_lgb_h
base_la = 0.50 * p_hgb_a + 0.50 * p_lgb_a

# 2. Over/Under 2.5 Direct Classifier
y_ou_train = ((df_train['FT_HomeScore'] + df_train['FT_AwayScore']) > 2.5).astype(int).values
clf_ou_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.035, random_state=42).fit(X_train, y_ou_train, sample_weight=w_train)
clf_ou_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.04, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_ou_train, sample_weight=w_train)
p_direct_ou = 0.50 * clf_ou_hgb.predict_proba(X_test)[:, 1] + 0.50 * clf_ou_lgb.predict_proba(X_test)[:, 1]

# 3. BTTS Domain-Augmented Direct Classifier
mkt_btts_tr = np.clip(1.0 / df_train['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in df_train else np.full(len(df_train), 0.55)
mkt_btts_te = np.clip(1.0 / df_test['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in df_test else np.full(len(df_test), 0.57)
mkt_btts_tr = np.nan_to_num(mkt_btts_tr, nan=0.55)
mkt_btts_te = np.nan_to_num(mkt_btts_te, nan=0.57)

X_tr_btts = np.column_stack([X_train, mkt_btts_tr.reshape(-1, 1)])
X_te_btts = np.column_stack([X_test, mkt_btts_te.reshape(-1, 1)])

y_btts_train = ((df_train['FT_HomeScore'] > 0) & (df_train['FT_AwayScore'] > 0)).astype(int).values
clf_btts_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, random_state=42).fit(X_tr_btts, y_btts_train, sample_weight=w_train)
clf_btts_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.035, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_btts, y_btts_train, sample_weight=w_train)
p_direct_btts = 0.50 * clf_btts_hgb.predict_proba(X_te_btts)[:, 1] + 0.50 * clf_btts_lgb.predict_proba(X_te_btts)[:, 1]

# Copula helper
def frank_copula(u, v, theta=-1.20):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

# Simulate 300 matches with 2D Harmonization (Dual Over/Under + Dual BTTS + Copula)
records = []
for i in range(len(df_test)):
    lh, la = float(base_lh[i]), float(base_la[i])
    fx = [poisson.cdf(k, lh) for k in range(9)]
    fy = [poisson.cdf(k, la) for k in range(9)]
    
    # 1. Base copula matrix
    mat = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
    mat = mat / mat.sum()
    
    # Structural probabilities
    x_idx, y_idx = np.indices(mat.shape)
    struct_ou = float(mat[x_idx + y_idx > 2.5].sum())
    struct_btts = float(mat[1:, 1:].sum())
    
    # Dual Blend Targets
    target_ou = 0.50 * struct_ou + 0.50 * p_direct_ou[i]
    target_btts = 0.50 * struct_btts + 0.50 * p_direct_btts[i]
    
    # 2D Harmonization (RAS scaling)
    # Step A: Scale Over/Under totals
    over_mask = (x_idx + y_idx) > 2.5
    under_mask = ~over_mask
    if mat[over_mask].sum() > 0:
        mat[over_mask] *= (target_ou / mat[over_mask].sum())
    if mat[under_mask].sum() > 0:
        mat[under_mask] *= ((1.0 - target_ou) / mat[under_mask].sum())
    mat = mat / mat.sum()
    
    # Step B: Harmonize BTTS interior
    interior_mask = (x_idx >= 1) & (y_idx >= 1)
    boundary_mask = ~interior_mask
    if mat[interior_mask].sum() > 0:
        mat[interior_mask] *= (target_btts / mat[interior_mask].sum())
    if mat[boundary_mask].sum() > 0:
        mat[boundary_mask] *= ((1.0 - target_btts) / mat[boundary_mask].sum())
    mat = mat / mat.sum()
    
    # Extract final consistent derivatives
    p_h = float(np.sum(np.tril(mat, -1)))
    p_d = float(np.sum(np.diag(mat)))
    p_a = float(np.sum(np.triu(mat, 1)))
    p_1x = p_h + p_d
    p_x2 = p_d + p_a
    
    final_ou = float(mat[x_idx + y_idx > 2.5].sum())
    final_btts = float(mat[1:, 1:].sum())
    
    max_idx = np.unravel_index(np.argmax(mat), mat.shape)
    top_score = f"{max_idx[0]}-{max_idx[1]}"
    top_prob = float(mat[max_idx])
    
    records.append({
        'lh': lh, 'la': la,
        'p_1x': p_1x, 'p_x2': p_x2,
        'p_ou25_over': final_ou, 'p_ou25_under': 1.0 - final_ou,
        'p_btts_yes': final_btts, 'p_btts_no': 1.0 - final_btts,
        'top_score': top_score, 'top_prob': top_prob
    })

df_rec = pd.DataFrame(records)

print("=" * 80)
print("UNIFIED PRODUCTION HARMONY AUDIT (300 TEST MATCHES)")
print("=" * 80)

# 1. Double Chance 1X / X2 (Checking that core betting ROI is preserved)
o_1x = df_test['DC_FT_1X'].values if 'DC_FT_1X' in df_test else np.nan
o_x2 = df_test['DC_FT_X2'].values if 'DC_FT_X2' in df_test else np.nan

optA_bets, optA_wins, optA_pnl = 0, 0, 0.0
for i in range(len(df_test)):
    p1x, px2 = df_rec.loc[i, 'p_1x'], df_rec.loc[i, 'p_x2']
    o1x, ox2 = o_1x[i], o_x2[i]
    act_1x, act_x2 = df_test.loc[i, 'Actual_DC_1X'], df_test.loc[i, 'Actual_DC_X2']
    
    # Option A Sniper: EV >= 12%, Prob >= 55%, Odds >= 1.60
    pick = None
    if pd.notnull(o1x) and o1x >= 1.60 and p1x >= 0.55 and (p1x * o1x >= 1.12):
        pick, odd, won = '1X', o1x, (act_1x == 1)
    elif pd.notnull(ox2) and ox2 >= 1.60 and px2 >= 0.55 and (px2 * ox2 >= 1.12):
        pick, odd, won = 'X2', ox2, (act_x2 == 1)
        
    if pick:
        optA_bets += 1
        if won:
            optA_wins += 1
            optA_pnl += (odd - 1.0)
        else:
            optA_pnl -= 1.0

print(f"Double Chance Option A Sniper: Bets={optA_bets}, WinRate={optA_wins/optA_bets*100:.1f}%, Profit={optA_pnl:+.2f}u, ROI={optA_pnl/optA_bets*100:+.2f}%")

# 2. Over/Under 2.5 Performance
p_o = df_rec['p_ou25_over'].values
over_fav = p_o > 0.50
under_fav = p_o <= 0.50
ou_hits = df_test.loc[over_fav, 'Actual_Over'].sum() + df_test.loc[under_fav, 'Actual_Under'].sum()
print(f"Over/Under 2.5 Accuracy: {ou_hits}/300 ({ou_hits/300*100:.2f}%) | Brier: {brier_score_loss(df_test['Actual_Over'], p_o):.4f}")
print(f"  Over Win Rate (>50%):  {df_test.loc[over_fav, 'Actual_Over'].mean()*100:.2f}% ({df_test.loc[over_fav, 'Actual_Over'].sum()}/{over_fav.sum()})")
print(f"  Under Win Rate (<=50%):{df_test.loc[under_fav, 'Actual_Under'].mean()*100:.2f}% ({df_test.loc[under_fav, 'Actual_Under'].sum()}/{under_fav.sum()})")

# 3. BTTS Performance
p_b = df_rec['p_btts_yes'].values
btts_yes_fav = p_b > 0.50
btts_no_fav = p_b <= 0.50
btts_hits = df_test.loc[btts_yes_fav, 'Actual_BTTS_Yes'].sum() + df_test.loc[btts_no_fav, 'Actual_BTTS_No'].sum()
print(f"BTTS Decision Accuracy:  {btts_hits}/300 ({btts_hits/300*100:.2f}%) | Brier: {brier_score_loss(df_test['Actual_BTTS_Yes'], p_b):.4f}")
print(f"  BTTS Yes Win Rate (>50%):  {df_test.loc[btts_yes_fav, 'Actual_BTTS_Yes'].mean()*100:.2f}% ({df_test.loc[btts_yes_fav, 'Actual_BTTS_Yes'].sum()}/{btts_yes_fav.sum()})")
print(f"  BTTS No Win Rate (<=50%):  {df_test.loc[btts_no_fav, 'Actual_BTTS_No'].mean()*100:.2f}% ({df_test.loc[btts_no_fav, 'Actual_BTTS_No'].sum()}/{btts_no_fav.sum()})")

# 4. Multi-Market Portfolio Value Betting Total Net Profit
o_btts_y = df_test['BTTS_Yes'].values
btts_val_bets, btts_val_pnl = 0, 0.0
for i in range(len(df_test)):
    if pd.notnull(o_btts_y[i]) and o_btts_y[i] > 1.0:
        if p_b[i] * o_btts_y[i] >= 1.05 and p_b[i] >= 0.52:
            btts_val_bets += 1
            if df_test.loc[i, 'Actual_BTTS_Yes'] == 1:
                btts_val_pnl += (o_btts_y[i] - 1.0)
            else:
                btts_val_pnl -= 1.0

print(f"\nSelective Value Betting on BTTS Yes (EV >= 5%, Prob >= 52%):")
print(f"  Bets Placed: {btts_val_bets} | Net Profit: {btts_val_pnl:+.2f}u | ROI: {btts_val_pnl/btts_val_bets*100:+.2f}%")

total_pnl = optA_pnl + btts_val_pnl
total_bets = optA_bets + btts_val_bets
print(f"\n================================================================================")
print(f"🔥 COMBINED MULTI-MARKET PORTFOLIO (DOUBLE CHANCE SNIPER + BTTS YES VALUE):")
print(f"  Total Bets: {total_bets} | Combined Profit: {total_pnl:+.2f} units | Combined ROI: {total_pnl/total_bets*100:+.2f}%")
print(f"================================================================================")
