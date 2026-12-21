import sys
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
from sklearn.metrics import brier_score_loss

BASE_DIR = r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league"
CACHE_NPZ = f"{BASE_DIR}/data/domain_features_cache.npz"
TRAIN_CSV = f"{BASE_DIR}/data/train_slate.csv"
TEST_CSV = f"{BASE_DIR}/data/test_slate_300.csv"

npz = np.load(CACHE_NPZ, allow_pickle=True)
X_train, X_test = npz['X_train'], npz['X_test']
y_h_train, y_a_train = npz['y_h_train'], npz['y_a_train']

df_train = pd.read_csv(TRAIN_CSV, low_memory=False)
df_test = pd.read_csv(TEST_CSV, low_memory=False)
df_train['Date_Parsed'] = pd.to_datetime(df_train['Date_Parsed'])

df_test['HG'] = df_test['FT_HomeScore'].astype(int)
df_test['AG'] = df_test['FT_AwayScore'].astype(int)
df_test['TotalGoals'] = df_test['HG'] + df_test['AG']
df_test['Actual_Over'] = (df_test['TotalGoals'] > 2.5).astype(int)
df_test['Actual_Under'] = (df_test['TotalGoals'] < 2.5).astype(int)

# Copula helper
def build_score_matrix(lh, la, theta=-1.20, max_goals=7):
    lh = max(0.05, float(lh))
    la = max(0.05, float(la))
    mat = np.zeros((max_goals, max_goals))
    fx = [poisson.cdf(k, lh) for k in range(max_goals + 1)]
    fy = [poisson.cdf(k, la) for k in range(max_goals + 1)]
    
    def frank(u, v):
        if abs(theta) < 1e-5: return u * v
        u_c = np.clip(u, 1e-9, 1.0)
        v_c = np.clip(v, 1e-9, 1.0)
        num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
        den = np.exp(-theta) - 1.0
        return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            mat[x, y] = max(0.0, frank(u1, v1) - frank(u1, v0) - frank(u0, v1) + frank(u0, v0))
    s = mat.sum()
    return mat / s if s > 0 else mat

def evaluate_preds(lh_arr, la_arr, name=""):
    p_overs = []
    p_unders = []
    tot_pred_goals = []
    for lh, la in zip(lh_arr, la_arr):
        mat = build_score_matrix(lh, la)
        x_idx, y_idx = np.indices(mat.shape)
        p_o = float(np.sum(mat[(x_idx + y_idx) > 2.5]))
        p_u = float(np.sum(mat[(x_idx + y_idx) < 2.5]))
        p_overs.append(p_o)
        p_unders.append(p_u)
        tot_pred_goals.append(lh + la)
    
    p_overs = np.array(p_overs)
    p_unders = np.array(p_unders)
    
    over_fav = p_overs > 0.50
    under_fav = p_unders > 0.50
    
    hit_over = df_test.loc[over_fav, 'Actual_Over'].mean() * 100 if over_fav.sum() > 0 else 0.0
    hit_under = df_test.loc[under_fav, 'Actual_Under'].mean() * 100 if under_fav.sum() > 0 else 0.0
    
    brier_o = brier_score_loss(df_test['Actual_Over'], p_overs)
    
    print(f"\n--- {name} ---")
    print(f"Mean Pred Total Goals: {np.mean(tot_pred_goals):.3f} (Actual: {df_test['TotalGoals'].mean():.3f})")
    print(f"Mean Pred P(Over):     {np.mean(p_overs)*100:.2f}% (Actual: {df_test['Actual_Over'].mean()*100:.2f}%)")
    print(f"Mean Pred P(Under):    {np.mean(p_unders)*100:.2f}% (Actual: {df_test['Actual_Under'].mean()*100:.2f}%)")
    print(f"Over Hits (>50%):      {df_test.loc[over_fav, 'Actual_Over'].sum()} / {over_fav.sum()} ({hit_over:.2f}%)")
    print(f"Under Hits (>50%):     {df_test.loc[under_fav, 'Actual_Under'].sum()} / {under_fav.sum()} ({hit_under:.2f}%)")
    print(f"Brier Score OU:        {brier_o:.4f}")
    return p_overs, p_unders

# 1. Baseline Unweighted HistGB
print("Training Baseline Unweighted HistGB...")
hgb_h0 = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_h_train)
hgb_a0 = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_a_train)
pred_h0 = np.clip(hgb_h0.predict(X_test), 0.2, 5.0)
pred_a0 = np.clip(hgb_a0.predict(X_test), 0.2, 5.0)
evaluate_preds(pred_h0, pred_a0, "Unweighted HistGB")

# 2. Test Recency Weightings
cutoff = pd.to_datetime('2021-01-01')
for hl in [2, 3, 4, 5]:
    decay_rate = np.log(2) / (hl * 365.25)
    days_before = (cutoff - df_train['Date_Parsed']).dt.days.clip(lower=0)
    w = np.exp(-decay_rate * days_before).values
    
    hgb_hw = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_h_train, sample_weight=w)
    hgb_aw = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_a_train, sample_weight=w)
    pred_hw = np.clip(hgb_hw.predict(X_test), 0.2, 5.0)
    pred_aw = np.clip(hgb_aw.predict(X_test), 0.2, 5.0)
    evaluate_preds(pred_hw, pred_aw, f"Recency Weighted HistGB (Half-life {hl}y)")
