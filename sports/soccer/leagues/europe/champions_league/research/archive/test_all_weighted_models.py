import sys
import numpy as np
import pandas as pd
from scipy.stats import poisson
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
from pytorch_tabnet.tab_model import TabNetRegressor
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

# Half-life = 2.5 years exponential decay prior to 2021
cutoff = pd.to_datetime('2021-01-01')
decay_rate = np.log(2) / (2.5 * 365.25)
days_before = (cutoff - df_train['Date_Parsed']).dt.days.clip(lower=0)
w = np.exp(-decay_rate * days_before).values

print("Training weighted models (Half-life = 2.5y before 2021)...")
# 1. HistGB
hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_h_train, sample_weight=w)
hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_a_train, sample_weight=w)
pred_hgb_h = np.clip(hgb_h.predict(X_test), 0.2, 5.0)
pred_hgb_a = np.clip(hgb_a.predict(X_test), 0.2, 5.0)

# 2. LightGBM
lgb_h = lgb.LGBMRegressor(objective='poisson', n_estimators=200, max_depth=3, num_leaves=6, learning_rate=0.0619, min_child_samples=43, subsample=0.762, colsample_bytree=0.916, reg_alpha=0.199, reg_lambda=0.019, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_h_train, sample_weight=w)
lgb_a = lgb.LGBMRegressor(objective='poisson', n_estimators=200, max_depth=3, num_leaves=6, learning_rate=0.0619, min_child_samples=43, subsample=0.762, colsample_bytree=0.916, reg_alpha=0.199, reg_lambda=0.019, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_a_train, sample_weight=w)
pred_lgb_h = np.clip(lgb_h.predict(X_test), 0.2, 5.0)
pred_lgb_a = np.clip(lgb_a.predict(X_test), 0.2, 5.0)

# 3. TabNet
tn_h = TabNetRegressor(n_d=32, n_a=32, n_steps=5, gamma=1.5, lambda_sparse=1e-3, verbose=0, seed=42)
tn_a = TabNetRegressor(n_d=32, n_a=32, n_steps=5, gamma=1.5, lambda_sparse=1e-3, verbose=0, seed=42)
tn_h.fit(X_train, y_h_train.reshape(-1, 1), weights=w, max_epochs=35, patience=10, batch_size=256, virtual_batch_size=64)
tn_a.fit(X_train, y_a_train.reshape(-1, 1), weights=w, max_epochs=35, patience=10, batch_size=256, virtual_batch_size=64)
pred_tn_h = np.clip(tn_h.predict(X_test).flatten(), 0.2, 5.0)
pred_tn_a = np.clip(tn_a.predict(X_test).flatten(), 0.2, 5.0)

# Ballot D (Grand Quad Super-Engine weights: 35% HistGB + 15% LGBM + 50% TabNet for quick evaluation)
# or pure tree consensus
bA_h = 0.50 * pred_hgb_h + 0.50 * pred_lgb_h
bA_a = 0.50 * pred_hgb_a + 0.50 * pred_lgb_a

bC_h = 0.40 * pred_hgb_h + 0.30 * pred_lgb_h + 0.30 * pred_tn_h
bC_a = 0.40 * pred_hgb_a + 0.30 * pred_lgb_a + 0.30 * pred_tn_a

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

for name, (lh_arr, la_arr) in [("Weighted HistGB", (pred_hgb_h, pred_hgb_a)),
                               ("Weighted LightGBM", (pred_lgb_h, pred_lgb_a)),
                               ("Weighted TabNet", (pred_tn_h, pred_tn_a)),
                               ("Weighted Consensus bC", (bC_h, bC_a))]:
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
    
    print(f"\nModel: {name}")
    print(f"  Pred Goals: {np.mean(tot_pred_goals):.3f} (Actual: 3.423)")
    print(f"  Pred P(Over): {np.mean(p_overs)*100:.1f}% | Pred P(Under): {np.mean(p_unders)*100:.1f}%")
    print(f"  Over Win Rate (>50%):  {hit_over:.2f}% ({df_test.loc[over_fav, 'Actual_Over'].sum()}/{over_fav.sum()})")
    print(f"  Under Win Rate (>50%): {hit_under:.2f}% ({df_test.loc[under_fav, 'Actual_Under'].sum()}/{under_fav.sum()})")
