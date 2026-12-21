import sys
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.metrics import brier_score_loss, log_loss

BASE_DIR = r"d:\Project\Desk\sports\soccer\leagues\england\premier_league"
DATA_DIR = f"{BASE_DIR}/data"

# Load cached domain features
npz = np.load(f"{DATA_DIR}/domain_features_cache.npz", allow_pickle=True)
X_train = npz['X_train']
X_test = npz['X_test']
y_h_train = npz['y_h_train']
y_a_train = npz['y_a_train']

df_train = pd.read_csv(f"{DATA_DIR}/train_slate.csv", low_memory=False)
df_test = pd.read_csv(f"{DATA_DIR}/test_slate_300.csv", low_memory=False)
df_train['Date_dt'] = pd.to_datetime(df_train['Date'])
df_test['Date_dt'] = pd.to_datetime(df_test['Date'])

df_test['HG'] = df_test['FT_HomeScore'].astype(int)
df_test['AG'] = df_test['FT_AwayScore'].astype(int)
df_test['TotalGoals'] = df_test['HG'] + df_test['AG']
df_test['Actual_Over'] = (df_test['TotalGoals'] > 2.5).astype(int)
df_test['Actual_Under'] = (df_test['TotalGoals'] < 2.5).astype(int)

# Copula helper
def build_score_matrix(lh, la, theta=-1.20, max_goals=8):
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

def evaluate_epl_preds(lh_arr, la_arr, name=""):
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
    
    n_over = over_fav.sum()
    n_under = under_fav.sum()
    
    hits_over = df_test.loc[over_fav, 'Actual_Over'].sum()
    hits_under = df_test.loc[under_fav, 'Actual_Under'].sum()
    
    hit_over_pct = (hits_over / n_over * 100.0) if n_over > 0 else 0.0
    hit_under_pct = (hits_under / n_under * 100.0) if n_under > 0 else 0.0
    
    # Overall threshold accuracy (when picking whichever is > 50%)
    overall_correct = hits_over + hits_under
    overall_calls = n_over + n_under
    overall_acc = overall_correct / overall_calls * 100.0 if overall_calls > 0 else 0.0
    
    brier = brier_score_loss(df_test['Actual_Over'], p_overs)
    
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {name}")
    print(f"{'='*70}")
    print(f"Mean Pred Goals:       {np.mean(tot_pred_goals):.3f} (Actual: {df_test['TotalGoals'].mean():.3f})")
    print(f"Mean Pred P(Over 2.5): {np.mean(p_overs)*100:.2f}% (Actual: {df_test['Actual_Over'].mean()*100:.2f}%)")
    print(f"Mean Pred P(Under 2.5):{np.mean(p_unders)*100:.2f}% (Actual: {df_test['Actual_Under'].mean()*100:.2f}%)")
    print(f"Over 2.5 Predicted (>50%):  {n_over:3d} matches | Hits: {hits_over:3d} ({hit_over_pct:.2f}%)")
    print(f"Under 2.5 Predicted (>50%): {n_under:3d} matches | Hits: {hits_under:3d} ({hit_under_pct:.2f}%)")
    print(f"Overall O/U Decision Accuracy: {overall_correct}/{overall_calls} ({overall_acc:.2f}%)")
    print(f"Brier Score OU:        {brier:.4f}")
    
    return {
        'name': name,
        'pred_goals': np.mean(tot_pred_goals),
        'pred_p_over': np.mean(p_overs),
        'pred_p_under': np.mean(p_unders),
        'n_over': n_over,
        'hits_over': hits_over,
        'hit_over_pct': hit_over_pct,
        'n_under': n_under,
        'hits_under': hits_under,
        'hit_under_pct': hit_under_pct,
        'overall_acc': overall_acc,
        'brier': brier
    }

results = []

# =========================================================================
# 1. BASELINE UNWEIGHTED MODELS
# =========================================================================
print("\n[1/5] Fitting Baseline Unweighted HistGB...")
hgb_h0 = HistGradientBoostingRegressor(loss='poisson', max_depth=4, max_leaf_nodes=7, learning_rate=0.035, min_samples_leaf=25, l2_regularization=0.05, random_state=42).fit(X_train, y_h_train)
hgb_a0 = HistGradientBoostingRegressor(loss='poisson', max_depth=4, max_leaf_nodes=7, learning_rate=0.035, min_samples_leaf=25, l2_regularization=0.05, random_state=42).fit(X_train, y_a_train)
pred_h0 = np.clip(hgb_h0.predict(X_test), 0.2, 5.0)
pred_a0 = np.clip(hgb_a0.predict(X_test), 0.2, 5.0)
results.append(evaluate_epl_preds(pred_h0, pred_a0, "1. Baseline Unweighted HistGB"))

print("[2/5] Fitting Baseline Unweighted LightGBM...")
lgb_h0 = lgb.LGBMRegressor(objective='poisson', max_depth=4, num_leaves=8, learning_rate=0.04, min_child_samples=30, random_state=42, verbose=-1).fit(X_train, y_h_train)
lgb_a0 = lgb.LGBMRegressor(objective='poisson', max_depth=4, num_leaves=8, learning_rate=0.04, min_child_samples=30, random_state=42, verbose=-1).fit(X_train, y_a_train)
pred_lgb_h0 = np.clip(lgb_h0.predict(X_test), 0.2, 5.0)
pred_lgb_a0 = np.clip(lgb_a0.predict(X_test), 0.2, 5.0)
results.append(evaluate_epl_preds(pred_lgb_h0, pred_lgb_a0, "2. Baseline Unweighted LightGBM"))

# =========================================================================
# 2. RECENCY WEIGHTED MODELS (Test multiple half-lives)
# =========================================================================
cutoff = pd.to_datetime('2021-01-01')

for hl in [2.0, 2.5, 3.5, 5.0]:
    decay_rate = np.log(2) / (hl * 365.25)
    days_before = (cutoff - df_train['Date_dt']).dt.days.clip(lower=0)
    w = np.exp(-decay_rate * days_before).values
    eff_n = (w.sum())**2 / (w**2).sum()
    
    # Fit HistGB with recency weights
    hgb_hw = HistGradientBoostingRegressor(loss='poisson', max_depth=4, max_leaf_nodes=7, learning_rate=0.035, min_samples_leaf=25, l2_regularization=0.05, random_state=42).fit(X_train, y_h_train, sample_weight=w)
    hgb_aw = HistGradientBoostingRegressor(loss='poisson', max_depth=4, max_leaf_nodes=7, learning_rate=0.035, min_samples_leaf=25, l2_regularization=0.05, random_state=42).fit(X_train, y_a_train, sample_weight=w)
    pred_hw = np.clip(hgb_hw.predict(X_test), 0.2, 5.0)
    pred_aw = np.clip(hgb_aw.predict(X_test), 0.2, 5.0)
    results.append(evaluate_epl_preds(pred_hw, pred_aw, f"Recency-Weighted HistGB (Half-life = {hl}y, Eff N = {eff_n:.0f})"))
    
    # Fit LightGBM with recency weights
    lgb_hw = lgb.LGBMRegressor(objective='poisson', max_depth=4, num_leaves=8, learning_rate=0.04, min_child_samples=30, random_state=42, verbose=-1).fit(X_train, y_h_train, sample_weight=w)
    lgb_aw = lgb.LGBMRegressor(objective='poisson', max_depth=4, num_leaves=8, learning_rate=0.04, min_child_samples=30, random_state=42, verbose=-1).fit(X_train, y_a_train, sample_weight=w)
    pred_lgb_hw = np.clip(lgb_hw.predict(X_test), 0.2, 5.0)
    pred_lgb_aw = np.clip(lgb_aw.predict(X_test), 0.2, 5.0)
    results.append(evaluate_epl_preds(pred_lgb_hw, pred_lgb_aw, f"Recency-Weighted LightGBM (Half-life = {hl}y, Eff N = {eff_n:.0f})"))

# =========================================================================
# 3. TABNET REGRESSOR TEST (Baseline vs Weighted)
# =========================================================================
print("\nFitting Baseline TabNet...")
tn_h0 = TabNetRegressor(n_d=24, n_a=24, n_steps=3, gamma=1.2, lambda_sparse=1e-4, verbose=0, seed=42)
tn_a0 = TabNetRegressor(n_d=24, n_a=24, n_steps=3, gamma=1.2, lambda_sparse=1e-4, verbose=0, seed=42)
tn_h0.fit(X_train, y_h_train.reshape(-1, 1), max_epochs=25, patience=8, batch_size=256, virtual_batch_size=64)
tn_a0.fit(X_train, y_a_train.reshape(-1, 1), max_epochs=25, patience=8, batch_size=256, virtual_batch_size=64)
pred_tn_h0 = np.clip(tn_h0.predict(X_test).flatten(), 0.2, 5.0)
pred_tn_a0 = np.clip(tn_a0.predict(X_test).flatten(), 0.2, 5.0)
results.append(evaluate_epl_preds(pred_tn_h0, pred_tn_a0, "Baseline Unweighted TabNet"))

print("Fitting Recency-Weighted TabNet (Half-life = 3.5y)...")
decay_rate35 = np.log(2) / (3.5 * 365.25)
w35 = np.exp(-decay_rate35 * (cutoff - df_train['Date_dt']).dt.days.clip(lower=0)).values
tn_hw = TabNetRegressor(n_d=24, n_a=24, n_steps=3, gamma=1.2, lambda_sparse=1e-4, verbose=0, seed=42)
tn_aw = TabNetRegressor(n_d=24, n_a=24, n_steps=3, gamma=1.2, lambda_sparse=1e-4, verbose=0, seed=42)
tn_hw.fit(X_train, y_h_train.reshape(-1, 1), weights=w35, max_epochs=25, patience=8, batch_size=256, virtual_batch_size=64)
tn_aw.fit(X_train, y_a_train.reshape(-1, 1), weights=w35, max_epochs=25, patience=8, batch_size=256, virtual_batch_size=64)
pred_tn_hw = np.clip(tn_hw.predict(X_test).flatten(), 0.2, 5.0)
pred_tn_aw = np.clip(tn_aw.predict(X_test).flatten(), 0.2, 5.0)
results.append(evaluate_epl_preds(pred_tn_hw, pred_tn_aw, "Recency-Weighted TabNet (Half-life = 3.5y)"))

# =========================================================================
# 4. QUAD / ENSEMBLE CONSENSUS (Unweighted vs Weighted)
# =========================================================================
# Baseline Ensemble: 50% HistGB + 50% TabNet (The current EPL V3 production blend)
ens_base_h = 0.50 * pred_h0 + 0.50 * pred_tn_h0
ens_base_a = 0.50 * pred_a0 + 0.50 * pred_tn_a0
results.append(evaluate_epl_preds(ens_base_h, ens_base_a, "★ CURRENT PRODUCTION EPL V3 (HistGB + TabNet Unweighted)"))

# Weighted Ensemble: 50% Weighted HistGB (3.5y) + 50% Weighted TabNet (3.5y)
hgb_h35 = HistGradientBoostingRegressor(loss='poisson', max_depth=4, max_leaf_nodes=7, learning_rate=0.035, min_samples_leaf=25, l2_regularization=0.05, random_state=42).fit(X_train, y_h_train, sample_weight=w35)
hgb_a35 = HistGradientBoostingRegressor(loss='poisson', max_depth=4, max_leaf_nodes=7, learning_rate=0.035, min_samples_leaf=25, l2_regularization=0.05, random_state=42).fit(X_train, y_a_train, sample_weight=w35)
pred_h35 = np.clip(hgb_h35.predict(X_test), 0.2, 5.0)
pred_a35 = np.clip(hgb_a35.predict(X_test), 0.2, 5.0)

ens_w_h = 0.50 * pred_h35 + 0.50 * pred_tn_hw
ens_w_a = 0.50 * pred_a35 + 0.50 * pred_tn_aw
results.append(evaluate_epl_preds(ens_w_h, ens_w_a, "★ RECENCY-WEIGHTED EPL V3 (HistGB + TabNet Weighted 3.5y)"))

# Save summary
res_df = pd.DataFrame(results)
res_df.to_csv(f"{BASE_DIR}/research/epl_recency_weighting_experiment_summary.csv", index=False)
print("\n" + "=" * 90)
print("FINAL EMPIRICAL COMPARISON SUMMARY")
print("=" * 90)
print(res_df[['name', 'pred_goals', 'hit_over_pct', 'hit_under_pct', 'overall_acc', 'brier']].to_string())
