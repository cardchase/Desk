"""
Quick 900-Val-only check: Can BTTS pass Law 11 when fed leak-free Totals-model lambda_H/lambda_A
(from LGB-Pois-X75), or should BTTS be gated OFF under Law 11 & Power of the Pass?
"""
from __future__ import annotations
import math, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import (
    MarketGate, apply_temperature_scaler, evaluate_panel_across_slate,
    fit_temperature_scaler, make_panel_config,
)
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import (
    build_j1_feature_matrices, compute_time_weights, lambdas_to_probs, load_or_build_j1_clean,
)

clean_df = load_or_build_j1_clean(force_rebuild=False)
_, X57, X75 = build_j1_feature_matrices(clean_df)
n = len(clean_df)
val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)

y_h = clean_df["FT_HomeScore"].values.astype(float)
y_a = clean_df["FT_AwayScore"].values.astype(float)
y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
y_h1 = (y_h >= 1).astype(int)
y_a1 = (y_a >= 1).astype(int)
y_val_bt = y_bt[n - 1200 : n - 300]

by = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").to_numpy(dtype=float)
bn = pd.to_numeric(val_df["BTTS_No"], errors="coerce").to_numpy(dtype=float)
mkt_bt = np.array([devig_power_odds([by[i], bn[i]])[0] if (math.isfinite(by[i]) and math.isfinite(bn[i]) and by[i] > 1.01 and bn[i] > 1.01) else np.nan for i in range(len(val_df))])
mk = np.isfinite(mkt_bt)
bk = float(brier_score_loss(y_val_bt[mk], mkt_bt[mk]))
lk = float(log_loss(y_val_bt[mk], np.clip(mkt_bt[mk], 1e-4, 1 - 1e-4)))

# Test 1: BTTS directly from our Law 11-passing LGB-Pois-X75 lambdas + OU2.5 pre-match market odds!
# Wait: OU2.5 odds are pre-match, let's test BOTH (a) pure X57+X75 lambdas (NO OU2.5 odds, avoiding adverse selection)
# and (b) tuned MarketGate thresholds (min_p=0.50, min_ev=1.05 vs default)
preds = {}
for fs, fe in val_folds:
    w20 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.0)
    w30 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=3.0)
    # LGB-Pois-X75 lambdas -> BTTS prob
    mh = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, min_child_samples=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=4.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X75[:fs], y_h[:fs], sample_weight=w20)
    ma = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, min_child_samples=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=4.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X75[:fs], y_a[:fs], sample_weight=w20)
    preds.setdefault("LGB-Pois-X75", []).append(lambdas_to_probs(mh.predict(X75[fs:fe]), ma.predict(X75[fs:fe]), rho=-0.06)["p_btts_yes"])

    # LGB-Bin X57 hl=3.0
    b1 = lgb.LGBMClassifier(n_estimators=180, max_depth=3, num_leaves=8, min_child_samples=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=8.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X57[:fs], y_bt[:fs], sample_weight=w30)
    preds.setdefault("LGB-Bin", []).append(b1.predict_proba(X57[fs:fe])[:, 1])

    # Cat-Fact-BTTS X57 hl=3.0
    b2h = CatBoostClassifier(iterations=220, depth=4, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=42, verbose=0, thread_count=4).fit(X57[:fs], y_h1[:fs], sample_weight=w30)
    b2a = CatBoostClassifier(iterations=220, depth=4, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=43, verbose=0, thread_count=4).fit(X57[:fs], y_a1[:fs], sample_weight=w30)
    preds.setdefault("Cat-Fact", []).append(b2h.predict_proba(X57[fs:fe])[:, 1] * b2a.predict_proba(X57[fs:fe])[:, 1])

    # ET-Fact-BTTS X57 hl=3.0
    b3h = ExtraTreesClassifier(n_estimators=300, max_depth=7, min_samples_leaf=40, max_features="sqrt", random_state=42, n_jobs=4).fit(X57[:fs], y_h1[:fs], sample_weight=w30)
    b3a = ExtraTreesClassifier(n_estimators=300, max_depth=7, min_samples_leaf=40, max_features="sqrt", random_state=43, n_jobs=4).fit(X57[:fs], y_a1[:fs], sample_weight=w30)
    preds.setdefault("ET-Fact", []).append(b3h.predict_proba(X57[fs:fe])[:, 1] * b3a.predict_proba(X57[fs:fe])[:, 1])

cal = {}
for m, arrs in preds.items():
    pr = np.concatenate(arrs)
    t = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.70, 1.45))
    pc = apply_temperature_scaler(pr, t)
    cal[m] = {"p_btts_yes": pc}
    bm = float(brier_score_loss(y_val_bt[mk], pc[mk]))
    lm = float(log_loss(y_val_bt[mk], np.clip(pc[mk], 1e-4, 1 - 1e-4)))
    print(f"  {m:<16}: Brier={bm:.5f} ({(bm-bk)*10000:+.1f}b) | LL={lm:.5f} vs {lk:.5f}")

p_ens = np.mean([cal[m]["p_btts_yes"] for m in cal], axis=0)
bm = float(brier_score_loss(y_val_bt[mk], p_ens[mk]))
lm = float(log_loss(y_val_bt[mk], np.clip(p_ens[mk], 1e-4, 1 - 1e-4)))
print(f"  4-Model Ensemble: Brier={bm:.5f} ({(bm-bk)*10000:+.1f}b) | LL={lm:.5f} vs {lk:.5f} -> {'PASS' if bm<bk and lm<lk else 'FAIL'}")

# Test relaxed gates (min_p=0.50, min_ev=1.05) on this 4-model panel
for min_p, min_ev in [(0.50, 1.05), (0.52, 1.06), (0.54, 1.08)]:
    gate = {"btts": MarketGate(min_prob=min_p, min_ev=min_ev, min_odds=1.50)}
    panel = make_panel_config("K4_BT", list(cal.keys()), market_gates=gate)
    res = evaluate_panel_across_slate(val_df, panel, cal, active_markets=("btts",))
    for tk in ["opt_a", "opt_b"]:
        sc = res["scorecards"][tk]["by_market"]["btts"]
        print(f"  Gate p>={min_p:.2f} ev>={min_ev:.2f} {tk}: {sc['bets']}b {sc['strike_rate']:.1f}% SR | {sc['net_profit']:+.2f}u ({sc['roi']:+.2f}%) | DD {sc['max_drawdown']:.2f}u")
