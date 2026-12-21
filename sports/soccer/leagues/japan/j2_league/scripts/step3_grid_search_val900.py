"""
sports/soccer/leagues/japan/j2_league/scripts/step3_grid_search_val900.py
========================================================================================
Japan J2 League — Step 3: Deep Hyperparameter, Feature-Set & Half-Life Grid (900-Val)
========================================================================================
Strictly on 3-Fold Expanding 900-Val (ZERO access to test_slate_300.csv):
  1. Sweeps Half-Lives (1.0y, 1.5y, 2.0y, 3.0y, 4.5y) x Feature Sets (X47, X57, X75)
     x Regularized Hyperparameter Grids across top Totals, BTTS, and Double Chance families.
  2. Saves all calibrated 900-Val candidate probability arrays to `j2_val900_candidates.npz`
     for exhaustive K=4 / K=5 orthogonal consensus search in Step 4.
========================================================================================
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import (
    apply_temperature_scaler,
    fit_temperature_scaler,
)
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    DATA_DIR,
    REPORTS_DIR,
    build_j2_feature_matrices,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j2_clean,
)


def eval_stream(val_df, p_yes, y_true, col_y, col_n, min_odds=1.50, min_ev=0.05):
    n = len(val_df)
    oy = pd.to_numeric(val_df[col_y], errors="coerce").to_numpy(dtype=float)
    on = pd.to_numeric(val_df[col_n], errors="coerce").to_numpy(dtype=float)
    mkt_p = np.full(n, np.nan)
    for i in range(n):
        if math.isfinite(oy[i]) and math.isfinite(on[i]) and oy[i] > 1.01 and on[i] > 1.01:
            mkt_p[i] = devig_power_odds([oy[i], on[i]])[0]
    mk = np.isfinite(mkt_p)
    bm = float(brier_score_loss(y_true[mk], np.clip(p_yes[mk], 1e-4, 1 - 1e-4)))
    bk = float(brier_score_loss(y_true[mk], np.clip(mkt_p[mk], 1e-4, 1 - 1e-4)))
    lm = float(log_loss(y_true[mk], np.clip(p_yes[mk], 1e-4, 1 - 1e-4)))
    lk = float(log_loss(y_true[mk], np.clip(mkt_p[mk], 1e-4, 1 - 1e-4)))
    pnls, fold_pnls, wins, bets = [], [0.0, 0.0, 0.0], 0, 0
    for i in range(n):
        if not mk[i]:
            continue
        py, pn = float(p_yes[i]), 1.0 - float(p_yes[i])
        ev_y = py * oy[i] - 1.0 if oy[i] >= min_odds else -999.0
        ev_n = pn * on[i] - 1.0 if on[i] >= min_odds else -999.0
        if max(ev_y, ev_n) >= min_ev:
            bets += 1
            if ev_y >= ev_n:
                w = int(y_true[i] == 1); pnl = (oy[i] - 1.0) if w else -1.0
            else:
                w = int(y_true[i] == 0); pnl = (on[i] - 1.0) if w else -1.0
            wins += w; pnls.append(pnl); fold_pnls[min(2, i // 300)] += pnl
    cum = np.cumsum(pnls) if bets else np.array([0.0])
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    net = float(cum[-1]) if bets else 0.0
    return {
        "brier": round(bm, 5), "diff_bps": round((bm - bk) * 10000.0, 1),
        "ll": round(lm, 5), "law11": bool(bm < bk and lm < lk),
        "bets": bets, "sr": round(100.0 * wins / bets, 1) if bets else 0.0,
        "pnl": round(net, 2), "roi": round(100.0 * net / bets, 2) if bets else 0.0,
        "dd": round(dd, 2), "calmar": round(net / max(1.0, dd), 2),
        "pos_folds": sum(1 for fp in fold_pnls if fp > 0),
        "folds": [round(fp, 2) for fp in fold_pnls],
    }


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J2 LEAGUE — STEP 3: DEEP HYPERPARAMETER & HALF-LIFE GRID SEARCH (900-VAL ONLY)")
    print("=" * 124)

    clean_df = load_or_build_j2_clean(force_rebuild=False)
    X47, X57, X75 = build_j2_feature_matrices(clean_df)
    X_MAP = {"X47": X47, "X57": X57, "X75": X75}

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)
    y_val_ov = y_ov[n - 1200 : test_start]
    y_val_bt = y_bt[n - 1200 : test_start]

    rho_j2 = -0.06
    tot_store: Dict[str, List[np.ndarray]] = {}
    bt_store: Dict[str, List[np.ndarray]] = {}

    # Define rich, regularized, orthogonal candidate grids
    tot_configs = []
    # 1. XGB-Poisson grid
    for fset in ["X75", "X57"]:
        for hl in [1.2, 2.0, 3.0, 4.5]:
            for depth, mcw, lam in [(2, 25, 12.0), (2, 40, 20.0), (3, 25, 10.0), (3, 40, 18.0)]:
                tot_configs.append((f"XGBPois_{fset}_hl{hl}_d{depth}_m{mcw}_l{int(lam)}", "xgb_pois", fset, hl, {"max_depth": depth, "min_child_weight": mcw, "reg_lambda": lam}))
    # 2. LGB-Poisson grid
    for fset in ["X75", "X57"]:
        for hl in [1.2, 2.0, 3.0, 4.5]:
            for depth, mcs, lam in [(2, 35, 12.0), (3, 30, 10.0), (3, 50, 20.0)]:
                tot_configs.append((f"LGBPois_{fset}_hl{hl}_d{depth}_m{mcs}_l{int(lam)}", "lgb_pois", fset, hl, {"max_depth": depth, "min_child_samples": mcs, "reg_lambda": lam}))
    # 3. CatBoost-Poisson grid
    for fset in ["X75", "X57"]:
        for hl in [1.2, 2.0, 3.0, 4.5]:
            for depth, l2 in [(2, 15.0), (3, 18.0), (4, 25.0)]:
                tot_configs.append((f"CatPois_{fset}_hl{hl}_d{depth}_l{int(l2)}", "cat_pois", fset, hl, {"depth": depth, "l2_leaf_reg": l2}))
    # 4. Binary Totals classifiers (HistGBDT, XGB-Bin, LGB-Bin, ElasticNet, RF, ET, Calib-SVM)
    for fset in ["X75", "X57"]:
        for hl in [1.2, 2.0, 3.5]:
            tot_configs.append((f"HistGB_{fset}_hl{hl}_d2_l20", "histgb", fset, hl, {"max_depth": 2, "min_samples_leaf": 50, "l2_regularization": 20.0}))
            tot_configs.append((f"HistGB_{fset}_hl{hl}_d3_l15", "histgb", fset, hl, {"max_depth": 3, "min_samples_leaf": 40, "l2_regularization": 15.0}))
            tot_configs.append((f"XGBBin_{fset}_hl{hl}_d2_l15", "xgb_bin", fset, hl, {"max_depth": 2, "min_child_weight": 35, "reg_lambda": 15.0}))
            tot_configs.append((f"LGBBin_{fset}_hl{hl}_d2_l15", "lgb_bin", fset, hl, {"max_depth": 2, "min_child_samples": 45, "reg_lambda": 15.0}))
            tot_configs.append((f"ENet_{fset}_hl{hl}_C004", "enet", fset, hl, {"C": 0.04, "l1_ratio": 0.5}))
            tot_configs.append((f"ENet_{fset}_hl{hl}_C002", "enet", fset, hl, {"C": 0.02, "l1_ratio": 0.3}))
            tot_configs.append((f"RF_{fset}_hl{hl}_d5_m35", "rf", fset, hl, {"max_depth": 5, "min_samples_leaf": 35}))
            tot_configs.append((f"ET_{fset}_hl{hl}_d5_m35", "et", fset, hl, {"max_depth": 5, "min_samples_leaf": 35}))
            tot_configs.append((f"SVM_{fset}_hl{hl}_C03", "svm", fset, hl, {"C": 0.3}))

    bt_configs = []
    # Factorized BTTS + Poisson BTTS + Linear/RF/ET/SVM BTTS
    for fset in ["X57", "X75"]:
        for hl in [1.2, 2.0, 3.0, 4.5]:
            bt_configs.append((f"CatFact_{fset}_hl{hl}_d2_l15", "cat_fact", fset, hl, {"depth": 2, "l2_leaf_reg": 15.0}))
            bt_configs.append((f"CatFact_{fset}_hl{hl}_d3_l20", "cat_fact", fset, hl, {"depth": 3, "l2_leaf_reg": 20.0}))
            bt_configs.append((f"LGBFact_{fset}_hl{hl}_d2_m40_l15", "lgb_fact", fset, hl, {"max_depth": 2, "min_child_samples": 40, "reg_lambda": 15.0}))
            bt_configs.append((f"XGBFact_{fset}_hl{hl}_d2_m30_l15", "xgb_fact", fset, hl, {"max_depth": 2, "min_child_weight": 30, "reg_lambda": 15.0}))
            bt_configs.append((f"ETFact_{fset}_hl{hl}_d5_m30", "et_fact", fset, hl, {"max_depth": 5, "min_samples_leaf": 30}))
            bt_configs.append((f"RFFact_{fset}_hl{hl}_d5_m30", "rf_fact", fset, hl, {"max_depth": 5, "min_samples_leaf": 30}))
            bt_configs.append((f"LogFact_{fset}_hl{hl}_C003", "log_fact", fset, hl, {"C": 0.03}))
            bt_configs.append((f"CatPoisBT_{fset}_hl{hl}_d3_l18", "cat_pois", fset, hl, {"depth": 3, "l2_leaf_reg": 18.0}))
            bt_configs.append((f"XGBPoisBT_{fset}_hl{hl}_d2_l15", "xgb_pois", fset, hl, {"max_depth": 2, "min_child_weight": 30, "reg_lambda": 15.0}))
            bt_configs.append((f"LGBPoisBT_{fset}_hl{hl}_d2_l15", "lgb_pois", fset, hl, {"max_depth": 2, "min_child_samples": 35, "reg_lambda": 15.0}))
            bt_configs.append((f"SVMBT_{fset}_hl{hl}_C04", "svm", fset, hl, {"C": 0.4}))

    print(f"Total configs to evaluate across 3 expanding folds: {len(tot_configs)} Totals + {len(bt_configs)} BTTS")

    for fi, (fs, fe) in enumerate(val_folds):
        t_f = time.time()
        print(f"\n--- Fold {fi+1}/3 [{fs}:{fe}] ---")
        w_cache = {
            hl: compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=hl)
            for hl in [1.2, 2.0, 3.0, 3.5, 4.5]
        }

        # Run Totals configs
        for name, kind, fset, hl, p in tot_configs:
            Xtr, Xva = X_MAP[fset][:fs], X_MAP[fset][fs:fe]
            w = w_cache[hl]
            if kind == "xgb_pois":
                mh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=4, **p).fit(Xtr, y_h[:fs], sample_weight=w)
                ma = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, random_state=43, n_jobs=4, **p).fit(Xtr, y_a[:fs], sample_weight=w)
                pr = lambdas_to_probs(mh.predict(Xva), ma.predict(Xva), rho=rho_j2)["p_over25"]
            elif kind == "lgb_pois":
                nl = 4 if p["max_depth"] == 2 else 7
                mh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, num_leaves=nl, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1, **p).fit(Xtr, y_h[:fs], sample_weight=w)
                ma = lgb.LGBMRegressor(objective="poisson", n_estimators=200, num_leaves=nl, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1, **p).fit(Xtr, y_a[:fs], sample_weight=w)
                pr = lambdas_to_probs(mh.predict(Xva), ma.predict(Xva), rho=rho_j2)["p_over25"]
            elif kind == "cat_pois":
                mh = CatBoostRegressor(loss_function="Poisson", iterations=240, learning_rate=0.025, random_seed=42, verbose=0, thread_count=4, **p).fit(Xtr, y_h[:fs], sample_weight=w)
                ma = CatBoostRegressor(loss_function="Poisson", iterations=240, learning_rate=0.025, random_seed=43, verbose=0, thread_count=4, **p).fit(Xtr, y_a[:fs], sample_weight=w)
                pr = lambdas_to_probs(mh.predict(Xva), ma.predict(Xva), rho=rho_j2)["p_over25"]
            elif kind == "histgb":
                m = HistGradientBoostingClassifier(max_iter=160, learning_rate=0.025, random_state=42, **p).fit(Xtr, y_ov[:fs], sample_weight=w)
                pr = m.predict_proba(Xva)[:, 1]
            elif kind == "xgb_bin":
                m = xgb.XGBClassifier(n_estimators=180, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, eval_metric="logloss", random_state=42, n_jobs=4, **p).fit(Xtr, y_ov[:fs], sample_weight=w)
                pr = m.predict_proba(Xva)[:, 1]
            elif kind == "lgb_bin":
                m = lgb.LGBMClassifier(n_estimators=180, num_leaves=5, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1, **p).fit(Xtr, y_ov[:fs], sample_weight=w)
                pr = m.predict_proba(Xva)[:, 1]
            elif kind == "enet":
                m = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", max_iter=500, **p)).fit(Xtr, y_ov[:fs], logisticregression__sample_weight=w)
                pr = m.predict_proba(Xva)[:, 1]
            elif kind == "rf":
                m = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=4, **p).fit(Xtr, y_ov[:fs], sample_weight=w)
                pr = m.predict_proba(Xva)[:, 1]
            elif kind == "et":
                m = ExtraTreesClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=4, **p).fit(Xtr, y_ov[:fs], sample_weight=w)
                pr = m.predict_proba(Xva)[:, 1]
            elif kind == "svm":
                m = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(kernel="rbf", **p), cv=3)).fit(Xtr, y_ov[:fs])
                pr = m.predict_proba(Xva)[:, 1]
            tot_store.setdefault(name, []).append(pr)

        # Run BTTS configs
        for name, kind, fset, hl, p in bt_configs:
            Xtr, Xva = X_MAP[fset][:fs], X_MAP[fset][fs:fe]
            w = w_cache[hl]
            if kind == "cat_fact":
                mh = CatBoostClassifier(iterations=220, learning_rate=0.025, random_seed=42, verbose=0, thread_count=4, **p).fit(Xtr, y_h1[:fs], sample_weight=w)
                ma = CatBoostClassifier(iterations=220, learning_rate=0.025, random_seed=43, verbose=0, thread_count=4, **p).fit(Xtr, y_a1[:fs], sample_weight=w)
                pr = mh.predict_proba(Xva)[:, 1] * ma.predict_proba(Xva)[:, 1]
            elif kind == "lgb_fact":
                mh = lgb.LGBMClassifier(n_estimators=180, num_leaves=5, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1, **p).fit(Xtr, y_h1[:fs], sample_weight=w)
                ma = lgb.LGBMClassifier(n_estimators=180, num_leaves=5, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1, **p).fit(Xtr, y_a1[:fs], sample_weight=w)
                pr = mh.predict_proba(Xva)[:, 1] * ma.predict_proba(Xva)[:, 1]
            elif kind == "xgb_fact":
                mh = xgb.XGBClassifier(n_estimators=180, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, eval_metric="logloss", random_state=42, n_jobs=4, **p).fit(Xtr, y_h1[:fs], sample_weight=w)
                ma = xgb.XGBClassifier(n_estimators=180, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, eval_metric="logloss", random_state=43, n_jobs=4, **p).fit(Xtr, y_a1[:fs], sample_weight=w)
                pr = mh.predict_proba(Xva)[:, 1] * ma.predict_proba(Xva)[:, 1]
            elif kind == "et_fact":
                mh = ExtraTreesClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=4, **p).fit(Xtr, y_h1[:fs], sample_weight=w)
                ma = ExtraTreesClassifier(n_estimators=300, max_features="sqrt", random_state=43, n_jobs=4, **p).fit(Xtr, y_a1[:fs], sample_weight=w)
                pr = mh.predict_proba(Xva)[:, 1] * ma.predict_proba(Xva)[:, 1]
            elif kind == "rf_fact":
                mh = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=4, **p).fit(Xtr, y_h1[:fs], sample_weight=w)
                ma = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=43, n_jobs=4, **p).fit(Xtr, y_a1[:fs], sample_weight=w)
                pr = mh.predict_proba(Xva)[:, 1] * ma.predict_proba(Xva)[:, 1]
            elif kind == "log_fact":
                mh = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, **p)).fit(Xtr, y_h1[:fs], logisticregression__sample_weight=w)
                ma = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, **p)).fit(Xtr, y_a1[:fs], logisticregression__sample_weight=w)
                pr = mh.predict_proba(Xva)[:, 1] * ma.predict_proba(Xva)[:, 1]
            elif kind == "cat_pois":
                mh = CatBoostRegressor(loss_function="Poisson", iterations=240, learning_rate=0.025, random_seed=42, verbose=0, thread_count=4, **p).fit(Xtr, y_h[:fs], sample_weight=w)
                ma = CatBoostRegressor(loss_function="Poisson", iterations=240, learning_rate=0.025, random_seed=43, verbose=0, thread_count=4, **p).fit(Xtr, y_a[:fs], sample_weight=w)
                pr = lambdas_to_probs(mh.predict(Xva), ma.predict(Xva), rho=rho_j2)["p_btts_yes"]
            elif kind == "xgb_pois":
                mh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=4, **p).fit(Xtr, y_h[:fs], sample_weight=w)
                ma = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, random_state=43, n_jobs=4, **p).fit(Xtr, y_a[:fs], sample_weight=w)
                pr = lambdas_to_probs(mh.predict(Xva), ma.predict(Xva), rho=rho_j2)["p_btts_yes"]
            elif kind == "lgb_pois":
                mh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, num_leaves=5, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1, **p).fit(Xtr, y_h[:fs], sample_weight=w)
                ma = lgb.LGBMRegressor(objective="poisson", n_estimators=200, num_leaves=5, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1, **p).fit(Xtr, y_a[:fs], sample_weight=w)
                pr = lambdas_to_probs(mh.predict(Xva), ma.predict(Xva), rho=rho_j2)["p_btts_yes"]
            elif kind == "svm":
                m = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(kernel="rbf", **p), cv=3)).fit(Xtr, y_bt[:fs])
                pr = m.predict_proba(Xva)[:, 1]
            bt_store.setdefault(name, []).append(pr)
        print(f"  Fold {fi+1} completed in {time.time()-t_f:.1f}s")

    # Calibrate & Save all candidates
    npz_dict = {}
    tot_rows, bt_rows = [], []
    for name, lst in tot_store.items():
        raw = np.concatenate(lst)
        t_opt = float(np.clip(fit_temperature_scaler(raw, y_val_ov), 0.70, 1.45))
        cal = apply_temperature_scaler(raw, t_opt)
        npz_dict[f"TOT__{name}"] = cal
        res = eval_stream(val_df, cal, y_val_ov, "OU25_Over", "OU25_Under", min_ev=0.05)
        res["model"] = name; res["T"] = round(t_opt, 3)
        tot_rows.append(res)

    for name, lst in bt_store.items():
        raw = np.concatenate(lst)
        t_opt = float(np.clip(fit_temperature_scaler(raw, y_val_bt), 0.70, 1.45))
        cal = apply_temperature_scaler(raw, t_opt)
        npz_dict[f"BT__{name}"] = cal
        res = eval_stream(val_df, cal, y_val_bt, "BTTS_Yes", "BTTS_No", min_ev=0.05)
        res["model"] = name; res["T"] = round(t_opt, 3)
        bt_rows.append(res)

    np.savez_compressed(DATA_DIR / "j2_val900_candidates.npz", **npz_dict)

    tot_rows.sort(key=lambda r: (r["diff_bps"], -r["pnl"]))
    bt_rows.sort(key=lambda r: (r["diff_bps"], -r["pnl"]))

    print("\n=== TOP 20 TOTALS CANDIDATES (SORTED BY LAW 11 BRIER DIFF) ===")
    for r in tot_rows[:20]:
        print(f"  {r['model']:<30} | Brier {r['brier']:.4f} ({r['diff_bps']:+6.1f} bps) | {r['bets']:3d}b {r['sr']:4.1f}% {r['pnl']:+7.2f}u ({r['roi']:+6.2f}%) DD {r['dd']:5.2f} | {r['pos_folds']}/3 {r['folds']}")

    tot_by_pnl = sorted(tot_rows, key=lambda r: (-r["pnl"], r["dd"]))
    print("\n=== TOP 15 TOTALS CANDIDATES (SORTED BY 900-VAL PNL @ EV>=5%) ===")
    for r in tot_by_pnl[:15]:
        print(f"  {r['model']:<30} | Brier {r['brier']:.4f} ({r['diff_bps']:+6.1f} bps) | {r['bets']:3d}b {r['sr']:4.1f}% {r['pnl']:+7.2f}u ({r['roi']:+6.2f}%) DD {r['dd']:5.2f} | {r['pos_folds']}/3 {r['folds']}")

    print("\n=== TOP 20 BTTS CANDIDATES (SORTED BY LAW 11 BRIER DIFF) ===")
    for r in bt_rows[:20]:
        print(f"  {r['model']:<30} | Brier {r['brier']:.4f} ({r['diff_bps']:+6.1f} bps) | {r['bets']:3d}b {r['sr']:4.1f}% {r['pnl']:+7.2f}u ({r['roi']:+6.2f}%) DD {r['dd']:5.2f} | {r['pos_folds']}/3 {r['folds']}")

    bt_by_pnl = sorted(bt_rows, key=lambda r: (-r["pnl"], r["dd"]))
    print("\n=== TOP 15 BTTS CANDIDATES (SORTED BY 900-VAL PNL @ EV>=5%) ===")
    for r in bt_by_pnl[:15]:
        print(f"  {r['model']:<30} | Brier {r['brier']:.4f} ({r['diff_bps']:+6.1f} bps) | {r['bets']:3d}b {r['sr']:4.1f}% {r['pnl']:+7.2f}u ({r['roi']:+6.2f}%) DD {r['dd']:5.2f} | {r['pos_folds']}/3 {r['folds']}")

    (REPORTS_DIR / "step3_grid_val900.json").write_text(json.dumps({"totals": tot_rows, "btts": bt_rows}, indent=2), encoding="utf-8")
    print(f"\n✅ Saved j2_val900_candidates.npz & step3_grid_val900.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
