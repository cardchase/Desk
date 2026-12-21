"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step13_per_model_hpo_val900.py
========================================================================================
Step 13 (STRICTLY 900-VAL) — Full Per-Model Hyperparameter Optimization (All 9 Models)
========================================================================================
ZERO TEST SNOOPING (Law 1): test_slate_300.csv is NEVER touched!
Systematically sweeps wide hyperparameter grids (from ultra-regularized stumps/low-C
to expressive deep/high-C configs) for ALL 9 Champion v3 models strictly on 900-Val
Log-Loss & Brier Score, then benchmarks the Tuned Ensemble vs Default Champion v3 on 900-Val.
========================================================================================
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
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
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
    safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import compute_3d_market_shocks, devig_power_odds
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import (
    compute_time_weights,
    lambdas_to_probs,
    load_serie_b_merged,
)
from sports.soccer.leagues.italy.serie_b.scripts.run_serie_b_dual_specialist import (
    BT_MODELS,
    TOT_MODELS,
    UNDER_TEMPO_GUARD_THR,
    compute_rolling_l20_goals,
    fit_dc_anchor_fold,
)

REPORTS_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/italy/serie_b/reports"


def score_preds(p_raw: np.ndarray, y_val: np.ndarray, mkt_p: np.ndarray):
    t_opt = float(np.clip(fit_temperature_scaler(p_raw, y_val), 0.70, 1.45))
    p_cal = apply_temperature_scaler(p_raw, t_opt)
    mk = np.isfinite(mkt_p)
    bm = brier_score_loss(y_val[mk], p_cal[mk])
    bk = brier_score_loss(y_val[mk], mkt_p[mk])
    lm = log_loss(y_val[mk], np.clip(p_cal[mk], 1e-4, 1 - 1e-4))
    return bm, (bm - bk) * 10000.0, lm, t_opt, p_cal


def main():
    t0 = time.time()
    print("=" * 124)
    print("🎛️  STEP 13 (900-VAL ONLY): FULL PER-MODEL HYPERPARAMETER TUNING ACROSS ALL 9 CHAMPION v3 MODELS")
    print("=" * 124)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)])
    lg_g20 = compute_rolling_l20_goals(clean_df)

    n = len(clean_df); vs, ts = n - 1200, n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[vs:ts].copy().reset_index(drop=True)
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_val_ov, y_val_bt = y_ov[vs:ts], y_bt[vs:ts]

    mkt_ov = np.array([devig_power_odds([safe_float(r["OU25_Over"]), safe_float(r["OU25_Under"])])[0] if math.isfinite(safe_float(r["OU25_Over"])) and math.isfinite(safe_float(r["OU25_Under"])) and safe_float(r["OU25_Over"]) > 1.01 and safe_float(r["OU25_Under"]) > 1.01 else np.nan for _, r in val_df.iterrows()])
    mkt_bt = np.array([devig_power_odds([safe_float(r["BTTS_Yes"]), safe_float(r["BTTS_No"])])[0] if math.isfinite(safe_float(r["BTTS_Yes"])) and math.isfinite(safe_float(r["BTTS_No"])) and safe_float(r["BTTS_Yes"]) > 1.01 and safe_float(r["BTTS_No"]) > 1.01 else np.nan for _, r in val_df.iterrows()])

    # Precompute fold weights and scaled matrices
    fold_wt_t = [compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=3.5) for fs, _ in val_folds]
    fold_wt_b = [compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.0) for fs, _ in val_folds]
    fold_sc_b = []
    for fs, fe in val_folds:
        sc = StandardScaler()
        fold_sc_b.append((sc.fit_transform(X69[:fs]), sc.transform(X69[fs:fe])))

    best_params = {}
    best_tot_cal, best_bt_cal = {}, {}

    # ==================== TOTALS 5 MODELS ====================
    print("\n  ================ STREAM 1: TOTALS (X79, hl=3.5y) HPO ================")

    # 1. XGB-Poisson
    grids_xp = [
        {"max_depth": 2, "n_estimators": 200, "learning_rate": 0.025, "reg_lambda": 12.0, "colsample_bytree": 0.65},
        {"max_depth": 2, "n_estimators": 320, "learning_rate": 0.02,  "reg_lambda": 25.0, "colsample_bytree": 0.60},
        {"max_depth": 3, "n_estimators": 220, "learning_rate": 0.03,  "reg_lambda": 4.0,  "colsample_bytree": 0.75},  # default
        {"max_depth": 3, "n_estimators": 300, "learning_rate": 0.02,  "reg_lambda": 15.0, "colsample_bytree": 0.65},
        {"max_depth": 4, "n_estimators": 180, "learning_rate": 0.025, "reg_lambda": 20.0, "colsample_bytree": 0.60},
    ]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_xp:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            mh = xgb.XGBRegressor(objective="count:poisson", subsample=0.8, random_state=42, n_jobs=4, **cfg)
            ma = xgb.XGBRegressor(objective="count:poisson", subsample=0.8, random_state=43, n_jobs=4, **cfg)
            mh.fit(X79[:fs], y_h[:fs], sample_weight=fold_wt_t[idx_f]); ma.fit(X79[:fs], y_a[:fs], sample_weight=fold_wt_t[idx_f])
            pr.append(lambdas_to_probs(mh.predict(X79[fs:fe]), ma.predict(X79[fs:fe]), rho=-0.08)["p_over25"])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_ov, mkt_ov)
        print(f"    XGB-Poisson  {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["XGB-Poisson"] = best_p; best_tot_cal["XGB-Poisson"] = {"p_over25": best_cal}

    # 2. LGB-Poisson
    grids_lp = [
        {"max_depth": 2, "num_leaves": 4,  "n_estimators": 240, "learning_rate": 0.025, "reg_lambda": 15.0, "min_child_samples": 40},
        {"max_depth": 2, "num_leaves": 4,  "n_estimators": 320, "learning_rate": 0.02,  "reg_lambda": 30.0, "min_child_samples": 60},
        {"max_depth": 3, "num_leaves": 8,  "n_estimators": 220, "learning_rate": 0.03,  "reg_lambda": 4.0,  "min_child_samples": 20},  # default
        {"max_depth": 3, "num_leaves": 6,  "n_estimators": 260, "learning_rate": 0.02,  "reg_lambda": 20.0, "min_child_samples": 50},
        {"max_depth": 4, "num_leaves": 10, "n_estimators": 180, "learning_rate": 0.025, "reg_lambda": 25.0, "min_child_samples": 60},
    ]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_lp:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            mh = lgb.LGBMRegressor(objective="poisson", subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=4, verbose=-1, **cfg)
            ma = lgb.LGBMRegressor(objective="poisson", subsample=0.8, colsample_bytree=0.7, random_state=43, n_jobs=4, verbose=-1, **cfg)
            mh.fit(X79[:fs], y_h[:fs], sample_weight=fold_wt_t[idx_f]); ma.fit(X79[:fs], y_a[:fs], sample_weight=fold_wt_t[idx_f])
            pr.append(lambdas_to_probs(mh.predict(X79[fs:fe]), ma.predict(X79[fs:fe]), rho=-0.08)["p_over25"])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_ov, mkt_ov)
        print(f"    LGB-Poisson  {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["LGB-Poisson"] = best_p; best_tot_cal["LGB-Poisson"] = {"p_over25": best_cal}

    # 3. CatBoost-Poisson
    grids_cp = [
        {"depth": 2, "iterations": 350, "learning_rate": 0.025, "l2_leaf_reg": 15.0},
        {"depth": 3, "iterations": 350, "learning_rate": 0.025, "l2_leaf_reg": 12.0},
        {"depth": 3, "iterations": 450, "learning_rate": 0.02,  "l2_leaf_reg": 25.0},
        {"depth": 4, "iterations": 280, "learning_rate": 0.03,  "l2_leaf_reg": 6.0},   # default
        {"depth": 5, "iterations": 250, "learning_rate": 0.025, "l2_leaf_reg": 20.0},
    ]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_cp:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            mh = CatBoostRegressor(loss_function="Poisson", random_seed=42, verbose=0, thread_count=4, **cfg)
            ma = CatBoostRegressor(loss_function="Poisson", random_seed=43, verbose=0, thread_count=4, **cfg)
            mh.fit(X79[:fs], y_h[:fs], sample_weight=fold_wt_t[idx_f]); ma.fit(X79[:fs], y_a[:fs], sample_weight=fold_wt_t[idx_f])
            pr.append(lambdas_to_probs(mh.predict(X79[fs:fe]), ma.predict(X79[fs:fe]), rho=-0.08)["p_over25"])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_ov, mkt_ov)
        print(f"    CatB-Poisson {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["CatBoost-Poisson"] = best_p; best_tot_cal["CatBoost-Poisson"] = {"p_over25": best_cal}

    # 4. XGB-Binary
    grids_xb = [
        {"max_depth": 2, "n_estimators": 200, "learning_rate": 0.025, "reg_lambda": 12.0, "colsample_bytree": 0.65},
        {"max_depth": 2, "n_estimators": 300, "learning_rate": 0.02,  "reg_lambda": 25.0, "colsample_bytree": 0.60},
        {"max_depth": 3, "n_estimators": 200, "learning_rate": 0.03,  "reg_lambda": 4.0,  "colsample_bytree": 0.75},  # default
        {"max_depth": 3, "n_estimators": 260, "learning_rate": 0.02,  "reg_lambda": 18.0, "colsample_bytree": 0.60},
    ]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_xb:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            clf = xgb.XGBClassifier(subsample=0.8, eval_metric="logloss", random_state=42, n_jobs=4, **cfg)
            clf.fit(X79[:fs], y_ov[:fs], sample_weight=fold_wt_t[idx_f])
            pr.append(clf.predict_proba(X79[fs:fe])[:, 1])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_ov, mkt_ov)
        print(f"    XGB-Binary   {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["XGB-Binary"] = best_p; best_tot_cal["XGB-Binary"] = {"p_over25": best_cal}

    # 5. ExtraTrees (Totals)
    grids_et = [
        {"n_estimators": 350, "max_depth": 4,  "min_samples_leaf": 35, "max_features": "sqrt"},
        {"n_estimators": 350, "max_depth": 6,  "min_samples_leaf": 18, "max_features": "sqrt"},  # default
        {"n_estimators": 350, "max_depth": 8,  "min_samples_leaf": 25, "max_features": 0.35},
        {"n_estimators": 350, "max_depth": 10, "min_samples_leaf": 15, "max_features": "sqrt"},
    ]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_et:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            clf = ExtraTreesClassifier(random_state=42, n_jobs=4, **cfg)
            clf.fit(X79[:fs], y_ov[:fs], sample_weight=fold_wt_t[idx_f])
            pr.append(clf.predict_proba(X79[fs:fe])[:, 1])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_ov, mkt_ov)
        print(f"    ExtraTrees   {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["ExtraTrees"] = best_p; best_tot_cal["ExtraTrees"] = {"p_over25": best_cal}

    # ==================== BTTS 4 MODELS ====================
    print("\n  ================ STREAM 2: BTTS (X69, hl=2.0y) HPO ================")

    # 6. Calibrated-SVM
    grids_svm = [
        {"C": 0.15, "gamma": "scale", "win": 3500},
        {"C": 0.50, "gamma": "scale", "win": 3500},  # default
        {"C": 1.20, "gamma": "scale", "win": 3500},
        {"C": 0.50, "gamma": 0.005,   "win": 3500},
        {"C": 0.50, "gamma": "scale", "win": 5000},
        {"C": 0.25, "gamma": "scale", "win": 2500},
    ]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_svm:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            Xs_tr, Xs_va = fold_sc_b[idx_f]
            s_i = max(0, fs - cfg["win"])
            clf = CalibratedClassifierCV(SVC(C=cfg["C"], kernel="rbf", gamma=cfg["gamma"], random_state=42), method="sigmoid", cv=3)
            clf.fit(Xs_tr[s_i:], y_bt[s_i:fs])
            pr.append(clf.predict_proba(Xs_va)[:, 1])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_bt, mkt_bt)
        print(f"    Calib-SVM    {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["Calibrated-SVM"] = best_p; best_bt_cal["Calibrated-SVM"] = {"p_btts_yes": best_cal}

    # 7. RandomForest (BTTS)
    grids_rf = [
        {"n_estimators": 350, "max_depth": 4,  "min_samples_leaf": 35, "max_features": "sqrt"},
        {"n_estimators": 350, "max_depth": 6,  "min_samples_leaf": 18, "max_features": "sqrt"},  # default
        {"n_estimators": 350, "max_depth": 8,  "min_samples_leaf": 25, "max_features": 0.30},
        {"n_estimators": 350, "max_depth": 10, "min_samples_leaf": 12, "max_features": "sqrt"},
    ]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_rf:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            clf = RandomForestClassifier(random_state=42, n_jobs=4, **cfg)
            clf.fit(X69[:fs], y_bt[:fs], sample_weight=fold_wt_b[idx_f])
            pr.append(clf.predict_proba(X69[fs:fe])[:, 1])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_bt, mkt_bt)
        print(f"    RandomForest {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["RandomForest"] = best_p; best_bt_cal["RandomForest"] = {"p_btts_yes": best_cal}

    # 8. Ridge-Logit (BTTS)
    grids_rl = [{"C": c} for c in [0.002, 0.008, 0.02, 0.04, 0.12, 0.50]]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_rl:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            Xs_tr, Xs_va = fold_sc_b[idx_f]
            clf = LogisticRegression(penalty="l2", C=cfg["C"], max_iter=350, random_state=42)
            clf.fit(Xs_tr, y_bt[:fs], sample_weight=fold_wt_b[idx_f])
            pr.append(clf.predict_proba(Xs_va)[:, 1])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_bt, mkt_bt)
        print(f"    Ridge-Logit  {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["Ridge-Logit"] = best_p; best_bt_cal["Ridge-Logit"] = {"p_btts_yes": best_cal}

    # 9. CatBoost-Binary (BTTS)
    grids_cb = [
        {"depth": 2, "iterations": 320, "learning_rate": 0.025, "l2_leaf_reg": 15.0},
        {"depth": 3, "iterations": 320, "learning_rate": 0.025, "l2_leaf_reg": 15.0},
        {"depth": 3, "iterations": 420, "learning_rate": 0.02,  "l2_leaf_reg": 25.0},
        {"depth": 4, "iterations": 260, "learning_rate": 0.03,  "l2_leaf_reg": 6.0},   # default
        {"depth": 5, "iterations": 220, "learning_rate": 0.025, "l2_leaf_reg": 20.0},
    ]
    best_ll, best_p, best_cal = 999.0, None, None
    for cfg in grids_cb:
        pr = []
        for idx_f, (fs, fe) in enumerate(val_folds):
            clf = CatBoostClassifier(loss_function="Logloss", random_seed=42, verbose=0, thread_count=4, **cfg)
            clf.fit(X69[:fs], y_bt[:fs], sample_weight=fold_wt_b[idx_f])
            pr.append(clf.predict_proba(X69[fs:fe])[:, 1])
        bm, bps, lm, to, pc = score_preds(np.concatenate(pr), y_val_bt, mkt_bt)
        print(f"    CatB-Binary  {str(cfg):<92} | {bps:+5.1f} bps | LL {lm:.5f}")
        if lm < best_ll:
            best_ll, best_p, best_cal = lm, cfg, pc
    best_params["CatBoost-Binary"] = best_p; best_bt_cal["CatBoost-Binary"] = {"p_btts_yes": best_cal}

    # ==================== EVALUATE TUNED CHAMPION v3.5 ON 900-VAL ====================
    d1x_l, dx2_l, dov_l = [], [], []
    for fs, fe in val_folds:
        _, _, d1x, dx2, dov, _ = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
        d1x_l.append(d1x); dx2_l.append(dx2); dov_l.append(dov)
    alerts = [s["shock_alert"] for s in compute_3d_market_shocks(val_df, np.concatenate(d1x_l), np.concatenate(dx2_l), np.concatenate(dov_l), np.full(900, 0.52))]

    mk_ov, mk_bt = np.isfinite(mkt_ov), np.isfinite(mkt_bt)
    p_ov = np.mean([best_tot_cal[m]["p_over25"] for m in TOT_MODELS], axis=0)
    p_bt = np.mean([best_bt_cal[m]["p_btts_yes"] for m in BT_MODELS], axis=0)
    bps_ov = (brier_score_loss(y_val_ov[mk_ov], p_ov[mk_ov]) - brier_score_loss(y_val_ov[mk_ov], mkt_ov[mk_ov])) * 10000.0
    bps_bt = (brier_score_loss(y_val_bt[mk_bt], p_bt[mk_bt]) - brier_score_loss(y_val_bt[mk_bt], mkt_bt[mk_bt])) * 10000.0

    tevs = evaluate_panel_across_slate(val_df, make_panel_config("T", TOT_MODELS), best_tot_cal, active_markets=("totals",))["per_market_evals"]["totals"]
    bevs = evaluate_panel_across_slate(val_df, make_panel_config("B", BT_MODELS), best_bt_cal, active_markets=("btts",))["per_market_evals"]["btts"]

    pnls, wins, bets, fp = [], 0, 0, [0.0, 0.0, 0.0]
    tb, tw, tp, bb, bw, bp = 0, 0, 0.0, 0, 0, 0.0
    for i in range(900):
        mp = 0.0
        if tevs[i]["in_opt_b"] and alerts[i] != "Favorite Flipped":
            if not ("Under 2.5" in tevs[i]["pick_tagged"] and lg_g20[vs + i] >= UNDER_TEMPO_GUARD_THR):
                bets += 1; wins += int(tevs[i]["result"] == "WON"); mp += float(tevs[i]["pnl"])
                tb += 1; tw += int(tevs[i]["result"] == "WON"); tp += float(tevs[i]["pnl"])
        if bevs[i]["in_opt_b"]:
            bets += 1; wins += int(bevs[i]["result"] == "WON"); mp += float(bevs[i]["pnl"])
            bb += 1; bw += int(bevs[i]["result"] == "WON"); bp += float(bevs[i]["pnl"])
        pnls.append(mp); fp[i // 300] += mp
    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
    net = float(cum[-1])

    print("\n  ================ 900-VAL HEAD-TO-HEAD: DEFAULT v3 vs HPO-TUNED v3.5 ================")
    print("  DEFAULT v3  : TOT -31.7bps 176b  51.7% +30.77u | BTTS -42.7bps 152b  60.5% +38.96u | ALL 328b SR 55.8% +69.73u (+21.3%) DD 9.27u Calmar 7.52 Folds [23.0, 16.2, 30.5]")
    print(f"  HPO v3.5    : TOT {bps_ov:+5.1f}bps {tb:3d}b {tw/max(1,tb)*100:5.1f}% {tp:+6.2f}u | BTTS {bps_bt:+5.1f}bps {bb:3d}b {bw/max(1,bb)*100:5.1f}% {bp:+6.2f}u | ALL {bets:3d}b SR {wins/max(1,bets)*100:5.1f}% {net:+6.2f}u ({net/max(1,bets)*100:+5.1f}%) DD {dd:5.2f}u Calmar {net/max(1,dd):4.2f} Folds {[round(x,1) for x in fp]}")

    (REPORTS_DIR / "rnd_step13_best_hpo_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    print(f"\n  ✅ Step 13 HPO complete in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
