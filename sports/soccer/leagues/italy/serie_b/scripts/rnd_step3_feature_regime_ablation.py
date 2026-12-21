"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step3_feature_regime_ablation.py
========================================================================================
Step 3 — Italy Serie B Feature Set & Recency Half-Life Ablation (STRICTLY 900-VAL)
========================================================================================
ZERO TEST SNOOPING (Law 1): test_slate_300.csv is NEVER touched!
A/B tests 4 feature regimes:
  - A: X47_Clean      (47 features: Tracker + Pi/Glicko/Tempo)
  - B: X69_FDUK       (69 features: X47 + FDUK Shots/SOT/Corners/Discipline)
  - C: X57_1X2        (57 features: X47 + 10 Pre-Match 1X2 Physics)
  - D: X79_FDUK_1X2   (79 features: X69_FDUK + 10 Pre-Match 1X2 Physics)
Plus Half-Life Sweep (1.2y, 1.8y, 2.5y, 3.5y) on winning feature set for Totals & BTTS.
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict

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
    fit_temperature_scaler,
    safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_backward_consensus import build_clean_47_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import (
    compute_time_weights,
    eval_single_model_betting,
    lambdas_to_probs,
    load_serie_b_merged,
)

REPORTS_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/italy/serie_b/reports"


def fit_eval_feature_set(
    clean_df: pd.DataFrame,
    X: np.ndarray,
    val_folds: list,
    y_all_h: np.ndarray,
    y_all_a: np.ndarray,
    y_all_ov: np.ndarray,
    y_all_bt: np.ndarray,
    half_life_years: float = 2.0,
) -> Dict[str, Dict[str, np.ndarray]]:
    tot_models = ["XGB-Poisson", "LGB-Poisson", "CatBoost-Poisson", "ExtraTrees", "RandomForest", "XGB-Binary"]
    bt_models = ["Calibrated-SVM", "ExtraTrees", "RandomForest", "Ridge-Logit", "ElasticNet", "XGB-Binary", "CatBoost-Binary", "LGB-Binary"]

    out_tot = {m: [] for m in tot_models}
    out_bt = {m: [] for m in bt_models}

    for fs, fe in val_folds:
        X_tr, X_va = X[:fs], X[fs:fe]
        ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
        w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=half_life_years)

        # Totals Poisson models (rho=-0.08 empirical Serie B mean)
        xp_h = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4)
        xp_a = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4)
        xp_h.fit(X_tr, y_all_h[:fs], sample_weight=w_tr); xp_a.fit(X_tr, y_all_a[:fs], sample_weight=w_tr)
        out_tot["XGB-Poisson"].append(lambdas_to_probs(xp_h.predict(X_va), xp_a.predict(X_va), rho=-0.08)["p_over25"])

        lp_h = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1)
        lp_a = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4, verbose=-1)
        lp_h.fit(X_tr, y_all_h[:fs], sample_weight=w_tr); lp_a.fit(X_tr, y_all_a[:fs], sample_weight=w_tr)
        out_tot["LGB-Poisson"].append(lambdas_to_probs(lp_h.predict(X_va), lp_a.predict(X_va), rho=-0.08)["p_over25"])

        cp_h = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
        cp_a = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=43, verbose=0, thread_count=4)
        cp_h.fit(X_tr, y_all_h[:fs], sample_weight=w_tr); cp_a.fit(X_tr, y_all_a[:fs], sample_weight=w_tr)
        out_tot["CatBoost-Poisson"].append(lambdas_to_probs(cp_h.predict(X_va), cp_a.predict(X_va), rho=-0.08)["p_over25"])

        # Totals Binary models
        et_t = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        et_t.fit(X_tr, y_all_ov[:fs], sample_weight=w_tr)
        out_tot["ExtraTrees"].append(et_t.predict_proba(X_va)[:, 1])

        rf_t = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        rf_t.fit(X_tr, y_all_ov[:fs], sample_weight=w_tr)
        out_tot["RandomForest"].append(rf_t.predict_proba(X_va)[:, 1])

        xb_t = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, eval_metric="logloss", random_state=42, n_jobs=4)
        xb_t.fit(X_tr, y_all_ov[:fs], sample_weight=w_tr)
        out_tot["XGB-Binary"].append(xb_t.predict_proba(X_va)[:, 1])

        # BTTS models
        et_b = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        et_b.fit(X_tr, y_all_bt[:fs], sample_weight=w_tr)
        out_bt["ExtraTrees"].append(et_b.predict_proba(X_va)[:, 1])

        rf_b = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        rf_b.fit(X_tr, y_all_bt[:fs], sample_weight=w_tr)
        out_bt["RandomForest"].append(rf_b.predict_proba(X_va)[:, 1])

        xb_b = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, eval_metric="logloss", random_state=42, n_jobs=4)
        xb_b.fit(X_tr, y_all_bt[:fs], sample_weight=w_tr)
        out_bt["XGB-Binary"].append(xb_b.predict_proba(X_va)[:, 1])

        cb_b = CatBoostClassifier(loss_function="Logloss", iterations=260, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
        cb_b.fit(X_tr, y_all_bt[:fs], sample_weight=w_tr)
        out_bt["CatBoost-Binary"].append(cb_b.predict_proba(X_va)[:, 1])

        lb_b = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1)
        lb_b.fit(X_tr, y_all_bt[:fs], sample_weight=w_tr)
        out_bt["LGB-Binary"].append(lb_b.predict_proba(X_va)[:, 1])

        sc = StandardScaler()
        Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)

        rl_b = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42)
        rl_b.fit(Xs_tr, y_all_bt[:fs], sample_weight=w_tr)
        out_bt["Ridge-Logit"].append(rl_b.predict_proba(Xs_va)[:, 1])

        en_b = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.35, C=0.08, max_iter=350, random_state=42)
        en_b.fit(Xs_tr, y_all_bt[:fs], sample_weight=w_tr)
        out_bt["ElasticNet"].append(en_b.predict_proba(Xs_va)[:, 1])

        svm_s = max(0, fs - 3500)
        svm_b = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=42), method="sigmoid", cv=3)
        svm_b.fit(Xs_tr[svm_s:], y_all_bt[svm_s:fs])
        out_bt["Calibrated-SVM"].append(svm_b.predict_proba(Xs_va)[:, 1])

    return {
        "totals": {m: np.concatenate(v) for m, v in out_tot.items()},
        "btts": {m: np.concatenate(v) for m, v in out_bt.items()},
    }


def summarize_regime(label: str, val_df: pd.DataFrame, res: dict, y_val_ov, y_val_bt, mkt_ov, mkt_bt):
    mk_ov, mk_bt = np.isfinite(mkt_ov), np.isfinite(mkt_bt)
    bk_ov = brier_score_loss(y_val_ov[mk_ov], mkt_ov[mk_ov])
    bk_bt = brier_score_loss(y_val_bt[mk_bt], mkt_bt[mk_bt])

    # Equal-weight calibrated ensemble across top models in each stream
    tot_cal = []
    for m, p in res["totals"].items():
        t_opt = float(np.clip(fit_temperature_scaler(p, y_val_ov), 0.70, 1.45))
        tot_cal.append(apply_temperature_scaler(p, t_opt))
    p_ov_ens = np.mean(tot_cal, axis=0)
    bm_ov = brier_score_loss(y_val_ov[mk_ov], p_ov_ens[mk_ov])
    bt_tot = eval_single_model_betting(val_df, {"p_over25": p_ov_ens}, "totals")

    bt_cal = []
    for m, p in res["btts"].items():
        t_opt = float(np.clip(fit_temperature_scaler(p, y_val_bt), 0.70, 1.45))
        bt_cal.append(apply_temperature_scaler(p, t_opt))
    p_bt_ens = np.mean(bt_cal, axis=0)
    bm_bt = brier_score_loss(y_val_bt[mk_bt], p_bt_ens[mk_bt])
    bt_btts = eval_single_model_betting(val_df, {"p_btts_yes": p_bt_ens}, "btts")

    print(
        f"  {label:<24} | TOT Brier {bm_ov:.4f} ({(bm_ov-bk_ov)*10000:+5.1f} bps) "
        f"{bt_tot['bets']:3d}b {bt_tot['sr']:4.1f}% {bt_tot['pnl']:+6.2f}u ({bt_tot['roi']:+5.1f}% DD {bt_tot['dd']:4.1f}u) "
        f"| BTTS Brier {bm_bt:.4f} ({(bm_bt-bk_bt)*10000:+5.1f} bps) "
        f"{bt_btts['bets']:3d}b {bt_btts['sr']:4.1f}% {bt_btts['pnl']:+6.2f}u ({bt_btts['roi']:+5.1f}% DD {bt_btts['dd']:4.1f}u)"
    )
    return {
        "Regime": label,
        "Tot_Brier_Diff_bps": round((bm_ov - bk_ov) * 10000.0, 1),
        "Tot_Bets": bt_tot["bets"], "Tot_PnL": bt_tot["pnl"], "Tot_ROI": bt_tot["roi"], "Tot_DD": bt_tot["dd"],
        "BTTS_Brier_Diff_bps": round((bm_bt - bk_bt) * 10000.0, 1),
        "BTTS_Bets": bt_btts["bets"], "BTTS_PnL": bt_btts["pnl"], "BTTS_ROI": bt_btts["roi"], "BTTS_DD": bt_btts["dd"],
    }


def main():
    t0 = time.time()
    print("=" * 130)
    print("🏛️  STEP 3: ITALY SERIE B — FEATURE SET & RECENCY HALF-LIFE ABLATION (STRICTLY 900-VAL)")
    print("=" * 130)

    clean_df, merged_df = load_serie_b_merged()
    X47 = np.nan_to_num(build_clean_47_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X10_1x2 = np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X57 = np.hstack([X47, X10_1x2])
    X79 = np.hstack([X69, X10_1x2])

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)

    y_all_h = clean_df["FT_HomeScore"].values.astype(float)
    y_all_a = clean_df["FT_AwayScore"].values.astype(float)
    y_all_ov = ((y_all_h + y_all_a) >= 3).astype(int)
    y_all_bt = ((y_all_h >= 1) & (y_all_a >= 1)).astype(int)
    y_val_ov = y_all_ov[n - 1200 : test_start]
    y_val_bt = y_all_bt[n - 1200 : test_start]

    mkt_ov, mkt_bt = [], []
    for _, r in val_df.iterrows():
        ov, un = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([ov, un])[0] if math.isfinite(ov) and math.isfinite(un) and ov > 1.01 and un > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    rows = []
    print("\n  --- PART A: 4 FEATURE REGIMES (hl=2.0y) ---")
    feat_sets = [
        ("A: X47_Clean", X47),
        ("B: X69_FDUK", X69),
        ("C: X57_1X2", X57),
        ("D: X79_FDUK_1X2", X79),
    ]
    best_tot_X, best_tot_bps, best_tot_name = X69, 999.0, "B: X69_FDUK"
    best_bt_X, best_bt_bps, best_bt_name = X69, 999.0, "B: X69_FDUK"
    for name, X in feat_sets:
        res = fit_eval_feature_set(clean_df, X, val_folds, y_all_h, y_all_a, y_all_ov, y_all_bt, half_life_years=2.0)
        row = summarize_regime(name, val_df, res, y_val_ov, y_val_bt, mkt_ov, mkt_bt)
        rows.append(row)
        if row["Tot_Brier_Diff_bps"] < best_tot_bps:
            best_tot_bps, best_tot_X, best_tot_name = row["Tot_Brier_Diff_bps"], X, name
        if row["BTTS_Brier_Diff_bps"] < best_bt_bps:
            best_bt_bps, best_bt_X, best_bt_name = row["BTTS_Brier_Diff_bps"], X, name

    print(f"\n  🏆 Best Totals Feature Set: {best_tot_name} ({best_tot_bps:+.1f} bps) | Best BTTS Feature Set: {best_bt_name} ({best_bt_bps:+.1f} bps)")

    print("\n  --- PART B: RECENCY HALF-LIFE SWEEP ON WINNING FEATURE SETS ---")
    for hl in [1.2, 1.8, 2.5, 3.5]:
        res_t = fit_eval_feature_set(clean_df, best_tot_X, val_folds, y_all_h, y_all_a, y_all_ov, y_all_bt, half_life_years=hl)
        if best_bt_name == best_tot_name:
            res_b = res_t
        else:
            res_b = fit_eval_feature_set(clean_df, best_bt_X, val_folds, y_all_h, y_all_a, y_all_ov, y_all_bt, half_life_years=hl)
        combined = {"totals": res_t["totals"], "btts": res_b["btts"]}
        row = summarize_regime(f"HL={hl:.1f}y (Best Feat)", val_df, combined, y_val_ov, y_val_bt, mkt_ov, mkt_bt)
        rows.append(row)

    out_csv = REPORTS_DIR / "rnd_step3_feature_regime_ablation_val900.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n  ✅ Saved Step 3 Feature & Regime Ablation to {out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
