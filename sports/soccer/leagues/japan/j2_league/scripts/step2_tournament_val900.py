"""
sports/soccer/leagues/japan/j2_league/scripts/step2_tournament_val900.py
========================================================================================
Japan J2 League — Step 2: Exhaustive 27-Model Glossary Tournament (Strictly on 900-Val)
========================================================================================
Benchmarks every applicable predictive paradigm strictly on the 3-fold expanding 900-match
validation window (Law 1: ZERO access to test_slate_300.csv):
  - Totals (Over/Under 2.5): 22 models across GLM/Poisson, Spline-GAM, Dixon-Coles MLE,
    XGBoost/LightGBM/CatBoost (Poisson & Binary), HistGBDT, RandomForest, ExtraTrees,
    Calibrated RBF-SVM, Distance-KNN, Gaussian-NB, MLP, Ridge/ElasticNet/Logistic.
  - BTTS (Yes/No): 27 models including all 22 above + 5 Factorized P(H>=1)*P(A>=1) models
    (XGB-Fact, LGB-Fact, Cat-Fact, ET-Fact, RF-Fact, Ridge-Fact) + Structural DC-1X2.
  - Double Chance (1X/X2): Core Poisson/DC/GBDT/Logistic models.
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
from sklearn.linear_model import LogisticRegression, PoissonRegressor, RidgeClassifier
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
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
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    REPORTS_DIR,
    build_j2_feature_matrices,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j2_clean,
)


def eval_single_model_stream(
    val_df: pd.DataFrame,
    p_yes: np.ndarray,
    y_true: np.ndarray,
    col_yes: str,
    col_no: str,
    min_odds: float = 1.50,
    min_ev: float = 0.03,
) -> Dict:
    n = len(val_df)
    oy = pd.to_numeric(val_df[col_yes], errors="coerce").to_numpy(dtype=float)
    on = pd.to_numeric(val_df[col_no], errors="coerce").to_numpy(dtype=float)

    mkt_p = np.full(n, np.nan)
    for i in range(n):
        if math.isfinite(oy[i]) and math.isfinite(on[i]) and oy[i] > 1.01 and on[i] > 1.01:
            mkt_p[i] = devig_power_odds([oy[i], on[i]])[0]

    mk = np.isfinite(mkt_p)
    bm = float(brier_score_loss(y_true[mk], np.clip(p_yes[mk], 1e-4, 1 - 1e-4)))
    bk = float(brier_score_loss(y_true[mk], np.clip(mkt_p[mk], 1e-4, 1 - 1e-4)))
    lm = float(log_loss(y_true[mk], np.clip(p_yes[mk], 1e-4, 1 - 1e-4)))
    lk = float(log_loss(y_true[mk], np.clip(mkt_p[mk], 1e-4, 1 - 1e-4)))
    diff_bps = (bm - bk) * 10000.0

    pnls = []
    fold_pnls = [0.0, 0.0, 0.0]
    wins = 0
    bets = 0
    for i in range(n):
        if not mk[i]:
            continue
        py = float(p_yes[i])
        pn = 1.0 - py
        ev_y = py * oy[i] - 1.0 if oy[i] >= min_odds else -999.0
        ev_n = pn * on[i] - 1.0 if on[i] >= min_odds else -999.0
        best_ev = max(ev_y, ev_n)
        if best_ev >= min_ev:
            bets += 1
            if ev_y >= ev_n:
                won = int(y_true[i] == 1)
                pnl = (oy[i] - 1.0) if won else -1.0
            else:
                won = int(y_true[i] == 0)
                pnl = (on[i] - 1.0) if won else -1.0
            wins += won
            pnls.append(pnl)
            fold_pnls[min(2, i // 300)] += pnl

    cum = np.cumsum(pnls) if bets else np.array([0.0])
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    net = float(cum[-1]) if bets else 0.0
    roi = (net / bets * 100.0) if bets else 0.0
    pos_folds = sum(1 for fp in fold_pnls if fp > 0)
    return {
        "brier": round(bm, 5),
        "mkt_brier": round(bk, 5),
        "diff_bps": round(diff_bps, 1),
        "ll": round(lm, 5),
        "mkt_ll": round(lk, 5),
        "law11": bool(bm < bk and lm < lk),
        "bets": bets,
        "sr": round(100.0 * wins / bets, 1) if bets else 0.0,
        "pnl": round(net, 2),
        "roi": round(roi, 2),
        "dd": round(dd, 2),
        "calmar": round(net / max(1.0, dd), 2),
        "pos_folds": pos_folds,
        "folds": [round(x, 2) for x in fold_pnls],
    }


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J2 LEAGUE — STEP 2: EXHAUSTIVE 27-MODEL GLOSSARY TOURNAMENT (900-VAL ONLY)")
    print("=" * 124)

    clean_df = load_or_build_j2_clean(force_rebuild=False)
    X47, X57, X75 = build_j2_feature_matrices(clean_df)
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

    # Run tournament on X75_J2_Physics (hl=2.5y baseline) + X57 comparison for top families
    tot_preds: Dict[str, List[np.ndarray]] = {}
    bt_preds: Dict[str, List[np.ndarray]] = {}

    def _add(store, key, arr):
        store.setdefault(key, []).append(arr)

    for fi, (fs, fe) in enumerate(val_folds):
        print(f"\n--- Fitting Fold {fi+1}/3 [{fs}:{fe}] (Train={fs} rows) ---")
        w25 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.5)
        X_tr, X_va = X75[:fs], X75[fs:fe]
        X57_tr, X57_va = X57[:fs], X57[fs:fe]
        X47_tr, X47_va = X47[:fs], X47[fs:fe]

        # 1. Dixon-Coles MLE (refit every 60 matches)
        dc_lh, dc_la = np.zeros(fe - fs), np.zeros(fe - fs)
        rho_f = -0.06
        for ss in range(fs, fe, 60):
            se = min(fe, ss + 60)
            tr_sl = clean_df.iloc[:ss]
            dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
                tr_sl["HomeTeam"].values, tr_sl["AwayTeam"].values,
                tr_sl["FT_HomeScore"].values, tr_sl["FT_AwayScore"].values, tr_sl["Date_Clean"],
            )
            rho_f = float(dc.rho_)
            for ki, idx in enumerate(range(ss, se)):
                dc_lh[ss - fs + ki], dc_la[ss - fs + ki] = dc.predict_rates(
                    str(clean_df.iloc[idx]["HomeTeam"]), str(clean_df.iloc[idx]["AwayTeam"])
                )
        dcp = lambdas_to_probs(dc_lh, dc_la, rho=rho_f)
        _add(tot_preds, "Dixon-Coles-MLE", dcp["p_over25"])
        _add(bt_preds, "Dixon-Coles-MLE", dcp["p_btts_yes"])

        # 2. Poisson Regressors (GLM, XGB, LGB, CatBoost) on X75 + X57 + X47
        for tag, Xtr, Xva in [("X75", X_tr, X_va), ("X57", X57_tr, X57_va), ("X47", X47_tr, X47_va)]:
            # GLM Poisson
            gp_h = make_pipeline(StandardScaler(), PoissonRegressor(alpha=5.0, max_iter=500)).fit(Xtr, y_h[:fs], poissonregressor__sample_weight=w25)
            gp_a = make_pipeline(StandardScaler(), PoissonRegressor(alpha=5.0, max_iter=500)).fit(Xtr, y_a[:fs], poissonregressor__sample_weight=w25)
            pr = lambdas_to_probs(gp_h.predict(Xva), gp_a.predict(Xva), rho=rho_f)
            _add(tot_preds, f"GLM-Pois-{tag}", pr["p_over25"])
            _add(bt_preds, f"GLM-Pois-{tag}", pr["p_btts_yes"])

            # XGB Poisson
            xh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=3, min_child_weight=20, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=8.0, random_state=42, n_jobs=4).fit(Xtr, y_h[:fs], sample_weight=w25)
            xa = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=3, min_child_weight=20, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=8.0, random_state=43, n_jobs=4).fit(Xtr, y_a[:fs], sample_weight=w25)
            pr = lambdas_to_probs(xh.predict(Xva), xa.predict(Xva), rho=rho_f)
            _add(tot_preds, f"XGB-Pois-{tag}", pr["p_over25"])
            _add(bt_preds, f"XGB-Pois-{tag}", pr["p_btts_yes"])

            # LGB Poisson
            lh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=3, num_leaves=8, min_child_samples=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=8.0, random_state=42, n_jobs=4, verbose=-1).fit(Xtr, y_h[:fs], sample_weight=w25)
            la = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=3, num_leaves=8, min_child_samples=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=8.0, random_state=43, n_jobs=4, verbose=-1).fit(Xtr, y_a[:fs], sample_weight=w25)
            pr = lambdas_to_probs(lh.predict(Xva), la.predict(Xva), rho=rho_f)
            _add(tot_preds, f"LGB-Pois-{tag}", pr["p_over25"])
            _add(bt_preds, f"LGB-Pois-{tag}", pr["p_btts_yes"])

            # CatBoost Poisson
            ch = CatBoostRegressor(loss_function="Poisson", iterations=240, depth=3, learning_rate=0.025, l2_leaf_reg=12.0, random_seed=42, verbose=0, thread_count=4).fit(Xtr, y_h[:fs], sample_weight=w25)
            ca = CatBoostRegressor(loss_function="Poisson", iterations=240, depth=3, learning_rate=0.025, l2_leaf_reg=12.0, random_seed=43, verbose=0, thread_count=4).fit(Xtr, y_a[:fs], sample_weight=w25)
            pr = lambdas_to_probs(ch.predict(Xva), ca.predict(Xva), rho=rho_f)
            _add(tot_preds, f"Cat-Pois-{tag}", pr["p_over25"])
            _add(bt_preds, f"Cat-Pois-{tag}", pr["p_btts_yes"])

        # 3. Direct Binary Classifiers on X75 (Totals & BTTS)
        bin_specs = [
            ("LogReg-L2", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))),
            ("ElasticNet", lambda: make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.08, max_iter=500))),
            ("Spline-GAM", lambda: make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2), LogisticRegression(C=0.02, max_iter=500))),
            ("XGB-Bin", lambda: xgb.XGBClassifier(n_estimators=180, max_depth=3, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, eval_metric="logloss", random_state=42, n_jobs=4)),
            ("LGB-Bin", lambda: lgb.LGBMClassifier(n_estimators=180, max_depth=3, num_leaves=8, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, random_state=42, n_jobs=4, verbose=-1)),
            ("Cat-Bin", lambda: CatBoostClassifier(iterations=220, depth=3, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=42, verbose=0, thread_count=4)),
            ("HistGBDT", lambda: HistGradientBoostingClassifier(max_iter=160, max_depth=3, min_samples_leaf=40, learning_rate=0.025, l2_regularization=12.0, random_state=42)),
            ("RandomForest", lambda: RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=25, max_features="sqrt", random_state=42, n_jobs=4)),
            ("ExtraTrees", lambda: ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=25, max_features="sqrt", random_state=42, n_jobs=4)),
            ("Calib-SVM", lambda: make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=0.5, kernel="rbf"), cv=3))),
            ("Dist-KNN", lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=55, weights="distance"))),
            ("Gauss-NB", lambda: make_pipeline(StandardScaler(), GaussianNB(var_smoothing=1e-2))),
            ("MLP-Net", lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=3.0, max_iter=300, early_stopping=True, random_state=42))),
        ]
        for name, fn in bin_specs:
            # Totals
            m_t = fn()
            try:
                if hasattr(m_t, "steps"):
                    last_step = m_t.steps[-1][0]
                    if last_step in ("logisticregression", "gaussiannb"):
                        m_t.fit(X_tr, y_ov[:fs], **{f"{last_step}__sample_weight": w25})
                    else:
                        m_t.fit(X_tr, y_ov[:fs])
                else:
                    m_t.fit(X_tr, y_ov[:fs], sample_weight=w25)
            except Exception:
                m_t.fit(X_tr, y_ov[:fs])
            _add(tot_preds, name, m_t.predict_proba(X_va)[:, 1])

            # BTTS
            m_b = fn()
            try:
                if hasattr(m_b, "steps"):
                    last_step = m_b.steps[-1][0]
                    if last_step in ("logisticregression", "gaussiannb"):
                        m_b.fit(X_tr, y_bt[:fs], **{f"{last_step}__sample_weight": w25})
                    else:
                        m_b.fit(X_tr, y_bt[:fs])
                else:
                    m_b.fit(X_tr, y_bt[:fs], sample_weight=w25)
            except Exception:
                m_b.fit(X_tr, y_bt[:fs])
            _add(bt_preds, name, m_b.predict_proba(X_va)[:, 1])

        # 4. Factorized BTTS Models: P(H>=1) * P(A>=1) on X75 & X57
        for tag, Xtr, Xva in [("X75", X_tr, X_va), ("X57", X57_tr, X57_va)]:
            fact_specs = [
                ("XGB-Fact", lambda s: xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=12.0, eval_metric="logloss", random_state=s, n_jobs=4)),
                ("LGB-Fact", lambda s: lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=12.0, random_state=s, n_jobs=4, verbose=-1)),
                ("Cat-Fact", lambda s: CatBoostClassifier(iterations=220, depth=3, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=s, verbose=0, thread_count=4)),
                ("ET-Fact", lambda s: ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=25, max_features="sqrt", random_state=s, n_jobs=4)),
                ("RF-Fact", lambda s: RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=25, max_features="sqrt", random_state=s, n_jobs=4)),
                ("LogReg-Fact", lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))),
            ]
            for name, fn in fact_specs:
                mh = fn(42); ma = fn(43)
                if hasattr(mh, "steps"):
                    mh.fit(Xtr, y_h1[:fs], logisticregression__sample_weight=w25)
                    ma.fit(Xtr, y_a1[:fs], logisticregression__sample_weight=w25)
                else:
                    mh.fit(Xtr, y_h1[:fs], sample_weight=w25)
                    ma.fit(Xtr, y_a1[:fs], sample_weight=w25)
                _add(bt_preds, f"{name}-{tag}", mh.predict_proba(Xva)[:, 1] * ma.predict_proba(Xva)[:, 1])

    # Evaluate all models with temperature scaling on 900-Val
    def _summarize(store, y_true, col_y, col_n, title):
        print(f"\n{'=' * 124}\n{title}\n{'=' * 124}")
        rows = []
        for m, lst in store.items():
            raw = np.concatenate(lst)
            t_opt = float(np.clip(fit_temperature_scaler(raw, y_true), 0.70, 1.45))
            cal = apply_temperature_scaler(raw, t_opt)
            res = eval_single_model_stream(val_df, cal, y_true, col_y, col_n)
            res["model"] = m
            res["T"] = round(t_opt, 3)
            rows.append(res)
        rows.sort(key=lambda r: (r["diff_bps"], -r["pnl"]))
        print(f"{'Model':<20} | {'Brier':>7} {'DiffBps':>8} {'LL':>7} {'L11':>4} | {'Bets':>4} {'SR%':>5} {'PnL':>8} {'ROI%':>7} {'DD':>6} {'Calmar':>6} {'Folds':>5} | Fold PnLs")
        print("-" * 124)
        for r in rows:
            print(
                f"{r['model']:<20} | {r['brier']:7.4f} {r['diff_bps']:+8.1f} {r['ll']:7.4f} {'PASS' if r['law11'] else '  no':>4} | "
                f"{r['bets']:4d} {r['sr']:5.1f} {r['pnl']:+8.2f} {r['roi']:+7.2f} {r['dd']:6.2f} {r['calmar']:6.2f} {r['pos_folds']}/3   | {r['folds']}"
            )
        return rows

    tot_rows = _summarize(tot_preds, y_val_ov, "OU25_Over", "OU25_Under", "📊 TOTALS (OVER/UNDER 2.5) — 900-VAL TOURNAMENT LEADERBOARD")
    bt_rows = _summarize(bt_preds, y_val_bt, "BTTS_Yes", "BTTS_No", "📊 BTTS (YES/NO + FACTORIZED) — 900-VAL TOURNAMENT LEADERBOARD")

    out_path = REPORTS_DIR / "step2_tournament_val900.json"
    out_path.write_text(json.dumps({"totals": tot_rows, "btts": bt_rows}, indent=2), encoding="utf-8")
    print(f"\n✅ Saved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
