"""
sports/soccer/leagues/netherlands/eredivisie/scripts/step1_tournament_val900.py
========================================================================================
Netherlands Eredivisie — Step 3: Multi-Family Orthogonal Model Tournament & Deep Grid
Strictly on 3-Fold Expanding 900-Match Validation (`[5466:6366]`, ZERO Test-300 Touch!)
========================================================================================
Evaluates diverse model families (Poisson GBDTs, Binary GBDTs, Factorized BTTS,
RandomForest, ExtraTrees, Ridge/ElasticNet Logit, Calibrated SVM, MLP, Dixon-Coles MLE)
across X47 / X57 / X75 / X99 and multiple recency half-lives (hl=1.2, 2.0, 3.5, 5.0y).

Outputs:
  - `data/val900_tournament_preds.npz` (all raw OOS 900-Val probabilities for Step 4)
  - `reports/val900_tournament_summary.json` (Brier, Log-Loss vs Devigged Closing Market,
    and standalone flat-1.0u EV PnL/ROI/SR on 900-Val)
========================================================================================
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import lightgbm as lgb
import xgboost as xgb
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
from sports.soccer.leagues.netherlands.eredivisie.scripts.eredivisie_data_and_features import (
    DATA_DIR,
    REPORTS_DIR,
    build_or_load_eredivisie_features,
    compute_time_weights,
    lambdas_to_probs,
)


def evaluate_single_stream(
    p_raw: np.ndarray,
    y_true: np.ndarray,
    odds_yes: np.ndarray,
    odds_no: np.ndarray,
    mkt_p: np.ndarray,
    ev_thr: float = 1.03,
    min_odds: float = 1.50,
    min_p: float = 0.45,
) -> Dict[str, float]:
    # Fit temperature scaler strictly on Fold 1+2? Even cleaner: 3-fold out-of-fold temp scaling!
    p_cal = np.zeros_like(p_raw)
    for k in range(3):
        s, e = k * 300, (k + 1) * 300
        tr_idx = np.r_[0:s, e:900]
        T = fit_temperature_scaler(p_raw[tr_idx], y_true[tr_idx])
        p_cal[s:e] = apply_temperature_scaler(p_raw[s:e], T)

    valid = np.isfinite(mkt_p) & np.isfinite(odds_yes) & np.isfinite(odds_no)
    brier_mod = float(brier_score_loss(y_true[valid], np.clip(p_cal[valid], 1e-5, 1 - 1e-5)))
    brier_mkt = float(brier_score_loss(y_true[valid], np.clip(mkt_p[valid], 1e-5, 1 - 1e-5)))
    ll_mod = float(log_loss(y_true[valid], np.clip(p_cal[valid], 1e-5, 1 - 1e-5)))
    ll_mkt = float(log_loss(y_true[valid], np.clip(mkt_p[valid], 1e-5, 1 - 1e-5)))

    bets, wins, pnl = 0, 0, 0.0
    fold_pnls = [0.0, 0.0, 0.0]
    for i in range(900):
        oy, on = odds_yes[i], odds_no[i]
        if not (math.isfinite(oy) and math.isfinite(on) and oy > 1.01 and on > 1.01):
            continue
        py = float(p_cal[i])
        pn = 1.0 - py
        ev_y = py * oy if (oy >= min_odds and py >= min_p) else 0.0
        ev_n = pn * on if (on >= min_odds and pn >= min_p) else 0.0
        if ev_y >= ev_thr and ev_y >= ev_n:
            bets += 1
            w = 1 if y_true[i] == 1 else 0
            wins += w
            profit = (oy - 1.0) if w else -1.0
            pnl += profit
            fold_pnls[i // 300] += profit
        elif ev_n >= ev_thr and ev_n > ev_y:
            bets += 1
            w = 1 if y_true[i] == 0 else 0
            wins += w
            profit = (on - 1.0) if w else -1.0
            pnl += profit
            fold_pnls[i // 300] += profit

    sr = (wins / bets * 100.0) if bets else 0.0
    roi = (pnl / bets * 100.0) if bets else 0.0
    pos_folds = sum(1 for fp in fold_pnls if fp > 0)
    return {
        "brier_mod": round(brier_mod, 5),
        "brier_mkt": round(brier_mkt, 5),
        "delta_bps": round((brier_mod - brier_mkt) * 10000.0, 1),
        "ll_mod": round(ll_mod, 5),
        "ll_mkt": round(ll_mkt, 5),
        "bets": bets,
        "sr": round(sr, 1),
        "pnl": round(pnl, 2),
        "roi": round(roi, 2),
        "pos_folds": pos_folds,
    }


def main():
    t0 = time.time()
    clean_df, X47, X57, X75, X99 = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    val_start = n - 1200
    val_end = n - 300  # Strictly excludes test_slate_300!
    folds = [(val_start + k * 300, val_start + (k + 1) * 300) for k in range(3)]

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)

    # Extract 900-Val market odds & devigged probabilities
    val_df = clean_df.iloc[val_start:val_end].reset_index(drop=True)
    ou_o = pd.to_numeric(val_df["OU25_Over"], errors="coerce").values
    ou_u = pd.to_numeric(val_df["OU25_Under"], errors="coerce").values
    bt_y = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").values
    bt_n = pd.to_numeric(val_df["BTTS_No"], errors="coerce").values
    dc_1x = pd.to_numeric(val_df["DC_FT_1X"], errors="coerce").values
    dc_x2 = pd.to_numeric(val_df["DC_FT_X2"], errors="coerce").values
    o1 = pd.to_numeric(val_df["FT_HomeOdds"], errors="coerce").values
    ox = pd.to_numeric(val_df["FT_DrawOdds"], errors="coerce").values
    o2 = pd.to_numeric(val_df["FT_AwayOdds"], errors="coerce").values

    mkt_ov = np.full(900, np.nan)
    mkt_bt = np.full(900, np.nan)
    mkt_1x = np.full(900, np.nan)
    mkt_x2 = np.full(900, np.nan)
    for i in range(900):
        if math.isfinite(ou_o[i]) and math.isfinite(ou_u[i]) and ou_o[i] > 1.01 and ou_u[i] > 1.01:
            mkt_ov[i], _ = devig_power_odds([ou_o[i], ou_u[i]])
        if math.isfinite(bt_y[i]) and math.isfinite(bt_n[i]) and bt_y[i] > 1.01 and bt_n[i] > 1.01:
            mkt_bt[i], _ = devig_power_odds([bt_y[i], bt_n[i]])
        if all(math.isfinite(v) and v > 1.01 for v in (o1[i], ox[i], o2[i])):
            p1, px, p2 = devig_power_odds([o1[i], ox[i], o2[i]])
            mkt_1x[i], mkt_x2[i] = p1 + px, p2 + px

    tot_preds: Dict[str, np.ndarray] = {}
    bt_preds: Dict[str, np.ndarray] = {}
    dc1x_preds: Dict[str, np.ndarray] = {}
    dcx2_preds: Dict[str, np.ndarray] = {}

    def _add(store: Dict[str, np.ndarray], name: str, fold_idx: int, vals: np.ndarray):
        if name not in store:
            store[name] = np.zeros(900, dtype=float)
        store[name][fold_idx * 300 : (fold_idx + 1) * 300] = vals

    feats_map = {"X47": X47, "X57": X57, "X75": X75, "X99": X99}

    print(f"=== NETHERLANDS EREDIVISIE: 3-FOLD 900-VAL TOURNAMENT ({val_start} -> {val_end}) ===")
    for fk, (fs, fe) in enumerate(folds):
        ft0 = time.time()
        ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
        w_map = {
            hl: compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=hl)
            for hl in (1.2, 2.0, 3.5, 5.0)
        }

        # 1. Pure Time-Decayed Dixon-Coles MLE
        tr_dc = clean_df.iloc[max(0, fs - 2200) : fs]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr_dc["HomeTeam"].values, tr_dc["AwayTeam"].values,
            tr_dc["FT_HomeScore"].values, tr_dc["FT_AwayScore"].values, tr_dc["Date_Clean"],
        )
        rho_f = float(dc.rho_)
        lh_dc = np.zeros(fe - fs)
        la_dc = np.zeros(fe - fs)
        for j, idx in enumerate(range(fs, fe)):
            lh_dc[j], la_dc[j] = dc.predict_rates(str(clean_df.iloc[idx]["HomeTeam"]), str(clean_df.iloc[idx]["AwayTeam"]))
        dc_probs = lambdas_to_probs(lh_dc, la_dc, rho=rho_f)
        _add(tot_preds, "DC-MLE", fk, dc_probs["p_over25"])
        _add(bt_preds, "DC-MLE", fk, dc_probs["p_btts_yes"])
        _add(dc1x_preds, "DC-MLE", fk, dc_probs["p_1x"])
        _add(dcx2_preds, "DC-MLE", fk, dc_probs["p_x2"])

        # 2. Poisson Regressors (XGB, LGB, CatBoost, HistGBDT) -> Totals, BTTS, DC
        for fkey in ("X57", "X75", "X99"):
            X = feats_map[fkey]
            for hl in (1.2, 2.0, 3.5):
                w = w_map[hl]
                # XGB Poisson
                mh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X[:fs], y_h[:fs], sample_weight=w)
                ma = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X[:fs], y_a[:fs], sample_weight=w)
                pr = lambdas_to_probs(mh.predict(X[fs:fe]), ma.predict(X[fs:fe]), rho=rho_f)
                nm = f"XGBPois-{fkey}-hl{hl}"
                _add(tot_preds, nm, fk, pr["p_over25"])
                _add(bt_preds, nm, fk, pr["p_btts_yes"])
                if hl == 2.0 and fkey == "X75":
                    _add(dc1x_preds, nm, fk, pr["p_1x"])
                    _add(dcx2_preds, nm, fk, pr["p_x2"])

                # LGB Poisson
                mh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X[:fs], y_h[:fs], sample_weight=w)
                ma = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X[:fs], y_a[:fs], sample_weight=w)
                pr = lambdas_to_probs(mh.predict(X[fs:fe]), ma.predict(X[fs:fe]), rho=rho_f)
                nm = f"LGBPois-{fkey}-hl{hl}"
                _add(tot_preds, nm, fk, pr["p_over25"])
                _add(bt_preds, nm, fk, pr["p_btts_yes"])

                # CatBoost Poisson (hl=2.0 & 3.5)
                if hl in (2.0, 3.5):
                    mh = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X[:fs], y_h[:fs], sample_weight=w)
                    ma = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=43, verbose=0, thread_count=4).fit(X[:fs], y_a[:fs], sample_weight=w)
                    pr = lambdas_to_probs(mh.predict(X[fs:fe]), ma.predict(X[fs:fe]), rho=rho_f)
                    nm = f"CatPois-{fkey}-hl{hl}"
                    _add(tot_preds, nm, fk, pr["p_over25"])
                    _add(bt_preds, nm, fk, pr["p_btts_yes"])

            # HistGBDT Poisson (hl=2.0)
            w2 = w_map[2.0]
            mh = HistGradientBoostingRegressor(loss="poisson", max_iter=180, max_depth=3, min_samples_leaf=45, learning_rate=0.03, l2_regularization=12.0, random_state=42).fit(X[:fs], y_h[:fs], sample_weight=w2)
            ma = HistGradientBoostingRegressor(loss="poisson", max_iter=180, max_depth=3, min_samples_leaf=45, learning_rate=0.03, l2_regularization=12.0, random_state=43).fit(X[:fs], y_a[:fs], sample_weight=w2)
            pr = lambdas_to_probs(mh.predict(X[fs:fe]), ma.predict(X[fs:fe]), rho=rho_f)
            _add(tot_preds, f"HGBPois-{fkey}-hl2.0", fk, pr["p_over25"])
            _add(bt_preds, f"HGBPois-{fkey}-hl2.0", fk, pr["p_btts_yes"])

        # 3. Direct Binary Classifiers (Totals & BTTS)
        for fkey in ("X47", "X57", "X75", "X99"):
            X = feats_map[fkey]
            for hl in (1.2, 2.0, 3.5):
                if fkey == "X47" and hl != 2.0:
                    continue
                w = w_map[hl]
                # XGB Binary
                mt = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X[:fs], y_ov[:fs], sample_weight=w)
                mb = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X[:fs], y_bt[:fs], sample_weight=w)
                _add(tot_preds, f"XGBBin-{fkey}-hl{hl}", fk, mt.predict_proba(X[fs:fe])[:, 1])
                _add(bt_preds, f"XGBBin-{fkey}-hl{hl}", fk, mb.predict_proba(X[fs:fe])[:, 1])

                # LGB Binary
                mt = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=45, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X[:fs], y_ov[:fs], sample_weight=w)
                mb = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=45, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X[:fs], y_bt[:fs], sample_weight=w)
                _add(tot_preds, f"LGBBin-{fkey}-hl{hl}", fk, mt.predict_proba(X[fs:fe])[:, 1])
                _add(bt_preds, f"LGBBin-{fkey}-hl{hl}", fk, mb.predict_proba(X[fs:fe])[:, 1])

                # CatBoost Binary (hl=2.0)
                if hl == 2.0:
                    mt = CatBoostClassifier(iterations=260, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X[:fs], y_ov[:fs], sample_weight=w)
                    mb = CatBoostClassifier(iterations=260, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X[:fs], y_bt[:fs], sample_weight=w)
                    _add(tot_preds, f"CatBin-{fkey}-hl2.0", fk, mt.predict_proba(X[fs:fe])[:, 1])
                    _add(bt_preds, f"CatBin-{fkey}-hl2.0", fk, mb.predict_proba(X[fs:fe])[:, 1])

                # Ridge Logit & ElasticNet Logit (hl=1.2 & 3.5)
                if hl in (1.2, 3.5) and fkey in ("X57", "X75", "X99"):
                    mt = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500)).fit(X[:fs], y_ov[:fs], logisticregression__sample_weight=w)
                    mb = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500)).fit(X[:fs], y_bt[:fs], logisticregression__sample_weight=w)
                    _add(tot_preds, f"Ridge-{fkey}-hl{hl}", fk, mt.predict_proba(X[fs:fe])[:, 1])
                    _add(bt_preds, f"Ridge-{fkey}-hl{hl}", fk, mb.predict_proba(X[fs:fe])[:, 1])

                    mt = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.04, max_iter=400)).fit(X[:fs], y_ov[:fs], logisticregression__sample_weight=w)
                    mb = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.04, max_iter=400)).fit(X[:fs], y_bt[:fs], logisticregression__sample_weight=w)
                    _add(tot_preds, f"ENet-{fkey}-hl{hl}", fk, mt.predict_proba(X[fs:fe])[:, 1])
                    _add(bt_preds, f"ENet-{fkey}-hl{hl}", fk, mb.predict_proba(X[fs:fe])[:, 1])

            # ExtraTrees, RandomForest, Calibrated SVM, MLP (hl=2.0 & 3.5 on X57/X75/X99)
            if fkey in ("X57", "X75", "X99"):
                for hl in (2.0, 3.5):
                    w = w_map[hl]
                    mt = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_ov[:fs], sample_weight=w)
                    mb = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_bt[:fs], sample_weight=w)
                    _add(tot_preds, f"ET-{fkey}-hl{hl}", fk, mt.predict_proba(X[fs:fe])[:, 1])
                    _add(bt_preds, f"ET-{fkey}-hl{hl}", fk, mb.predict_proba(X[fs:fe])[:, 1])

                    mt = RandomForestClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_ov[:fs], sample_weight=w)
                    mb = RandomForestClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_bt[:fs], sample_weight=w)
                    _add(tot_preds, f"RF-{fkey}-hl{hl}", fk, mt.predict_proba(X[fs:fe])[:, 1])
                    _add(bt_preds, f"RF-{fkey}-hl{hl}", fk, mb.predict_proba(X[fs:fe])[:, 1])

                # Calibrated SVM (last 2400 matches for speed & recency)
                s0 = max(0, fs - 2400)
                mt = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=0.4, kernel="rbf"), cv=3)).fit(X[s0:fs], y_ov[s0:fs])
                mb = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=0.4, kernel="rbf"), cv=3)).fit(X[s0:fs], y_bt[s0:fs])
                _add(tot_preds, f"SVM-{fkey}", fk, mt.predict_proba(X[fs:fe])[:, 1])
                _add(bt_preds, f"SVM-{fkey}", fk, mb.predict_proba(X[fs:fe])[:, 1])

                # MLP
                mt = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=2.5, max_iter=200, early_stopping=True, random_state=42)).fit(X[s0:fs], y_ov[s0:fs])
                mb = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=2.5, max_iter=200, early_stopping=True, random_state=42)).fit(X[s0:fs], y_bt[s0:fs])
                _add(tot_preds, f"MLP-{fkey}", fk, mt.predict_proba(X[fs:fe])[:, 1])
                _add(bt_preds, f"MLP-{fkey}", fk, mb.predict_proba(X[fs:fe])[:, 1])

        # 4. Factorized BTTS Physics: P(H>=1) * P(A>=1)
        for fkey in ("X57", "X75", "X99"):
            X = feats_map[fkey]
            for hl in (1.2, 2.0, 3.5, 5.0):
                w = w_map[hl]
                # Logit-Fact
                mh = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500)).fit(X[:fs], y_h1[:fs], logisticregression__sample_weight=w)
                ma = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500)).fit(X[:fs], y_a1[:fs], logisticregression__sample_weight=w)
                _add(bt_preds, f"LogFact-{fkey}-hl{hl}", fk, mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1])

                if hl in (1.2, 2.0, 3.5):
                    # XGB-Fact
                    mh = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X[:fs], y_h1[:fs], sample_weight=w)
                    ma = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X[:fs], y_a1[:fs], sample_weight=w)
                    _add(bt_preds, f"XGBFact-{fkey}-hl{hl}", fk, mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1])

                    # RF-Fact
                    if hl in (1.2, 3.5):
                        mh = RandomForestClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_h1[:fs], sample_weight=w)
                        ma = RandomForestClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=43, n_jobs=4).fit(X[:fs], y_a1[:fs], sample_weight=w)
                        _add(bt_preds, f"RFFact-{fkey}-hl{hl}", fk, mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1])

                        mh = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_h1[:fs], sample_weight=w)
                        ma = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=43, n_jobs=4).fit(X[:fs], y_a1[:fs], sample_weight=w)
                        _add(bt_preds, f"ETFact-{fkey}-hl{hl}", fk, mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1])

        print(f"  Fold {fk+1}/3 [{fs}:{fe}] done in {time.time()-ft0:.1f}s (rho_dc={rho_f:+.4f})")

    # Score all models on 900-Val
    y_ov_v = y_ov[val_start:val_end]
    y_bt_v = y_bt[val_start:val_end]

    tot_res = {k: evaluate_single_stream(v, y_ov_v, ou_o, ou_u, mkt_ov) for k, v in tot_preds.items()}
    bt_res = {k: evaluate_single_stream(v, y_bt_v, bt_y, bt_n, mkt_bt) for k, v in bt_preds.items()}

    # Print top 15 Totals by Brier and by PnL
    print("\n=== TOP 15 TOTALS MODELS BY BRIER (900-VAL) ===")
    for k, r in sorted(tot_res.items(), key=lambda x: x[1]["brier_mod"])[:15]:
        print(f"  {k:22s} | Brier={r['brier_mod']:.5f} (mkt={r['brier_mkt']:.5f}, {r['delta_bps']:+5.1f}bps) | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) [{r['pos_folds']}/3]")

    print("\n=== TOP 15 TOTALS MODELS BY PNL (900-VAL) ===")
    for k, r in sorted(tot_res.items(), key=lambda x: -x[1]["pnl"])[:15]:
        print(f"  {k:22s} | Brier={r['brier_mod']:.5f} ({r['delta_bps']:+5.1f}bps) | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) [{r['pos_folds']}/3]")

    print("\n=== TOP 15 BTTS MODELS BY BRIER (900-VAL) ===")
    for k, r in sorted(bt_res.items(), key=lambda x: x[1]["brier_mod"])[:15]:
        print(f"  {k:22s} | Brier={r['brier_mod']:.5f} (mkt={r['brier_mkt']:.5f}, {r['delta_bps']:+5.1f}bps) | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) [{r['pos_folds']}/3]")

    print("\n=== TOP 15 BTTS MODELS BY PNL (900-VAL) ===")
    for k, r in sorted(bt_res.items(), key=lambda x: -x[1]["pnl"])[:15]:
        print(f"  {k:22s} | Brier={r['brier_mod']:.5f} ({r['delta_bps']:+5.1f}bps) | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) [{r['pos_folds']}/3]")

    # Check DC baseline (1X / X2) on 900-Val
    y_1x_v = (y_h[val_start:val_end] >= y_a[val_start:val_end]).astype(int)
    y_x2_v = (y_a[val_start:val_end] >= y_h[val_start:val_end]).astype(int)
    print("\n=== DOUBLE CHANCE DIAGNOSTIC (900-VAL) ===")
    for nm in dc1x_preds:
        valid_dc = np.isfinite(mkt_1x) & np.isfinite(dc_1x) & np.isfinite(dc_x2)
        b1x = brier_score_loss(y_1x_v[valid_dc], np.clip(dc1x_preds[nm][valid_dc], 1e-5, 1 - 1e-5))
        bm1x = brier_score_loss(y_1x_v[valid_dc], np.clip(mkt_1x[valid_dc], 1e-5, 1 - 1e-5))
        bx2 = brier_score_loss(y_x2_v[valid_dc], np.clip(dcx2_preds[nm][valid_dc], 1e-5, 1 - 1e-5))
        bmx2 = brier_score_loss(y_x2_v[valid_dc], np.clip(mkt_x2[valid_dc], 1e-5, 1 - 1e-5))
        # Flat 1.0u EV>=1.03 Odds>=1.50
        bets, pnl = 0, 0.0
        for i in range(900):
            if not (math.isfinite(dc_1x[i]) and math.isfinite(dc_x2[i])):
                continue
            e1x = dc1x_preds[nm][i] * dc_1x[i] if dc_1x[i] >= 1.50 else 0.0
            ex2 = dcx2_preds[nm][i] * dc_x2[i] if dc_x2[i] >= 1.50 else 0.0
            if e1x >= 1.03 and e1x >= ex2:
                bets += 1
                pnl += (dc_1x[i] - 1.0) if y_1x_v[i] else -1.0
            elif ex2 >= 1.03 and ex2 > e1x:
                bets += 1
                pnl += (dc_x2[i] - 1.0) if y_x2_v[i] else -1.0
        print(f"  {nm:18s} | 1X Brier={b1x:.5f} (mkt={bm1x:.5f}) | X2 Brier={bx2:.5f} (mkt={bmx2:.5f}) | DC {bets}b {pnl:+.2f}u")

    # Save predictions & summary
    save_dict = {}
    for k, v in tot_preds.items():
        save_dict[f"tot__{k}"] = v.astype(np.float32)
    for k, v in bt_preds.items():
        save_dict[f"bt__{k}"] = v.astype(np.float32)
    np.savez_compressed(DATA_DIR / "val900_tournament_preds.npz", **save_dict)

    summary = {"totals": tot_res, "btts": bt_res, "elapsed_sec": round(time.time() - t0, 1)}
    (REPORTS_DIR / "val900_tournament_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Step 1 Tournament] Saved {len(tot_preds)} Totals & {len(bt_preds)} BTTS models in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
