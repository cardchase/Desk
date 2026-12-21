"""
sports/soccer/leagues/japan/j1_league/scripts/j1_step3_glossary_tournament.py
========================================================================================
Japan J1 League — Step 3: Exhaustive Glossary Predictive Model Tournament (900-Val ONLY)
========================================================================================
Tests 22+ distinct model paradigms from `encyclopedia_of_predictive_models.md` across
ALL 3 streams (Totals O/U 2.5, BTTS Yes/No + Factorized Physics, Double Chance 1X/X2)
strictly on 3-Fold Expanding 900-Match Validation (Law 1: ZERO test_slate_300 peeking).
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
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import HuberRegressor, LogisticRegression, PoissonRegressor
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
from sports.soccer.engine.scoreline_harmonizer import (
    calculate_dutch_1x2,
    devig_power_odds,
)
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import (
    REPORTS_DIR,
    build_j1_feature_matrices,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j1_clean,
)


def _biv_poisson_probs(lh: np.ndarray, la: np.ndarray, l0: float = 0.08) -> Dict[str, np.ndarray]:
    """Karlis & Ntzoufras (2003) Bivariate Poisson with shared tempo shock l0."""
    n = len(lh)
    p_ov = np.zeros(n)
    p_bt = np.zeros(n)
    p_1x = np.zeros(n)
    p_x2 = np.zeros(n)
    mg = 8
    facts = np.array([math.factorial(k) for k in range(mg + 1)], dtype=float)
    for i in range(n):
        l1 = max(0.10, float(lh[i]) - l0)
        l2 = max(0.10, float(la[i]) - l0)
        mat = np.zeros((mg + 1, mg + 1), dtype=float)
        c0 = math.exp(-(l1 + l2 + l0))
        for x in range(mg + 1):
            for y in range(mg + 1):
                s = 0.0
                for k in range(min(x, y) + 1):
                    s += (l1 ** (x - k) / facts[x - k]) * (l2 ** (y - k) / facts[y - k]) * (l0 ** k / facts[k])
                mat[x, y] = c0 * s
        mat /= max(1e-12, mat.sum())
        xi, yi = np.indices(mat.shape)
        p_ov[i] = float(mat[(xi + yi) >= 3].sum())
        p_bt[i] = float(mat[(xi >= 1) & (yi >= 1)].sum())
        p_1x[i] = float(mat[xi >= yi].sum())
        p_x2[i] = float(mat[yi >= xi].sum())
    return {"p_over25": p_ov, "p_btts_yes": p_bt, "p_1x": p_1x, "p_x2": p_x2}


def _structural_dc_1x2_probs(df_slice: pd.DataFrame, base_tot: float = 2.60, rho: float = -0.06) -> Dict[str, np.ndarray]:
    """1X2-Implied Structural Dixon-Coles: solves (lh, la) from devigged 1X2 odds."""
    n = len(df_slice)
    lh, la = np.full(n, base_tot * 0.54), np.full(n, base_tot * 0.46)
    for i, (_, r) in enumerate(df_slice.iterrows()):
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            # Draw prob inversely tracks total goals; supremacy splits home/away share
            tot_est = float(np.clip(base_tot + 2.4 * (0.24 - px), 1.9, 3.4))
            share_h = float(np.clip(p1 + 0.5 * px, 0.18, 0.82))
            lh[i] = tot_est * share_h
            la[i] = tot_est * (1.0 - share_h)
    return lambdas_to_probs(lh, la, rho=rho)


def eval_single_stream(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    p_raw: np.ndarray,
    odds_yes: np.ndarray,
    odds_no: np.ndarray,
    mkt_p: np.ndarray,
    min_ev: float = 1.05,
    min_odds: float = 1.50,
    min_p: float = 0.48,
) -> dict:
    t_opt = float(np.clip(fit_temperature_scaler(p_raw, y_true), 0.65, 1.55))
    p_cal = apply_temperature_scaler(p_raw, t_opt)

    mk = np.isfinite(mkt_p)
    bm = float(brier_score_loss(y_true[mk], p_cal[mk]))
    bk = float(brier_score_loss(y_true[mk], mkt_p[mk]))
    lm = float(log_loss(y_true[mk], np.clip(p_cal[mk], 1e-4, 1 - 1e-4)))
    lk = float(log_loss(y_true[mk], np.clip(mkt_p[mk], 1e-4, 1 - 1e-4)))
    bps = (bm - bk) * 10000.0
    beats = (bm < bk) and (lm < lk)

    pnls = np.zeros(len(y_true), dtype=float)
    bets, wins = 0, 0
    for i in range(len(y_true)):
        oy, on = odds_yes[i], odds_no[i]
        py, pn = p_cal[i], 1.0 - p_cal[i]
        ev_y = py * oy if (math.isfinite(oy) and oy >= min_odds and py >= min_p) else -1.0
        ev_n = pn * on if (math.isfinite(on) and on >= min_odds and pn >= min_p) else -1.0
        if max(ev_y, ev_n) >= min_ev:
            bets += 1
            if ev_y >= ev_n:
                if y_true[i] == 1:
                    wins += 1; pnls[i] = oy - 1.0
                else:
                    pnls[i] = -1.0
            else:
                if y_true[i] == 0:
                    wins += 1; pnls[i] = on - 1.0
                else:
                    pnls[i] = -1.0

    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    f1, f2, f3 = float(pnls[:300].sum()), float(pnls[300:600].sum()), float(pnls[600:].sum())
    net = float(pnls.sum())
    return {
        "brier": round(bm, 5),
        "mkt_brier": round(bk, 5),
        "bps": round(bps, 1),
        "ll": round(lm, 5),
        "mkt_ll": round(lk, 5),
        "law11": beats,
        "t_opt": round(t_opt, 3),
        "bets": bets,
        "sr": round(100.0 * wins / bets, 1) if bets else 0.0,
        "pnl": round(net, 2),
        "roi": round(100.0 * net / bets, 2) if bets else 0.0,
        "dd": round(dd, 2),
        "folds": [round(f1, 2), round(f2, 2), round(f3, 2)],
        "pos_folds": int(f1 > 0) + int(f2 > 0) + int(f3 > 0),
    }


def run_tournament():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J1 LEAGUE — STEP 3: EXHAUSTIVE GLOSSARY MODEL TOURNAMENT (3-FOLD EXPANDING 900-VAL ONLY)")
    print("=" * 124)

    clean_df = load_or_build_j1_clean(force_rebuild=False)
    X47, X57, X75 = build_j1_feature_matrices(clean_df)
    X = X57  # Standard 57-feature baseline for fair tournament comparison (Step 4 ablates X47 vs X57 vs X75)

    n = len(clean_df)
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)
    y_1x = (y_h >= y_a).astype(int)
    y_x2 = (y_a >= y_h).astype(int)

    # Extract market arrays on val_df
    oo = pd.to_numeric(val_df["OU25_Over"], errors="coerce").values
    ou = pd.to_numeric(val_df["OU25_Under"], errors="coerce").values
    by = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").values
    bn = pd.to_numeric(val_df["BTTS_No"], errors="coerce").values
    o1 = pd.to_numeric(val_df["FT_HomeOdds"], errors="coerce").values
    ox = pd.to_numeric(val_df["FT_DrawOdds"], errors="coerce").values
    o2 = pd.to_numeric(val_df["FT_AwayOdds"], errors="coerce").values
    dc1x = pd.to_numeric(val_df["DC_FT_1X"], errors="coerce").to_numpy(dtype=float, copy=True)
    dcx2 = pd.to_numeric(val_df["DC_FT_X2"], errors="coerce").to_numpy(dtype=float, copy=True)
    for i in range(len(val_df)):
        if not math.isfinite(dc1x[i]) and math.isfinite(o1[i]) and math.isfinite(ox[i]):
            dc1x[i], _, _ = calculate_dutch_1x2(o1[i], ox[i])
        if not math.isfinite(dcx2[i]) and math.isfinite(o2[i]) and math.isfinite(ox[i]):
            dcx2[i], _, _ = calculate_dutch_1x2(o2[i], ox[i])

    mkt_ov = np.array([devig_power_odds([oo[i], ou[i]])[0] if (math.isfinite(oo[i]) and math.isfinite(ou[i]) and oo[i] > 1.01 and ou[i] > 1.01) else np.nan for i in range(len(val_df))])
    mkt_bt = np.array([devig_power_odds([by[i], bn[i]])[0] if (math.isfinite(by[i]) and math.isfinite(bn[i]) and by[i] > 1.01 and bn[i] > 1.01) else np.nan for i in range(len(val_df))])
    mkt_1x = np.array([1.0 - devig_power_odds([o1[i], ox[i], o2[i]])[2] if all(math.isfinite(x) and x > 1.01 for x in (o1[i], ox[i], o2[i])) else np.nan for i in range(len(val_df))])

    preds_tot: Dict[str, List[np.ndarray]] = {}
    preds_bt: Dict[str, List[np.ndarray]] = {}
    preds_1x: Dict[str, List[np.ndarray]] = {}
    preds_x2: Dict[str, List[np.ndarray]] = {}

    def _add(d, k, arr):
        d.setdefault(k, []).append(np.asarray(arr, dtype=float))

    for fold_i, (fs, fe) in enumerate(val_folds, 1):
        print(f"\n--- Running Fold {fold_i}/3: train [0:{fs}] -> val [{fs}:{fe}] ---")
        X_tr, X_va = X[:fs], X[fs:fe]
        w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.5)
        sc = StandardScaler()
        Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)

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
                dc_lh[ss - fs + ki], dc_la[ss - fs + ki] = dc.predict_rates(str(clean_df.iloc[idx]["HomeTeam"]), str(clean_df.iloc[idx]["AwayTeam"]))
        dcp = lambdas_to_probs(dc_lh, dc_la, rho=rho_f)
        _add(preds_tot, "Dixon-Coles-MLE", dcp["p_over25"])
        _add(preds_bt, "Dixon-Coles-MLE", dcp["p_btts_yes"])
        _add(preds_1x, "Dixon-Coles-MLE", dcp["p_1x"])
        _add(preds_x2, "Dixon-Coles-MLE", dcp["p_x2"])

        # 2. Karlis-Ntzoufras Bivariate Poisson (on DC lambdas)
        bvp = _biv_poisson_probs(dc_lh, dc_la, l0=0.08)
        _add(preds_tot, "Biv-Poisson-Karlis", bvp["p_over25"])
        _add(preds_bt, "Biv-Poisson-Karlis", bvp["p_btts_yes"])
        _add(preds_1x, "Biv-Poisson-Karlis", bvp["p_1x"])
        _add(preds_x2, "Biv-Poisson-Karlis", bvp["p_x2"])

        # 3. Structural DC-1X2
        sdc = _structural_dc_1x2_probs(clean_df.iloc[fs:fe], base_tot=float((y_h[:fs] + y_a[:fs]).mean()), rho=rho_f)
        _add(preds_tot, "Structural-DC-1X2", sdc["p_over25"])
        _add(preds_bt, "Structural-DC-1X2", sdc["p_btts_yes"])
        _add(preds_1x, "Structural-DC-1X2", sdc["p_1x"])
        _add(preds_x2, "Structural-DC-1X2", sdc["p_x2"])

        # 4. Poisson GLM (Count Regression -> DC matrix)
        pg_h = PoissonRegressor(alpha=1.5, max_iter=300).fit(Xs_tr, y_h[:fs], sample_weight=w_tr)
        pg_a = PoissonRegressor(alpha=1.5, max_iter=300).fit(Xs_tr, y_a[:fs], sample_weight=w_tr)
        pgp = lambdas_to_probs(pg_h.predict(Xs_va), pg_a.predict(Xs_va), rho=rho_f)
        _add(preds_tot, "Poisson-GLM", pgp["p_over25"])
        _add(preds_bt, "Poisson-GLM", pgp["p_btts_yes"])
        _add(preds_1x, "Poisson-GLM", pgp["p_1x"])
        _add(preds_x2, "Poisson-GLM", pgp["p_x2"])

        # 5. Huber Regressor (Robust Regression -> DC matrix)
        hb_h = HuberRegressor(alpha=5.0, max_iter=300).fit(Xs_tr, y_h[:fs], sample_weight=w_tr)
        hb_a = HuberRegressor(alpha=5.0, max_iter=300).fit(Xs_tr, y_a[:fs], sample_weight=w_tr)
        hbp = lambdas_to_probs(hb_h.predict(Xs_va), hb_a.predict(Xs_va), rho=rho_f)
        _add(preds_tot, "Huber-Goals", hbp["p_over25"])
        _add(preds_bt, "Huber-Goals", hbp["p_btts_yes"])
        _add(preds_1x, "Huber-Goals", hbp["p_1x"])
        _add(preds_x2, "Huber-Goals", hbp["p_x2"])

        # 6-8. XGB / LGB / CatBoost Poisson Count Regressors -> DC matrix
        xp_h = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4).fit(X_tr, y_h[:fs], sample_weight=w_tr)
        xp_a = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4).fit(X_tr, y_a[:fs], sample_weight=w_tr)
        xpp = lambdas_to_probs(xp_h.predict(X_va), xp_a.predict(X_va), rho=rho_f)
        _add(preds_tot, "XGB-Poisson", xpp["p_over25"]); _add(preds_bt, "XGB-Poisson", xpp["p_btts_yes"]); _add(preds_1x, "XGB-Poisson", xpp["p_1x"]); _add(preds_x2, "XGB-Poisson", xpp["p_x2"])

        lp_h = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_h[:fs], sample_weight=w_tr)
        lp_a = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4, verbose=-1).fit(X_tr, y_a[:fs], sample_weight=w_tr)
        lpp = lambdas_to_probs(lp_h.predict(X_va), lp_a.predict(X_va), rho=rho_f)
        _add(preds_tot, "LGB-Poisson", lpp["p_over25"]); _add(preds_bt, "LGB-Poisson", lpp["p_btts_yes"]); _add(preds_1x, "LGB-Poisson", lpp["p_1x"]); _add(preds_x2, "LGB-Poisson", lpp["p_x2"])

        cp_h = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4).fit(X_tr, y_h[:fs], sample_weight=w_tr)
        cp_a = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=43, verbose=0, thread_count=4).fit(X_tr, y_a[:fs], sample_weight=w_tr)
        cpp = lambdas_to_probs(cp_h.predict(X_va), cp_a.predict(X_va), rho=rho_f)
        _add(preds_tot, "CatBoost-Poisson", cpp["p_over25"]); _add(preds_bt, "CatBoost-Poisson", cpp["p_btts_yes"]); _add(preds_1x, "CatBoost-Poisson", cpp["p_1x"]); _add(preds_x2, "CatBoost-Poisson", cpp["p_x2"])

        # Direct Binary Classifiers across all Glossary families for Totals, BTTS, 1X, X2
        for target_name, y_t, store in [("tot", y_ov, preds_tot), ("bt", y_bt, preds_bt), ("1x", y_1x, preds_1x), ("x2", y_x2, preds_x2)]:
            # 9. Ridge-Logit (L2)
            m = LogisticRegression(penalty="l2", C=0.05, max_iter=350, random_state=42).fit(Xs_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "Ridge-Logit", m.predict_proba(Xs_va)[:, 1])

            # 10. Lasso-Logit (L1)
            m = LogisticRegression(penalty="l1", solver="saga", C=0.08, max_iter=350, random_state=42).fit(Xs_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "Lasso-Logit", m.predict_proba(Xs_va)[:, 1])

            # 11. ElasticNet-Logit (L1+L2)
            m = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.35, C=0.06, max_iter=350, random_state=42).fit(Xs_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "ElasticNet-Logit", m.predict_proba(Xs_va)[:, 1])

            # 12. GAM-Spline-Logit (Non-linear Spline GAM)
            gam = make_pipeline(SplineTransformer(n_knots=4, degree=2), LogisticRegression(penalty="l2", C=0.02, max_iter=350, random_state=42))
            gam.fit(Xs_tr, y_t[:fs], logisticregression__sample_weight=w_tr)
            _add(store, "GAM-Spline-Logit", gam.predict_proba(Xs_va)[:, 1])

            # 13. RandomForest
            m = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4).fit(X_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "RandomForest", m.predict_proba(X_va)[:, 1])

            # 14. ExtraTrees
            m = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4).fit(X_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "ExtraTrees", m.predict_proba(X_va)[:, 1])

            # 15. XGB-Binary
            m = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=5.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "XGB-Binary", m.predict_proba(X_va)[:, 1])

            # 16. LGB-Binary
            m = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=5.0, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "LGB-Binary", m.predict_proba(X_va)[:, 1])

            # 17. CatBoost-Binary
            m = CatBoostClassifier(iterations=260, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4).fit(X_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "CatBoost-Binary", m.predict_proba(X_va)[:, 1])

            # 18. HistGBDT
            m = HistGradientBoostingClassifier(max_iter=180, max_depth=3, learning_rate=0.03, min_samples_leaf=25, l2_regularization=5.0, random_state=42).fit(X_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "HistGBDT", m.predict_proba(X_va)[:, 1])

            # 19. Calibrated-SVM (RBF Kernel)
            svm = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=42), method="sigmoid", cv=3).fit(Xs_tr, y_t[:fs])
            _add(store, "Calibrated-SVM", svm.predict_proba(Xs_va)[:, 1])

            # 20. KNN-Distance
            knn = KNeighborsClassifier(n_neighbors=55, weights="distance", p=1, n_jobs=4).fit(Xs_tr, y_t[:fs])
            _add(store, "KNN-Distance", knn.predict_proba(Xs_va)[:, 1])

            # 21. Gaussian-NB
            gnb = GaussianNB(var_smoothing=1e-2).fit(Xs_tr, y_t[:fs], sample_weight=w_tr)
            _add(store, "Gaussian-NB", gnb.predict_proba(Xs_va)[:, 1])

            # 22. MLP-Neural
            mlp = MLPClassifier(hidden_layer_sizes=(48, 24), alpha=1.5, max_iter=250, early_stopping=True, random_state=42).fit(Xs_tr, y_t[:fs])
            _add(store, "MLP-Neural", mlp.predict_proba(Xs_va)[:, 1])

        # 23-27. Factorized BTTS Physics: P(H>=1) * P(A>=1)
        xh = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X_tr, y_h1[:fs], sample_weight=w_tr)
        xa = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X_tr, y_a1[:fs], sample_weight=w_tr)
        _add(preds_bt, "XGB-Fact-BTTS", xh.predict_proba(X_va)[:, 1] * xa.predict_proba(X_va)[:, 1])

        lh_b = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_h1[:fs], sample_weight=w_tr)
        la_b = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, random_state=43, n_jobs=4, verbose=-1).fit(X_tr, y_a1[:fs], sample_weight=w_tr)
        _add(preds_bt, "LGB-Fact-BTTS", lh_b.predict_proba(X_va)[:, 1] * la_b.predict_proba(X_va)[:, 1])

        cbh = CatBoostClassifier(iterations=260, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4).fit(X_tr, y_h1[:fs], sample_weight=w_tr)
        cba = CatBoostClassifier(iterations=260, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=43, verbose=0, thread_count=4).fit(X_tr, y_a1[:fs], sample_weight=w_tr)
        _add(preds_bt, "CatBoost-Fact-BTTS", cbh.predict_proba(X_va)[:, 1] * cba.predict_proba(X_va)[:, 1])

        rh = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42).fit(Xs_tr, y_h1[:fs], sample_weight=w_tr)
        ra = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=43).fit(Xs_tr, y_a1[:fs], sample_weight=w_tr)
        _add(preds_bt, "Ridge-Fact-BTTS", rh.predict_proba(Xs_va)[:, 1] * ra.predict_proba(Xs_va)[:, 1])

        eth = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4).fit(X_tr, y_h1[:fs], sample_weight=w_tr)
        eta = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=43, n_jobs=4).fit(X_tr, y_a1[:fs], sample_weight=w_tr)
        _add(preds_bt, "ExtraTrees-Fact-BTTS", eth.predict_proba(X_va)[:, 1] * eta.predict_proba(X_va)[:, 1])

    y_val_ov = y_ov[n - 1200 : n - 300]
    y_val_bt = y_bt[n - 1200 : n - 300]
    y_val_1x = y_1x[n - 1200 : n - 300]

    results = {"totals": {}, "btts": {}, "dc_1x": {}}

    print("\n" + "=" * 124)
    print("📊 STREAM 1: TOTALS OVER/UNDER 2.5 — 22 GLOSSARY MODELS (900-VAL, ZERO TEST SNOOPING)")
    print("=" * 124)
    print(f"{'Model':<22} | {'Brier':>7} | {'vsMkt':>7} | {'LogLoss':>7} | {'Law11':>5} | {'Bets':>4} | {'SR%':>5} | {'PnL':>8} | {'ROI%':>7} | {'DD':>6} | {'Folds (F1/F2/F3)'}")
    tot_rows = []
    for m, arrs in preds_tot.items():
        res = eval_single_stream(val_df, y_val_ov, np.concatenate(arrs), oo, ou, mkt_ov)
        results["totals"][m] = res
        tot_rows.append((m, res))
    for m, r in sorted(tot_rows, key=lambda x: x[1]["bps"]):
        l11 = "PASS" if r["law11"] else "no"
        print(f"{m:<22} | {r['brier']:.5f} | {r['bps']:+6.1f}b | {r['ll']:.5f} | {l11:>5} | {r['bets']:>4} | {r['sr']:5.1f} | {r['pnl']:+7.2f}u | {r['roi']:+6.2f}% | {r['dd']:5.2f}u | {r['folds']}")

    print("\n" + "=" * 124)
    print("📊 STREAM 2: BTTS YES/NO — 27 GLOSSARY + FACTORIZED PHYSICS MODELS (900-VAL, ZERO TEST SNOOPING)")
    print("=" * 124)
    print(f"{'Model':<22} | {'Brier':>7} | {'vsMkt':>7} | {'LogLoss':>7} | {'Law11':>5} | {'Bets':>4} | {'SR%':>5} | {'PnL':>8} | {'ROI%':>7} | {'DD':>6} | {'Folds (F1/F2/F3)'}")
    bt_rows = []
    for m, arrs in preds_bt.items():
        res = eval_single_stream(val_df, y_val_bt, np.concatenate(arrs), by, bn, mkt_bt)
        results["btts"][m] = res
        bt_rows.append((m, res))
    for m, r in sorted(bt_rows, key=lambda x: x[1]["bps"]):
        l11 = "PASS" if r["law11"] else "no"
        print(f"{m:<22} | {r['brier']:.5f} | {r['bps']:+6.1f}b | {r['ll']:.5f} | {l11:>5} | {r['bets']:>4} | {r['sr']:5.1f} | {r['pnl']:+7.2f}u | {r['roi']:+6.2f}% | {r['dd']:5.2f}u | {r['folds']}")

    print("\n" + "=" * 124)
    print("📊 STREAM 3: DOUBLE CHANCE 1X — LAW 11 CALIBRATION CHECK (900-VAL)")
    print("=" * 124)
    dc_pass = 0
    dc_rows = []
    for m, arrs in preds_1x.items():
        res = eval_single_stream(val_df, y_val_1x, np.concatenate(arrs), dc1x, np.full_like(dc1x, np.nan), mkt_1x)
        results["dc_1x"][m] = res
        dc_rows.append((m, res))
        if res["law11"]:
            dc_pass += 1
    for m, r in sorted(dc_rows, key=lambda x: x[1]["bps"])[:8]:
        l11 = "PASS" if r["law11"] else "no"
        print(f"{m:<22} | {r['brier']:.5f} | {r['bps']:+6.1f}b | {r['ll']:.5f} | {l11:>5} | {r['bets']:>4} | {r['sr']:5.1f} | {r['pnl']:+7.2f}u | {r['roi']:+6.2f}% | {r['dd']:5.2f}u")
    print(f"Double Chance 1X Law 11 Pass Count: {dc_pass}/{len(preds_1x)}")

    out_path = REPORTS_DIR / "step3_glossary_tournament_val900.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n✅ Saved Step 3 Glossary Tournament results to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_tournament()
