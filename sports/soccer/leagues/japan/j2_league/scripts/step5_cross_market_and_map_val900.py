"""
sports/soccer/leagues/japan/j2_league/scripts/step5_cross_market_and_map_val900.py
========================================================================================
Japan J2 League — Step 5: Cross-Market Structural DC (BTTS & Totals) + 3-Regime MAP Sweep
========================================================================================
Strictly on 3-Fold Expanding 900-Val (ZERO access to test_slate_300.csv):
  1. Cross-Market Structural DC BTTS (`1X2 + OU2.5 -> BTTS`, ZERO BTTS odds!):
     - Evaluates pure StructDC + Factorized P(H>=1)*P(A>=1) panel (`XGB/Cat/LGB/ET/RF-Fact-Cross`)
     - Audits Law 11 Brier/LL, Top-40 BTTS Yes/No hit rates vs closing market, and betting PnL.
  2. Mirror-Image Cross-Market Structural DC Totals (`1X2 + BTTS -> Totals`, ZERO OU2.5 odds!):
     - Evaluates pure StructDC + Poisson/Binary models (`Cat/XGB/LGB-Pois-Cross`, `HistGB-Cross`)
     - Audits Law 11 Brier/LL, Top-40 Over/Under 2.5 hit rates vs closing market, and betting PnL.
  3. Sweeps 3-Regime Hierarchical MAP `(FavThr, GapThr)` strictly on 900-Val to minimize
     Opposite-Winner flips while preserving full scoreline diversity & 0 contradictions.
========================================================================================
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    devig_power_odds,
    extract_1x2_from_matrix,
    harmonize_scoreline_matrix,
)
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    DATA_DIR,
    REPORTS_DIR,
    build_j2_feature_matrices,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j2_clean,
)

J2_BASE_OV25 = 0.465
J2_BASE_BTTS = 0.505


def invert_poisson_over25(p_ov: float) -> float:
    p = float(np.clip(p_ov, 0.12, 0.88))
    return float(brentq(lambda mu: (1.0 - math.exp(-mu) * (1.0 + mu + 0.5 * mu * mu)) - p, 0.4, 8.0))


def solve_structural_btts_from_1x2_ou25(clean_df: pd.DataFrame, rho: float = -0.06) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100% pre-match Structural Dixon-Coles solver from devigged 1X2 + OU2.5 odds (ZERO BTTS odds!)."""
    n = len(clean_df)
    oo_all = pd.to_numeric(clean_df["OU25_Over"], errors="coerce").to_numpy(dtype=float)
    ou_all = pd.to_numeric(clean_df["OU25_Under"], errors="coerce").to_numpy(dtype=float)
    mkt_ov = np.array([
        devig_power_odds([oo_all[i], ou_all[i]])[0]
        if (math.isfinite(oo_all[i]) and math.isfinite(ou_all[i]) and oo_all[i] > 1.01 and ou_all[i] > 1.01)
        else np.nan
        for i in range(n)
    ])
    p_sdc = np.full(n, J2_BASE_BTTS, dtype=float)
    lh_arr = np.full(n, 1.33, dtype=float)
    la_arr = np.full(n, 1.15, dtype=float)
    for i, (_, r) in enumerate(clean_df.iterrows()):
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        pov = float(mkt_ov[i]) if math.isfinite(mkt_ov[i]) else J2_BASE_OV25
        tot_mu = float(np.clip(invert_poisson_over25(pov), 1.45, 4.60))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            def _loss(x):
                lh = float(np.clip(x[0], 0.18, tot_mu - 0.18))
                la = tot_mu - lh
                mc = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
                ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
                return (ph - p1) ** 2 + (pa - p2) ** 2 + 0.5 * (pd_ - px) ** 2
            opt = minimize(_loss, [tot_mu * (p1 + 0.5 * px)], method="Nelder-Mead", options={"maxiter": 50})
            lh = float(np.clip(opt.x[0], 0.18, tot_mu - 0.18))
            la = tot_mu - lh
        else:
            lh, la = tot_mu * 0.54, tot_mu * 0.46
        mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
        xi, yi = np.indices(mat.shape)
        p_sdc[i] = float(mat[(xi >= 1) & (yi >= 1)].sum())
        lh_arr[i], la_arr[i] = lh, la
    mkt_ov_fill = np.where(np.isfinite(mkt_ov), mkt_ov, J2_BASE_OV25)
    return p_sdc, lh_arr, la_arr, mkt_ov_fill


def solve_structural_totals_from_1x2_btts(clean_df: pd.DataFrame, rho: float = -0.06) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100% pre-match Structural Dixon-Coles solver from devigged 1X2 + BTTS odds (ZERO OU2.5 odds!)."""
    n = len(clean_df)
    p_ov_sdc = np.full(n, J2_BASE_OV25, dtype=float)
    lh_arr = np.full(n, 1.33, dtype=float)
    la_arr = np.full(n, 1.15, dtype=float)
    mkt_bt_arr = np.full(n, J2_BASE_BTTS, dtype=float)
    for i, (_, r) in enumerate(clean_df.iterrows()):
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        has_1x2 = all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2))
        has_bt = math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01
        p1, px, p2 = devig_power_odds([o1, ox, o2]) if has_1x2 else (0.41, 0.27, 0.32)
        pbt = float(devig_power_odds([by, bn])[0]) if has_bt else J2_BASE_BTTS
        mkt_bt_arr[i] = pbt
        if has_1x2 and has_bt:
            def _loss(xy):
                lh = float(np.clip(xy[0], 0.20, 4.20))
                la = float(np.clip(xy[1], 0.20, 4.20))
                mc = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
                ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
                xi, yi = np.indices(mc.shape)
                pb = float(mc[(xi >= 1) & (yi >= 1)].sum())
                return (ph - p1) ** 2 + (pa - p2) ** 2 + 0.5 * (pd_ - px) ** 2 + 2.5 * (pb - pbt) ** 2
            init_tot = float(np.clip(1.5 + 2.0 * pbt, 1.7, 3.8))
            sh = float(np.clip(p1 + 0.5 * px, 0.20, 0.80))
            opt = minimize(_loss, [init_tot * sh, init_tot * (1.0 - sh)], method="Nelder-Mead", options={"maxiter": 65})
            lh = float(np.clip(opt.x[0], 0.20, 4.20))
            la = float(np.clip(opt.x[1], 0.20, 4.20))
        else:
            lh, la = 1.33, 1.15
        mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
        xi, yi = np.indices(mat.shape)
        p_ov_sdc[i] = float(mat[(xi + yi) >= 3].sum())
        lh_arr[i], la_arr[i] = lh, la
    return p_ov_sdc, lh_arr, la_arr, mkt_bt_arr


def eval_prob_and_tails(name: str, p_raw: np.ndarray, y_true: np.ndarray, mkt_p: np.ndarray, val_df: pd.DataFrame, col_y: str, col_n: str, p_floor: float):
    t_opt = float(np.clip(fit_temperature_scaler(p_raw, y_true), 0.70, 1.45))
    p_cal = apply_temperature_scaler(p_raw, t_opt)
    mk = np.isfinite(mkt_p)
    bm = float(brier_score_loss(y_true[mk], p_cal[mk]))
    bk = float(brier_score_loss(y_true[mk], mkt_p[mk]))
    lm = float(log_loss(y_true[mk], np.clip(p_cal[mk], 1e-4, 1 - 1e-4)))
    lk = float(log_loss(y_true[mk], np.clip(mkt_p[mk], 1e-4, 1 - 1e-4)))
    bps = (bm - bk) * 10000.0
    l11 = (bm < bk) and (lm < lk)

    pm, yt = p_cal[mk], y_true[mk]
    i_y = np.argsort(pm)[::-1][:40]; i_n = np.argsort(pm)[:40]
    t40_y, t40_n = 100.0 * float(yt[i_y].mean()), 100.0 * float((1 - yt[i_n]).mean())

    oy = pd.to_numeric(val_df[col_y], errors="coerce").to_numpy(dtype=float)
    on = pd.to_numeric(val_df[col_n], errors="coerce").to_numpy(dtype=float)
    pnls = np.zeros(len(y_true))
    bets = wins = 0
    for i in range(len(y_true)):
        if not mk[i]: continue
        py, pn = p_cal[i], 1.0 - p_cal[i]
        ey = py * oy[i] if (oy[i] >= 1.50 and py >= p_floor) else -1.0
        en = pn * on[i] if (on[i] >= 1.50 and pn >= p_floor) else -1.0
        if max(ey, en) >= 1.05:
            bets += 1
            if ey >= en:
                if y_true[i] == 1: wins += 1; pnls[i] = oy[i] - 1.0
                else: pnls[i] = -1.0
            else:
                if y_true[i] == 0: wins += 1; pnls[i] = on[i] - 1.0
                else: pnls[i] = -1.0
    cum = np.cumsum(pnls[pnls != 0]) if bets else np.array([0.0])
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    net = float(pnls.sum())
    folds = [round(float(pnls[:300].sum()), 1), round(float(pnls[300:600].sum()), 1), round(float(pnls[600:].sum()), 1)]
    print(f"  {name:<26} | {bm:.5f} ({bps:+5.1f}b) {'L11' if l11 else '   '} | T40 Y={t40_y:4.1f}% N={t40_n:4.1f}% | [{100*p_cal.min():4.1f}..{100*p_cal.max():4.1f}] | {bets:3d}b {100*wins/max(1,bets):4.1f}% {net:+6.2f}u ({100*net/max(1,bets):+5.1f}%) DD {dd:5.2f} {folds}")
    return p_cal, t_opt, bps, l11


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J2 LEAGUE — STEP 5: CROSS-MARKET STRUCTURAL DC & 3-REGIME MAP SWEEP (900-VAL ONLY)")
    print("=" * 124)

    clean_df = load_or_build_j2_clean(force_rebuild=False)
    _, X57, X75 = build_j2_feature_matrices(clean_df)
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
    y_val_ov, y_val_bt = y_ov[n - 1200 : test_start], y_bt[n - 1200 : test_start]

    print("Solving pre-match Structural Dixon-Coles (1X2+OU2.5 -> BTTS) and (1X2+BTTS -> Totals)...")
    p_bt_sdc, lh_ou, la_ou, mkt_ov_fill = solve_structural_btts_from_1x2_ou25(clean_df, rho=-0.06)
    p_ov_sdc, lh_bt, la_bt, mkt_bt_fill = solve_structural_totals_from_1x2_btts(clean_df, rho=-0.06)

    X_bt_cross = np.column_stack([
        X57, p_bt_sdc, logit(np.clip(p_bt_sdc, 1e-4, 1 - 1e-4)),
        mkt_ov_fill, lh_ou, la_ou, np.minimum(lh_ou, la_ou), lh_ou * la_ou,
    ])
    X_tot_cross = np.column_stack([
        X75, p_ov_sdc, logit(np.clip(p_ov_sdc, 1e-4, 1 - 1e-4)),
        mkt_bt_fill, lh_bt, la_bt, lh_bt + la_bt, np.abs(lh_bt - la_bt),
    ])

    # Market implied probs on 900-Val
    mkt_ov_val = np.array([
        devig_power_odds([safe_float(r["OU25_Over"]), safe_float(r["OU25_Under"])])[0]
        if (math.isfinite(safe_float(r["OU25_Over"])) and math.isfinite(safe_float(r["OU25_Under"])) and safe_float(r["OU25_Over"]) > 1.01 and safe_float(r["OU25_Under"]) > 1.01)
        else np.nan for _, r in val_df.iterrows()
    ])
    mkt_bt_val = np.array([
        devig_power_odds([safe_float(r["BTTS_Yes"]), safe_float(r["BTTS_No"])])[0]
        if (math.isfinite(safe_float(r["BTTS_Yes"])) and math.isfinite(safe_float(r["BTTS_No"])) and safe_float(r["BTTS_Yes"]) > 1.01 and safe_float(r["BTTS_No"]) > 1.01)
        else np.nan for _, r in val_df.iterrows()
    ])

    # Market Top-40 reference
    mk_ov = np.isfinite(mkt_ov_val); mk_bt = np.isfinite(mkt_bt_val)
    print(f"\n  Closing Market Reference (900-Val):")
    print(f"    Totals Market: Brier={brier_score_loss(y_val_ov[mk_ov], mkt_ov_val[mk_ov]):.5f} | T40 O={100*y_val_ov[mk_ov][np.argsort(mkt_ov_val[mk_ov])[::-1][:40]].mean():.1f}% U={100*(1-y_val_ov[mk_ov][np.argsort(mkt_ov_val[mk_ov])[:40]]).mean():.1f}%")
    print(f"    BTTS   Market: Brier={brier_score_loss(y_val_bt[mk_bt], mkt_bt_val[mk_bt]):.5f} | T40 Y={100*y_val_bt[mk_bt][np.argsort(mkt_bt_val[mk_bt])[::-1][:40]].mean():.1f}% N={100*(1-y_val_bt[mk_bt][np.argsort(mkt_bt_val[mk_bt])[:40]]).mean():.1f}%")

    # Fit Cross-Market BTTS & Totals specialists across 3 expanding folds
    bt_raw: Dict[str, list] = {k: [] for k in ["XGB-Fact-Cross", "Cat-Fact-Cross", "LGB-Fact-Cross", "ET-Fact-Cross", "RF-Fact-Cross"]}
    tot_raw: Dict[str, list] = {k: [] for k in ["Cat-Pois-Cross", "XGB-Pois-Cross", "LGB-Pois-Cross", "HistGB-Cross", "XGB-Bin-Cross"]}

    for fs, fe in val_folds:
        w30 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=3.0)
        w20 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.0)

        # BTTS Cross-Market (X57 + StructDC 1X2+OU2.5)
        Xtr, Xva = X_bt_cross[:fs], X_bt_cross[fs:fe]
        xh = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(Xtr, y_h1[:fs], sample_weight=w30)
        xa = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(Xtr, y_a1[:fs], sample_weight=w30)
        bt_raw["XGB-Fact-Cross"].append(xh.predict_proba(Xva)[:, 1] * xa.predict_proba(Xva)[:, 1])

        ch = CatBoostClassifier(iterations=220, depth=3, learning_rate=0.025, l2_leaf_reg=18.0, random_seed=42, verbose=0, thread_count=4).fit(Xtr, y_h1[:fs], sample_weight=w30)
        ca = CatBoostClassifier(iterations=220, depth=3, learning_rate=0.025, l2_leaf_reg=18.0, random_seed=43, verbose=0, thread_count=4).fit(Xtr, y_a1[:fs], sample_weight=w30)
        bt_raw["Cat-Fact-Cross"].append(ch.predict_proba(Xva)[:, 1] * ca.predict_proba(Xva)[:, 1])

        lh = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=42, n_jobs=4, verbose=-1).fit(Xtr, y_h1[:fs], sample_weight=w30)
        la = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=43, n_jobs=4, verbose=-1).fit(Xtr, y_a1[:fs], sample_weight=w30)
        bt_raw["LGB-Fact-Cross"].append(lh.predict_proba(Xva)[:, 1] * la.predict_proba(Xva)[:, 1])

        eh = ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, y_h1[:fs], sample_weight=w30)
        ea = ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(Xtr, y_a1[:fs], sample_weight=w30)
        bt_raw["ET-Fact-Cross"].append(eh.predict_proba(Xva)[:, 1] * ea.predict_proba(Xva)[:, 1])

        rh = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, y_h1[:fs], sample_weight=w30)
        ra = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(Xtr, y_a1[:fs], sample_weight=w30)
        bt_raw["RF-Fact-Cross"].append(rh.predict_proba(Xva)[:, 1] * ra.predict_proba(Xva)[:, 1])

        # Totals Cross-Market (X75 + StructDC 1X2+BTTS, ZERO OU2.5 odds!)
        Xt_tr, Xt_va = X_tot_cross[:fs], X_tot_cross[fs:fe]
        cth = CatBoostRegressor(loss_function="Poisson", iterations=240, depth=3, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=42, verbose=0, thread_count=4).fit(Xt_tr, y_h[:fs], sample_weight=w20)
        cta = CatBoostRegressor(loss_function="Poisson", iterations=240, depth=3, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=43, verbose=0, thread_count=4).fit(Xt_tr, y_a[:fs], sample_weight=w20)
        tot_raw["Cat-Pois-Cross"].append(lambdas_to_probs(cth.predict(Xt_va), cta.predict(Xt_va), rho=-0.06)["p_over25"])

        xth = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=42, n_jobs=4).fit(Xt_tr, y_h[:fs], sample_weight=w20)
        xta = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=43, n_jobs=4).fit(Xt_tr, y_a[:fs], sample_weight=w20)
        tot_raw["XGB-Pois-Cross"].append(lambdas_to_probs(xth.predict(Xt_va), xta.predict(Xt_va), rho=-0.06)["p_over25"])

        lth = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=42, n_jobs=4, verbose=-1).fit(Xt_tr, y_h[:fs], sample_weight=w20)
        lta = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=43, n_jobs=4, verbose=-1).fit(Xt_tr, y_a[:fs], sample_weight=w20)
        tot_raw["LGB-Pois-Cross"].append(lambdas_to_probs(lth.predict(Xt_va), lta.predict(Xt_va), rho=-0.06)["p_over25"])

        ht = HistGradientBoostingClassifier(max_iter=160, max_depth=2, min_samples_leaf=45, learning_rate=0.025, l2_regularization=18.0, random_state=42).fit(Xt_tr, y_ov[:fs], sample_weight=w20)
        tot_raw["HistGB-Cross"].append(ht.predict_proba(Xt_va)[:, 1])

        xb = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(Xt_tr, y_ov[:fs], sample_weight=w20)
        tot_raw["XGB-Bin-Cross"].append(xb.predict_proba(Xt_va)[:, 1])

    print("\n=== CROSS-MARKET BTTS (1X2 + OU2.5 -> BTTS, ZERO BTTS ODDS) ON 900-VAL ===")
    p_bt_sdc_val = p_bt_sdc[n - 1200 : test_start]
    eval_prob_and_tails("Pure StructDC(1X2+OU2.5)", p_bt_sdc_val, y_val_bt, mkt_bt_val, val_df, "BTTS_Yes", "BTTS_No", 0.52)
    bt_cal = {}
    for k, lst in bt_raw.items():
        pc, _, _, _ = eval_prob_and_tails(k, np.concatenate(lst), y_val_bt, mkt_bt_val, val_df, "BTTS_Yes", "BTTS_No", 0.52)
        bt_cal[k] = pc
    p_bt_k4 = np.mean([bt_cal[k] for k in ["XGB-Fact-Cross", "Cat-Fact-Cross", "ET-Fact-Cross", "RF-Fact-Cross"]], axis=0)
    eval_prob_and_tails("K4_BTTS_Fact_Cross (Mean)", p_bt_k4, y_val_bt, mkt_bt_val, val_df, "BTTS_Yes", "BTTS_No", 0.52)
    p_bt_blend = 0.5 * p_bt_sdc_val + 0.5 * p_bt_k4
    eval_prob_and_tails("0.5*StructDC + 0.5*K4_BT", p_bt_blend, y_val_bt, mkt_bt_val, val_df, "BTTS_Yes", "BTTS_No", 0.52)

    print("\n=== CROSS-MARKET TOTALS (1X2 + BTTS -> TOTALS, ZERO OU2.5 ODDS) ON 900-VAL ===")
    p_ov_sdc_val = p_ov_sdc[n - 1200 : test_start]
    eval_prob_and_tails("Pure StructDC(1X2+BTTS)", p_ov_sdc_val, y_val_ov, mkt_ov_val, val_df, "OU25_Over", "OU25_Under", 0.45)
    tot_cal = {}
    for k, lst in tot_raw.items():
        pc, _, _, _ = eval_prob_and_tails(k, np.concatenate(lst), y_val_ov, mkt_ov_val, val_df, "OU25_Over", "OU25_Under", 0.45)
        tot_cal[k] = pc
    p_ov_blend_cat = 0.5 * p_ov_sdc_val + 0.5 * tot_cal["Cat-Pois-Cross"]
    eval_prob_and_tails("0.5*StructDC+0.5*CatCross", p_ov_blend_cat, y_val_ov, mkt_ov_val, val_df, "OU25_Over", "OU25_Under", 0.45)
    p_ov_k4_cross = np.mean([tot_cal[k] for k in ["Cat-Pois-Cross", "XGB-Pois-Cross", "LGB-Pois-Cross", "HistGB-Cross"]], axis=0)
    eval_prob_and_tails("K4_Tot_Cross (Mean)", p_ov_k4_cross, y_val_ov, mkt_ov_val, val_df, "OU25_Over", "OU25_Under", 0.45)

    # Check K4 Cross-Market Consensus Betting Panels (Opt A / Opt B) on 900-Val
    print("\n=== CROSS-MARKET CONSENSUS BETTING CHECK (900-VAL) ===")
    for lbl, mkt, c_dict, pkey in [
        ("K4_BTTS_Fact_Cross", "btts", {k: bt_cal[k] for k in ["XGB-Fact-Cross", "Cat-Fact-Cross", "ET-Fact-Cross", "RF-Fact-Cross"]}, "p_btts_yes"),
        ("K4_Tot_Cross", "totals", {k: tot_cal[k] for k in ["Cat-Pois-Cross", "XGB-Pois-Cross", "LGB-Pois-Cross", "HistGB-Cross"]}, "p_over25"),
    ]:
        panel = make_panel_config(lbl, list(c_dict.keys()))
        ev = evaluate_panel_across_slate(val_df, panel, {k: {pkey: v} for k, v in c_dict.items()}, active_markets=(mkt,))["per_market_evals"][mkt]
        for tier, fl in [("Opt A", "in_opt_a"), ("Opt B", "in_opt_b")]:
            pnls = [float(e["pnl"]) for e in ev if e[fl]]
            wins = sum(int(e["result"] == "WON") for e in ev if e[fl])
            nb = len(pnls); net = sum(pnls)
            f = [round(sum(float(ev[i]["pnl"]) for i in range(a, b) if ev[i][fl]), 2) for a, b in [(0, 300), (300, 600), (600, 900)]]
            cum = np.cumsum(pnls) if nb else np.array([0.0])
            dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if nb else 0.0
            print(f"  {lbl:<20} {tier:5s}: {nb:3d}b {100*wins/max(1,nb):5.1f}% | {net:+7.2f}u ({100*net/max(1,nb):+6.2f}%) DD {dd:5.2f} | Folds {f}")

    # 3-Regime Hierarchical MAP (FavThr, GapThr) Sweep on 900-Val
    print("\n=== 3-REGIME HIERARCHICAL MAP PARITY THRESHOLD SWEEP ON 900-VAL ===")
    p_ov_disp = p_ov_blend_cat
    p_bt_disp = p_bt_blend
    # Precompute harmonized matrices on 900-Val
    val_mats, val_p1x2, val_xg = [], [], []
    for i in range(len(val_df)):
        r = val_df.iloc[i]
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        p_ov_cons = 0.5 * (float(p_ov_disp[i]) + (float(mkt_ov_val[i]) if math.isfinite(mkt_ov_val[i]) else float(p_ov_disp[i])))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            tot_mu = float(np.clip(invert_poisson_over25(p_ov_cons), 1.50, 4.60))
            sh = float(np.clip(p1 + 0.5 * px, 0.22, 0.78))
            xg_h, xg_a = tot_mu * sh, tot_mu * (1.0 - sh)
        else:
            p1, px, p2 = 0.41, 0.27, 0.32
            xg_h, xg_a = 1.33, 1.15
        mat_h, _, _ = harmonize_scoreline_matrix(xg_h, xg_a, target_over_25=float(p_ov_disp[i]), target_btts_yes=float(p_bt_disp[i]), max_goals=9, dixon_coles_rho=-0.06)
        _, _, _, p1x_m, px2_m = extract_1x2_from_matrix(mat_h)
        val_mats.append(mat_h); val_p1x2.append((p1, px, p2, p1x_m, px2_m, p_ov_cons)); val_xg.append((xg_h, xg_a))

    hg_val = val_df["FT_HomeScore"].values.astype(int)
    ag_val = val_df["FT_AwayScore"].values.astype(int)
    best_map = None
    for fav_thr in [0.40, 0.42, 0.44, 0.46, 0.48]:
        for gap_thr in [0.10, 0.12, 0.14, 0.16, 0.18]:
            flips = exact = dir_h = contr = 0
            scores_set = set()
            for i in range(len(val_df)):
                mat_h = val_mats[i]
                p1, px, p2, p1x_m, px2_m, p_ov_cons = val_p1x2[i]
                xg_h, xg_a = val_xg[i]
                xi, yi = np.indices(mat_h.shape)
                if p1 >= p2 and p1 >= fav_thr and (p1 - p2) >= gap_thr:
                    win_mask = (xi > yi); is_draw = False
                elif p2 > p1 and p2 >= fav_thr and (p2 - p1) >= gap_thr:
                    win_mask = (yi > xi); is_draw = False
                else:
                    win_mask = (xi == yi); is_draw = True
                dir_mask = (xi >= yi) if (p1x_m >= px2_m) else (yi >= xi)
                want_ov = (p_ov_disp[i] >= 0.50)
                tot_mask = ((xi + yi) >= 3) if want_ov else ((xi + yi) <= 2)
                want_bt = True if (is_draw and want_ov) else (p_bt_disp[i] >= 0.50)
                bt_mask = ((xi >= 1) & (yi >= 1)) if want_bt else ((xi == 0) | (yi == 0))
                extra = np.ones_like(mat_h, dtype=bool)
                if want_ov and p_ov_cons >= 0.66: extra &= ((xi + yi) >= 5)
                elif want_ov and p_ov_cons >= 0.58: extra &= ((xi + yi) >= 4)
                if (not is_draw) and max(p1, p2) >= 0.50 and abs(xg_h - xg_a) >= 0.65: extra &= (np.abs(xi - yi) >= 2)
                bh, ba = 1, 1
                for msk in [win_mask & dir_mask & tot_mask & bt_mask & extra, win_mask & dir_mask & tot_mask & bt_mask, win_mask & dir_mask & tot_mask, win_mask & dir_mask, dir_mask]:
                    if np.any(msk):
                        bh, ba = np.unravel_index(int(np.argmax(np.where(msk, mat_h, -1.0))), mat_h.shape)
                        break
                scores_set.add(f"{bh}-{ba}")
                if (p1x_m > px2_m and bh < ba) or (px2_m > p1x_m and ba < bh): contr += 1
                if (bh > ba and hg_val[i] < ag_val[i]) or (bh < ba and hg_val[i] > ag_val[i]): flips += 1
                if bh == hg_val[i] and ba == ag_val[i]: exact += 1
                if np.sign(bh - ba) == np.sign(hg_val[i] - ag_val[i]): dir_h += 1
            if gap_thr in (0.12, 0.14, 0.16):
                print(f"  FavThr={fav_thr:.2f} GapThr={gap_thr:.2f} | Flips={flips:3d}/900 ({flips/9:4.1f}%) | Dir={dir_h:3d}/900 ({dir_h/9:4.1f}%) | Exact={exact:2d}/900 ({exact/9:4.1f}%) | Unique={len(scores_set):2d} | Contr={contr}")
            if len(scores_set) >= 10 and contr == 0:
                score_obj = (flips, -dir_h, -exact)
                if best_map is None or score_obj < best_map[0]:
                    best_map = (score_obj, fav_thr, gap_thr, flips, dir_h, exact, len(scores_set))

    if best_map:
        _, ft, gt, fl, dh, ex, uq = best_map
        print(f"\n  🏆 OPTIMAL 3-REGIME MAP ON 900-VAL: FavThr={ft:.2f}, GapThr={gt:.2f} | Flips={fl}/900 ({fl/9:.1f}%) | Dir={dh}/900 ({dh/9:.1f}%) | Exact={ex}/900 ({ex/9:.1f}%) | Unique={uq} | Contr=0")

    print(f"\n✅ Step 5 completed in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
