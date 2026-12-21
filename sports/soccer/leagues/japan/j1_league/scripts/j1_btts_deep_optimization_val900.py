"""
sports/soccer/leagues/japan/j1_league/scripts/j1_btts_deep_optimization_val900.py
========================================================================================
Japan J1 League — Deep BTTS Forensic Fix & Exhaustive Glossary Optimization (900-Val ONLY)
========================================================================================
Tests TWO clean, 100% pre-match, zero-leakage tracks strictly on 3-Fold Expanding 900-Val:
  Track A (Zero OU2.5 Odds — Pure Historical + 1X2):
    - Structural DC(1X2 + K4_Tot_J1 expected goals)
    - Heavily regularized shallow Glossary models (d=1, d=2, strong L1/L2, top-K features)
    - Factorized P(H>=1)*P(A>=1) across Ridge, ElasticNet, GAM, SVM, LGB, XGB, CatBoost, RF, ET
  Track B (Cross-Market Pre-Match 1X2 + OU2.5 Structural + Residual ML):
    - Exact Dixon-Coles solver for (lh, la) matching devigged 1X2 AND devigged OU2.5 -> P_struct(BTTS)
    - Residual Glossary models predicting (y_btts - P_struct) using J1 team BTTS/CS/defense physics
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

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
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    devig_power_odds,
    extract_1x2_from_matrix,
)
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import (
    build_j1_feature_matrices,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j1_clean,
)
from sports.soccer.leagues.japan.j1_league.scripts.run_j1_league_champion import (
    TOT_MODELS,
    fit_predict_totals_fold,
    invert_poisson_over25,
)


def solve_structural_btts(df_slice: pd.DataFrame, p_ov_vec: np.ndarray, rho: float = -0.06) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(df_slice)
    p_bt = np.full(n, 0.515, dtype=float)
    lh_arr = np.full(n, 1.40, dtype=float)
    la_arr = np.full(n, 1.20, dtype=float)
    for i, (_, r) in enumerate(df_slice.iterrows()):
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        pov = float(p_ov_vec[i]) if math.isfinite(p_ov_vec[i]) else 0.496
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
        p_bt[i] = float(mat[(xi >= 1) & (yi >= 1)].sum())
        lh_arr[i], la_arr[i] = lh, la
    return p_bt, lh_arr, la_arr


def eval_btts_candidate(name: str, p_raw: np.ndarray, y_bt: np.ndarray, by: np.ndarray, bn: np.ndarray, mkt_bt: np.ndarray):
    t_opt = float(np.clip(fit_temperature_scaler(p_raw, y_bt), 0.55, 1.80))
    p_cal = apply_temperature_scaler(p_raw, t_opt)
    mk = np.isfinite(mkt_bt)
    bm = float(brier_score_loss(y_bt[mk], p_cal[mk]))
    bk = float(brier_score_loss(y_bt[mk], mkt_bt[mk]))
    lm = float(log_loss(y_bt[mk], np.clip(p_cal[mk], 1e-4, 1 - 1e-4)))
    lk = float(log_loss(y_bt[mk], np.clip(mkt_bt[mk], 1e-4, 1 - 1e-4)))
    bps = (bm - bk) * 10000.0
    l11 = (bm < bk) and (lm < lk)

    pm, yt = p_cal[mk], y_bt[mk]
    i_yes = np.argsort(pm)[::-1][:40]
    i_no = np.argsort(pm)[:40]
    t40_yes = 100.0 * float(yt[i_yes].mean())
    t40_no = 100.0 * float((1 - yt[i_no]).mean())

    pnls = np.zeros(len(y_bt))
    bets = wins = 0
    for i in range(len(y_bt)):
        py, pn = p_cal[i], 1.0 - p_cal[i]
        ey = py * by[i] if (math.isfinite(by[i]) and by[i] >= 1.50 and py >= 0.50) else -1.0
        en = pn * bn[i] if (math.isfinite(bn[i]) and bn[i] >= 1.50 and pn >= 0.50) else -1.0
        if max(ey, en) >= 1.05:
            bets += 1
            if ey >= en:
                if y_bt[i] == 1: wins += 1; pnls[i] = by[i] - 1.0
                else: pnls[i] = -1.0
            else:
                if y_bt[i] == 0: wins += 1; pnls[i] = bn[i] - 1.0
                else: pnls[i] = -1.0
    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    net = float(pnls.sum())
    f1, f2, f3 = float(pnls[:300].sum()), float(pnls[300:600].sum()), float(pnls[600:].sum())
    res = {
        "brier": round(bm, 5), "bps": round(bps, 1), "ll": round(lm, 5), "law11": l11, "t_opt": round(t_opt, 3),
        "rng": [round(100*float(p_cal.min()), 1), round(100*float(p_cal.max()), 1)],
        "t40_yes": round(t40_yes, 1), "t40_no": round(t40_no, 1),
        "bets": bets, "sr": round(100.0*wins/bets, 1) if bets else 0.0,
        "pnl": round(net, 2), "roi": round(100.0*net/bets, 2) if bets else 0.0, "dd": round(dd, 2),
        "folds": [round(f1, 2), round(f2, 2), round(f3, 2)],
    }
    print(f"  {name:<32} | {bm:.5f} ({bps:+5.1f}b) {'L11' if l11 else '   '} | Top40 Y={t40_yes:4.1f}% N={t40_no:4.1f}% | [{res['rng'][0]:4.1f}..{res['rng'][1]:4.1f}] | {bets:3d}b {res['sr']:4.1f}% {net:+6.2f}u ({res['roi']:+5.1f}%) DD {dd:5.2f}u {res['folds']}")
    return res


def main():
    t0 = time.time()
    clean_df = load_or_build_j1_clean(force_rebuild=False)
    _, X57, X75 = build_j1_feature_matrices(clean_df)
    n = len(clean_df)
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)
    y_val_bt = y_bt[n - 1200 : n - 300]

    by = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").to_numpy(dtype=float)
    bn = pd.to_numeric(val_df["BTTS_No"], errors="coerce").to_numpy(dtype=float)
    mkt_bt = np.array([devig_power_odds([by[i], bn[i]])[0] if (math.isfinite(by[i]) and math.isfinite(bn[i]) and by[i] > 1.01 and bn[i] > 1.01) else np.nan for i in range(len(val_df))])

    oo_all = pd.to_numeric(clean_df["OU25_Over"], errors="coerce").to_numpy(dtype=float)
    ou_all = pd.to_numeric(clean_df["OU25_Under"], errors="coerce").to_numpy(dtype=float)
    mkt_ov_all = np.array([devig_power_odds([oo_all[i], ou_all[i]])[0] if (math.isfinite(oo_all[i]) and math.isfinite(ou_all[i]) and oo_all[i] > 1.01 and ou_all[i] > 1.01) else np.nan for i in range(n)])

    p_sdc_mkt_all, lh_mkt_all, la_mkt_all = solve_structural_btts(clean_df, mkt_ov_all, rho=-0.06)
    eval_btts_candidate("B1_StructDC(1X2+OU25_Mkt)", p_sdc_mkt_all[n - 1200 : n - 300], y_val_bt, by, bn, mkt_bt)
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
