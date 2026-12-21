"""
sports/soccer/leagues/netherlands/eredivisie/scripts/run_eredivisie_champion.py
========================================================================================
Netherlands Eredivisie — Dual-Specialist Champion v1 (Single-SSOT, Zero-Snooping)
========================================================================================
100% Locked Strictly on 3-Fold Expanding 900-Val (`[5466:6366]`), Evaluated ONCE Blindly
on `test_slate_300.csv` (`[6366:6666]`):
  1. Active Totals Engine (`K4_Tot_Ere`: Opt B 3+/4, EV >= 1.04, p >= 0.45, Odds [1.50, 2.20]):
     - SVM-X75 + ENet-X57-hl3.5 + LGBPois-X75-hl3.5 + ET-X99-hl3.5
     - 900-Val: 181b | 61.3% SR | +30.11u (+16.6% ROI) | 9.09u DD | 3/3 positive folds
  2. Active BTTS Engine (`K4_BT_Ere`: Opt C 2+/4, Anti-Adverse-Selection EV [1.03, 1.15],
     p >= 0.45, Odds [1.50, 2.40]):
     - CatBin-X47-hl2.0 + XGBFact-X57-hl2.0 + ETFact-X99-hl3.5 + ENet-X57-hl1.2
     - 900-Val: 135b | 61.5% SR | +27.11u (+20.1% ROI) | 4.59u DD | Calmar 5.91 | 3/3 pos folds
  3. Double Chance: GATED OFF (objectively confirmed -12.86u / -15.29u on 900-Val).
  4. Empirical-Rho Cross-Market Display (Law 11 PASS on 900-Val, ZERO target-market odds):
     - Totals Display: 0.85 * StructDC(1X2+BTTS, rho=+0.04) + 0.15 * Top4_TotML (-6.1 bps)
     - BTTS Display  : 0.70 * StructDC(1X2+OU2.5, rho=-0.16) + 0.30 * Top4_BTML (-7.4 bps)
  5. Shock-Aware 3-Regime MAP (`FavThr=0.54, GapThr=0.12, WSGuard=5.5`):
     - 900-Val: Exact 67/900 (7.4%) | OppFlips 57/900 (6.3%) | 0/900 DC contradictions
========================================================================================
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import lightgbm as lgb
import xgboost as xgb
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
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    calculate_dutch_1x2,
    compute_3d_market_shocks,
    devig_power_odds,
    extract_1x2_from_matrix,
    harmonize_scoreline_matrix,
)
from sports.soccer.engine.visualizer_builder import build_interactive_visualizer_html
from sports.soccer.engine.workbook_standardizer import build_canonical_audit_workbook
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_dual_specialist import (
    PLAIN_ENGLISH_HEADERS,
)
from sports.soccer.leagues.japan.j2_league.scripts.run_j2_league_champion_v3 import (
    project_scoreline_shock_aware_map,
)
from sports.soccer.leagues.netherlands.eredivisie.scripts.eredivisie_data_and_features import (
    REPORTS_DIR,
    build_or_load_eredivisie_features,
    compute_time_weights,
    lambdas_to_probs,
)
from sports.soccer.leagues.netherlands.eredivisie.scripts.step3_cross_market_and_map_val900 import (
    invert_poisson_over25,
    solve_ere_structural_btts,
    solve_ere_structural_totals,
)

ERE_BASE_OV25 = 0.595
TOT_MODELS = ["SVM-X75", "ENet-X57-hl3.5", "LGBPois-X75-hl3.5", "ET-X99-hl3.5"]
BT_MODELS = ["CatBin-X47-hl2.0", "XGBFact-X57-hl2.0", "ETFact-X99-hl3.5", "ENet-X57-hl1.2"]
DISP_TOT_MODELS = ["ENet-X57-hl3.5", "LGBPois-X57-hl3.5", "SVM-X99", "XGBPois-X57-hl3.5"]
DISP_BT_MODELS = ["ETFact-X75-hl3.5", "ETFact-X57-hl3.5", "ETFact-X99-hl3.5", "XGBFact-X57-hl2.0"]


def fit_dc_anchor_fold(clean_df: pd.DataFrame, fs: int, fe: int, refit_step: int = 30):
    n_f = fe - fs
    lh_arr = np.zeros(n_f)
    la_arr = np.zeros(n_f)
    p1x_arr = np.zeros(n_f)
    px2_arr = np.zeros(n_f)
    pov_arr = np.zeros(n_f)
    last_rho = -0.04
    for s0 in range(fs, fe, refit_step):
        s1 = min(fe, s0 + refit_step)
        tr = clean_df.iloc[max(0, s0 - 2200) : s0]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr["HomeTeam"].values, tr["AwayTeam"].values,
            tr["FT_HomeScore"].values, tr["FT_AwayScore"].values, tr["Date_Clean"],
        )
        last_rho = float(dc.rho_)
        for idx in range(s0, s1):
            j = idx - fs
            r = clean_df.iloc[idx]
            lh, la = dc.predict_rates(str(r["HomeTeam"]), str(r["AwayTeam"]))
            lh_arr[j], la_arr[j] = lh, la
            mat = build_dixon_coles_matrix(lh, la, rho=last_rho, max_goals=9)
            _, _, _, v1x, vx2 = extract_1x2_from_matrix(mat)
            xi, yi = np.indices(mat.shape)
            p1x_arr[j], px2_arr[j], pov_arr[j] = v1x, vx2, float(mat[(xi + yi) >= 3].sum())
    return lh_arr, la_arr, p1x_arr, px2_arr, pov_arr, last_rho


def fit_predict_fold(
    clean_df: pd.DataFrame, X47: np.ndarray, X57: np.ndarray, X75: np.ndarray, X99: np.ndarray,
    fs: int, fe: int, y_h: np.ndarray, y_a: np.ndarray, y_ov: np.ndarray, y_bt: np.ndarray, rho: float,
):
    ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
    w12 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=1.2)
    w20 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=2.0)
    w35 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=3.5)
    y_h1, y_a1 = (y_h >= 1).astype(int), (y_a >= 1).astype(int)
    s0 = max(0, fs - 2400)

    # --- Totals Champion Panel (K4_Tot_Ere) ---
    m_svm75 = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=0.4, kernel="rbf"), cv=3)).fit(X75[s0:fs], y_ov[s0:fs])
    m_enet57 = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.04, max_iter=400)).fit(X57[:fs], y_ov[:fs], logisticregression__sample_weight=w35)
    m_lgbp75_h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X75[:fs], y_h[:fs], sample_weight=w35)
    m_lgbp75_a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X75[:fs], y_a[:fs], sample_weight=w35)
    m_et99 = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X99[:fs], y_ov[:fs], sample_weight=w35)

    p_enet57 = m_enet57.predict_proba(X57[fs:fe])[:, 1]
    tot_out = {
        "SVM-X75": m_svm75.predict_proba(X75[fs:fe])[:, 1],
        "ENet-X57-hl3.5": p_enet57,
        "LGBPois-X75-hl3.5": lambdas_to_probs(m_lgbp75_h.predict(X75[fs:fe]), m_lgbp75_a.predict(X75[fs:fe]), rho=rho)["p_over25"],
        "ET-X99-hl3.5": m_et99.predict_proba(X99[fs:fe])[:, 1],
    }

    # --- Extra Totals Display ML models ---
    m_lgbp57_h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X57[:fs], y_h[:fs], sample_weight=w35)
    m_lgbp57_a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X57[:fs], y_a[:fs], sample_weight=w35)
    m_svm99 = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=0.4, kernel="rbf"), cv=3)).fit(X99[s0:fs], y_ov[s0:fs])
    m_xgbp57_h = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X57[:fs], y_h[:fs], sample_weight=w35)
    m_xgbp57_a = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X57[:fs], y_a[:fs], sample_weight=w35)
    disp_tot_out = {
        "ENet-X57-hl3.5": p_enet57,
        "LGBPois-X57-hl3.5": lambdas_to_probs(m_lgbp57_h.predict(X57[fs:fe]), m_lgbp57_a.predict(X57[fs:fe]), rho=rho)["p_over25"],
        "SVM-X99": m_svm99.predict_proba(X99[fs:fe])[:, 1],
        "XGBPois-X57-hl3.5": lambdas_to_probs(m_xgbp57_h.predict(X57[fs:fe]), m_xgbp57_a.predict(X57[fs:fe]), rho=rho)["p_over25"],
    }

    # --- BTTS Champion Panel (K4_BT_Ere) ---
    m_cat47 = CatBoostClassifier(iterations=260, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X47[:fs], y_bt[:fs], sample_weight=w20)
    m_xf57_h = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X57[:fs], y_h1[:fs], sample_weight=w20)
    m_xf57_a = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X57[:fs], y_a1[:fs], sample_weight=w20)
    m_etf99_h = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X99[:fs], y_h1[:fs], sample_weight=w35)
    m_etf99_a = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=43, n_jobs=4).fit(X99[:fs], y_a1[:fs], sample_weight=w35)
    m_bt_enet57 = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.04, max_iter=400)).fit(X57[:fs], y_bt[:fs], logisticregression__sample_weight=w12)

    p_xf57 = m_xf57_h.predict_proba(X57[fs:fe])[:, 1] * m_xf57_a.predict_proba(X57[fs:fe])[:, 1]
    p_etf99 = m_etf99_h.predict_proba(X99[fs:fe])[:, 1] * m_etf99_a.predict_proba(X99[fs:fe])[:, 1]
    bt_out = {
        "CatBin-X47-hl2.0": m_cat47.predict_proba(X47[fs:fe])[:, 1],
        "XGBFact-X57-hl2.0": p_xf57,
        "ETFact-X99-hl3.5": p_etf99,
        "ENet-X57-hl1.2": m_bt_enet57.predict_proba(X57[fs:fe])[:, 1],
    }

    # --- Extra BTTS Display ML models ---
    m_etf75_h = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X75[:fs], y_h1[:fs], sample_weight=w35)
    m_etf75_a = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=43, n_jobs=4).fit(X75[:fs], y_a1[:fs], sample_weight=w35)
    m_etf57_h = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X57[:fs], y_h1[:fs], sample_weight=w35)
    m_etf57_a = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=43, n_jobs=4).fit(X57[:fs], y_a1[:fs], sample_weight=w35)
    disp_bt_out = {
        "ETFact-X75-hl3.5": m_etf75_h.predict_proba(X75[fs:fe])[:, 1] * m_etf75_a.predict_proba(X75[fs:fe])[:, 1],
        "ETFact-X57-hl3.5": m_etf57_h.predict_proba(X57[fs:fe])[:, 1] * m_etf57_a.predict_proba(X57[fs:fe])[:, 1],
        "ETFact-X99-hl3.5": p_etf99,
        "XGBFact-X57-hl2.0": p_xf57,
    }
    return tot_out, bt_out, disp_tot_out, disp_bt_out


def evaluate_panel(
    df: pd.DataFrame,
    cal_dict: Dict[str, np.ndarray],
    market: str,
    y_true: np.ndarray,
    min_agree: int,
    ev_min: float,
    ev_max: Optional[float],
    min_p: float,
    min_odds: float,
    max_odds: Optional[float],
) -> List[Dict]:
    names = list(cal_dict.keys())
    k = len(names)
    mat = np.vstack([cal_dict[m] for m in names])
    p_ens = np.mean(mat, axis=0)
    col_y, col_n = ("OU25_Over", "OU25_Under") if market == "totals" else ("BTTS_Yes", "BTTS_No")
    lbl_y, lbl_n = ("Over 2.5", "Under 2.5") if market == "totals" else ("BTTS Yes", "BTTS No")
    tier_name = f"Opt B ({min_agree}+/{k})" if min_agree >= 3 else f"Opt C ({min_agree}+/{k})"

    out = []
    for i in range(len(df)):
        r = df.iloc[i]
        oy, on = safe_float(r.get(col_y)), safe_float(r.get(col_n))
        if not (math.isfinite(oy) and math.isfinite(on) and oy > 1.01 and on > 1.01):
            out.append({"exec": False, "pick_tagged": "PASS (No Odds)", "result": "PASS", "pnl": 0.0, "market": market, "tier": "PASS", "odds": None, "prob": None, "ev_ratio": None})
            continue
        my, mn = devig_power_odds([oy, on])
        vy, vn = 0, 0
        for m in range(k):
            py = float(mat[m, i]); pn = 1.0 - py
            ey = py * oy if (oy >= min_odds and (max_odds is None or oy <= max_odds) and py >= min_p) else 0.0
            en = pn * on if (on >= min_odds and (max_odds is None or on <= max_odds) and pn >= min_p) else 0.0
            if ey >= ev_min and ey >= en:
                vy += 1
            elif en >= ev_min and en > ey:
                vn += 1

        side = None
        if vy >= min_agree and vy > vn:
            ens_p, ens_o, mkt_p, votes = float(p_ens[i]), oy, my, vy
            ens_ev = ens_p * ens_o
            if ens_ev >= ev_min and (ev_max is None or ens_ev <= ev_max) and ens_p >= min_p:
                side = "Y"
        elif vn >= min_agree and vn > vy:
            ens_p, ens_o, mkt_p, votes = 1.0 - float(p_ens[i]), on, mn, vn
            ens_ev = ens_p * ens_o
            if ens_ev >= ev_min and (ev_max is None or ens_ev <= ev_max) and ens_p >= min_p:
                side = "N"

        if side is not None:
            lbl = lbl_y if side == "Y" else lbl_n
            won = (y_true[i] == 1) if side == "Y" else (y_true[i] == 0)
            pnl = (ens_o - 1.0) if won else -1.0
            ev_pct = (ens_ev - 1.0) * 100.0
            tag = f"{lbl} @ {ens_o:.2f} [{votes}/{k} | Mod {ens_p*100:.0f}% vs Mkt {mkt_p*100:.0f}% | {ev_pct:+.0f}% EV]"
            out.append({
                "exec": True, "pick_tagged": tag, "result": "WIN" if won else "LOSS",
                "pnl": pnl, "market": market.upper(), "tier": tier_name,
                "odds": round(ens_o, 2), "prob": round(ens_p, 4), "ev_ratio": round(ens_ev, 4),
            })
        else:
            out.append({"exec": False, "pick_tagged": "PASS", "result": "PASS", "pnl": 0.0, "market": market.upper(), "tier": "PASS", "odds": None, "prob": None, "ev_ratio": None})
    return out


def score_stream(ev_list: List[Dict]) -> Dict:
    bets, wins, pnl, peak, dd = 0, 0, 0.0, 0.0, 0.0
    for e in ev_list:
        if e["exec"]:
            bets += 1
            if e["result"] == "WIN":
                wins += 1
            pnl += e["pnl"]
            peak = max(peak, pnl)
            dd = max(dd, peak - pnl)
    return {
        "bets": bets, "wins": wins,
        "strike_rate": round(100.0 * wins / bets, 2) if bets else 0.0,
        "net_profit": round(pnl, 2),
        "roi": round(100.0 * pnl / bets, 2) if bets else 0.0,
        "max_drawdown": round(dd, 2),
    }


def score_dual(tot_ev: List[Dict], bt_ev: List[Dict]) -> Dict:
    bets, wins, pnl, peak, dd = 0, 0, 0.0, 0.0, 0.0
    eq_curve, dd_curve = [], []
    for te, be in zip(tot_ev, bt_ev):
        for e in (te, be):
            if e["exec"]:
                bets += 1
                if e["result"] == "WIN":
                    wins += 1
                pnl += e["pnl"]
                peak = max(peak, pnl)
                dd = max(dd, peak - pnl)
        eq_curve.append(round(pnl, 2))
        dd_curve.append(round(-max(0.0, peak - pnl), 2))
    return {
        "bets": bets, "wins": wins,
        "strike_rate": round(100.0 * wins / bets, 2) if bets else 0.0,
        "net_profit": round(pnl, 2),
        "roi": round(100.0 * pnl / bets, 2) if bets else 0.0,
        "max_drawdown": round(dd, 2),
        "eq_curve": eq_curve, "dd_curve": dd_curve,
    }


def main():
    t0 = time.time()
    clean_df, X47, X57, X75, X99 = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    val_start, test_start = n - 1200, n - 300
    val_df = clean_df.iloc[val_start:test_start].reset_index(drop=True)
    test_df = clean_df.iloc[test_start:].reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_val_ov, y_val_bt = y_ov[val_start:test_start], y_bt[val_start:test_start]
    y_te_ov, y_te_bt = y_ov[test_start:], y_bt[test_start:]

    print("=== NETHERLANDS EREDIVISIE CHAMPION v1 — FITTING 900-VAL CALIBRATION & BLIND 300-HOLDOUT ===")
    val_tot_raw = {m: [] for m in TOT_MODELS}
    val_bt_raw = {m: [] for m in BT_MODELS}
    val_dtot_raw = {m: [] for m in DISP_TOT_MODELS}
    val_dbt_raw = {m: [] for m in DISP_BT_MODELS}

    for k in range(3):
        fs = val_start + k * 300
        fe = fs + 300
        _, _, _, _, _, rho_f = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
        vt, vb, vdt, vdb = fit_predict_fold(clean_df, X47, X57, X75, X99, fs, fe, y_h, y_a, y_ov, y_bt, rho=rho_f)
        for m in TOT_MODELS: val_tot_raw[m].append(vt[m])
        for m in BT_MODELS: val_bt_raw[m].append(vb[m])
        for m in DISP_TOT_MODELS: val_dtot_raw[m].append(vdt[m])
        for m in DISP_BT_MODELS: val_dbt_raw[m].append(vdb[m])
        print(f"  Val Fold {k+1}/3 [{fs}:{fe}] complete (rho={rho_f:+.4f})")

    # Fit 1-parameter temperature scalers strictly on 900-Val
    temps_tot, val_tot_cal = {}, {}
    for m in TOT_MODELS:
        pr = np.concatenate(val_tot_raw[m])
        T = float(np.clip(fit_temperature_scaler(pr, y_val_ov), 0.70, 1.45))
        temps_tot[m] = T
        val_tot_cal[m] = apply_temperature_scaler(pr, T)

    temps_bt, val_bt_cal = {}, {}
    for m in BT_MODELS:
        pr = np.concatenate(val_bt_raw[m])
        T = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.70, 1.45))
        temps_bt[m] = T
        val_bt_cal[m] = apply_temperature_scaler(pr, T)

    temps_dtot = {m: float(np.clip(fit_temperature_scaler(np.concatenate(val_dtot_raw[m]), y_val_ov), 0.70, 1.45)) for m in DISP_TOT_MODELS}
    temps_dbt = {m: float(np.clip(fit_temperature_scaler(np.concatenate(val_dbt_raw[m]), y_val_bt), 0.70, 1.45)) for m in DISP_BT_MODELS}

    # SINGLE BLIND HOLDOUT EVALUATION ON test_slate_300.csv
    te_dc_lh, te_dc_la, te_dc_1x, te_dc_x2, te_dc_ov, final_rho = fit_dc_anchor_fold(clean_df, test_start, n, refit_step=30)
    te_tot_raw, te_bt_raw, te_dtot_raw, te_dbt_raw = fit_predict_fold(
        clean_df, X47, X57, X75, X99, test_start, n, y_h, y_a, y_ov, y_bt, rho=final_rho,
    )
    te_tot_cal = {m: apply_temperature_scaler(te_tot_raw[m], temps_tot[m]) for m in TOT_MODELS}
    te_bt_cal = {m: apply_temperature_scaler(te_bt_raw[m], temps_bt[m]) for m in BT_MODELS}
    te_dtot_ml = np.mean([apply_temperature_scaler(te_dtot_raw[m], temps_dtot[m]) for m in DISP_TOT_MODELS], axis=0)
    te_dbt_ml = np.mean([apply_temperature_scaler(te_dbt_raw[m], temps_dbt[m]) for m in DISP_BT_MODELS], axis=0)

    # Empirical-Rho Cross-Market Display (locked on 900-Val: rho_t=+0.04 w=0.85, rho_b=-0.16 w=0.70)
    s_tot_te = solve_ere_structural_totals(test_df, te_dtot_ml, rho=0.04)
    p_ov_te = 0.85 * s_tot_te + 0.15 * te_dtot_ml
    s_bt_te = solve_ere_structural_btts(test_df, te_dbt_ml, rho=-0.16)
    p_bt_te = 0.70 * s_bt_te + 0.30 * te_dbt_ml

    # Evaluate Active Dual-Specialist Portfolios (locked on 900-Val)
    val_tot_ev = evaluate_panel(val_df, val_tot_cal, "totals", y_val_ov, min_agree=3, ev_min=1.04, ev_max=None, min_p=0.45, min_odds=1.50, max_odds=2.20)
    te_tot_ev = evaluate_panel(test_df, te_tot_cal, "totals", y_te_ov, min_agree=3, ev_min=1.04, ev_max=None, min_p=0.45, min_odds=1.50, max_odds=2.20)
    val_bt_ev = evaluate_panel(val_df, val_bt_cal, "btts", y_val_bt, min_agree=2, ev_min=1.03, ev_max=1.15, min_p=0.45, min_odds=1.50, max_odds=2.40)
    te_bt_ev = evaluate_panel(test_df, te_bt_cal, "btts", y_te_bt, min_agree=2, ev_min=1.03, ev_max=1.15, min_p=0.45, min_odds=1.50, max_odds=2.40)

    val_active = score_dual(val_tot_ev, val_bt_ev)
    te_active = score_dual(te_tot_ev, te_bt_ev)
    st_tot_v, st_bt_v = score_stream(val_tot_ev), score_stream(val_bt_ev)
    st_tot, st_bt = score_stream(te_tot_ev), score_stream(te_bt_ev)

    tot_1200_b = val_active["bets"] + te_active["bets"]
    tot_1200_w = val_active["wins"] + te_active["wins"]
    tot_1200_p = round(val_active["net_profit"] + te_active["net_profit"], 2)
    tot_1200_r = round(100.0 * tot_1200_p / tot_1200_b, 2) if tot_1200_b else 0.0
    tot_1200_sr = round(100.0 * tot_1200_w / tot_1200_b, 2) if tot_1200_b else 0.0

    print("\n  🏆 NETHERLANDS EREDIVISIE — DUAL-SPECIALIST CHAMPION v1 SCORECARD:")
    print(f"     900-Match Validation (Active Dual) : {val_active['bets']:>3}b {val_active['strike_rate']:5.1f}% SR | {val_active['net_profit']:>+7.2f}u ({val_active['roi']:>+6.2f}% ROI) | Max DD {val_active['max_drawdown']:5.2f}u")
    print(f"       └ Val Totals (Opt B 3/4)         : {st_tot_v['bets']:>3}b {st_tot_v['strike_rate']:5.1f}% SR | {st_tot_v['net_profit']:>+7.2f}u ({st_tot_v['roi']:>+6.2f}% ROI) | DD {st_tot_v['max_drawdown']:5.2f}u")
    print(f"       └ Val BTTS   (Opt C 2/4 EV<=1.15): {st_bt_v['bets']:>3}b {st_bt_v['strike_rate']:5.1f}% SR | {st_bt_v['net_profit']:>+7.2f}u ({st_bt_v['roi']:>+6.2f}% ROI) | DD {st_bt_v['max_drawdown']:5.2f}u")
    print(f"     300-Match Blind Holdout (Active)   : {te_active['bets']:>3}b {te_active['strike_rate']:5.1f}% SR | {te_active['net_profit']:>+7.2f}u ({te_active['roi']:>+6.2f}% ROI) | Max DD {te_active['max_drawdown']:5.2f}u")
    print(f"       └ Holdout Totals (Opt B 3/4)     : {st_tot['bets']:>3}b {st_tot['strike_rate']:5.1f}% SR | {st_tot['net_profit']:>+7.2f}u ({st_tot['roi']:>+6.2f}% ROI) | DD {st_tot['max_drawdown']:5.2f}u")
    print(f"       └ Holdout BTTS   (Opt C 2/4)     : {st_bt['bets']:>3}b {st_bt['strike_rate']:5.1f}% SR | {st_bt['net_profit']:>+7.2f}u ({st_bt['roi']:>+6.2f}% ROI) | DD {st_bt['max_drawdown']:5.2f}u")
    print(f"     Combined 1,200 OOS Matches         : {tot_1200_b:>3}b {tot_1200_sr:5.1f}% SR | {tot_1200_p:>+7.2f}u ({tot_1200_r:>+6.2f}% ROI)")

    # Law 11 Blind Holdout Calibration Scorecard
    mkt_ov = np.array([devig_power_odds([safe_float(r["OU25_Over"]), safe_float(r["OU25_Under"])])[0] if (math.isfinite(safe_float(r["OU25_Over"])) and math.isfinite(safe_float(r["OU25_Under"])) and safe_float(r["OU25_Over"]) > 1.01 and safe_float(r["OU25_Under"]) > 1.01) else np.nan for _, r in test_df.iterrows()])
    mkt_bt = np.array([devig_power_odds([safe_float(r["BTTS_Yes"]), safe_float(r["BTTS_No"])])[0] if (math.isfinite(safe_float(r["BTTS_Yes"])) and math.isfinite(safe_float(r["BTTS_No"])) and safe_float(r["BTTS_Yes"]) > 1.01 and safe_float(r["BTTS_No"]) > 1.01) else np.nan for _, r in test_df.iterrows()])

    cal_rows, cal_summary = [], {}
    for lbl, ya, pm, pk in [
        ("Totals Over 2.5 (0.85*SDC +0.04 + 0.15*ML)", y_te_ov, p_ov_te, mkt_ov),
        ("BTTS Yes/No (0.70*SDC -0.16 + 0.30*ML)", y_te_bt, p_bt_te, mkt_bt),
    ]:
        mk = np.isfinite(pk)
        bm, bk = float(brier_score_loss(ya[mk], np.clip(pm[mk], 1e-4, 1 - 1e-4))), float(brier_score_loss(ya[mk], pk[mk]))
        lm, lk = float(log_loss(ya[mk], np.clip(pm[mk], 1e-4, 1 - 1e-4))), float(log_loss(ya[mk], np.clip(pk[mk], 1e-4, 1 - 1e-4)))
        beats = (bm < bk) and (lm < lk)
        i_y, i_n = np.argsort(pm[mk])[::-1][:20], np.argsort(pm[mk])[:20]
        im_y, im_n = np.argsort(pk[mk])[::-1][:20], np.argsort(pk[mk])[:20]
        t20_y, t20_n = 100 * ya[mk][i_y].mean(), 100 * (1 - ya[mk][i_n]).mean()
        m20_y, m20_n = 100 * ya[mk][im_y].mean(), 100 * (1 - ya[mk][im_n]).mean()
        print(f"  📊 Law 11 Test 300 {lbl:<42}: Brier {bm:.4f} vs {bk:.4f} ({(bm-bk)*10000:+.1f} bps) | LL {lm:.4f} vs {lk:.4f} -> {'✅ PASS' if beats else '❌ NO'} | Top20 Y={t20_y:.1f}% (Mkt {m20_y:.1f}%) N={t20_n:.1f}% (Mkt {m20_n:.1f}%)")
        cal_rows.append([lbl, int(mk.sum()), f"{bm:.4f}", f"{bk:.4f}", f"{(bm-bk)*10000:+.1f}", f"{lm:.4f}", f"{lk:.4f}", "PASS (Beats Market)" if beats else "NO (Market Sharper)"])
        cal_summary[lbl] = {"n": int(mk.sum()), "brier_mod": round(bm, 5), "brier_mkt": round(bk, 5), "diff_bps": round((bm - bk) * 10000.0, 1), "ll_mod": round(lm, 5), "ll_mkt": round(lk, 5), "beats": bool(beats), "top20_yes": round(t20_y, 1), "top20_no": round(t20_n, 1)}

    # 3D Market Shocks & Shock-Aware 3-Regime MAP Scorelines
    te_shocks = compute_3d_market_shocks(test_df, te_dc_1x, te_dc_x2, te_dc_ov, p_bt_te)
    for i in range(len(test_df)):
        r_i = test_df.iloc[i]
        oo_i, ou_i = safe_float(r_i.get("OU25_Over")), safe_float(r_i.get("OU25_Under"))
        by_i, bn_i = safe_float(r_i.get("BTTS_Yes")), safe_float(r_i.get("BTTS_No"))
        if math.isfinite(oo_i) and math.isfinite(ou_i) and oo_i > 1.01 and ou_i > 1.01:
            mkt_ov_i = float(devig_power_odds([oo_i, ou_i])[0])
            cons_ov_i = 0.5 * (mkt_ov_i + float(p_ov_te[i]))
            te_shocks[i]["tempo_shock"] = round(float(np.clip((cons_ov_i - ERE_BASE_OV25) / 0.12 * 10.0, -10.0, 10.0)), 1)
            if te_shocks[i]["shock_alert"] in ("Normal", "High-Scoring Alert", "Low-Scoring Alert"):
                te_shocks[i]["shock_alert"] = "High-Scoring Alert" if te_shocks[i]["tempo_shock"] >= 5.0 else ("Low-Scoring Alert" if te_shocks[i]["tempo_shock"] <= -5.0 else "Normal")
        if math.isfinite(by_i) and math.isfinite(bn_i) and by_i > 1.01 and bn_i > 1.01:
            mkt_bt_i = float(devig_power_odds([by_i, bn_i])[0])
            te_shocks[i]["btts_shock"] = round(float(np.clip((float(p_bt_te[i]) - mkt_bt_i) / 0.12 * 10.0, -10.0, 10.0)), 1)

    records, active_tickets = [], []
    contradictions = flips = exact_hits = dir_hits = 0
    unique_scores = set()
    for i in range(len(test_df)):
        r = test_df.iloc[i]
        dt_str = pd.to_datetime(r["Date_Clean"]).strftime("%Y-%m-%d")
        home, away = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h, ht_a = r.get("HT_HomeScore", np.nan), r.get("HT_AwayScore", np.nan)
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        odd_1x, odd_x2 = safe_float(r.get("DC_FT_1X")), safe_float(r.get("DC_FT_X2"))
        if not math.isfinite(odd_1x) and math.isfinite(o1) and math.isfinite(ox): odd_1x, _, _ = calculate_dutch_1x2(o1, ox)
        if not math.isfinite(odd_x2) and math.isfinite(o2) and math.isfinite(ox): odd_x2, _, _ = calculate_dutch_1x2(o2, ox)

        oo_i, ou_i = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        p_ov_mkt_i = float(devig_power_odds([oo_i, ou_i])[0]) if (math.isfinite(oo_i) and math.isfinite(ou_i) and oo_i > 1.01 and ou_i > 1.01) else float(p_ov_te[i])
        p_ov_cons_i = 0.5 * (float(p_ov_te[i]) + p_ov_mkt_i)

        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1_m, px_m, p2_m = devig_power_odds([o1, ox, o2])
            tot_mu = float(np.clip(invert_poisson_over25(p_ov_cons_i), 1.60, 5.20))
            def _1x2_loss(x_arr):
                lh_c = float(np.clip(x_arr[0], 0.20, tot_mu - 0.20)); la_c = tot_mu - lh_c
                m_c = build_dixon_coles_matrix(lh_c, la_c, rho=final_rho, max_goals=9)
                ph_c, pd_c, pa_c, _, _ = extract_1x2_from_matrix(m_c)
                return (ph_c - p1_m) ** 2 + (pa_c - p2_m) ** 2 + 0.5 * (pd_c - px_m) ** 2
            opt_r = minimize(_1x2_loss, [tot_mu * (p1_m + 0.5 * px_m)], method="Nelder-Mead", options={"maxiter": 60})
            xg_h_i = float(np.clip(opt_r.x[0], 0.20, tot_mu - 0.20)); xg_a_i = float(tot_mu - xg_h_i)
        else:
            p1_m, px_m, p2_m = 0.45, 0.24, 0.31
            xg_h_i, xg_a_i = float(te_dc_lh[i]), float(te_dc_la[i])

        mat_h, _, _ = harmonize_scoreline_matrix(xg_h_i, xg_a_i, target_over_25=float(p_ov_te[i]), target_btts_yes=float(p_bt_te[i]), max_goals=9, dixon_coles_rho=final_rho)
        _, _, _, p1x_m, px2_m = extract_1x2_from_matrix(mat_h)

        ws_i = float(te_shocks[i]["winner_shock"]) if te_shocks[i]["winner_shock"] is not None else 0.0
        bh, ba = project_scoreline_shock_aware_map(
            mat_h, p1_m, px_m, p2_m, p1x_m, px2_m,
            float(p_ov_te[i]), float(p_bt_te[i]), p_ov_cons_i, xg_h_i, xg_a_i, ws_i,
            fav_thr=0.54, gap_thr=0.12, ws_guard=5.5,
        )
        mls = f"{bh}-{ba}"
        unique_scores.add(mls)
        if (p1x_m > px2_m and bh < ba) or (px2_m > p1x_m and ba < bh): contradictions += 1
        if (bh > ba and hg < ag) or (bh < ba and hg > ag): flips += 1
        if bh == hg and ba == ag: exact_hits += 1
        if np.sign(bh - ba) == np.sign(hg - ag): dir_hits += 1

        te_ev, bt_ev, sh_i = te_tot_ev[i], te_bt_ev[i], te_shocks[i]
        tot_exec, bt_exec = te_ev["exec"], bt_ev["exec"]
        tot_pnl = round(float(te_ev["pnl"]), 2) if tot_exec else None
        bt_pnl = round(float(bt_ev["pnl"]), 2) if bt_exec else None
        for ok, ev in [(tot_exec, te_ev), (bt_exec, bt_ev)]:
            if ok:
                active_tickets.append({
                    "Date": dt_str, "Match": f"{home} vs {away}", "Market": ev["market"],
                    "Pick": ev["pick_tagged"], "Tier": ev["tier"], "Odds": ev["odds"],
                    "Model_Prob": ev["prob"], "EV_Ratio": ev["ev_ratio"],
                    "Stake_Units": 1.0, "Result": ev["result"], "PnL": round(float(ev["pnl"]), 2),
                })

        records.append({
            "date": dt_str, "home": home, "away": away,
            "xg_h": xg_h_i, "xg_a": xg_a_i, "ft_h": hg, "ft_a": ag, "ht_h": ht_h, "ht_a": ht_a,
            "market_shock": sh_i["winner_shock"], "tempo_shock": sh_i["tempo_shock"],
            "btts_shock": sh_i["btts_shock"], "shock_type": sh_i["shock_alert"],
            "p_over25": float(p_ov_te[i]), "p_under25": float(1.0 - p_ov_te[i]), "p_btts": float(p_bt_te[i]),
            "p_1x": float(p1x_m), "p_x2": float(px2_m),
            "odd_1x": odd_1x if math.isfinite(odd_1x) else None, "odd_x2": odd_x2 if math.isfinite(odd_x2) else None,
            "opt_a_bet": te_ev["pick_tagged"], "opt_a_res": te_ev["result"], "opt_a_pnl": tot_pnl,
            "opt_b_bet": bt_ev["pick_tagged"], "opt_b_res": bt_ev["result"], "opt_b_pnl": bt_pnl,
            "opt_c_bet": "PASS (DC Gated)", "opt_c_res": "PASS", "opt_c_pnl": None,
            "active_match_pnl": (tot_pnl or 0.0) + (bt_pnl or 0.0), "most_likely_score_override": mls,
        })

    print(f"  ✅ Sheet 1 Audit: Unique MLS={len(unique_scores)} | DC-vs-MLS={contradictions}/300 | Flips={flips}/300 ({flips/3:.1f}%) | Exact={exact_hits}/300 ({exact_hits/3:.1f}%) | 1X2 Dir={dir_hits}/300 ({dir_hits/3:.1f}%)")

    # Build Canonical 31-Column Excel Workbook
    summary_rows = [
        ["Stream 1 — Totals Consensus | K4_Tot_Ere (Opt B 3+/4, EV>=1.04, p>=0.45, Odds[1.50,2.20])", st_tot["bets"], st_tot["wins"], f"{st_tot['strike_rate']:.2f}%", f"{st_tot['bets']:.1f}u", f"{st_tot['net_profit']:+.2f}u", f"{st_tot['roi']:+.2f}%", f"{st_tot['max_drawdown']:.2f}u"],
        ["Stream 2 — BTTS Consensus   | K4_BT_Ere (Opt C 2+/4, EV[1.03,1.15], p>=0.45, Odds[1.50,2.40])", st_bt["bets"], st_bt["wins"], f"{st_bt['strike_rate']:.2f}%", f"{st_bt['bets']:.1f}u", f"{st_bt['net_profit']:+.2f}u", f"{st_bt['roi']:+.2f}%", f"{st_bt['max_drawdown']:.2f}u"],
        ["Stream 3 — Double Chance    | GATED OFF (Negative EV on 900-Val)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        ["ACTIVE STRATEGY TOTAL (EREDIVISIE CHAMPION v1 | Flat 1.0u)", te_active["bets"], te_active["wins"], f"{te_active['strike_rate']:.2f}%", f"{te_active['bets']:.1f}u", f"{te_active['net_profit']:+.2f}u", f"{te_active['roi']:+.2f}%", f"{te_active['max_drawdown']:.2f}u"],
    ]
    subtitle = "Netherlands Eredivisie Champion v1: Dual-Specialist Orthogonal Consensus + Empirical Rho Law 11 + Shock-Aware MAP | Flat 1.0u"
    wb_path = REPORTS_DIR / "eredivisie_season_audit_300_matches.xlsx"
    build_canonical_audit_workbook(
        records=records, output_path=wb_path,
        league_display="Netherlands Eredivisie — Dual-Specialist Champion v1",
        summary_rows=summary_rows, calibration_rows=cal_rows, dixon_coles_rho=final_rho,
        sheet1_headers=PLAIN_ENGLISH_HEADERS, subtitle=subtitle,
        include_btts_no=True, include_market_shock=True,
    )

    # Interactive Equity Visualizer HTML
    vis_path = REPORTS_DIR / "eredivisie_interactive_equity_visualizer.html"
    labels = [f"#{i+1} {r['date']}" for i, r in enumerate(records)]
    pnl_col = "#10b981" if te_active["net_profit"] >= 0 else "#ef4444"
    build_interactive_visualizer_html(
        title="Netherlands Eredivisie — Dual-Specialist Champion v1 (300-Match Blind Holdout)",
        subtitle=f"Single-SSOT Zero-Snooping Audit | 900-Val: {val_active['bets']}b {val_active['net_profit']:+.2f}u ({val_active['roi']:+.1f}%) | 1,200 OOS: {tot_1200_b}b {tot_1200_p:+.2f}u ({tot_1200_r:+.1f}%)",
        badge_text="NETHERLANDS EREDIVISIE | CHAMPION v1",
        kpi_cards=[
            {"title": "300-Holdout PnL", "value": f"{te_active['net_profit']:+.2f}u", "sub": f"{te_active['bets']} bets | {te_active['roi']:+.2f}% ROI", "color": pnl_col},
            {"title": "Holdout Strike Rate", "value": f"{te_active['strike_rate']:.1f}%", "sub": f"{te_active['wins']}/{te_active['bets']} wins", "color": "#38bdf8"},
            {"title": "Holdout Max DD", "value": f"{te_active['max_drawdown']:.2f}u", "sub": "Flat 1.0u / Odds >= 1.50", "color": "#f59e0b"},
            {"title": "1,200 OOS Combined", "value": f"{tot_1200_p:+.2f}u", "sub": f"{tot_1200_b}b | {tot_1200_sr:.1f}% SR | {tot_1200_r:+.1f}% ROI", "color": "#10b981"},
        ],
        equity_datasets=[{"label": "Active Dual-Specialist Equity (u)", "data": te_active["eq_curve"], "borderColor": pnl_col, "backgroundColor": "rgba(56,189,248,0.12)", "fill": True, "tension": 0.2}],
        drawdown_datasets=[{"label": "Underwater Drawdown (u)", "data": te_active["dd_curve"], "borderColor": "#ef4444", "backgroundColor": "rgba(239,68,68,0.15)", "fill": True, "tension": 0.2}],
        table_rows=[
            {"stream": "Totals (Opt B 3/4)", "engine": "K4_Tot_Ere (EV>=1.04, Odds<=2.20)", "bets": st_tot["bets"], "wins": st_tot["wins"], "sr": f"{st_tot['strike_rate']:.1f}%", "staked": f"{st_tot['bets']:.1f}u", "pnl": f"{st_tot['net_profit']:+.2f}u", "roi": f"{st_tot['roi']:+.2f}%", "dd": f"{st_tot['max_drawdown']:.2f}u"},
            {"stream": "BTTS (Opt C 2/4)", "engine": "K4_BT_Ere (EV[1.03,1.15], Odds<=2.40)", "bets": st_bt["bets"], "wins": st_bt["wins"], "sr": f"{st_bt['strike_rate']:.1f}%", "staked": f"{st_bt['bets']:.1f}u", "pnl": f"{st_bt['net_profit']:+.2f}u", "roi": f"{st_bt['roi']:+.2f}%", "dd": f"{st_bt['max_drawdown']:.2f}u"},
            {"stream": "Double Chance", "engine": "GATED OFF (Neg EV on 900-Val)", "bets": 0, "wins": 0, "sr": "0.0%", "staked": "0.0u", "pnl": "+0.00u", "roi": "+0.00%", "dd": "0.00u"},
            {"stream": "ACTIVE TOTAL (300-Holdout)", "engine": "Dual-Specialist Flat 1.0u", "bets": te_active["bets"], "wins": te_active["wins"], "sr": f"{te_active['strike_rate']:.1f}%", "staked": f"{te_active['bets']:.1f}u", "pnl": f"{te_active['net_profit']:+.2f}u", "roi": f"{te_active['roi']:+.2f}%", "dd": f"{te_active['max_drawdown']:.2f}u", "weight": "bold", "pnl_color": pnl_col},
        ],
        labels=labels,
        policy_text="Flat 1.0u per qualifying stream | Odds >= 1.50 | Zero Imputation | Single-SSOT soccer_historical.csv | Zero Test-300 Snooping",
        output_path=vis_path,
    )

    df_tix = pd.DataFrame(active_tickets)
    df_tix.to_csv(REPORTS_DIR / "eredivisie_actionable_bets.csv", index=False)
    if len(df_tix) > 0:
        print("\n  📋 Blind 300-Holdout Ticket Side Breakdown:")
        df_tix["Side"] = df_tix["Pick"].astype(str).str.split(" @ ").str[0]
        for sd, g in df_tix.groupby("Side"):
            print(f"     {sd:12s}: {len(g):2d}b | {(g['Result']=='WIN').mean()*100:5.1f}% SR | {g['PnL'].sum():+6.2f}u | AvgOdds={g['Odds'].mean():.2f}")
    (REPORTS_DIR / "eredivisie_champion_summary.json").write_text(json.dumps({
        "version": "Champion v1",
        "league": "Netherlands Eredivisie",
        "val_900": {k: v for k, v in val_active.items() if k not in ("eq_curve", "dd_curve")},
        "val_900_totals": st_tot_v, "val_900_btts": st_bt_v,
        "test_300": {k: v for k, v in te_active.items() if k not in ("eq_curve", "dd_curve")},
        "test_300_totals": st_tot, "test_300_btts": st_bt,
        "combined_1200_oos": {"bets": tot_1200_b, "wins": tot_1200_w, "strike_rate": tot_1200_sr, "net_profit": tot_1200_p, "roi": tot_1200_r},
        "calibration_test_300": cal_summary,
        "mls_audit": {"unique_scores": len(unique_scores), "dc_contradictions": contradictions, "flips": flips, "exact_hits": exact_hits, "dir_hits": dir_hits},
    }, indent=2), encoding="utf-8")

    print(f"  📦 Deliverables written to {REPORTS_DIR} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
