"""
sports/soccer/leagues/japan/j2_league/scripts/run_j2_league_champion.py
========================================================================================
Japan J2 League — Ground-Up Dual-Specialist Champion v1 (Single-SSOT, Zero Snooping)
========================================================================================
Architecture Locked 100% Strictly on 3-Fold Expanding 900-Match Validation (Law 1):
  - Data Source: Single SSOT `soccer_historical.csv` ONLY (NO FDUK).
      * 3,145 clean 2015-2026 matches (51 sparse pre-2015 playoff rows dropped, 0 dups, 0 corrupt odds)
      * Team Alias Repair: `Shimizu S -> Shimizu S-Pulse`, `V -> V-Varen Nagasaki` (121 matches)
      * 90-Minute Regulation Score Restoration on 27 penalty-shootout rows (incl. 19 in 2026)
  - Active Betting Stream 1 (Totals O/U 2.5) — K4_Tot_J2 (Opt B 3+/4 + Early-Season MW 1-4 Gate):
      * 4 Orthogonal Families: HistGBDT (X57, hl=1.2y) + LightGBM (X57, hl=3.5y)
        + RandomForest (X75, hl=2.0y) + XGBoost (X75, hl=1.2y)
      * 900-Val: 152b | 51.3% SR | +21.72u (+14.29% ROI) | 11.78u DD | 3/3 positive folds
  - Active Betting Stream 2 (BTTS Yes/No) — K4_BTTS_J2 (Opt B 3+/4 + Early-Season MW 1-4 Gate):
      * 4 Orthogonal Factorized P(H>=1)*P(A>=1) Families: CatBoost (X57, hl=3.0y)
        + ExtraTrees (X75, hl=1.2y) + RandomForest (X57, hl=1.2y) + XGBoost (X57, hl=4.5y)
      * 900-Val: 31b | 61.3% SR | +8.57u (+27.65% ROI) | 4.00u DD | 3/3 positive folds
  - Stream 3 (Double Chance): GATED OFF.
  - Cross-Market Structural DC Display & Matrix Calibration (Zero Adverse Selection):
      * Totals Display: Pure StructDC(1X2+BTTS) — ZERO OU2.5 odds (+1.3 bps on 900-Val; T40 O=60%, U=82.5%)
      * BTTS Display  : Pure StructDC(1X2+OU2.5) — ZERO BTTS odds (-9.4 bps Law 11 PASS on 900-Val; T40 Y=72.5%, N=67.5%)
  - 3-Regime Hierarchical MAP Scoreline Engine (FavThr=0.46, GapThr=0.14; 9.4% flips, 10.8% exact, 0 contr on 900-Val).
  - Canonical 31-Column Shock-Adjacent Sheet 1 + Inline Edge Bet Tags + Interactive Visualizer + CSV + JSON.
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
from scipy.optimize import brentq, minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import brier_score_loss, log_loss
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
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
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
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    REPORTS_DIR,
    build_j2_feature_matrices,
    compute_j2_early_season_mask,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j2_clean,
)
from sports.soccer.leagues.japan.j2_league.scripts.step5_cross_market_and_map_val900 import (
    invert_poisson_over25,
    solve_structural_btts_from_1x2_ou25,
    solve_structural_totals_from_1x2_btts,
)

TOT_MODELS = ["HistGB-X57-hl1.2", "LGBBin-X57-hl3.5", "RF-X75-hl2.0", "XGBBin-X75-hl1.2"]
BT_MODELS = ["CatFact-X57-hl3.0", "ETFact-X75-hl1.2", "RFFact-X57-hl1.2", "XGBFact-X57-hl4.5"]
J2_BASE_OV25 = 0.465


def project_scoreline_hierarchical_map(
    mat_h: np.ndarray, p1_m: float, px_m: float, p2_m: float, p1x_m: float, px2_m: float,
    p_ov: float, p_bt: float, p_ov_cons: float, xg_h: float, xg_a: float,
    fav_thr: float = 0.46, gap_thr: float = 0.14,
) -> tuple[int, int]:
    xi, yi = np.indices(mat_h.shape)
    if p1_m >= p2_m and p1_m >= fav_thr and (p1_m - p2_m) >= gap_thr:
        win_mask = (xi > yi); is_draw = False
    elif p2_m > p1_m and p2_m >= fav_thr and (p2_m - p1_m) >= gap_thr:
        win_mask = (yi > xi); is_draw = False
    else:
        win_mask = (xi == yi); is_draw = True

    dir_mask = (xi >= yi) if (p1x_m >= px2_m) else (yi >= xi)
    want_over = (p_ov >= 0.50)
    tot_mask = ((xi + yi) >= 3) if want_over else ((xi + yi) <= 2)
    want_btts = True if (is_draw and want_over) else (p_bt >= 0.50)
    bt_mask = ((xi >= 1) & (yi >= 1)) if want_btts else ((xi == 0) | (yi == 0))

    extra_mask = np.ones_like(mat_h, dtype=bool)
    if want_over and p_ov_cons >= 0.66:
        extra_mask &= ((xi + yi) >= 5)
    elif want_over and p_ov_cons >= 0.58:
        extra_mask &= ((xi + yi) >= 4)
    if (not is_draw) and max(p1_m, p2_m) >= 0.50 and abs(xg_h - xg_a) >= 0.65:
        extra_mask &= (np.abs(xi - yi) >= 2)

    for mask in [
        win_mask & dir_mask & tot_mask & bt_mask & extra_mask,
        win_mask & dir_mask & tot_mask & bt_mask,
        win_mask & dir_mask & tot_mask,
        win_mask & dir_mask,
        dir_mask,
    ]:
        if np.any(mask):
            bh, ba = np.unravel_index(int(np.argmax(np.where(mask, mat_h, -1.0))), mat_h.shape)
            return int(bh), int(ba)
    return 1, 1


def fit_predict_totals_fold(clean_df: pd.DataFrame, X57: np.ndarray, X75: np.ndarray, fs: int, fe: int, y_ov: np.ndarray) -> Dict[str, np.ndarray]:
    ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
    w12 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=1.2)
    w20 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=2.0)
    w35 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=3.5)

    m1 = HistGradientBoostingClassifier(max_iter=160, max_depth=2, min_samples_leaf=50, learning_rate=0.025, l2_regularization=20.0, random_state=42).fit(X57[:fs], y_ov[:fs], sample_weight=w12)
    m2 = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=45, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X57[:fs], y_ov[:fs], sample_weight=w35)
    m3 = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X75[:fs], y_ov[:fs], sample_weight=w20)
    m4 = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X75[:fs], y_ov[:fs], sample_weight=w12)

    return {
        "HistGB-X57-hl1.2": m1.predict_proba(X57[fs:fe])[:, 1],
        "LGBBin-X57-hl3.5": m2.predict_proba(X57[fs:fe])[:, 1],
        "RF-X75-hl2.0": m3.predict_proba(X75[fs:fe])[:, 1],
        "XGBBin-X75-hl1.2": m4.predict_proba(X75[fs:fe])[:, 1],
    }


def fit_predict_btts_fold(clean_df: pd.DataFrame, X57: np.ndarray, X75: np.ndarray, fs: int, fe: int, y_h: np.ndarray, y_a: np.ndarray) -> Dict[str, np.ndarray]:
    ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
    w12 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=1.2)
    w30 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=3.0)
    w45 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=4.5)
    y_h1, y_a1 = (y_h >= 1).astype(int), (y_a >= 1).astype(int)

    ch = CatBoostClassifier(iterations=220, depth=2, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=42, verbose=0, thread_count=4).fit(X57[:fs], y_h1[:fs], sample_weight=w30)
    ca = CatBoostClassifier(iterations=220, depth=2, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=43, verbose=0, thread_count=4).fit(X57[:fs], y_a1[:fs], sample_weight=w30)

    eh = ExtraTreesClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(X75[:fs], y_h1[:fs], sample_weight=w12)
    ea = ExtraTreesClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(X75[:fs], y_a1[:fs], sample_weight=w12)

    rh = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(X57[:fs], y_h1[:fs], sample_weight=w12)
    ra = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(X57[:fs], y_a1[:fs], sample_weight=w12)

    xh = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X57[:fs], y_h1[:fs], sample_weight=w45)
    xa = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X57[:fs], y_a1[:fs], sample_weight=w45)

    return {
        "CatFact-X57-hl3.0": ch.predict_proba(X57[fs:fe])[:, 1] * ca.predict_proba(X57[fs:fe])[:, 1],
        "ETFact-X75-hl1.2": eh.predict_proba(X75[fs:fe])[:, 1] * ea.predict_proba(X75[fs:fe])[:, 1],
        "RFFact-X57-hl1.2": rh.predict_proba(X57[fs:fe])[:, 1] * ra.predict_proba(X57[fs:fe])[:, 1],
        "XGBFact-X57-hl4.5": xh.predict_proba(X57[fs:fe])[:, 1] * xa.predict_proba(X57[fs:fe])[:, 1],
    }


def fit_dc_anchor_fold(clean_df: pd.DataFrame, fs: int, fe: int, refit_step: int = 60):
    dc_lh, dc_la = np.zeros(fe - fs), np.zeros(fe - fs)
    rho_last = -0.06
    for step_s in range(fs, fe, refit_step):
        step_e = min(fe, step_s + refit_step)
        tr_sl = clean_df.iloc[:step_s]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr_sl["HomeTeam"].values, tr_sl["AwayTeam"].values,
            tr_sl["FT_HomeScore"].values, tr_sl["FT_AwayScore"].values, tr_sl["Date_Clean"],
        )
        rho_last = float(dc.rho_)
        for ki, idx in enumerate(range(step_s, step_e)):
            dc_lh[step_s - fs + ki], dc_la[step_s - fs + ki] = dc.predict_rates(
                str(clean_df.iloc[idx]["HomeTeam"]), str(clean_df.iloc[idx]["AwayTeam"])
            )
    dcp = lambdas_to_probs(dc_lh, dc_la, rho=rho_last)
    return dc_lh, dc_la, dcp["p_1x"], dcp["p_x2"], dcp["p_over25"], rho_last


def score_dual(ev_t, ev_b, early_mask, tot_flag: str, bt_flag: str, use_early_gate: bool = True):
    pnls, wins, bets = [], 0, 0
    for i in range(len(ev_t)):
        mp = 0.0
        blk = use_early_gate and bool(early_mask[i])
        if ev_t[i][tot_flag] and not blk:
            bets += 1; wins += int(ev_t[i]["result"] == "WON"); mp += float(ev_t[i]["pnl"])
        if ev_b[i][bt_flag] and not blk:
            bets += 1; wins += int(ev_b[i]["result"] == "WON"); mp += float(ev_b[i]["pnl"])
        pnls.append(mp)
    cum = np.cumsum(pnls)
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = cum - pk
    max_dd = float(np.max(-dd)) if len(dd) else 0.0
    net = round(float(cum[-1]), 2) if len(cum) else 0.0
    return {
        "bets": bets, "wins": wins,
        "strike_rate": round(wins / bets * 100.0, 2) if bets else 0.0,
        "net_profit": net, "roi": round(net / bets * 100.0, 2) if bets else 0.0,
        "max_drawdown": round(max_dd, 2),
        "eq_curve": [round(float(x), 2) for x in cum],
        "dd_curve": [round(float(x), 2) for x in dd],
    }


def _stream_dict(ps, ws):
    nb = len(ps); net = round(float(sum(ps)), 2)
    c = np.cumsum(ps) if nb else np.array([0.0])
    dd = float(np.max(np.maximum.accumulate(np.insert(c, 0, 0.0))[1:] - c)) if nb else 0.0
    return {
        "bets": nb, "wins": ws,
        "strike_rate": round(100.0 * ws / nb, 2) if nb else 0.0,
        "net_profit": net,
        "roi": round(100.0 * net / nb, 2) if nb else 0.0,
        "max_drawdown": round(dd, 2),
    }


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J2 LEAGUE — DUAL-SPECIALIST CHAMPION v1 (K4_Tot_J2 Opt B + K4_BTTS_J2 Opt B | MW 1-4 Gate)")
    print("=" * 124)

    clean_df = load_or_build_j2_clean(force_rebuild=False)
    _, X57, X75 = build_j2_feature_matrices(clean_df)
    early_all = compute_j2_early_season_mask(clean_df, min_games=4)

    # Pre-match Cross-Market Structural DC for ultra-sharp Display/Matrix Calibration (ZERO target-market odds!)
    p_bt_sdc_all, _, _, _ = solve_structural_btts_from_1x2_ou25(clean_df, rho=-0.06)
    p_ov_sdc_all, _, _, _ = solve_structural_totals_from_1x2_btts(clean_df, rho=-0.06)

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    test_df = clean_df.iloc[test_start:].copy().reset_index(drop=True)
    early_val = early_all[n - 1200 : test_start]
    early_te = early_all[test_start:]

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_val_ov, y_val_bt = y_ov[n - 1200 : test_start], y_bt[n - 1200 : test_start]
    y_te_ov, y_te_bt = y_ov[test_start:], y_bt[test_start:]

    # ---- 1. 3-FOLD 900-VAL TEMPERATURE CALIBRATION ----
    val_tot_raw = {m: [] for m in TOT_MODELS}
    val_bt_raw = {m: [] for m in BT_MODELS}
    for fs, fe in val_folds:
        vt = fit_predict_totals_fold(clean_df, X57, X75, fs, fe, y_ov)
        vb = fit_predict_btts_fold(clean_df, X57, X75, fs, fe, y_h, y_a)
        for m in TOT_MODELS: val_tot_raw[m].append(vt[m])
        for m in BT_MODELS: val_bt_raw[m].append(vb[m])

    val_tot_cal, temps_tot = {}, {}
    for m in TOT_MODELS:
        pr = np.concatenate(val_tot_raw[m])
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_ov), 0.70, 1.45))
        temps_tot[m] = t_opt
        val_tot_cal[m] = {"p_over25": apply_temperature_scaler(pr, t_opt)}

    val_bt_cal, temps_bt = {}, {}
    for m in BT_MODELS:
        pr = np.concatenate(val_bt_raw[m])
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.70, 1.45))
        temps_bt[m] = t_opt
        val_bt_cal[m] = {"p_btts_yes": apply_temperature_scaler(pr, t_opt)}

    # Calibrate Display StructDC strictly on 900-Val
    t_ov_disp = float(np.clip(fit_temperature_scaler(p_ov_sdc_all[n - 1200 : test_start], y_val_ov), 0.70, 1.45))
    t_bt_disp = float(np.clip(fit_temperature_scaler(p_bt_sdc_all[n - 1200 : test_start], y_val_bt), 0.70, 1.45))

    # ---- 2. SINGLE BLIND 300-MATCH HOLDOUT EVALUATION ----
    te_dc_lh, te_dc_la, te_dc_1x, te_dc_x2, te_dc_ov, final_rho = fit_dc_anchor_fold(clean_df, test_start, n, refit_step=30)
    te_tot_raw = fit_predict_totals_fold(clean_df, X57, X75, test_start, n, y_ov)
    te_bt_raw = fit_predict_btts_fold(clean_df, X57, X75, test_start, n, y_h, y_a)

    te_tot_cal = {m: {"p_over25": apply_temperature_scaler(te_tot_raw[m], temps_tot[m])} for m in TOT_MODELS}
    te_bt_cal = {m: {"p_btts_yes": apply_temperature_scaler(te_bt_raw[m], temps_bt[m])} for m in BT_MODELS}

    # Display probabilities (Cross-Market StructDC calibrated strictly on 900-Val)
    p_ov_te = apply_temperature_scaler(p_ov_sdc_all[test_start:], t_ov_disp)
    p_bt_te = apply_temperature_scaler(p_bt_sdc_all[test_start:], t_bt_disp)

    tot_panel = make_panel_config("K4_Tot_J2", TOT_MODELS)
    bt_panel = make_panel_config("K4_BTTS_J2", BT_MODELS)
    val_tot_ev = evaluate_panel_across_slate(val_df, tot_panel, val_tot_cal, active_markets=("totals",))["per_market_evals"]["totals"]
    te_tot_ev = evaluate_panel_across_slate(test_df, tot_panel, te_tot_cal, active_markets=("totals",))["per_market_evals"]["totals"]
    val_bt_ev = evaluate_panel_across_slate(val_df, bt_panel, val_bt_cal, active_markets=("btts",))["per_market_evals"]["btts"]
    te_bt_ev = evaluate_panel_across_slate(test_df, bt_panel, te_bt_cal, active_markets=("btts",))["per_market_evals"]["btts"]

    # 3D Market Shocks with Consensus Tempo Shock (J2 baseline = 0.465)
    te_shocks = compute_3d_market_shocks(test_df, te_dc_1x, te_dc_x2, te_dc_ov, p_bt_te)
    for i in range(len(test_df)):
        r_i = test_df.iloc[i]
        oo_i, ou_i = safe_float(r_i.get("OU25_Over")), safe_float(r_i.get("OU25_Under"))
        by_i, bn_i = safe_float(r_i.get("BTTS_Yes")), safe_float(r_i.get("BTTS_No"))
        if math.isfinite(oo_i) and math.isfinite(ou_i) and oo_i > 1.01 and ou_i > 1.01:
            mkt_ov_i = float(devig_power_odds([oo_i, ou_i])[0])
            cons_ov_i = 0.5 * (mkt_ov_i + float(p_ov_te[i]))
            te_shocks[i]["tempo_shock"] = round(float(np.clip((cons_ov_i - J2_BASE_OV25) / 0.12 * 10.0, -10.0, 10.0)), 1)
            if te_shocks[i]["shock_alert"] in ("Normal", "High-Scoring Alert", "Low-Scoring Alert"):
                te_shocks[i]["shock_alert"] = "High-Scoring Alert" if te_shocks[i]["tempo_shock"] >= 5.0 else ("Low-Scoring Alert" if te_shocks[i]["tempo_shock"] <= -5.0 else "Normal")
        if math.isfinite(by_i) and math.isfinite(bn_i) and by_i > 1.01 and bn_i > 1.01:
            mkt_bt_i = float(devig_power_odds([by_i, bn_i])[0])
            te_shocks[i]["btts_shock"] = round(float(np.clip((float(p_bt_te[i]) - mkt_bt_i) / 0.12 * 10.0, -10.0, 10.0)), 1)

    # Score Active Strategy (Totals Opt B + BTTS Opt B, both with Early-Season MW 1-4 Gate)
    val_active = score_dual(val_tot_ev, val_bt_ev, early_val, "in_opt_b", "in_opt_b", use_early_gate=True)
    te_active = score_dual(te_tot_ev, te_bt_ev, early_te, "in_opt_b", "in_opt_b", use_early_gate=True)
    te_opt_a = score_dual(te_tot_ev, te_bt_ev, early_te, "in_opt_a", "in_opt_a", use_early_gate=True)
    te_opt_b_nogate = score_dual(te_tot_ev, te_bt_ev, early_te, "in_opt_b", "in_opt_b", use_early_gate=False)
    te_opt_c = score_dual(te_tot_ev, te_bt_ev, early_te, "in_opt_c", "in_opt_c", use_early_gate=True)

    # Individual streams on Holdout
    t_pnls = [float(te_tot_ev[i]["pnl"]) for i in range(len(test_df)) if te_tot_ev[i]["in_opt_b"] and not early_te[i]]
    t_wins = sum(int(te_tot_ev[i]["result"] == "WON") for i in range(len(test_df)) if te_tot_ev[i]["in_opt_b"] and not early_te[i])
    b_pnls = [float(te_bt_ev[i]["pnl"]) for i in range(len(test_df)) if te_bt_ev[i]["in_opt_b"] and not early_te[i]]
    b_wins = sum(int(te_bt_ev[i]["result"] == "WON") for i in range(len(test_df)) if te_bt_ev[i]["in_opt_b"] and not early_te[i])
    st_tot = _stream_dict(t_pnls, t_wins)
    st_bt = _stream_dict(b_pnls, b_wins)

    tot_1200_b = val_active["bets"] + te_active["bets"]
    tot_1200_p = round(val_active["net_profit"] + te_active["net_profit"], 2)
    tot_1200_r = round(100.0 * tot_1200_p / tot_1200_b, 2) if tot_1200_b else 0.0

    print("\n  🏆 JAPAN J2 LEAGUE — DUAL-SPECIALIST CHAMPION v1 SCORECARD:")
    print(f"     900-Match Validation (Active Dual) : {val_active['bets']:>3}b {val_active['strike_rate']:5.1f}% SR | {val_active['net_profit']:>+7.2f}u ({val_active['roi']:>+6.2f}% ROI) | Max DD {val_active['max_drawdown']:5.2f}u")
    print(f"     300-Match Blind Test (Active Dual) : {te_active['bets']:>3}b {te_active['strike_rate']:5.1f}% SR | {te_active['net_profit']:>+7.2f}u ({te_active['roi']:>+6.2f}% ROI) | Max DD {te_active['max_drawdown']:5.2f}u")
    print(f"     Combined 1,200 OOS Matches         : {tot_1200_b:>3}b | {tot_1200_p:>+7.2f}u ({tot_1200_r:>+6.2f}% ROI)")
    print(f"     Holdout Stream 1 — Totals (Opt B)  : {st_tot['bets']:>3}b {st_tot['strike_rate']:5.1f}% SR | {st_tot['net_profit']:>+7.2f}u ({st_tot['roi']:>+6.2f}% ROI) | DD {st_tot['max_drawdown']:5.2f}u")
    print(f"     Holdout Stream 2 — BTTS   (Opt B)  : {st_bt['bets']:>3}b {st_bt['strike_rate']:5.1f}% SR | {st_bt['net_profit']:>+7.2f}u ({st_bt['roi']:>+6.2f}% ROI) | DD {st_bt['max_drawdown']:5.2f}u")
    print(f"     Holdout Opt A (4/4 Strictest)      : {te_opt_a['bets']:>3}b {te_opt_a['strike_rate']:5.1f}% SR | {te_opt_a['net_profit']:>+7.2f}u ({te_opt_a['roi']:>+6.2f}% ROI) | DD {te_opt_a['max_drawdown']:5.2f}u")

    # ---- 3. LAW 11 CALIBRATION & TOP-20 TAIL AUDIT ON BLIND TEST 300 ----
    mkt_ov, mkt_bt = [], []
    for _, r in test_df.iterrows():
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([oo, ou])[0] if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    cal_rows, cal_summary = [], {}
    for lbl, ya, pm, pk in [
        ("Totals Over 2.5 (StructDC 1X2+BTTS)", y_te_ov, p_ov_te, mkt_ov),
        ("BTTS Yes/No (StructDC 1X2+OU2.5)", y_te_bt, p_bt_te, mkt_bt),
    ]:
        mk = np.isfinite(pk)
        bm, bk = float(brier_score_loss(ya[mk], pm[mk])), float(brier_score_loss(ya[mk], pk[mk]))
        lm, lk = float(log_loss(ya[mk], np.clip(pm[mk], 1e-4, 1 - 1e-4))), float(log_loss(ya[mk], np.clip(pk[mk], 1e-4, 1 - 1e-4)))
        beats = (bm < bk) and (lm < lk)
        i_y = np.argsort(pm[mk])[::-1][:20]; i_n = np.argsort(pm[mk])[:20]
        im_y = np.argsort(pk[mk])[::-1][:20]; im_n = np.argsort(pk[mk])[:20]
        t20_y, t20_n = 100 * ya[mk][i_y].mean(), 100 * (1 - ya[mk][i_n]).mean()
        m20_y, m20_n = 100 * ya[mk][im_y].mean(), 100 * (1 - ya[mk][im_n]).mean()
        print(f"  📊 Law 11 Test 300 {lbl:<35}: Brier {bm:.4f} vs {bk:.4f} ({(bm-bk)*10000:+.1f} bps) | LL {lm:.4f} vs {lk:.4f} -> {'✅ PASS' if beats else '❌ NO'} | Top20 Y={t20_y:.1f}% (Mkt {m20_y:.1f}%) N={t20_n:.1f}% (Mkt {m20_n:.1f}%)")
        cal_rows.append([lbl, int(mk.sum()), f"{bm:.4f}", f"{bk:.4f}", f"{(bm-bk)*10000:+.1f}", f"{lm:.4f}", f"{lk:.4f}", "PASS (Beats Market)" if beats else "NO (Market Sharper)"])
        cal_summary[lbl] = {
            "n": int(mk.sum()), "brier_mod": round(bm, 5), "brier_mkt": round(bk, 5),
            "diff_bps": round((bm - bk) * 10000.0, 1), "ll_mod": round(lm, 5), "ll_mkt": round(lk, 5),
            "beats": bool(beats), "top20_yes": round(t20_y, 1), "top20_no": round(t20_n, 1),
            "mkt_top20_yes": round(m20_y, 1), "mkt_top20_no": round(m20_n, 1),
        }

    # ---- 4. BUILD CANONICAL 31-COLUMN WORKBOOK, VISUALIZER, CSV & JSON ----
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
            tot_mu = float(np.clip(invert_poisson_over25(p_ov_cons_i), 1.50, 4.60))
            def _1x2_loss(x_arr):
                lh_c = float(np.clip(x_arr[0], 0.20, tot_mu - 0.20)); la_c = tot_mu - lh_c
                m_c = build_dixon_coles_matrix(lh_c, la_c, rho=final_rho, max_goals=9)
                ph_c, pd_c, pa_c, _, _ = extract_1x2_from_matrix(m_c)
                return (ph_c - p1_m) ** 2 + (pa_c - p2_m) ** 2 + 0.5 * (pd_c - px_m) ** 2
            opt_r = minimize(_1x2_loss, [tot_mu * (p1_m + 0.5 * px_m)], method="Nelder-Mead", options={"maxiter": 60})
            xg_h_i = float(np.clip(opt_r.x[0], 0.20, tot_mu - 0.20)); xg_a_i = float(tot_mu - xg_h_i)
        else:
            p1_m, px_m, p2_m = 0.41, 0.27, 0.32
            xg_h_i, xg_a_i = float(te_dc_lh[i]), float(te_dc_la[i])

        mat_h, _, _ = harmonize_scoreline_matrix(xg_h_i, xg_a_i, target_over_25=float(p_ov_te[i]), target_btts_yes=float(p_bt_te[i]), max_goals=9, dixon_coles_rho=final_rho)
        _, _, _, p1x_m, px2_m = extract_1x2_from_matrix(mat_h)

        bh, ba = project_scoreline_hierarchical_map(mat_h, p1_m, px_m, p2_m, p1x_m, px2_m, float(p_ov_te[i]), float(p_bt_te[i]), p_ov_cons_i, xg_h_i, xg_a_i, fav_thr=0.46, gap_thr=0.14)
        mls = f"{bh}-{ba}"
        unique_scores.add(mls)
        if (p1x_m > px2_m and bh < ba) or (px2_m > p1x_m and ba < bh): contradictions += 1
        if (bh > ba and hg < ag) or (bh < ba and hg > ag): flips += 1
        if bh == hg and ba == ag: exact_hits += 1
        if np.sign(bh - ba) == np.sign(hg - ag): dir_hits += 1

        te_ev, bt_ev, sh_i = te_tot_ev[i], te_bt_ev[i], te_shocks[i]
        blk = bool(early_te[i])
        tot_exec = te_ev["in_opt_b"] and (not blk)
        bt_exec = bt_ev["in_opt_b"] and (not blk)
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
            "opt_a_bet": te_ev["pick_tagged"] if tot_exec else ("PASS (MW 1-4 Gate)" if (te_ev["in_opt_b"] and blk) else "PASS"),
            "opt_a_res": te_ev["result"] if tot_exec else "PASS", "opt_a_pnl": tot_pnl,
            "opt_b_bet": bt_ev["pick_tagged"] if bt_exec else ("PASS (MW 1-4 Gate)" if (bt_ev["in_opt_b"] and blk) else "PASS"),
            "opt_b_res": bt_ev["result"] if bt_exec else "PASS", "opt_b_pnl": bt_pnl,
            "opt_c_bet": "PASS (DC Gated)", "opt_c_res": "PASS", "opt_c_pnl": None,
            "active_match_pnl": (tot_pnl or 0.0) + (bt_pnl or 0.0), "most_likely_score_override": mls,
        })

    print(f"  ✅ Sheet 1 Audit: Unique MLS={len(unique_scores)} | DC-vs-MLS={contradictions}/300 | Flips={flips}/300 ({flips/3:.1f}%) | Exact={exact_hits}/300 ({exact_hits/3:.1f}%) | 1X2 Dir={dir_hits}/300 ({dir_hits/3:.1f}%)")

    summary_rows = [
        ["Stream 1 — Totals (Over/Under 2.5) | K4_Tot_J2 (Opt B 3+/4 + MW 1-4 Gate)", st_tot["bets"], st_tot["wins"], f"{st_tot['strike_rate']:.2f}%", f"{st_tot['bets']:.1f}u", f"{st_tot['net_profit']:+.2f}u", f"{st_tot['roi']:+.2f}%", f"{st_tot['max_drawdown']:.2f}u"],
        ["Stream 2 — BTTS (Yes/No) | K4_BTTS_J2 Factorized (Opt B 3+/4 + MW 1-4 Gate)", st_bt["bets"], st_bt["wins"], f"{st_bt['strike_rate']:.2f}%", f"{st_bt['bets']:.1f}u", f"{st_bt['net_profit']:+.2f}u", f"{st_bt['roi']:+.2f}%", f"{st_bt['max_drawdown']:.2f}u"],
        ["Stream 3 — Double Chance | GATED OFF (Thin Volume / Low Edge)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        ["ACTIVE STRATEGY TOTAL (J2 LEAGUE CHAMPION v1 | Flat 1.0u)", te_active["bets"], te_active["wins"], f"{te_active['strike_rate']:.2f}%", f"{te_active['bets']:.1f}u", f"{te_active['net_profit']:+.2f}u", f"{te_active['roi']:+.2f}%", f"{te_active['max_drawdown']:.2f}u"],
    ]
    consensus_rows = [
        ["Active Dual: Totals Opt B + BTTS Opt B (+MW 1-4 Gate) [ACTIVE]", te_active["bets"], te_active["wins"], f"{te_active['strike_rate']:.2f}%", f"{te_active['bets']:.1f}u", f"{te_active['net_profit']:+.2f}u", f"{te_active['roi']:+.2f}%", f"{te_active['max_drawdown']:.2f}u"],
        ["Option A Only — Strictest (4/4 Tot + 4/4 BTTS + MW 1-4 Gate)", te_opt_a["bets"], te_opt_a["wins"], f"{te_opt_a['strike_rate']:.2f}%", f"{te_opt_a['bets']:.1f}u", f"{te_opt_a['net_profit']:+.2f}u", f"{te_opt_a['roi']:+.2f}%", f"{te_opt_a['max_drawdown']:.2f}u"],
        ["Option B (No MW 1-4 Gate) — Unfiltered Baseline", te_opt_b_nogate["bets"], te_opt_b_nogate["wins"], f"{te_opt_b_nogate['strike_rate']:.2f}%", f"{te_opt_b_nogate['bets']:.1f}u", f"{te_opt_b_nogate['net_profit']:+.2f}u", f"{te_opt_b_nogate['roi']:+.2f}%", f"{te_opt_b_nogate['max_drawdown']:.2f}u"],
        ["Option C Only — Broadest (2+/4 Tot + 2+/4 BTTS + MW 1-4 Gate)", te_opt_c["bets"], te_opt_c["wins"], f"{te_opt_c['strike_rate']:.2f}%", f"{te_opt_c['bets']:.1f}u", f"{te_opt_c['net_profit']:+.2f}u", f"{te_opt_c['roi']:+.2f}%", f"{te_opt_c['max_drawdown']:.2f}u"],
    ]

    subtitle = "Japan J2 League Champion v1: K4_Tot_J2 Totals (Opt B 3+/4) + K4_BTTS_J2 Factorized BTTS (Opt B 3+/4) | MW 1-4 Gate | Flat 1.0u, Odds >= 1.50"
    wb_path = REPORTS_DIR / "j2_league_season_audit_300_matches.xlsx"
    build_canonical_audit_workbook(
        records=records, output_path=wb_path, league_display="Japan J2 League — Dual-Specialist Champion v1 (Totals + Factorized BTTS)",
        summary_rows=summary_rows, calibration_rows=cal_rows, dixon_coles_rho=final_rho,
        sheet1_headers=PLAIN_ENGLISH_HEADERS, subtitle=subtitle, consensus_rows=consensus_rows,
        include_btts_no=True, include_market_shock=True,
    )

    labels_vis = [f"M{i+1}: {records[i]['date']} {records[i]['home']} v {records[i]['away']}" for i in range(len(records))]
    build_interactive_visualizer_html(
        title="Japan J2 League — Dual-Specialist Champion v1 (300-Match Audit)",
        subtitle=subtitle,
        badge_text=f"CHAMPION v1: {te_active['net_profit']:+.2f}u ({te_active['roi']:+.2f}% ROI) | SR {te_active['strike_rate']:.1f}% | DD {te_active['max_drawdown']:.2f}u",
        kpi_cards=[
            {"title": "Active Dual Net Profit", "value": f"{te_active['net_profit']:+.2f}u", "sub": f"{te_active['bets']} bets | {te_active['strike_rate']:.1f}% Win Rate", "color": "#10b981" if te_active["net_profit"] >= 0 else "#ef4444"},
            {"title": "Active Dual ROI", "value": f"{te_active['roi']:+.2f}%", "sub": f"Worst Dip (Max DD): {te_active['max_drawdown']:.2f}u", "color": "#38bdf8"},
            {"title": "Totals Stream (Opt B)", "value": f"{st_tot['net_profit']:+.2f}u ({st_tot['roi']:+.1f}%)", "sub": f"{st_tot['bets']}b | {st_tot['strike_rate']:.1f}% SR | DD {st_tot['max_drawdown']:.1f}u", "color": "#f59e0b"},
            {"title": "BTTS Stream (Opt B)", "value": f"{st_bt['net_profit']:+.2f}u ({st_bt['roi']:+.1f}%)", "sub": f"{st_bt['bets']}b | {st_bt['strike_rate']:.1f}% SR | DD {st_bt['max_drawdown']:.1f}u", "color": "#a855f7"},
        ],
        equity_datasets=[
            {"label": f"Active Dual — Totals Opt B + BTTS Opt B ({te_active['net_profit']:+.2f}u)", "data": te_active["eq_curve"], "borderColor": "#10b981", "backgroundColor": "rgba(16,185,129,0.12)", "borderWidth": 2.8, "tension": 0.15, "fill": True},
            {"label": f"Option A Only — Strictest 4/4 ({te_opt_a['net_profit']:+.2f}u)", "data": te_opt_a["eq_curve"], "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.08)", "borderWidth": 2.0, "tension": 0.15, "fill": False},
            {"label": f"Option B Unfiltered ({te_opt_b_nogate['net_profit']:+.2f}u)", "data": te_opt_b_nogate["eq_curve"], "borderColor": "#a855f7", "backgroundColor": "rgba(168,85,247,0.08)", "borderWidth": 1.8, "tension": 0.15, "fill": False},
            {"label": f"Option C Broadest ({te_opt_c['net_profit']:+.2f}u)", "data": te_opt_c["eq_curve"], "borderColor": "#38bdf8", "backgroundColor": "rgba(56,189,248,0.08)", "borderWidth": 1.8, "tension": 0.15, "fill": False},
        ],
        drawdown_datasets=[
            {"label": "Active Strategy Drawdown", "data": te_active["dd_curve"], "borderColor": "#ef4444", "backgroundColor": "rgba(239,68,68,0.14)", "borderWidth": 2.0, "fill": True},
            {"label": "Option A Drawdown", "data": te_opt_a["dd_curve"], "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.08)", "borderWidth": 1.5, "fill": False},
        ],
        table_rows=[
            {"stream": "Totals (Over/Under 2.5)", "engine": "K4_Tot_J2 (Opt B 3+/4 + MW 1-4 Gate)", "bets": st_tot["bets"], "wins": st_tot["wins"], "sr": f"{st_tot['strike_rate']:.2f}%", "staked": f"{st_tot['bets']:.1f}u", "pnl": f"{st_tot['net_profit']:+.2f}u", "roi": f"{st_tot['roi']:+.2f}%", "dd": f"{st_tot['max_drawdown']:.2f}u", "color": "#f59e0b", "pnl_color": "#10b981" if st_tot["net_profit"] >= 0 else "#ef4444"},
            {"stream": "BTTS (Yes/No)", "engine": "K4_BTTS_J2 Factorized (Opt B 3+/4 + MW 1-4)", "bets": st_bt["bets"], "wins": st_bt["wins"], "sr": f"{st_bt['strike_rate']:.2f}%", "staked": f"{st_bt['bets']:.1f}u", "pnl": f"{st_bt['net_profit']:+.2f}u", "roi": f"{st_bt['roi']:+.2f}%", "dd": f"{st_bt['max_drawdown']:.2f}u", "color": "#a855f7", "pnl_color": "#10b981" if st_bt["net_profit"] >= 0 else "#ef4444"},
            {"stream": "ACTIVE DUAL TOTAL", "engine": "Japan J2 Champion v1 | Flat 1.0u", "bets": te_active["bets"], "wins": te_active["wins"], "sr": f"{te_active['strike_rate']:.2f}%", "staked": f"{te_active['bets']:.1f}u", "pnl": f"{te_active['net_profit']:+.2f}u", "roi": f"{te_active['roi']:+.2f}%", "dd": f"{te_active['max_drawdown']:.2f}u", "color": "#10b981", "weight": "bold", "pnl_color": "#10b981" if te_active["net_profit"] >= 0 else "#ef4444"},
        ],
        labels=labels_vis,
        policy_text=f"Flat 1.0u | Odds >= 1.50 | {subtitle}",
        output_path=REPORTS_DIR / "j2_league_interactive_equity_visualizer.html",
    )
    pd.DataFrame(active_tickets).to_csv(REPORTS_DIR / "j2_league_actionable_bets.csv", index=False)

    summary_json = {
        "league": "Japan J2 League",
        "version": "Dual-Specialist Champion v1 (Totals + Factorized BTTS, Single-SSOT)",
        "totals_panel": {"models": TOT_MODELS, "tier": "Opt B (3+/4 + MW 1-4 Gate)"},
        "btts_panel": {"models": BT_MODELS, "tier": "Opt B (3+/4 + MW 1-4 Gate)"},
        "display_calibration": {"totals": "Pure StructDC(1X2+BTTS)", "btts": "Pure StructDC(1X2+OU2.5)"},
        "map_thresholds": {"fav_thr": 0.46, "gap_thr": 0.14},
        "val_900": {k: v for k, v in val_active.items() if k not in ("eq_curve", "dd_curve")},
        "test_300": {k: v for k, v in te_active.items() if k not in ("eq_curve", "dd_curve")},
        "test_300_totals": st_tot,
        "test_300_btts": st_bt,
        "test_300_opt_a": {k: v for k, v in te_opt_a.items() if k not in ("eq_curve", "dd_curve")},
        "combined_1200_oos": {"bets": tot_1200_b, "net_profit": tot_1200_p, "roi": tot_1200_r},
        "calibration_test_300": cal_summary,
        "mls_audit": {"unique_scores": len(unique_scores), "dc_contradictions": contradictions, "flips": flips, "exact_hits": exact_hits, "dir_hits": dir_hits},
    }
    (REPORTS_DIR / "j2_league_champion_v1_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"  ✅ Saved {wb_path.name}, visualizer, actionable CSV & JSON in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
