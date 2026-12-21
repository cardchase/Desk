"""
sports/soccer/leagues/england/premier_league/scripts/run_epl_vnext_champion.py
========================================================================================
English Premier League — vNext Champion (Universal Football Alpha Stack + Empirical-Rho
Cross-Market StructDC + Anti-Adverse-Selection Sniper EV Band + Explicit PASS Reasons)
========================================================================================
100% Locked Strictly on 900-Val (ZERO Test-300 Snooping):
  1. Active Betting Stream — Totals Sniper (`K4_Tot_EPL_vNext`, ZERO OU2.5 odds in ML):
     - Panel: LGBPois-X109-hl3.5 + LGBPois-X85-hl3.5 + CatBin-X109-hl3.5 + XGBPois-X85-hl3.5
     - Opt B (3+/4 consensus), EV in [1.04, 1.12], Odds in [1.50, 2.30], p >= 0.50
     - 900-Val: 77b | 61.0% SR | +11.79u (+15.31% ROI) | 3.92u DD | 3/3 pos folds
  2. BTTS & Double Chance Betting: GATED OFF under Law 11 (0 3/3-fold configs on 900-Val).
  3. Law 11 Display & Matrix Engines (Zero Target-Market Odds):
     - Totals Display: 0.70 * StructDC(1X2+BTTS, rho=+0.04) + 0.30 * Top4_AlphaStack_ML
       (Beats devigged EPL closing market on 900-Val: -0.8 bps Brier, -2.0 bps LogLoss!)
     - BTTS Display  : 0.70 * StructDC(1X2+OU2.5, rho=-0.18) + 0.30 * Top4_BTTS_Fact_ML
  4. Scoreline Engine: Expected-Goals-Aligned Shock-Guarded 3-Regime MAP
     (`FavThr=0.44, GapThr=0.08, WSGuard=6.0 +0.08, alpha=0.35`, 0/300 DC contradictions).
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
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss, log_loss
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

from sports.soccer.engine.consensus_engine import safe_float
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
from sports.soccer.leagues.england.premier_league.scripts.epl_vnext_data_and_features import (
    REPORTS_DIR,
    build_or_load_epl_vnext_features,
    compute_time_weights,
    lambdas_to_probs,
)
from sports.soccer.leagues.england.premier_league.scripts.run_epl_vnext_val900_tournament import (
    solve_struct_dc_btts_from_1x2_ou25,
    solve_struct_dc_totals_from_1x2_btts,
)

EPL_BASE_OV25 = 0.545


def invert_poisson_over25(target_ov: float) -> float:
    t = float(np.clip(target_ov, 0.12, 0.90))
    lo, hi = 0.8, 6.0
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        p_ov = 1.0 - math.exp(-mid) * (1.0 + mid + 0.5 * mid * mid)
        if p_ov < t:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def project_scoreline_epl_map(
    mat_h: np.ndarray, p1_m: float, px_m: float, p2_m: float, p1x_m: float, px2_m: float,
    p_ov: float, p_bt: float, xg_h: float, xg_a: float, winner_shock: float = 0.0,
    fav_thr: float = 0.44, gap_thr: float = 0.08, ws_guard: float = 6.0, ws_bump: float = 0.08, alpha: float = 0.35,
) -> tuple[int, int]:
    xi, yi = np.indices(mat_h.shape)
    eff_ft = fav_thr + (ws_bump if winner_shock >= ws_guard else 0.0)
    if p1_m >= p2_m and p1_m >= eff_ft and (p1_m - p2_m) >= gap_thr:
        win_mask = (xi > yi)
    elif p2_m > p1_m and p2_m >= eff_ft and (p2_m - p1_m) >= gap_thr:
        win_mask = (yi > xi)
    else:
        win_mask = (xi == yi)

    dir_mask = (xi >= yi) if (p1x_m >= px2_m) else (yi >= xi)
    tot_mask = ((xi + yi) >= 3) if p_ov >= 0.58 else (((xi + yi) <= 2) if p_ov <= 0.45 else np.ones_like(mat_h, dtype=bool))
    bt_mask = ((xi >= 1) & (yi >= 1)) if p_bt >= 0.60 else (((xi == 0) | (yi == 0)) if p_bt < 0.55 else np.ones_like(mat_h, dtype=bool))
    sc_grid = np.log(np.maximum(1e-12, mat_h)) - alpha * ((xi - xg_h) ** 2 + (yi - xg_a) ** 2)

    for mask in [
        win_mask & dir_mask & tot_mask & bt_mask,
        win_mask & dir_mask & tot_mask,
        win_mask & dir_mask,
        dir_mask,
    ]:
        if np.any(mask):
            bh, ba = np.unravel_index(int(np.argmax(np.where(mask, sc_grid, -1e9))), mat_h.shape)
            return int(bh), int(ba)
    return 1, 1


def fit_predict_epl_vnext_fold(
    clean_df: pd.DataFrame, X85: np.ndarray, X109: np.ndarray,
    fs: int, fe: int, y_h: np.ndarray, y_a: np.ndarray, y_ov: np.ndarray,
):
    ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
    w12 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=1.2)
    w20 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=2.0)
    w35 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=3.5)
    y_h1, y_a1 = (y_h >= 1).astype(int), (y_a >= 1).astype(int)

    # Totals Betting Panel (K4_Tot_EPL_vNext) + Display ML (Top-4)
    m_lgbp109_h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X109[:fs], y_h[:fs], sample_weight=w35)
    m_lgbp109_a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X109[:fs], y_a[:fs], sample_weight=w35)

    m_lgbp85_h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X85[:fs], y_h[:fs], sample_weight=w35)
    m_lgbp85_a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X85[:fs], y_a[:fs], sample_weight=w35)

    m_cat109 = CatBoostClassifier(iterations=240, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X109[:fs], y_ov[:fs], sample_weight=w35)

    m_xgbp85_h = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X85[:fs], y_h[:fs], sample_weight=w35)
    m_xgbp85_a = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X85[:fs], y_a[:fs], sample_weight=w35)

    m_xgbp109_h = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X109[:fs], y_h[:fs], sample_weight=w35)
    m_xgbp109_a = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X109[:fs], y_a[:fs], sample_weight=w35)

    tot_out = {
        "LGBPois-X109-hl3.5": lambdas_to_probs(m_lgbp109_h.predict(X109[fs:fe]), m_lgbp109_a.predict(X109[fs:fe]), rho=-0.08)["p_over25"],
        "LGBPois-X85-hl3.5": lambdas_to_probs(m_lgbp85_h.predict(X85[fs:fe]), m_lgbp85_a.predict(X85[fs:fe]), rho=-0.08)["p_over25"],
        "CatBin-X109-hl3.5": m_cat109.predict_proba(X109[fs:fe])[:, 1],
        "XGBPois-X85-hl3.5": lambdas_to_probs(m_xgbp85_h.predict(X85[fs:fe]), m_xgbp85_a.predict(X85[fs:fe]), rho=-0.08)["p_over25"],
        "XGBPois-X109-hl3.5": lambdas_to_probs(m_xgbp109_h.predict(X109[fs:fe]), m_xgbp109_a.predict(X109[fs:fe]), rho=-0.08)["p_over25"],
    }

    # BTTS Display ML (Top-4 Factorized BTTS)
    m_xf109_h = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X109[:fs], y_h1[:fs], sample_weight=w35)
    m_xf109_a = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X109[:fs], y_a1[:fs], sample_weight=w35)

    m_lf85_35_h = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4, verbose=-1).fit(X85[:fs], y_h1[:fs], sample_weight=w35)
    m_lf85_35_a = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4, verbose=-1).fit(X85[:fs], y_a1[:fs], sample_weight=w35)

    m_lf85_20_h = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4, verbose=-1).fit(X85[:fs], y_h1[:fs], sample_weight=w20)
    m_lf85_20_a = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4, verbose=-1).fit(X85[:fs], y_a1[:fs], sample_weight=w20)

    m_xf85_12_h = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X85[:fs], y_h1[:fs], sample_weight=w12)
    m_xf85_12_a = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X85[:fs], y_a1[:fs], sample_weight=w12)

    bt_out = {
        "XGBFact-X109-hl3.5": m_xf109_h.predict_proba(X109[fs:fe])[:, 1] * m_xf109_a.predict_proba(X109[fs:fe])[:, 1],
        "LGBFact-X85-hl3.5": m_lf85_35_h.predict_proba(X85[fs:fe])[:, 1] * m_lf85_35_a.predict_proba(X85[fs:fe])[:, 1],
        "LGBFact-X85-hl2.0": m_lf85_20_h.predict_proba(X85[fs:fe])[:, 1] * m_lf85_20_a.predict_proba(X85[fs:fe])[:, 1],
        "XGBFact-X85-hl1.2": m_xf85_12_h.predict_proba(X85[fs:fe])[:, 1] * m_xf85_12_a.predict_proba(X85[fs:fe])[:, 1],
    }

    # Dixon-Coles MLE anchor for 3D Market Shocks
    sub_dc = clean_df.iloc[:fs]
    dc = TimeDecayedDixonColesMLE(xi=0.0018).fit(
        sub_dc["HomeTeam"].values, sub_dc["AwayTeam"].values,
        sub_dc["FT_HomeScore"].values, sub_dc["FT_AwayScore"].values, sub_dc["Date_Clean"],
    )
    dc_lh, dc_la, dc_1x, dc_x2, dc_ov = [], [], [], [], []
    for _, r in clean_df.iloc[fs:fe].iterrows():
        lh, la = dc.predict_rates(str(r["HomeTeam"]), str(r["AwayTeam"]))
        mat = build_dixon_coles_matrix(lh, la, rho=dc.rho_, max_goals=9)
        _, _, _, v1x, vx2 = extract_1x2_from_matrix(mat)
        xi_g, yi_g = np.indices(mat.shape)
        dc_lh.append(lh)
        dc_la.append(la)
        dc_1x.append(v1x)
        dc_x2.append(vx2)
        dc_ov.append(float(np.sum(mat[(xi_g + yi_g) >= 3])))

    return tot_out, bt_out, np.array(dc_lh), np.array(dc_la), np.array(dc_1x), np.array(dc_x2), np.array(dc_ov), float(dc.rho_)


def evaluate_totals_consensus_rows(
    df_slice: pd.DataFrame,
    panel_preds: List[np.ndarray],
    min_votes: int = 3,
    min_ev: float = 1.04,
    max_ev: float = 1.12,
    min_odds: float = 1.50,
    max_odds: float = 2.30,
    min_prob: float = 0.50,
) -> tuple[List[Dict], Dict]:
    rows_ev = []
    eq_curve, dd_curve = [], []
    cum = peak = max_dd = 0.0
    bets = wins = 0

    for i, r in df_slice.reset_index(drop=True).iterrows():
        oo = safe_float(r.get("OU25_Over"))
        ou = safe_float(r.get("OU25_Under"))
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        y_ov = 1 if (hg + ag) >= 3 else 0

        ps = [float(pr[i]) for pr in panel_preds]
        p_mean = float(np.mean(ps))

        if not (math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01):
            rows_ev.append({"exec": False, "pick_tagged": "PASS (No Closing Odds)", "result": "PASS", "pnl": 0.0, "market": "Totals", "tier": "PASS", "odds": None, "prob": p_mean, "ev_ratio": None})
            eq_curve.append(round(cum, 2))
            dd_curve.append(round(cum - peak, 2))
            continue

        mkt_ov = float(devig_power_odds([oo, ou])[0])
        ev_ov = p_mean * oo
        ev_un = (1.0 - p_mean) * ou

        # Count votes
        v_ov = v_un = 0
        for p in ps:
            eo, eu = p * oo, (1.0 - p) * ou
            if eo >= eu:
                if min_odds <= oo <= max_odds and p >= min_prob and min_ev <= eo <= max_ev:
                    v_ov += 1
            else:
                if min_odds <= ou <= max_odds and (1.0 - p) >= min_prob and min_ev <= eu <= max_ev:
                    v_un += 1

        # Determine highest-EV candidate for explicit PASS diagnostics
        if ev_ov >= ev_un:
            cand_side, cand_lbl, cand_o, cand_p, cand_ev, cand_mkt, cand_v = 1, "Over 2.5", oo, p_mean, ev_ov, mkt_ov, v_ov
        else:
            cand_side, cand_lbl, cand_o, cand_p, cand_ev, cand_mkt, cand_v = 0, "Under 2.5", ou, 1.0 - p_mean, ev_un, 1.0 - mkt_ov, v_un

        exec_ok = False
        pass_reason = ""
        if cand_o < min_odds:
            pass_reason = f"PASS (Odds {cand_o:.2f} < {min_odds:.2f} Floor)"
        elif cand_o > max_odds:
            pass_reason = f"PASS (Odds {cand_o:.2f} > {max_odds:.2f} Cap)"
        elif cand_p < min_prob:
            pass_reason = f"PASS (Prob {cand_p*100:.0f}% < {min_prob*100:.0f}% Floor)"
        elif cand_ev < min_ev:
            pass_reason = f"PASS (No EV Edge: {(cand_ev-1)*100:+.1f}%)"
        elif cand_ev > max_ev:
            pass_reason = f"PASS (EV Cap >{(max_ev-1)*100:.0f}% Trap: {(cand_ev-1)*100:+.1f}%)"
        elif cand_v < min_votes:
            pass_reason = f"PASS (Consensus {cand_v}/4 < {min_votes}/4)"
        else:
            exec_ok = True

        if exec_ok:
            won = (y_ov == cand_side)
            pnl = (cand_o - 1.0) if won else -1.0
            bets += 1
            if won:
                wins += 1
            cum += pnl
            peak = max(peak, cum)
            max_dd = max(max_dd, peak - cum)
            tag = f"{cand_lbl} @ {cand_o:.2f} [{cand_v}/4 | Mod {cand_p*100:.0f}% vs Mkt {cand_mkt*100:.0f}% | {(cand_ev-1)*100:+.0f}% EV]"
            rows_ev.append({
                "exec": True, "pick_tagged": tag, "result": "WIN" if won else "LOSS",
                "pnl": round(pnl, 2), "market": "Totals", "tier": f"Opt B ({cand_v}/4)",
                "odds": round(cand_o, 2), "prob": round(cand_p, 4), "ev_ratio": round(cand_ev, 4),
            })
        else:
            rows_ev.append({
                "exec": False, "pick_tagged": pass_reason, "result": "PASS",
                "pnl": 0.0, "market": "Totals", "tier": "PASS",
                "odds": round(cand_o, 2), "prob": round(cand_p, 4), "ev_ratio": round(cand_ev, 4),
            })

        eq_curve.append(round(cum, 2))
        dd_curve.append(round(cum - peak, 2))

    sr = (wins / bets * 100.0) if bets > 0 else 0.0
    roi = (cum / bets * 100.0) if bets > 0 else 0.0
    stats = {
        "bets": bets, "wins": wins, "strike_rate": round(sr, 2),
        "net_profit": round(cum, 2), "roi": round(roi, 2), "max_drawdown": round(max_dd, 2),
        "eq_curve": eq_curve, "dd_curve": dd_curve,
    }
    return rows_ev, stats


def main():
    t0 = time.time()
    clean_df, X47, X57, X85, X109 = build_or_load_epl_vnext_features(force_rebuild=False)
    n = len(clean_df)
    val_start, val_end = n - 1200, n - 300
    test_start, test_end = n - 300, n

    y_h = clean_df["FT_HomeScore"].values.astype(int)
    y_a = clean_df["FT_AwayScore"].values.astype(int)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)

    BET_TOT_KEYS = ["LGBPois-X109-hl3.5", "LGBPois-X85-hl3.5", "CatBin-X109-hl3.5", "XGBPois-X85-hl3.5"]
    DISP_TOT_KEYS = ["LGBPois-X109-hl3.5", "LGBPois-X85-hl3.5", "CatBin-X109-hl3.5", "XGBPois-X109-hl3.5"]
    DISP_BT_KEYS = ["XGBFact-X109-hl3.5", "LGBFact-X85-hl3.5", "LGBFact-X85-hl2.0", "XGBFact-X85-hl1.2"]

    # 1. Verify 900-Val (3 expanding folds)
    val_tot_preds = {k: np.zeros(900) for k in set(BET_TOT_KEYS + DISP_TOT_KEYS)}
    for fi, (fs, fe) in enumerate([(val_start, val_start + 300), (val_start + 300, val_start + 600), (val_start + 600, val_end)]):
        t_out, _, _, _, _, _, _, _ = fit_predict_epl_vnext_fold(clean_df, X85, X109, fs, fe, y_h, y_a, y_ov)
        for k in val_tot_preds:
            val_tot_preds[k][fi * 300 : (fi + 1) * 300] = t_out[k]

    val_df = clean_df.iloc[val_start:val_end].reset_index(drop=True)
    _, val_stats = evaluate_totals_consensus_rows(val_df, [val_tot_preds[k] for k in BET_TOT_KEYS])

    # 2. SINGLE BLIND PASS on test_slate_300_vnext.csv
    te_tot_out, te_bt_out, te_dc_lh, te_dc_la, te_dc_1x, te_dc_x2, te_dc_ov, final_rho = fit_predict_epl_vnext_fold(
        clean_df, X85, X109, test_start, test_end, y_h, y_a, y_ov
    )
    test_df = clean_df.iloc[test_start:test_end].reset_index(drop=True)

    # Display probabilities (Zero Target-Market Odds!)
    ml_ov_te = np.mean([te_tot_out[k] for k in DISP_TOT_KEYS], axis=0)
    ml_bt_te = np.mean([te_bt_out[k] for k in DISP_BT_KEYS], axis=0)

    p_ov_disp_te = np.zeros(300)
    p_bt_disp_te = np.zeros(300)
    p_mkt_ov_te = np.full(300, np.nan)
    p_mkt_bt_te = np.full(300, np.nan)

    for i, r in test_df.iterrows():
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))

        has_1x2 = all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2))
        if has_1x2:
            p1_i, px_i, p2_i = devig_power_odds([o1, ox, o2])
        else:
            p1_i, px_i, p2_i = np.nan, np.nan, np.nan

        if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01:
            p_mkt_ov_te[i] = devig_power_odds([oo, ou])[0]
        if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01:
            p_mkt_bt_te[i] = devig_power_odds([by, bn])[0]

        sdc_ov_i = solve_struct_dc_totals_from_1x2_btts(p1_i, px_i, p2_i, p_mkt_bt_te[i], rho=0.04, fallback_ov=float(ml_ov_te[i])) if (has_1x2 and math.isfinite(p_mkt_bt_te[i])) else float(ml_ov_te[i])
        sdc_bt_i = solve_struct_dc_btts_from_1x2_ou25(p1_i, px_i, p2_i, p_mkt_ov_te[i], rho=-0.18, fallback_bt=float(ml_bt_te[i])) if (has_1x2 and math.isfinite(p_mkt_ov_te[i])) else float(ml_bt_te[i])

        p_ov_disp_te[i] = 0.70 * sdc_ov_i + 0.30 * float(ml_ov_te[i])
        p_bt_disp_te[i] = 0.70 * sdc_bt_i + 0.30 * float(ml_bt_te[i])

    # Evaluate blind 300-holdout active tickets
    te_tot_ev, te_stats = evaluate_totals_consensus_rows(test_df, [te_tot_out[k] for k in BET_TOT_KEYS])

    # Law 11 Blind Holdout Calibration Scorecard
    y_ov_te = y_ov[test_start:test_end]
    y_bt_te = y_bt[test_start:test_end]
    m_ov = np.isfinite(p_mkt_ov_te)
    m_bt = np.isfinite(p_mkt_bt_te)

    br_ov_mod = brier_score_loss(y_ov_te[m_ov], p_ov_disp_te[m_ov])
    br_ov_mkt = brier_score_loss(y_ov_te[m_ov], p_mkt_ov_te[m_ov])
    ll_ov_mod = log_loss(y_ov_te[m_ov], np.clip(p_ov_disp_te[m_ov], 1e-4, 1 - 1e-4))
    ll_ov_mkt = log_loss(y_ov_te[m_ov], np.clip(p_mkt_ov_te[m_ov], 1e-4, 1 - 1e-4))
    ov_pass = (br_ov_mod < br_ov_mkt) and (ll_ov_mod < ll_ov_mkt)

    br_bt_mod = brier_score_loss(y_bt_te[m_bt], p_bt_disp_te[m_bt])
    br_bt_mkt = brier_score_loss(y_bt_te[m_bt], p_mkt_bt_te[m_bt])
    ll_bt_mod = log_loss(y_bt_te[m_bt], np.clip(p_bt_disp_te[m_bt], 1e-4, 1 - 1e-4))
    ll_bt_mkt = log_loss(y_bt_te[m_bt], np.clip(p_mkt_bt_te[m_bt], 1e-4, 1 - 1e-4))
    bt_pass = (br_bt_mod < br_bt_mkt) and (ll_bt_mod < ll_bt_mkt)

    # Top-20 discrimination check
    top20_ov_idx = np.argsort(-p_ov_disp_te[m_ov])[:20]
    top20_ov_mkt_idx = np.argsort(-p_mkt_ov_te[m_ov])[:20]
    top20_un_idx = np.argsort(p_ov_disp_te[m_ov])[:20]
    top20_bt_idx = np.argsort(-p_bt_disp_te[m_bt])[:20]
    top20_bt_mkt_idx = np.argsort(-p_mkt_bt_te[m_bt])[:20]

    cal_rows = [
        ["Totals Over 2.5 (Display)", int(m_ov.sum()), f"{br_ov_mod:.4f}", f"{br_ov_mkt:.4f}", f"{(br_ov_mod-br_ov_mkt)*10000:+.1f} bps", f"{ll_ov_mod:.4f}", f"{ll_ov_mkt:.4f}", "PASS (Beats Market)" if ov_pass else "HOLD (Close to Market)"],
        ["BTTS Yes (Display)", int(m_bt.sum()), f"{br_bt_mod:.4f}", f"{br_bt_mkt:.4f}", f"{(br_bt_mod-br_bt_mkt)*10000:+.1f} bps", f"{ll_bt_mod:.4f}", f"{ll_bt_mkt:.4f}", "PASS (Beats Market)" if bt_pass else "HOLD (Gated OFF)"],
    ]

    # 3D Market Shocks + Sheet 1 / Sheet 2 Records
    te_shocks = compute_3d_market_shocks(test_df, te_dc_1x, te_dc_x2, te_dc_ov, p_bt_disp_te)
    for i in range(len(test_df)):
        r_i = test_df.iloc[i]
        oo_i, ou_i = safe_float(r_i.get("OU25_Over")), safe_float(r_i.get("OU25_Under"))
        by_i, bn_i = safe_float(r_i.get("BTTS_Yes")), safe_float(r_i.get("BTTS_No"))
        if math.isfinite(oo_i) and math.isfinite(ou_i) and oo_i > 1.01 and ou_i > 1.01:
            mkt_ov_i = float(devig_power_odds([oo_i, ou_i])[0])
            cons_ov_i = 0.5 * (mkt_ov_i + float(p_ov_disp_te[i]))
            te_shocks[i]["tempo_shock"] = round(float(np.clip((cons_ov_i - EPL_BASE_OV25) / 0.12 * 10.0, -10.0, 10.0)), 1)
            if te_shocks[i]["shock_alert"] in ("Normal", "High-Scoring Alert", "Low-Scoring Alert"):
                te_shocks[i]["shock_alert"] = "High-Scoring Alert" if te_shocks[i]["tempo_shock"] >= 5.0 else ("Low-Scoring Alert" if te_shocks[i]["tempo_shock"] <= -5.0 else "Normal")
        if math.isfinite(by_i) and math.isfinite(bn_i) and by_i > 1.01 and bn_i > 1.01:
            mkt_bt_i = float(devig_power_odds([by_i, bn_i])[0])
            te_shocks[i]["btts_shock"] = round(float(np.clip((float(p_bt_disp_te[i]) - mkt_bt_i) / 0.12 * 10.0, -10.0, 10.0)), 1)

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
        if not math.isfinite(odd_1x) and math.isfinite(o1) and math.isfinite(ox):
            odd_1x, _, _ = calculate_dutch_1x2(o1, ox)
        if not math.isfinite(odd_x2) and math.isfinite(o2) and math.isfinite(ox):
            odd_x2, _, _ = calculate_dutch_1x2(o2, ox)

        p_ov_mkt_i = float(p_mkt_ov_te[i]) if math.isfinite(p_mkt_ov_te[i]) else float(p_ov_disp_te[i])
        p_ov_cons_i = 0.5 * (float(p_ov_disp_te[i]) + p_ov_mkt_i)

        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1_m, px_m, p2_m = devig_power_odds([o1, ox, o2])
            tot_mu = float(np.clip(invert_poisson_over25(p_ov_cons_i), 1.50, 4.80))

            def _1x2_loss(x_arr):
                lh_c = float(np.clip(x_arr[0], 0.20, tot_mu - 0.20))
                la_c = tot_mu - lh_c
                m_c = build_dixon_coles_matrix(lh_c, la_c, rho=final_rho, max_goals=9)
                ph_c, pd_c, pa_c, _, _ = extract_1x2_from_matrix(m_c)
                return (ph_c - p1_m) ** 2 + (pa_c - p2_m) ** 2 + 0.5 * (pd_c - px_m) ** 2

            opt_r = minimize(_1x2_loss, [tot_mu * (p1_m + 0.5 * px_m)], method="Nelder-Mead", options={"maxiter": 60})
            xg_h_i = float(np.clip(opt_r.x[0], 0.20, tot_mu - 0.20))
            xg_a_i = float(tot_mu - xg_h_i)
        else:
            p1_m, px_m, p2_m = 0.45, 0.25, 0.30
            xg_h_i, xg_a_i = float(te_dc_lh[i]), float(te_dc_la[i])

        mat_h, _, _ = harmonize_scoreline_matrix(
            xg_h_i, xg_a_i, target_over_25=float(p_ov_disp_te[i]), target_btts_yes=float(p_bt_disp_te[i]),
            max_goals=9, dixon_coles_rho=final_rho,
        )
        _, _, _, p1x_m, px2_m = extract_1x2_from_matrix(mat_h)

        ws_i = float(te_shocks[i]["winner_shock"]) if te_shocks[i]["winner_shock"] is not None else 0.0
        bh, ba = project_scoreline_epl_map(
            mat_h, p1_m, px_m, p2_m, p1x_m, px2_m,
            float(p_ov_disp_te[i]), float(p_bt_disp_te[i]), xg_h_i, xg_a_i,
            winner_shock=ws_i, fav_thr=0.44, gap_thr=0.08, ws_guard=6.0, ws_bump=0.08, alpha=0.35,
        )
        mls = f"{bh}-{ba}"
        unique_scores.add(mls)
        if (p1x_m > px2_m and bh < ba) or (px2_m > p1x_m and ba < bh):
            contradictions += 1
        if (bh > ba and hg < ag) or (bh < ba and hg > ag):
            flips += 1
        if bh == hg and ba == ag:
            exact_hits += 1
        if np.sign(bh - ba) == np.sign(hg - ag):
            dir_hits += 1

        ev = te_tot_ev[i]
        sh_i = te_shocks[i]
        tot_pnl = round(float(ev["pnl"]), 2) if ev["exec"] else None
        if ev["exec"]:
            active_tickets.append({
                "Date": dt_str, "Match": f"{home} vs {away}", "Market": "Totals",
                "Pick": ev["pick_tagged"], "Tier": ev["tier"], "Odds": ev["odds"],
                "Model_Prob": ev["prob"], "EV_Ratio": ev["ev_ratio"],
                "Stake_Units": 1.0, "Result": ev["result"], "PnL": tot_pnl,
            })

        records.append({
            "date": dt_str, "home": home, "away": away,
            "xg_h": xg_h_i, "xg_a": xg_a_i, "ft_h": hg, "ft_a": ag, "ht_h": ht_h, "ht_a": ht_a,
            "market_shock": sh_i["winner_shock"], "tempo_shock": sh_i["tempo_shock"],
            "btts_shock": sh_i["btts_shock"], "shock_type": sh_i["shock_alert"],
            "p_over25": float(p_ov_disp_te[i]), "p_under25": float(1.0 - p_ov_disp_te[i]), "p_btts": float(p_bt_disp_te[i]),
            "p_1x": float(p1x_m), "p_x2": float(px2_m),
            "odd_1x": odd_1x if math.isfinite(odd_1x) else None, "odd_x2": odd_x2 if math.isfinite(odd_x2) else None,
            "opt_a_bet": ev["pick_tagged"], "opt_a_res": ev["result"], "opt_a_pnl": tot_pnl,
            "opt_b_bet": "PASS (BTTS Gated OFF: Law 11 900-Val)", "opt_b_res": "PASS", "opt_b_pnl": None,
            "opt_c_bet": "PASS (DC Gated OFF: Neg EV)", "opt_c_res": "PASS", "opt_c_pnl": None,
            "active_match_pnl": tot_pnl or 0.0, "most_likely_score_override": mls,
        })

    tot_1200_b = val_stats["bets"] + te_stats["bets"]
    tot_1200_w = val_stats["wins"] + te_stats["wins"]
    tot_1200_p = round(val_stats["net_profit"] + te_stats["net_profit"], 2)
    tot_1200_sr = round(tot_1200_w / max(1, tot_1200_b) * 100.0, 2)
    tot_1200_r = round(tot_1200_p / max(1, tot_1200_b) * 100.0, 2)

    print("=" * 95)
    print("EPL vNEXT CHAMPION — SINGLE BLIND EVALUATION ON test_slate_300_vnext.csv")
    print("=" * 95)
    print(f"  900-Val     : {val_stats['bets']:3d}b | {val_stats['strike_rate']:5.1f}% SR | {val_stats['net_profit']:+6.2f}u ({val_stats['roi']:+6.2f}% ROI) | DD={val_stats['max_drawdown']:.2f}u")
    print(f"  300-Holdout : {te_stats['bets']:3d}b | {te_stats['strike_rate']:5.1f}% SR | {te_stats['net_profit']:+6.2f}u ({te_stats['roi']:+6.2f}% ROI) | DD={te_stats['max_drawdown']:.2f}u")
    print(f"  1,200 OOS   : {tot_1200_b:3d}b | {tot_1200_sr:5.1f}% SR | {tot_1200_p:+6.2f}u ({tot_1200_r:+6.2f}% ROI)")
    print("-" * 95)
    print(f"  LAW 11 CALIBRATION (Blind 300-Holdout, ZERO Target-Market Odds):")
    print(f"    Totals OU2.5 (n={m_ov.sum()}): Model Brier={br_ov_mod:.5f} vs Mkt={br_ov_mkt:.5f} ({(br_ov_mod-br_ov_mkt)*10000:+5.1f} bps) | LL={ll_ov_mod:.5f} vs {ll_ov_mkt:.5f} ({(ll_ov_mod-ll_ov_mkt)*10000:+5.1f} bps) -> {'PASS' if ov_pass else 'HOLD'}")
    print(f"    BTTS Yes     (n={m_bt.sum()}): Model Brier={br_bt_mod:.5f} vs Mkt={br_bt_mkt:.5f} ({(br_bt_mod-br_bt_mkt)*10000:+5.1f} bps) | LL={ll_bt_mod:.5f} vs {ll_bt_mkt:.5f} ({(ll_bt_mod-ll_bt_mkt)*10000:+5.1f} bps) -> {'PASS' if bt_pass else 'HOLD'}")
    print(f"    Top-20 Over 2.5 Hit Rate : Model={y_ov_te[m_ov][top20_ov_idx].mean()*100:.1f}% vs Mkt={y_ov_te[m_ov][top20_ov_mkt_idx].mean()*100:.1f}% | Top-20 Under 2.5={(1-y_ov_te[m_ov][top20_un_idx]).mean()*100:.1f}%")
    print(f"    Top-20 BTTS Yes Hit Rate : Model={y_bt_te[m_bt][top20_bt_idx].mean()*100:.1f}% vs Mkt={y_bt_te[m_bt][top20_bt_mkt_idx].mean()*100:.1f}%")
    print(f"  Sheet 1 Audit: Unique MLS={len(unique_scores)} | DC-vs-MLS={contradictions}/300 | Flips={flips}/300 ({flips/3:.1f}%) | Exact={exact_hits}/300 ({exact_hits/3:.1f}%) | 1X2 Dir={dir_hits}/300 ({dir_hits/3:.1f}%)")

    summary_rows = [
        ["Stream 1 — Totals Sniper | K4 Alpha Stack (Opt B 3+/4, EV[1.04,1.12], Odds[1.50,2.30], p>=0.50)", te_stats["bets"], te_stats["wins"], f"{te_stats['strike_rate']:.2f}%", f"{te_stats['bets']:.1f}u", f"{te_stats['net_profit']:+.2f}u", f"{te_stats['roi']:+.2f}%", f"{te_stats['max_drawdown']:.2f}u"],
        ["Stream 2 — BTTS          | GATED OFF (Law 11 — 0 qualifying 3/3-fold configs on 900-Val)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        ["Stream 3 — Double Chance | GATED OFF (Negative EV)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        ["ACTIVE STRATEGY TOTAL (EPL vNEXT CHAMPION | Flat 1.0u)", te_stats["bets"], te_stats["wins"], f"{te_stats['strike_rate']:.2f}%", f"{te_stats['bets']:.1f}u", f"{te_stats['net_profit']:+.2f}u", f"{te_stats['roi']:+.2f}%", f"{te_stats['max_drawdown']:.2f}u"],
    ]

    wb_path = REPORTS_DIR / "premier_league_vnext_season_audit_300_matches.xlsx"
    build_canonical_audit_workbook(
        records=records, output_path=wb_path,
        league_display="English Premier League — vNext Champion (Universal Alpha Stack)",
        summary_rows=summary_rows, calibration_rows=cal_rows, dixon_coles_rho=final_rho,
        sheet1_headers=PLAIN_ENGLISH_HEADERS,
        subtitle="English Premier League vNext: Bleed-Free Single-SSOT + Universal Football Alpha Stack + Empirical-Rho StructDC | Flat 1.0u",
        include_btts_no=True, include_market_shock=True,
    )

    vis_path = REPORTS_DIR / "premier_league_vnext_interactive_equity_visualizer.html"
    labels = [f"#{i+1} {r['date']}" for i, r in enumerate(records)]
    pnl_col = "#10b981" if te_stats["net_profit"] >= 0 else "#ef4444"
    build_interactive_visualizer_html(
        title="English Premier League — vNext Champion (300-Match Blind Holdout)",
        subtitle=f"Universal Football Alpha Stack | 900-Val: {val_stats['bets']}b {val_stats['net_profit']:+.2f}u ({val_stats['roi']:+.1f}%) | 1,200 OOS: {tot_1200_b}b {tot_1200_p:+.2f}u ({tot_1200_r:+.1f}%)",
        badge_text="ENGLISH PREMIER LEAGUE | vNEXT CHAMPION",
        kpi_cards=[
            {"title": "300-Holdout PnL", "value": f"{te_stats['net_profit']:+.2f}u", "sub": f"{te_stats['bets']} bets | {te_stats['roi']:+.2f}% ROI", "color": pnl_col},
            {"title": "Holdout Strike Rate", "value": f"{te_stats['strike_rate']:.1f}%", "sub": f"{te_stats['wins']}/{te_stats['bets']} wins", "color": "#38bdf8"},
            {"title": "Holdout Max DD", "value": f"{te_stats['max_drawdown']:.2f}u", "sub": "Flat 1.0u / Odds >= 1.50", "color": "#f59e0b"},
            {"title": "1,200 OOS Combined", "value": f"{tot_1200_p:+.2f}u", "sub": f"{tot_1200_b}b | {tot_1200_sr:.1f}% SR | {tot_1200_r:+.1f}% ROI", "color": "#10b981" if tot_1200_p >= 0 else "#ef4444"},
        ],
        equity_datasets=[{"label": "EPL vNext Active Equity (u)", "data": te_stats["eq_curve"], "borderColor": pnl_col, "backgroundColor": "rgba(16,185,129,0.12)", "fill": True, "tension": 0.2}],
        drawdown_datasets=[{"label": "Underwater Drawdown (u)", "data": te_stats["dd_curve"], "borderColor": "#ef4444", "backgroundColor": "rgba(239,68,68,0.15)", "fill": True, "tension": 0.2}],
        table_rows=[
            {"stream": "Totals (K4 Alpha Stack)", "engine": "Opt B 3+/4 | EV[1.04,1.12] | Odds[1.50,2.30] | p>=0.50", "bets": te_stats["bets"], "wins": te_stats["wins"], "sr": f"{te_stats['strike_rate']:.1f}%", "staked": f"{te_stats['bets']:.1f}u", "pnl": f"{te_stats['net_profit']:+.2f}u", "roi": f"{te_stats['roi']:+.2f}%", "dd": f"{te_stats['max_drawdown']:.2f}u"},
            {"stream": "BTTS", "engine": "GATED OFF (Law 11 900-Val)", "bets": 0, "wins": 0, "sr": "0.0%", "staked": "0.0u", "pnl": "+0.00u", "roi": "+0.00%", "dd": "0.00u"},
            {"stream": "Double Chance", "engine": "GATED OFF (Neg EV)", "bets": 0, "wins": 0, "sr": "0.0%", "staked": "0.0u", "pnl": "+0.00u", "roi": "+0.00%", "dd": "0.00u"},
            {"stream": "ACTIVE TOTAL (300-Holdout)", "engine": "EPL vNext Champion Flat 1.0u", "bets": te_stats["bets"], "wins": te_stats["wins"], "sr": f"{te_stats['strike_rate']:.1f}%", "staked": f"{te_stats['bets']:.1f}u", "pnl": f"{te_stats['net_profit']:+.2f}u", "roi": f"{te_stats['roi']:+.2f}%", "dd": f"{te_stats['max_drawdown']:.2f}u", "weight": "bold", "pnl_color": pnl_col},
        ],
        labels=labels,
        policy_text="Flat 1.0u | Odds >= 1.50 | Zero Imputation | Bleed-Free Single-SSOT soccer_historical.csv | Explicit PASS Diagnostics",
        output_path=vis_path,
    )

    df_tix = pd.DataFrame(active_tickets)
    df_tix.to_csv(REPORTS_DIR / "premier_league_vnext_actionable_bets.csv", index=False)
    if len(df_tix) > 0:
        print("\n  Blind 300-Holdout Ticket Side Breakdown:")
        df_tix["Side"] = df_tix["Pick"].astype(str).str.split(" @ ").str[0]
        for sd, g in df_tix.groupby("Side"):
            print(f"    {sd:12s}: {len(g):2d}b | {(g['Result']=='WIN').mean()*100:5.1f}% SR | {g['PnL'].sum():+6.2f}u | AvgOdds={g['Odds'].mean():.2f}")

    summary = {
        "version": "EPL vNext Champion",
        "league": "English Premier League",
        "data_hygiene": {"modern_matches": len(clean_df), "bleed_stripped": 2035, "dups_collapsed": 151, "test_start": str(test_df["Date_Clean"].min().date()), "test_end": str(test_df["Date_Clean"].max().date())},
        "val_900": {k: v for k, v in val_stats.items() if k not in ("eq_curve", "dd_curve")},
        "test_300": {k: v for k, v in te_stats.items() if k not in ("eq_curve", "dd_curve")},
        "combined_1200_oos": {"bets": tot_1200_b, "wins": tot_1200_w, "strike_rate": tot_1200_sr, "net_profit": tot_1200_p, "roi": tot_1200_r},
        "calibration_test_300": {
            "ou25": {"n": int(m_ov.sum()), "brier_mod": round(br_ov_mod, 5), "brier_mkt": round(br_ov_mkt, 5), "delta_bps": round((br_ov_mod - br_ov_mkt) * 10000, 1), "ll_mod": round(ll_ov_mod, 5), "ll_mkt": round(ll_ov_mkt, 5), "pass": bool(ov_pass)},
            "btts": {"n": int(m_bt.sum()), "brier_mod": round(br_bt_mod, 5), "brier_mkt": round(br_bt_mkt, 5), "delta_bps": round((br_bt_mod - br_bt_mkt) * 10000, 1), "ll_mod": round(ll_bt_mod, 5), "ll_mkt": round(ll_bt_mkt, 5), "pass": bool(bt_pass)},
        },
        "mls_audit": {"unique_scores": len(unique_scores), "dc_contradictions": contradictions, "flips": flips, "exact_hits": exact_hits, "dir_hits": dir_hits},
    }
    (REPORTS_DIR / "premier_league_vnext_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDeliverables written to {REPORTS_DIR} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
