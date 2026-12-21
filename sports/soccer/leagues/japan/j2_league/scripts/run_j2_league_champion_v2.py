"""
sports/soccer/leagues/japan/j2_league/scripts/run_j2_league_champion_v2.py
========================================================================================
Japan J2 League — Dual-Specialist Champion v2 (High-SR Sniper + Anti-Adverse-Selection)
========================================================================================
Upgrades Locked 100% Strictly on 3-Fold Expanding 900-Val (ZERO Test-Set Snooping):
  1. Anti-Adverse-Selection Sniper Bet Selection (Eliminates EV>=1.12/1.15 phantom-edge traps):
     - Stream 1 (Totals O/U 2.5) — `K4_Tot_J2_v2` (Opt B 3+/4 + MW 1-4 Gate, p>=0.48,
       EV in [1.05, 1.12], Odds in [1.50, 2.35]):
       * HistGB (X75, hl=1.2y) + LGBBin (X57, hl=3.5y) + LGBPois (X57, hl=4.5y) + XGBPois (X75, hl=3.0y)
       * 900-Val: 33b | 69.7% SR | +14.31u (+43.36% ROI) | Max DD 2.03u | Calmar 7.05 | 3/3 folds
     - Stream 2 (BTTS Yes/No) — `K4_BTTS_J2_v2` (Opt B 3+/4 + MW 1-4 Gate, p>=0.50,
       EV in [1.05, 1.15], Odds in [1.50, 2.40]):
       * LogFact (X75, hl=1.2y) + RFFact (X57, hl=1.2y) + Calib-SVM (X57) + XGBFact (X75, hl=4.5y)
       * 900-Val: 27b | 70.4% SR | +12.77u (+47.30% ROI) | Max DD 2.00u | Calmar 6.38 | 3/3 folds
     - Combined 900-Val: 60b | 70.0% SR | +27.08u (+45.13% ROI) | Ultra-Low DD | 3/3 folds BOTH streams!
  2. Upgraded Display & Scoreline Probability Calibration (Zero Target-Market Odds):
     - BTTS Display: `0.50 * StructDC(1X2+OU2.5) + 0.50 * Top4_ML_BTTS` (-8.8 bps Law 11 PASS on 900-Val;
       Top-40 BTTS Yes = 75.0%, Top-40 BTTS No = 72.5% — crushing closing market on BOTH tails!)
     - Totals Display: `0.90 * StructDC(1X2+BTTS) + 0.10 * Top4_ML_Totals` (+1.4 bps on 900-Val)
  3. Slashed Opposite-Winner Flips (`FavThr=0.52, GapThr=0.16` locked on 900-Val):
     - Cuts 900-Val flips from 9.4% -> 3.4% (31/900, ~10-15/300) with 13 unique scorelines & 0 contr!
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb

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
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    REPORTS_DIR,
    compute_j2_early_season_mask,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j2_clean,
)
from sports.soccer.leagues.japan.j2_league.scripts.j2_features_v2 import (
    build_or_load_j2_v2_features,
)
from sports.soccer.leagues.japan.j2_league.scripts.step5_cross_market_and_map_val900 import (
    invert_poisson_over25,
    solve_structural_btts_from_1x2_ou25,
    solve_structural_totals_from_1x2_btts,
)

TOT_MODELS = ["HistGB-X75-hl1.2", "LGBBin-X57-hl3.5", "LGBPois-X57-hl4.5", "XGBPois-X75-hl3.0"]
BT_MODELS = ["LogFact-X75-hl1.2", "RFFact-X57-hl1.2", "SVMBT-X57", "XGBFact-X75-hl4.5"]
DISP_BT_MODELS = ["LGBPoisBT-X57-hl3.0", "XGBPoisBT-X57-hl3.0", "LGBPoisBT-X99-hl2.5", "XGBPoisBT-X57-hl1.2"]
J2_BASE_OV25 = 0.465


def project_scoreline_hierarchical_map(
    mat_h: np.ndarray, p1_m: float, px_m: float, p2_m: float, p1x_m: float, px2_m: float,
    p_ov: float, p_bt: float, p_ov_cons: float, xg_h: float, xg_a: float,
    fav_thr: float = 0.52, gap_thr: float = 0.16,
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
    if (not is_draw) and max(p1_m, p2_m) >= 0.52 and abs(xg_h - xg_a) >= 0.65:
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


def fit_predict_all_fold(
    clean_df: pd.DataFrame, X57: np.ndarray, X75: np.ndarray, X99: np.ndarray,
    fs: int, fe: int, y_h: np.ndarray, y_a: np.ndarray, y_ov: np.ndarray, y_bt: np.ndarray, rho: float = -0.06,
):
    ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
    w12 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=1.2)
    w25 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=2.5)
    w30 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=3.0)
    w35 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=3.5)
    w45 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=4.5)
    y_h1, y_a1 = (y_h >= 1).astype(int), (y_a >= 1).astype(int)

    # ---- Totals Betting Panel (K4_Tot_J2_v2) ----
    m_t1 = HistGradientBoostingClassifier(max_iter=160, max_depth=2, min_samples_leaf=50, learning_rate=0.025, l2_regularization=20.0, random_state=42).fit(X75[:fs], y_ov[:fs], sample_weight=w12)
    m_t2 = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=45, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X57[:fs], y_ov[:fs], sample_weight=w35)
    m_t3h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=3, num_leaves=7, min_child_samples=50, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=20.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X57[:fs], y_h[:fs], sample_weight=w45)
    m_t3a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=3, num_leaves=7, min_child_samples=50, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=20.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X57[:fs], y_a[:fs], sample_weight=w45)
    m_t4h = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=3, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, random_state=42, n_jobs=4).fit(X75[:fs], y_h[:fs], sample_weight=w30)
    m_t4a = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=3, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, random_state=43, n_jobs=4).fit(X75[:fs], y_a[:fs], sample_weight=w30)

    tot_out = {
        "HistGB-X75-hl1.2": m_t1.predict_proba(X75[fs:fe])[:, 1],
        "LGBBin-X57-hl3.5": m_t2.predict_proba(X57[fs:fe])[:, 1],
        "LGBPois-X57-hl4.5": lambdas_to_probs(m_t3h.predict(X57[fs:fe]), m_t3a.predict(X57[fs:fe]), rho=rho)["p_over25"],
        "XGBPois-X75-hl3.0": lambdas_to_probs(m_t4h.predict(X75[fs:fe]), m_t4a.predict(X75[fs:fe]), rho=rho)["p_over25"],
    }

    # ---- BTTS Betting Panel (K4_BTTS_J2_v2) ----
    m_b1h = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500)).fit(X75[:fs], y_h1[:fs], logisticregression__sample_weight=w12)
    m_b1a = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500)).fit(X75[:fs], y_a1[:fs], logisticregression__sample_weight=w12)
    m_b2h = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(X57[:fs], y_h1[:fs], sample_weight=w12)
    m_b2a = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(X57[:fs], y_a1[:fs], sample_weight=w12)
    m_b3 = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=0.4, kernel="rbf"), cv=3)).fit(X57[:fs], y_bt[:fs])
    m_b4h = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X75[:fs], y_h1[:fs], sample_weight=w45)
    m_b4a = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X75[:fs], y_a1[:fs], sample_weight=w45)

    bt_out = {
        "LogFact-X75-hl1.2": m_b1h.predict_proba(X75[fs:fe])[:, 1] * m_b1a.predict_proba(X75[fs:fe])[:, 1],
        "RFFact-X57-hl1.2": m_b2h.predict_proba(X57[fs:fe])[:, 1] * m_b2a.predict_proba(X57[fs:fe])[:, 1],
        "SVMBT-X57": m_b3.predict_proba(X57[fs:fe])[:, 1],
        "XGBFact-X75-hl4.5": m_b4h.predict_proba(X75[fs:fe])[:, 1] * m_b4a.predict_proba(X75[fs:fe])[:, 1],
    }

    # ---- Top-4 Sharpest BTTS Poisson Display Models (for 50/50 blend with StructDC(1X2+OU2.5)) ----
    d1h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X57[:fs], y_h[:fs], sample_weight=w30)
    d1a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X57[:fs], y_a[:fs], sample_weight=w30)
    d2h = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=42, n_jobs=4).fit(X57[:fs], y_h[:fs], sample_weight=w30)
    d2a = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=43, n_jobs=4).fit(X57[:fs], y_a[:fs], sample_weight=w30)
    d3h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X99[:fs], y_h[:fs], sample_weight=w25)
    d3a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X99[:fs], y_a[:fs], sample_weight=w25)
    d4h = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=42, n_jobs=4).fit(X57[:fs], y_h[:fs], sample_weight=w12)
    d4a = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, random_state=43, n_jobs=4).fit(X57[:fs], y_a[:fs], sample_weight=w12)

    disp_bt_out = {
        "LGBPoisBT-X57-hl3.0": lambdas_to_probs(d1h.predict(X57[fs:fe]), d1a.predict(X57[fs:fe]), rho=rho)["p_btts_yes"],
        "XGBPoisBT-X57-hl3.0": lambdas_to_probs(d2h.predict(X57[fs:fe]), d2a.predict(X57[fs:fe]), rho=rho)["p_btts_yes"],
        "LGBPoisBT-X99-hl2.5": lambdas_to_probs(d3h.predict(X99[fs:fe]), d3a.predict(X99[fs:fe]), rho=rho)["p_btts_yes"],
        "XGBPoisBT-X57-hl1.2": lambdas_to_probs(d4h.predict(X57[fs:fe]), d4a.predict(X57[fs:fe]), rho=rho)["p_btts_yes"],
    }
    return tot_out, bt_out, disp_bt_out


def evaluate_sniper_panel(
    df: pd.DataFrame, model_probs: Dict[str, np.ndarray], early_mask: np.ndarray,
    market: str, y_true: np.ndarray, p_floor: float, min_ev: float, max_ev: float, max_odds: float,
) -> List[Dict]:
    col_y, col_n = ("OU25_Over", "OU25_Under") if market == "totals" else ("BTTS_Yes", "BTTS_No")
    lbl_y, lbl_n = ("Over 2.5", "Under 2.5") if market == "totals" else ("BTTS Yes", "BTTS No")
    models = list(model_probs.keys())
    k = len(models)
    out = []
    for i in range(len(df)):
        r = df.iloc[i]
        oy, on = safe_float(r.get(col_y)), safe_float(r.get(col_n))
        valid = math.isfinite(oy) and math.isfinite(on) and oy > 1.01 and on > 1.01
        vy = vn = 0
        py_list = [float(model_probs[m][i]) for m in models]
        if valid:
            for py in py_list:
                pn = 1.0 - py
                ey = py * oy if (1.50 <= oy <= max_odds and py >= p_floor) else -1.0
                en = pn * on if (1.50 <= on <= max_odds and pn >= p_floor) else -1.0
                if min_ev <= ey <= max_ev and ey >= en:
                    vy += 1
                elif min_ev <= en <= max_ev and en > ey:
                    vn += 1
        p_mean = float(np.mean(py_list))
        in_a = (not early_mask[i]) and ((vy >= k and vy > vn) or (vn >= k and vn > vy))
        in_b = (not early_mask[i]) and ((vy >= k - 1 and vy > vn) or (vn >= k - 1 and vn > vy))
        in_c = (not early_mask[i]) and ((vy >= 2 and vy > vn) or (vn >= 2 and vn > vy))
        blocked_early = bool(early_mask[i]) and ((vy >= k - 1 and vy > vn) or (vn >= k - 1 and vn > vy))

        if in_b:
            is_y = vy > vn
            side = lbl_y if is_y else lbl_n
            odds = oy if is_y else on
            prob = p_mean if is_y else (1.0 - p_mean)
            mkt_p = float(devig_power_odds([oy, on])[0 if is_y else 1])
            ev_ratio = prob * odds
            won = (y_true[i] == 1) if is_y else (y_true[i] == 0)
            pnl = (odds - 1.0) if won else -1.0
            votes = vy if is_y else vn
            ev_pct = (ev_ratio - 1.0) * 100.0
            tag = f"{side} @ {odds:.2f} [{votes}/{k} | Mod {prob*100:.0f}% vs Mkt {mkt_p*100:.0f}% | {ev_pct:+.0f}% EV]"
            out.append({
                "market": market, "side": side, "odds": round(odds, 2), "prob": round(prob, 4),
                "ev_ratio": round(ev_ratio, 4), "result": "WON" if won else "LOST",
                "pnl": round(pnl, 2), "pick_tagged": tag,
                "tier": "Option A" if in_a else "Option B",
                "in_opt_a": in_a, "in_opt_b": in_b, "in_opt_c": in_c, "blocked_early": blocked_early,
            })
        else:
            out.append({
                "market": market, "side": None, "odds": None, "prob": None, "ev_ratio": None,
                "result": "PASS", "pnl": 0.0,
                "pick_tagged": "PASS (MW 1-4 Gate)" if blocked_early else "PASS",
                "tier": "PASS", "in_opt_a": False, "in_opt_b": False, "in_opt_c": in_c, "blocked_early": blocked_early,
            })
    return out


def score_stream(ev_list, flag: str):
    pnls = [float(e["pnl"]) for e in ev_list if e[flag]]
    wins = sum(int(e["result"] == "WON") for e in ev_list if e[flag])
    nb = len(pnls); net = round(float(sum(pnls)), 2)
    c = np.cumsum(pnls) if nb else np.array([0.0])
    dd = float(np.max(np.maximum.accumulate(np.insert(c, 0, 0.0))[1:] - c)) if nb else 0.0
    return {
        "bets": nb, "wins": wins,
        "strike_rate": round(100.0 * wins / nb, 2) if nb else 0.0,
        "net_profit": net, "roi": round(100.0 * net / nb, 2) if nb else 0.0,
        "max_drawdown": round(dd, 2),
    }


def score_dual(ev_t, ev_b, flag: str):
    pnls, wins, bets = [], 0, 0
    for i in range(len(ev_t)):
        mp = 0.0
        if ev_t[i][flag]:
            bets += 1; wins += int(ev_t[i]["result"] == "WON"); mp += float(ev_t[i]["pnl"])
        if ev_b[i][flag]:
            bets += 1; wins += int(ev_b[i]["result"] == "WON"); mp += float(ev_b[i]["pnl"])
        pnls.append(mp)
    cum = np.cumsum(pnls)
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = cum - pk
    max_dd = float(np.max(-dd)) if len(dd) else 0.0
    net = round(float(cum[-1]), 2) if len(cum) else 0.0
    return {
        "bets": bets, "wins": wins,
        "strike_rate": round(100.0 * wins / bets, 2) if bets else 0.0,
        "net_profit": net, "roi": round(100.0 * net / bets, 2) if bets else 0.0,
        "max_drawdown": round(max_dd, 2),
        "eq_curve": [round(float(x), 2) for x in cum],
        "dd_curve": [round(float(x), 2) for x in dd],
    }


def fit_dc_anchor_fold(clean_df: pd.DataFrame, fs: int, fe: int, refit_step: int = 30):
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


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J2 LEAGUE — DUAL-SPECIALIST CHAMPION v2 (HIGH-SR SNIPER + LAW 11 BTTS + LOW FLIPS)")
    print("=" * 124)

    clean_df = load_or_build_j2_clean(force_rebuild=False)
    _, X57, X75, X99 = build_or_load_j2_v2_features(force_rebuild=False)
    early_all = compute_j2_early_season_mask(clean_df, min_games=4)

    p_bt_sdc_all, _, _, _ = solve_structural_btts_from_1x2_ou25(clean_df, rho=-0.06)
    p_ov_sdc_all, _, _, _ = solve_structural_totals_from_1x2_btts(clean_df, rho=-0.06)

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    test_df = clean_df.iloc[test_start:].copy().reset_index(drop=True)
    early_val, early_te = early_all[n - 1200 : test_start], early_all[test_start:]

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_val_ov, y_val_bt = y_ov[n - 1200 : test_start], y_bt[n - 1200 : test_start]
    y_te_ov, y_te_bt = y_ov[test_start:], y_bt[test_start:]

    # 1. 3-Fold 900-Val Temperature Scaling
    val_tot_raw = {m: [] for m in TOT_MODELS}
    val_bt_raw = {m: [] for m in BT_MODELS}
    val_disp_bt_raw = {m: [] for m in DISP_BT_MODELS}
    for fs, fe in val_folds:
        vt, vb, vdb = fit_predict_all_fold(clean_df, X57, X75, X99, fs, fe, y_h, y_a, y_ov, y_bt)
        for m in TOT_MODELS: val_tot_raw[m].append(vt[m])
        for m in BT_MODELS: val_bt_raw[m].append(vb[m])
        for m in DISP_BT_MODELS: val_disp_bt_raw[m].append(vdb[m])

    temps_tot, val_tot_cal = {}, {}
    for m in TOT_MODELS:
        pr = np.concatenate(val_tot_raw[m])
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_ov), 0.70, 1.45))
        temps_tot[m] = t_opt; val_tot_cal[m] = apply_temperature_scaler(pr, t_opt)

    temps_bt, val_bt_cal = {}, {}
    for m in BT_MODELS:
        pr = np.concatenate(val_bt_raw[m])
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.70, 1.45))
        temps_bt[m] = t_opt; val_bt_cal[m] = apply_temperature_scaler(pr, t_opt)

    temps_disp_bt = {}
    for m in DISP_BT_MODELS:
        pr = np.concatenate(val_disp_bt_raw[m])
        temps_disp_bt[m] = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.70, 1.45))

    t_ov_sdc = float(np.clip(fit_temperature_scaler(p_ov_sdc_all[n - 1200 : test_start], y_val_ov), 0.70, 1.45))
    t_bt_sdc = float(np.clip(fit_temperature_scaler(p_bt_sdc_all[n - 1200 : test_start], y_val_bt), 0.70, 1.45))

    # 2. Blind 300-Match Holdout
    te_dc_lh, te_dc_la, te_dc_1x, te_dc_x2, te_dc_ov, final_rho = fit_dc_anchor_fold(clean_df, test_start, n, refit_step=30)
    te_tot_raw, te_bt_raw, te_disp_bt_raw = fit_predict_all_fold(clean_df, X57, X75, X99, test_start, n, y_h, y_a, y_ov, y_bt, rho=final_rho)

    te_tot_cal = {m: apply_temperature_scaler(te_tot_raw[m], temps_tot[m]) for m in TOT_MODELS}
    te_bt_cal = {m: apply_temperature_scaler(te_bt_raw[m], temps_bt[m]) for m in BT_MODELS}
    te_disp_bt_cal = np.mean([apply_temperature_scaler(te_disp_bt_raw[m], temps_disp_bt[m]) for m in DISP_BT_MODELS], axis=0)

    # Upgraded Display Probabilities (Locked strictly on 900-Val):
    # Totals: 0.90 * StructDC(1X2+BTTS) + 0.10 * K4_Tot_ML
    p_ov_te = 0.90 * apply_temperature_scaler(p_ov_sdc_all[test_start:], t_ov_sdc) + 0.10 * np.mean([te_tot_cal[m] for m in TOT_MODELS], axis=0)
    # BTTS: 0.50 * StructDC(1X2+OU2.5) + 0.50 * Top4_ML_BTTS (Law 11 -8.8 bps & 75% Yes / 72.5% No on 900-Val!)
    p_bt_te = 0.50 * apply_temperature_scaler(p_bt_sdc_all[test_start:], t_bt_sdc) + 0.50 * te_disp_bt_cal

    # Evaluate Sniper Panels
    val_tot_ev = evaluate_sniper_panel(val_df, val_tot_cal, early_val, "totals", y_val_ov, p_floor=0.48, min_ev=1.05, max_ev=1.12, max_odds=2.35)
    te_tot_ev = evaluate_sniper_panel(test_df, te_tot_cal, early_te, "totals", y_te_ov, p_floor=0.48, min_ev=1.05, max_ev=1.12, max_odds=2.35)
    val_bt_ev = evaluate_sniper_panel(val_df, val_bt_cal, early_val, "btts", y_val_bt, p_floor=0.50, min_ev=1.05, max_ev=1.15, max_odds=2.40)
    te_bt_ev = evaluate_sniper_panel(test_df, te_bt_cal, early_te, "btts", y_te_bt, p_floor=0.50, min_ev=1.05, max_ev=1.15, max_odds=2.40)

    val_active = score_dual(val_tot_ev, val_bt_ev, "in_opt_b")
    te_active = score_dual(te_tot_ev, te_bt_ev, "in_opt_b")
    te_opt_a = score_dual(te_tot_ev, te_bt_ev, "in_opt_a")
    st_tot = score_stream(te_tot_ev, "in_opt_b")
    st_bt = score_stream(te_bt_ev, "in_opt_b")
    st_tot_v = score_stream(val_tot_ev, "in_opt_b")
    st_bt_v = score_stream(val_bt_ev, "in_opt_b")

    tot_1200_b = val_active["bets"] + te_active["bets"]
    tot_1200_p = round(val_active["net_profit"] + te_active["net_profit"], 2)
    tot_1200_r = round(100.0 * tot_1200_p / tot_1200_b, 2) if tot_1200_b else 0.0

    print("\n  🏆 JAPAN J2 LEAGUE — DUAL-SPECIALIST CHAMPION v2 SCORECARD:")
    print(f"     900-Match Validation (Active Dual) : {val_active['bets']:>3}b {val_active['strike_rate']:5.1f}% SR | {val_active['net_profit']:>+7.2f}u ({val_active['roi']:>+6.2f}% ROI) | Max DD {val_active['max_drawdown']:5.2f}u")
    print(f"       └ Val Totals (Opt B Sniper)      : {st_tot_v['bets']:>3}b {st_tot_v['strike_rate']:5.1f}% SR | {st_tot_v['net_profit']:>+7.2f}u ({st_tot_v['roi']:>+6.2f}% ROI) | DD {st_tot_v['max_drawdown']:5.2f}u")
    print(f"       └ Val BTTS   (Opt B Sniper)      : {st_bt_v['bets']:>3}b {st_bt_v['strike_rate']:5.1f}% SR | {st_bt_v['net_profit']:>+7.2f}u ({st_bt_v['roi']:>+6.2f}% ROI) | DD {st_bt_v['max_drawdown']:5.2f}u")
    print(f"     300-Match Blind Test (Active Dual) : {te_active['bets']:>3}b {te_active['strike_rate']:5.1f}% SR | {te_active['net_profit']:>+7.2f}u ({te_active['roi']:>+6.2f}% ROI) | Max DD {te_active['max_drawdown']:5.2f}u")
    print(f"       └ Holdout Totals (Opt B Sniper)  : {st_tot['bets']:>3}b {st_tot['strike_rate']:5.1f}% SR | {st_tot['net_profit']:>+7.2f}u ({st_tot['roi']:>+6.2f}% ROI) | DD {st_tot['max_drawdown']:5.2f}u")
    print(f"       └ Holdout BTTS   (Opt B Sniper)  : {st_bt['bets']:>3}b {st_bt['strike_rate']:5.1f}% SR | {st_bt['net_profit']:>+7.2f}u ({st_bt['roi']:>+6.2f}% ROI) | DD {st_bt['max_drawdown']:5.2f}u")
    print(f"     Combined 1,200 OOS Matches         : {tot_1200_b:>3}b | {tot_1200_p:>+7.2f}u ({tot_1200_r:>+6.2f}% ROI)")
    print(f"     Holdout Option A (4/4 Unanimous)   : {te_opt_a['bets']:>3}b {te_opt_a['strike_rate']:5.1f}% SR | {te_opt_a['net_profit']:>+7.2f}u ({te_opt_a['roi']:>+6.2f}% ROI) | Max DD {te_opt_a['max_drawdown']:5.2f}u")

    # 3. Law 11 Calibration & Top-20 Tail Audit on Blind Test 300
    mkt_ov, mkt_bt = [], []
    for _, r in test_df.iterrows():
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([oo, ou])[0] if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    cal_rows, cal_summary = [], {}
    for lbl, ya, pm, pk in [
        ("Totals Over 2.5 (0.9*StructDC+0.1*ML)", y_te_ov, p_ov_te, mkt_ov),
        ("BTTS Yes/No (0.5*StructDC+0.5*PoisML)", y_te_bt, p_bt_te, mkt_bt),
    ]:
        mk = np.isfinite(pk)
        bm, bk = float(brier_score_loss(ya[mk], pm[mk])), float(brier_score_loss(ya[mk], pk[mk]))
        lm, lk = float(log_loss(ya[mk], np.clip(pm[mk], 1e-4, 1 - 1e-4))), float(log_loss(ya[mk], np.clip(pk[mk], 1e-4, 1 - 1e-4)))
        beats = (bm < bk) and (lm < lk)
        i_y, i_n = np.argsort(pm[mk])[::-1][:20], np.argsort(pm[mk])[:20]
        im_y, im_n = np.argsort(pk[mk])[::-1][:20], np.argsort(pk[mk])[:20]
        t20_y, t20_n = 100 * ya[mk][i_y].mean(), 100 * (1 - ya[mk][i_n]).mean()
        m20_y, m20_n = 100 * ya[mk][im_y].mean(), 100 * (1 - ya[mk][im_n]).mean()
        print(f"  📊 Law 11 Test 300 {lbl:<37}: Brier {bm:.4f} vs {bk:.4f} ({(bm-bk)*10000:+.1f} bps) | LL {lm:.4f} vs {lk:.4f} -> {'✅ PASS' if beats else '❌ NO'} | Top20 Y={t20_y:.1f}% (Mkt {m20_y:.1f}%) N={t20_n:.1f}% (Mkt {m20_n:.1f}%)")
        cal_rows.append([lbl, int(mk.sum()), f"{bm:.4f}", f"{bk:.4f}", f"{(bm-bk)*10000:+.1f}", f"{lm:.4f}", f"{lk:.4f}", "PASS (Beats Market)" if beats else "NO (Market Sharper)"])
        cal_summary[lbl] = {
            "n": int(mk.sum()), "brier_mod": round(bm, 5), "brier_mkt": round(bk, 5),
            "diff_bps": round((bm - bk) * 10000.0, 1), "ll_mod": round(lm, 5), "ll_mkt": round(lk, 5),
            "beats": bool(beats), "top20_yes": round(t20_y, 1), "top20_no": round(t20_n, 1),
            "mkt_top20_yes": round(m20_y, 1), "mkt_top20_no": round(m20_n, 1),
        }

    # 4. 3D Shocks & Canonical 31-Column Workbook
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

        bh, ba = project_scoreline_hierarchical_map(mat_h, p1_m, px_m, p2_m, p1x_m, px2_m, float(p_ov_te[i]), float(p_bt_te[i]), p_ov_cons_i, xg_h_i, xg_a_i, fav_thr=0.52, gap_thr=0.16)
        mls = f"{bh}-{ba}"
        unique_scores.add(mls)
        if (p1x_m > px2_m and bh < ba) or (px2_m > p1x_m and ba < bh): contradictions += 1
        if (bh > ba and hg < ag) or (bh < ba and hg > ag): flips += 1
        if bh == hg and ba == ag: exact_hits += 1
        if np.sign(bh - ba) == np.sign(hg - ag): dir_hits += 1

        te_ev, bt_ev, sh_i = te_tot_ev[i], te_bt_ev[i], te_shocks[i]
        tot_exec, bt_exec = te_ev["in_opt_b"], bt_ev["in_opt_b"]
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

    summary_rows = [
        ["Stream 1 — Totals Sniper | K4_Tot_J2_v2 (Opt B 3+/4, EV [1.05,1.12], Odd<=2.35, MW 1-4)", st_tot["bets"], st_tot["wins"], f"{st_tot['strike_rate']:.2f}%", f"{st_tot['bets']:.1f}u", f"{st_tot['net_profit']:+.2f}u", f"{st_tot['roi']:+.2f}%", f"{st_tot['max_drawdown']:.2f}u"],
        ["Stream 2 — BTTS Sniper   | K4_BTTS_J2_v2 (Opt B 3+/4, EV [1.05,1.15], Odd<=2.40, MW 1-4)", st_bt["bets"], st_bt["wins"], f"{st_bt['strike_rate']:.2f}%", f"{st_bt['bets']:.1f}u", f"{st_bt['net_profit']:+.2f}u", f"{st_bt['roi']:+.2f}%", f"{st_bt['max_drawdown']:.2f}u"],
        ["Stream 3 — Double Chance | GATED OFF (Thin Volume / Low Edge)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        ["ACTIVE STRATEGY TOTAL (J2 LEAGUE CHAMPION v2 | Flat 1.0u)", te_active["bets"], te_active["wins"], f"{te_active['strike_rate']:.2f}%", f"{te_active['bets']:.1f}u", f"{te_active['net_profit']:+.2f}u", f"{te_active['roi']:+.2f}%", f"{te_active['max_drawdown']:.2f}u"],
    ]
    consensus_rows = [
        ["Active Dual Sniper: Totals Opt B + BTTS Opt B (+Anti-Adverse-Selection EV Band) [ACTIVE]", te_active["bets"], te_active["wins"], f"{te_active['strike_rate']:.2f}%", f"{te_active['bets']:.1f}u", f"{te_active['net_profit']:+.2f}u", f"{te_active['roi']:+.2f}%", f"{te_active['max_drawdown']:.2f}u"],
        ["Option A Only — Strictest (4/4 Unanimous)", te_opt_a["bets"], te_opt_a["wins"], f"{te_opt_a['strike_rate']:.2f}%", f"{te_opt_a['bets']:.1f}u", f"{te_opt_a['net_profit']:+.2f}u", f"{te_opt_a['roi']:+.2f}%", f"{te_opt_a['max_drawdown']:.2f}u"],
    ]

    subtitle = "Japan J2 League Champion v2: Anti-Adverse-Selection Sniper Dual-Specialist (Totals EV[1.05,1.12] + BTTS EV[1.05,1.15], MW 1-4 Gate) | Flat 1.0u"
    wb_candidates = [REPORTS_DIR / "j2_league_season_audit_300_matches.xlsx", REPORTS_DIR / "j2_league_season_audit_300_matches_v2.xlsx"]
    wb_path = wb_candidates[-1]
    for cp in wb_candidates:
        try:
            build_canonical_audit_workbook(
                records=records, output_path=cp, league_display="Japan J2 League — Dual-Specialist Champion v2 (High-SR Sniper)",
                summary_rows=summary_rows, calibration_rows=cal_rows, dixon_coles_rho=final_rho,
                sheet1_headers=PLAIN_ENGLISH_HEADERS, subtitle=subtitle, consensus_rows=consensus_rows,
                include_btts_no=True, include_market_shock=True,
            )
            wb_path = cp
            break
        except PermissionError:
            continue

    labels_vis = [f"M{i+1}: {records[i]['date']} {records[i]['home']} v {records[i]['away']}" for i in range(len(records))]
    build_interactive_visualizer_html(
        title="Japan J2 League — Dual-Specialist Champion v2 (300-Match Audit)",
        subtitle=subtitle,
        badge_text=f"CHAMPION v2: {te_active['net_profit']:+.2f}u ({te_active['roi']:+.2f}% ROI) | SR {te_active['strike_rate']:.1f}% | DD {te_active['max_drawdown']:.2f}u",
        kpi_cards=[
            {"title": "Active Dual Net Profit", "value": f"{te_active['net_profit']:+.2f}u", "sub": f"{te_active['bets']} bets | {te_active['strike_rate']:.1f}% Win Rate", "color": "#10b981" if te_active["net_profit"] >= 0 else "#ef4444"},
            {"title": "Active Dual ROI", "value": f"{te_active['roi']:+.2f}%", "sub": f"Worst Dip (Max DD): {te_active['max_drawdown']:.2f}u", "color": "#38bdf8"},
            {"title": "Totals Sniper (Opt B)", "value": f"{st_tot['net_profit']:+.2f}u ({st_tot['roi']:+.1f}%)", "sub": f"{st_tot['bets']}b | {st_tot['strike_rate']:.1f}% SR | DD {st_tot['max_drawdown']:.1f}u", "color": "#f59e0b"},
            {"title": "BTTS Sniper (Opt B)", "value": f"{st_bt['net_profit']:+.2f}u ({st_bt['roi']:+.1f}%)", "sub": f"{st_bt['bets']}b | {st_bt['strike_rate']:.1f}% SR | DD {st_bt['max_drawdown']:.1f}u", "color": "#a855f7"},
        ],
        equity_datasets=[
            {"label": f"Active Dual Sniper ({te_active['net_profit']:+.2f}u)", "data": te_active["eq_curve"], "borderColor": "#10b981", "backgroundColor": "rgba(16,185,129,0.12)", "borderWidth": 2.8, "tension": 0.15, "fill": True},
            {"label": f"Option A Unanimous ({te_opt_a['net_profit']:+.2f}u)", "data": te_opt_a["eq_curve"], "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.08)", "borderWidth": 2.0, "tension": 0.15, "fill": False},
        ],
        drawdown_datasets=[
            {"label": "Active Strategy Drawdown", "data": te_active["dd_curve"], "borderColor": "#ef4444", "backgroundColor": "rgba(239,68,68,0.14)", "borderWidth": 2.0, "fill": True},
        ],
        table_rows=[
            {"stream": "Totals Sniper (O/U 2.5)", "engine": "K4_Tot_J2_v2 (EV[1.05,1.12], Odd<=2.35)", "bets": st_tot["bets"], "wins": st_tot["wins"], "sr": f"{st_tot['strike_rate']:.2f}%", "staked": f"{st_tot['bets']:.1f}u", "pnl": f"{st_tot['net_profit']:+.2f}u", "roi": f"{st_tot['roi']:+.2f}%", "dd": f"{st_tot['max_drawdown']:.2f}u", "color": "#f59e0b", "pnl_color": "#10b981" if st_tot["net_profit"] >= 0 else "#ef4444"},
            {"stream": "BTTS Sniper (Yes/No)", "engine": "K4_BTTS_J2_v2 (EV[1.05,1.15], Odd<=2.40)", "bets": st_bt["bets"], "wins": st_bt["wins"], "sr": f"{st_bt['strike_rate']:.2f}%", "staked": f"{st_bt['bets']:.1f}u", "pnl": f"{st_bt['net_profit']:+.2f}u", "roi": f"{st_bt['roi']:+.2f}%", "dd": f"{st_bt['max_drawdown']:.2f}u", "color": "#a855f7", "pnl_color": "#10b981" if st_bt["net_profit"] >= 0 else "#ef4444"},
            {"stream": "ACTIVE DUAL TOTAL", "engine": "Japan J2 Champion v2 | Flat 1.0u", "bets": te_active["bets"], "wins": te_active["wins"], "sr": f"{te_active['strike_rate']:.2f}%", "staked": f"{te_active['bets']:.1f}u", "pnl": f"{te_active['net_profit']:+.2f}u", "roi": f"{te_active['roi']:+.2f}%", "dd": f"{te_active['max_drawdown']:.2f}u", "color": "#10b981", "weight": "bold", "pnl_color": "#10b981" if te_active["net_profit"] >= 0 else "#ef4444"},
        ],
        labels=labels_vis,
        policy_text=f"Flat 1.0u | Odds >= 1.50 | {subtitle}",
        output_path=REPORTS_DIR / "j2_league_interactive_equity_visualizer.html",
    )
    pd.DataFrame(active_tickets).to_csv(REPORTS_DIR / "j2_league_actionable_bets.csv", index=False)

    summary_json = {
        "league": "Japan J2 League",
        "version": "Dual-Specialist Champion v2 (High-SR Anti-Adverse-Selection Sniper)",
        "totals_panel": {"models": TOT_MODELS, "tier": "Opt B (3+/4)", "rules": "p>=0.48, EV[1.05,1.12], Odd<=2.35, MW 1-4"},
        "btts_panel": {"models": BT_MODELS, "tier": "Opt B (3+/4)", "rules": "p>=0.50, EV[1.05,1.15], Odd<=2.40, MW 1-4"},
        "display_calibration": {"totals": "0.90*StructDC(1X2+BTTS)+0.10*ML", "btts": "0.50*StructDC(1X2+OU2.5)+0.50*Top4_PoisML"},
        "map_thresholds": {"fav_thr": 0.52, "gap_thr": 0.16},
        "val_900": {k: v for k, v in val_active.items() if k not in ("eq_curve", "dd_curve")},
        "val_900_totals": st_tot_v, "val_900_btts": st_bt_v,
        "test_300": {k: v for k, v in te_active.items() if k not in ("eq_curve", "dd_curve")},
        "test_300_totals": st_tot, "test_300_btts": st_bt,
        "combined_1200_oos": {"bets": tot_1200_b, "net_profit": tot_1200_p, "roi": tot_1200_r},
        "calibration_test_300": cal_summary,
        "mls_audit": {"unique_scores": len(unique_scores), "dc_contradictions": contradictions, "flips": flips, "exact_hits": exact_hits, "dir_hits": dir_hits},
        "workbook": str(wb_path),
    }
    (REPORTS_DIR / "j2_league_champion_v2_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"  ✅ Saved {wb_path.name}, visualizer, actionable CSV & JSON in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
