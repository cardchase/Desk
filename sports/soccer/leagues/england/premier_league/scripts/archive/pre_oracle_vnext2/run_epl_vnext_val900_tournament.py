"""
sports/soccer/leagues/england/premier_league/scripts/run_epl_vnext_val900_tournament.py
========================================================================================
English Premier League (vNext) — Strict 900-Val Multi-Family Tournament, Cross-Market
Empirical-Rho StructDC Calibration, Anti-Flat-Std Guard & Sniper EV/Gate Optimizer
========================================================================================
ZERO TEST-SET SNOOPING: `test_slate_300_vnext.csv` (indices [n-300:n]) is NEVER read or
referenced anywhere in this script.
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
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    devig_power_odds,
    extract_1x2_from_matrix,
)
from sports.soccer.leagues.england.premier_league.scripts.epl_vnext_data_and_features import (
    VNEXT_DATA_DIR,
    build_or_load_epl_vnext_features,
    compute_early_season_mask,
    compute_min_prior_games,
    compute_time_weights,
    lambdas_to_probs,
)


def solve_struct_dc_totals_from_1x2_btts(
    p1: float, px: float, p2: float, p_btts: float, rho: float = -0.04, fallback_ov: float = 0.54
) -> float:
    """Inverts (1X2 + BTTS) -> (lam_h, lam_a) via Dixon-Coles matrix to imply P(Over 2.5) with ZERO OU2.5 odds."""
    if not (math.isfinite(p1) and math.isfinite(p_btts)):
        return fallback_ov

    def loss(params):
        lh, la = float(np.exp(params[0])), float(np.exp(params[1]))
        mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=8)
        m1, mx, m2, _, _ = extract_1x2_from_matrix(mat)
        xi, yi = np.indices(mat.shape)
        mbt = float(np.sum(mat[(xi >= 1) & (yi >= 1)]))
        return (m1 - p1) ** 2 + (mx - px) ** 2 + (m2 - p2) ** 2 + 1.5 * (mbt - p_btts) ** 2

    res = minimize(loss, x0=[0.35, 0.20], method="Nelder-Mead", options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-5})
    lh, la = float(np.clip(np.exp(res.x[0]), 0.15, 4.5)), float(np.clip(np.exp(res.x[1]), 0.15, 4.5))
    mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
    xi, yi = np.indices(mat.shape)
    return float(np.clip(np.sum(mat[(xi + yi) >= 3]), 0.05, 0.95))


def solve_struct_dc_btts_from_1x2_ou25(
    p1: float, px: float, p2: float, p_ov25: float, rho: float = -0.10, fallback_bt: float = 0.53
) -> float:
    """Inverts (1X2 + OU2.5) -> (lam_h, lam_a) via Dixon-Coles matrix to imply P(BTTS Yes) with ZERO BTTS odds."""
    if not (math.isfinite(p1) and math.isfinite(p_ov25)):
        return fallback_bt

    def loss(params):
        lh, la = float(np.exp(params[0])), float(np.exp(params[1]))
        mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=8)
        m1, mx, m2, _, _ = extract_1x2_from_matrix(mat)
        xi, yi = np.indices(mat.shape)
        mov = float(np.sum(mat[(xi + yi) >= 3]))
        return (m1 - p1) ** 2 + (mx - px) ** 2 + (m2 - p2) ** 2 + 1.5 * (mov - p_ov25) ** 2

    res = minimize(loss, x0=[0.35, 0.20], method="Nelder-Mead", options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-5})
    lh, la = float(np.clip(np.exp(res.x[0]), 0.15, 4.5)), float(np.clip(np.exp(res.x[1]), 0.15, 4.5))
    mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
    xi, yi = np.indices(mat.shape)
    return float(np.clip(np.sum(mat[(xi >= 1) & (yi >= 1)]), 0.05, 0.95))


def eval_stream_bets(
    p_arr: np.ndarray,
    y_arr: np.ndarray,
    o_yes: np.ndarray,
    o_no: np.ndarray,
    gate_mask: np.ndarray,
    min_ev: float = 1.04,
    max_ev: float = 1.15,
    min_odds: float = 1.50,
    max_odds: float = 2.40,
    min_prob: float = 0.48,
) -> Dict:
    pnls = []
    fold_pnls = [0.0, 0.0, 0.0]
    fold_bets = [0, 0, 0]
    wins = 0
    for i in range(len(p_arr)):
        if gate_mask[i]:
            continue
        p = float(p_arr[i])
        oy, on = float(o_yes[i]), float(o_no[i])
        if not (math.isfinite(oy) and math.isfinite(on) and oy > 1.01 and on > 1.01):
            continue
        ev_y = p * oy
        ev_n = (1.0 - p) * on
        # Unbiased highest-EV selection
        if ev_y >= ev_n:
            side, ev, odds, prob = 1, ev_y, oy, p
        else:
            side, ev, odds, prob = 0, ev_n, on, 1.0 - p
        if odds < min_odds or odds > max_odds or prob < min_prob or ev < min_ev or ev > max_ev:
            continue
        won = (y_arr[i] == side)
        pnl = (odds - 1.0) if won else -1.0
        pnls.append(pnl)
        if won:
            wins += 1
        fidx = min(2, i // 300)
        fold_pnls[fidx] += pnl
        fold_bets[fidx] += 1

    nb = len(pnls)
    if nb == 0:
        return {"bets": 0, "wins": 0, "sr": 0.0, "pnl": 0.0, "roi": 0.0, "dd": 0.0, "folds": [0.0, 0.0, 0.0], "pos_folds": 0}
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(peak - cum))
    net = float(cum[-1])
    return {
        "bets": nb,
        "wins": wins,
        "sr": round(wins / nb * 100.0, 1),
        "pnl": round(net, 2),
        "roi": round(net / nb * 100.0, 2),
        "dd": round(dd, 2),
        "folds": [round(x, 2) for x in fold_pnls],
        "pos_folds": sum(1 for x in fold_pnls if x > 0),
    }


def eval_consensus_panel(
    preds_list: List[np.ndarray],
    y_arr: np.ndarray,
    o_yes: np.ndarray,
    o_no: np.ndarray,
    gate_mask: np.ndarray,
    min_votes: int,
    min_ev: float,
    max_ev: float,
    min_odds: float,
    max_odds: float,
    min_prob: float,
) -> Dict:
    n = len(y_arr)
    pnls = []
    fold_pnls = [0.0, 0.0, 0.0]
    wins = 0
    for i in range(n):
        if gate_mask[i]:
            continue
        oy, on = float(o_yes[i]), float(o_no[i])
        if not (math.isfinite(oy) and math.isfinite(on) and oy > 1.01 and on > 1.01):
            continue
        vy, vn = 0, 0
        ps = [float(pr[i]) for pr in preds_list]
        p_mean = float(np.mean(ps))
        for p in ps:
            ev_y, ev_n = p * oy, (1.0 - p) * on
            if ev_y >= ev_n:
                if oy >= min_odds and oy <= max_odds and p >= min_prob and ev_y >= min_ev and ev_y <= max_ev:
                    vy += 1
            else:
                if on >= min_odds and on <= max_odds and (1.0 - p) >= min_prob and ev_n >= min_ev and ev_n <= max_ev:
                    vn += 1
        side = -1
        if vy >= min_votes and vy > vn:
            ev_m = p_mean * oy
            if oy >= min_odds and oy <= max_odds and p_mean >= min_prob and ev_m >= min_ev and ev_m <= max_ev:
                side, odds = 1, oy
        elif vn >= min_votes and vn > vy:
            ev_m = (1.0 - p_mean) * on
            if on >= min_odds and on <= max_odds and (1.0 - p_mean) >= min_prob and ev_m >= min_ev and ev_m <= max_ev:
                side, odds = 0, on
        if side < 0:
            continue
        won = (y_arr[i] == side)
        pnl = (odds - 1.0) if won else -1.0
        pnls.append(pnl)
        if won:
            wins += 1
        fold_pnls[min(2, i // 300)] += pnl

    nb = len(pnls)
    if nb == 0:
        return {"bets": 0, "wins": 0, "sr": 0.0, "pnl": 0.0, "roi": 0.0, "dd": 0.0, "folds": [0.0, 0.0, 0.0], "pos_folds": 0}
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(peak - cum))
    net = float(cum[-1])
    return {
        "bets": nb,
        "wins": wins,
        "sr": round(wins / nb * 100.0, 1),
        "pnl": round(net, 2),
        "roi": round(net / nb * 100.0, 2),
        "dd": round(dd, 2),
        "folds": [round(x, 2) for x in fold_pnls],
        "pos_folds": sum(1 for x in fold_pnls if x > 0),
    }


def main():
    t0 = time.time()
    clean_df, X47, X57, X85, X109 = build_or_load_epl_vnext_features(force_rebuild=False)
    n = len(clean_df)
    val_start, val_end = n - 1200, n - 300
    assert (val_end - val_start) == 900

    y_h = clean_df["FT_HomeScore"].values.astype(int)
    y_a = clean_df["FT_AwayScore"].values.astype(int)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)

    val_df = clean_df.iloc[val_start:val_end].reset_index(drop=True)
    y_ov_v = y_ov[val_start:val_end]
    y_bt_v = y_bt[val_start:val_end]
    o_ov_v = pd.to_numeric(val_df["OU25_Over"], errors="coerce").values
    o_un_v = pd.to_numeric(val_df["OU25_Under"], errors="coerce").values
    o_by_v = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").values
    o_bn_v = pd.to_numeric(val_df["BTTS_No"], errors="coerce").values

    # Devigged closing market probabilities on 900-Val (strictly for Law 11 scoring & StructDC cross-market inputs)
    p_mkt_ov = np.full(900, np.nan)
    p_mkt_bt = np.full(900, np.nan)
    p1_v = np.full(900, np.nan)
    px_v = np.full(900, np.nan)
    p2_v = np.full(900, np.nan)

    for i, r in val_df.iterrows():
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1_v[i], px_v[i], p2_v[i] = devig_power_odds([o1, ox, o2])
        if math.isfinite(o_ov_v[i]) and math.isfinite(o_un_v[i]) and o_ov_v[i] > 1.01 and o_un_v[i] > 1.01:
            p_mkt_ov[i] = devig_power_odds([o_ov_v[i], o_un_v[i]])[0]
        if math.isfinite(o_by_v[i]) and math.isfinite(o_bn_v[i]) and o_by_v[i] > 1.01 and o_bn_v[i] > 1.01:
            p_mkt_bt[i] = devig_power_odds([o_by_v[i], o_bn_v[i]])[0]

    m_ov = np.isfinite(p_mkt_ov)
    m_bt = np.isfinite(p_mkt_bt)
    mkt_ov_br = brier_score_loss(y_ov_v[m_ov], p_mkt_ov[m_ov])
    mkt_ov_ll = log_loss(y_ov_v[m_ov], p_mkt_ov[m_ov])
    mkt_bt_br = brier_score_loss(y_bt_v[m_bt], p_mkt_bt[m_bt])
    mkt_bt_ll = log_loss(y_bt_v[m_bt], p_mkt_bt[m_bt])

    print("=" * 95)
    print("EPL vNEXT — STRICT 900-VAL BENCHMARK (ZERO TEST-300 CONTACT)")
    print(f"  Market OU2.5 (n={m_ov.sum()}): Brier={mkt_ov_br:.5f} | LogLoss={mkt_ov_ll:.5f}")
    print(f"  Market BTTS  (n={m_bt.sum()}): Brier={mkt_bt_br:.5f} | LogLoss={mkt_bt_ll:.5f}")
    print("=" * 95)

    # 1. Cross-Market Empirical-Rho Structural DC Sweep on 900-Val
    print("\n[1] EMPIRICAL-RHO CROSS-MARKET STRUCTDC SWEEP ON 900-VAL")
    sdc_tot_preds = {}
    best_rho_tot, best_br_tot = -0.04, 999.0
    for rho_t in [-0.12, -0.08, -0.04, 0.00, 0.04]:
        arr = np.array([solve_struct_dc_totals_from_1x2_btts(p1_v[i], px_v[i], p2_v[i], p_mkt_bt[i], rho=rho_t) for i in range(900)])
        br = brier_score_loss(y_ov_v[m_ov], arr[m_ov])
        ll = log_loss(y_ov_v[m_ov], arr[m_ov])
        bps = (br - mkt_ov_br) * 10000
        print(f"  StructDC(1X2+BTTS -> OU2.5, rho={rho_t:+.2f}): Brier={br:.5f} ({bps:+6.1f} bps) | LL={ll:.5f} | std={np.std(arr):.4f}")
        sdc_tot_preds[rho_t] = arr
        if br < best_br_tot:
            best_br_tot, best_rho_tot = br, rho_t

    sdc_bt_preds = {}
    best_rho_bt, best_br_bt = -0.10, 999.0
    for rho_b in [-0.18, -0.14, -0.10, -0.06, -0.02]:
        arr = np.array([solve_struct_dc_btts_from_1x2_ou25(p1_v[i], px_v[i], p2_v[i], p_mkt_ov[i], rho=rho_b) for i in range(900)])
        br = brier_score_loss(y_bt_v[m_bt], arr[m_bt])
        ll = log_loss(y_bt_v[m_bt], arr[m_bt])
        bps = (br - mkt_bt_br) * 10000
        print(f"  StructDC(1X2+OU2.5 -> BTTS, rho={rho_b:+.2f}): Brier={br:.5f} ({bps:+6.1f} bps) | LL={ll:.5f} | std={np.std(arr):.4f}")
        sdc_bt_preds[rho_b] = arr
        if br < best_br_bt:
            best_br_bt, best_rho_bt = br, rho_b

    # 2. Expanding 3-Fold (3x300 = 900) Multi-Family ML Tournament
    print("\n[2] EXPANDING 3-FOLD (900-VAL) MULTI-FAMILY TOURNAMENT (TWO-SPEED RECENCY + ALPHA STACK)")
    X_MAP = {"X47": X47, "X57": X57, "X85": X85, "X109": X109}
    tot_models: Dict[str, np.ndarray] = {}
    bt_models: Dict[str, np.ndarray] = {}

    tot_specs = [
        ("LGBPois-X57-hl1.2", "lgbp", "X57", 1.2),
        ("LGBPois-X85-hl1.2", "lgbp", "X85", 1.2),
        ("LGBPois-X85-hl2.0", "lgbp", "X85", 2.0),
        ("LGBPois-X85-hl3.5", "lgbp", "X85", 3.5),
        ("LGBPois-X109-hl3.5", "lgbp", "X109", 3.5),
        ("XGBPois-X57-hl2.0", "xgbp", "X57", 2.0),
        ("XGBPois-X85-hl2.0", "xgbp", "X85", 2.0),
        ("XGBPois-X85-hl3.5", "xgbp", "X85", 3.5),
        ("XGBPois-X109-hl3.5", "xgbp", "X109", 3.5),
        ("CatBin-X57-hl2.0", "catb", "X57", 2.0),
        ("CatBin-X85-hl2.0", "catb", "X85", 2.0),
        ("CatBin-X85-hl3.5", "catb", "X85", 3.5),
        ("CatBin-X109-hl3.5", "catb", "X109", 3.5),
        ("LGBBin-X85-hl1.2", "lgbb", "X85", 1.2),
        ("LGBBin-X85-hl2.0", "lgbb", "X85", 2.0),
        ("ET-X85-hl3.5", "et", "X85", 3.5),
        ("ET-X109-hl3.5", "et", "X109", 3.5),
        ("ENet-X57-hl3.5", "enet", "X57", 3.5),
        ("ENet-X85-hl3.5", "enet", "X85", 3.5),
    ]

    bt_specs = [
        ("XGBFact-X57-hl1.2", "xgbf", "X57", 1.2),
        ("XGBFact-X85-hl1.2", "xgbf", "X85", 1.2),
        ("XGBFact-X85-hl2.0", "xgbf", "X85", 2.0),
        ("XGBFact-X85-hl3.5", "xgbf", "X85", 3.5),
        ("XGBFact-X109-hl3.5", "xgbf", "X109", 3.5),
        ("LGBFact-X57-hl2.0", "lgbf", "X57", 2.0),
        ("LGBFact-X85-hl2.0", "lgbf", "X85", 2.0),
        ("LGBFact-X85-hl3.5", "lgbf", "X85", 3.5),
        ("ETFact-X85-hl3.5", "etf", "X85", 3.5),
        ("ETFact-X109-hl3.5", "etf", "X109", 3.5),
        ("RFFact-X85-hl3.5", "rff", "X85", 3.5),
        ("LogFact-X57-hl2.0", "logf", "X57", 2.0),
        ("LogFact-X85-hl2.0", "logf", "X85", 2.0),
        ("LogFact-X85-hl3.5", "logf", "X85", 3.5),
        ("CatBin-X47-hl2.0", "catb", "X47", 2.0),
        ("CatBin-X57-hl2.0", "catb", "X57", 2.0),
        ("CatBin-X85-hl2.0", "catb", "X85", 2.0),
        ("CatBin-X85-hl3.5", "catb", "X85", 3.5),
        ("ENet-X85-hl3.5", "enet", "X85", 3.5),
    ]

    for name, _, _, _ in tot_specs:
        tot_models[name] = np.zeros(900)
    for name, _, _, _ in bt_specs:
        bt_models[name] = np.zeros(900)

    folds = [(val_start, val_start + 300), (val_start + 300, val_start + 600), (val_start + 600, val_end)]
    for fi, (fs, fe) in enumerate(folds):
        ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
        w_map = {hl: compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=hl) for hl in (1.2, 2.0, 3.5)}
        s0, s1 = fi * 300, (fi + 1) * 300

        for name, fam, xk, hl in tot_specs:
            X = X_MAP[xk]
            w = w_map[hl]
            if fam == "lgbp":
                mh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X[:fs], y_h[:fs], sample_weight=w)
                ma = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X[:fs], y_a[:fs], sample_weight=w)
                tot_models[name][s0:s1] = lambdas_to_probs(mh.predict(X[fs:fe]), ma.predict(X[fs:fe]), rho=-0.08)["p_over25"]
            elif fam == "xgbp":
                mh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X[:fs], y_h[:fs], sample_weight=w)
                ma = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X[:fs], y_a[:fs], sample_weight=w)
                tot_models[name][s0:s1] = lambdas_to_probs(mh.predict(X[fs:fe]), ma.predict(X[fs:fe]), rho=-0.08)["p_over25"]
            elif fam == "catb":
                m = CatBoostClassifier(iterations=240, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X[:fs], y_ov[:fs], sample_weight=w)
                tot_models[name][s0:s1] = m.predict_proba(X[fs:fe])[:, 1]
            elif fam == "lgbb":
                m = lgb.LGBMClassifier(n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4, verbose=-1).fit(X[:fs], y_ov[:fs], sample_weight=w)
                tot_models[name][s0:s1] = m.predict_proba(X[fs:fe])[:, 1]
            elif fam == "et":
                m = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_ov[:fs], sample_weight=w)
                tot_models[name][s0:s1] = m.predict_proba(X[fs:fe])[:, 1]
            elif fam == "enet":
                m = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.04, max_iter=350)).fit(X[:fs], y_ov[:fs], logisticregression__sample_weight=w)
                tot_models[name][s0:s1] = m.predict_proba(X[fs:fe])[:, 1]

        for name, fam, xk, hl in bt_specs:
            X = X_MAP[xk]
            w = w_map[hl]
            if fam == "xgbf":
                mh = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X[:fs], y_h1[:fs], sample_weight=w)
                ma = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X[:fs], y_a1[:fs], sample_weight=w)
                bt_models[name][s0:s1] = mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1]
            elif fam == "lgbf":
                mh = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4, verbose=-1).fit(X[:fs], y_h1[:fs], sample_weight=w)
                ma = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4, verbose=-1).fit(X[:fs], y_a1[:fs], sample_weight=w)
                bt_models[name][s0:s1] = mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1]
            elif fam == "etf":
                mh = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_h1[:fs], sample_weight=w)
                ma = ExtraTreesClassifier(n_estimators=260, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=43, n_jobs=4).fit(X[:fs], y_a1[:fs], sample_weight=w)
                bt_models[name][s0:s1] = mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1]
            elif fam == "rff":
                mh = RandomForestClassifier(n_estimators=240, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(X[:fs], y_h1[:fs], sample_weight=w)
                ma = RandomForestClassifier(n_estimators=240, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=43, n_jobs=4).fit(X[:fs], y_a1[:fs], sample_weight=w)
                bt_models[name][s0:s1] = mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1]
            elif fam == "logf":
                mh = make_pipeline(StandardScaler(), LogisticRegression(C=0.04, max_iter=300)).fit(X[:fs], y_h1[:fs], logisticregression__sample_weight=w)
                ma = make_pipeline(StandardScaler(), LogisticRegression(C=0.04, max_iter=300)).fit(X[:fs], y_a1[:fs], logisticregression__sample_weight=w)
                bt_models[name][s0:s1] = mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1]
            elif fam == "catb":
                m = CatBoostClassifier(iterations=240, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X[:fs], y_bt[:fs], sample_weight=w)
                bt_models[name][s0:s1] = m.predict_proba(X[fs:fe])[:, 1]
            elif fam == "enet":
                m = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.04, max_iter=350)).fit(X[:fs], y_bt[:fs], logisticregression__sample_weight=w)
                bt_models[name][s0:s1] = m.predict_proba(X[fs:fe])[:, 1]
        print(f"  Fold {fi+1}/3 complete ({time.time()-t0:.1f}s)")

    # Add best StructDC models into pools for calibration/betting comparison
    tot_models[f"StructDC_Tot(rho={best_rho_tot:+.2f})"] = sdc_tot_preds[best_rho_tot]
    bt_models[f"StructDC_BT(rho={best_rho_bt:+.2f})"] = sdc_bt_preds[best_rho_bt]

    # Print individual model scoreboards (with Anti-Flat-Std Guard: std >= 0.035)
    print("\n[3] INDIVIDUAL TOTALS MODELS ON 900-VAL (Anti-Flat-Std Guard: std >= 0.035)")
    no_gate = np.zeros(900, dtype=bool)
    tot_rank = []
    for name, pr in tot_models.items():
        br = brier_score_loss(y_ov_v[m_ov], pr[m_ov])
        ll = log_loss(y_ov_v[m_ov], np.clip(pr[m_ov], 1e-4, 1 - 1e-4))
        std = float(np.std(pr))
        res = eval_stream_bets(pr, y_ov_v, o_ov_v, o_un_v, no_gate, min_ev=1.04, max_ev=1.15, min_odds=1.50, max_odds=2.30, min_prob=0.48)
        flag = "FLAT-BAN" if std < 0.035 else "OK"
        tot_rank.append((br, name, std, (br - mkt_ov_br) * 10000, ll, res, flag))
    tot_rank.sort(key=lambda x: x[0])
    for br, name, std, bps, ll, res, flag in tot_rank:
        print(f"  {name:<26s} | Brier={br:.5f} ({bps:+6.1f} bps) | LL={ll:.5f} | std={std:.4f} [{flag:<8s}] | EV[1.04-1.15]: {res['bets']:3d}b {res['sr']:5.1f}% {res['pnl']:+6.2f}u ({res['roi']:+6.2f}%) F={res['folds']}")

    print("\n[4] INDIVIDUAL BTTS MODELS ON 900-VAL (Anti-Flat-Std Guard: std >= 0.035)")
    bt_rank = []
    for name, pr in bt_models.items():
        br = brier_score_loss(y_bt_v[m_bt], pr[m_bt])
        ll = log_loss(y_bt_v[m_bt], np.clip(pr[m_bt], 1e-4, 1 - 1e-4))
        std = float(np.std(pr))
        res = eval_stream_bets(pr, y_bt_v, o_by_v, o_bn_v, no_gate, min_ev=1.04, max_ev=1.15, min_odds=1.50, max_odds=2.40, min_prob=0.48)
        flag = "FLAT-BAN" if std < 0.035 else "OK"
        bt_rank.append((br, name, std, (br - mkt_bt_br) * 10000, ll, res, flag))
    bt_rank.sort(key=lambda x: x[0])
    for br, name, std, bps, ll, res, flag in bt_rank:
        print(f"  {name:<26s} | Brier={br:.5f} ({bps:+6.1f} bps) | LL={ll:.5f} | std={std:.4f} [{flag:<8s}] | EV[1.04-1.15]: {res['bets']:3d}b {res['sr']:5.1f}% {res['pnl']:+6.2f}u ({res['roi']:+6.2f}%) F={res['folds']}")

    # 5. Cross-Market Display Calibration Blends on 900-Val (StructDC + Top-4 ML)
    top4_tot_ml = [x[1] for x in tot_rank if not x[1].startswith("StructDC") and x[2] >= 0.035][:4]
    top4_bt_ml = [x[1] for x in bt_rank if not x[1].startswith("StructDC") and x[2] >= 0.035][:4]
    ml_tot_avg = np.mean([tot_models[k] for k in top4_tot_ml], axis=0)
    ml_bt_avg = np.mean([bt_models[k] for k in top4_bt_ml], axis=0)

    print(f"\n[5] DISPLAY CALIBRATION BLENDS ON 900-VAL (Top-4 High-Std ML + Empirical-Rho StructDC)")
    print(f"  Top-4 Totals ML: {top4_tot_ml}")
    for w_s in [1.0, 0.85, 0.70, 0.50, 0.30, 0.0]:
        bl = w_s * sdc_tot_preds[best_rho_tot] + (1.0 - w_s) * ml_tot_avg
        br = brier_score_loss(y_ov_v[m_ov], bl[m_ov])
        ll = log_loss(y_ov_v[m_ov], np.clip(bl[m_ov], 1e-4, 1 - 1e-4))
        print(f"    Totals Blend w_StructDC={w_s:.2f}: Brier={br:.5f} ({(br-mkt_ov_br)*10000:+6.1f} bps) | LL={ll:.5f} ({(ll-mkt_ov_ll)*10000:+6.1f} bps)")

    print(f"  Top-4 BTTS ML  : {top4_bt_ml}")
    for w_s in [1.0, 0.85, 0.70, 0.50, 0.30, 0.0]:
        bl = w_s * sdc_bt_preds[best_rho_bt] + (1.0 - w_s) * ml_bt_avg
        br = brier_score_loss(y_bt_v[m_bt], bl[m_bt])
        ll = log_loss(y_bt_v[m_bt], np.clip(bl[m_bt], 1e-4, 1 - 1e-4))
        print(f"    BTTS   Blend w_StructDC={w_s:.2f}: Brier={br:.5f} ({(br-mkt_bt_br)*10000:+6.1f} bps) | LL={ll:.5f} ({(ll-mkt_bt_ll)*10000:+6.1f} bps)")

    # 6. Discipline Gates & Consensus Sniper Sweep on 900-Val
    mw4_mask = compute_early_season_mask(clean_df, min_games=4)[val_start:val_end]
    min_pg_mask = compute_min_prior_games(clean_df)[val_start:val_end] < 15
    gates = {
        "None": np.zeros(900, dtype=bool),
        "MW1-4": mw4_mask,
        "Prior<15": min_pg_mask,
        "MW1-4+Prior<15": mw4_mask | min_pg_mask,
    }

    # Build top orthogonal K4 candidates (strictly std >= 0.035)
    elig_tot = [x[1] for x in tot_rank if x[2] >= 0.035 and not x[1].startswith("StructDC")][:8]
    elig_bt = [x[1] for x in bt_rank if x[2] >= 0.035 and not x[1].startswith("StructDC")][:8]

    print("\n[6] STRICT 900-VAL SNIPER CONSENSUS & GATE SWEEP (REQUIRE >=20 BETS & 3/3 POSITIVE FOLDS)")
    # Test pure StructDC + K4 panels for Totals
    best_tot_cfgs = []
    tot_panels = {"StructDC_Pure": [sdc_tot_preds[best_rho_tot]]}
    for comb in itertools.combinations(elig_tot[:6], 4):
        fams = {c.split("-")[0] for c in comb}
        if len(fams) >= 3:
            tot_panels["+".join(comb)] = [tot_models[c] for c in comb]

    for pname, plist in tot_panels.items():
        mv_opts = [1] if len(plist) == 1 else [3, 4]
        for mv in mv_opts:
            for gname, gmask in gates.items():
                for min_ev in [1.03, 1.04, 1.05]:
                    for max_ev in [1.12, 1.15, 1.25]:
                        for max_o in [2.15, 2.30, 2.50]:
                            for min_p in [0.46, 0.50]:
                                res = eval_consensus_panel(plist, y_ov_v, o_ov_v, o_un_v, gmask, mv, min_ev, max_ev, 1.50, max_o, min_p)
                                if res["bets"] >= 20 and res["pos_folds"] == 3 and res["pnl"] > 0:
                                    score = res["pnl"] - 0.5 * res["dd"]
                                    best_tot_cfgs.append((score, pname, mv, gname, min_ev, max_ev, max_o, min_p, res))

    best_tot_cfgs.sort(key=lambda x: x[0], reverse=True)
    print(f"  TOTALS qualifying 3/3-fold configs: {len(best_tot_cfgs)}")
    for item in best_tot_cfgs[:8]:
        sc, pname, mv, gname, mev, xev, xo, mp, r = item
        print(f"    {pname[:46]:<46s} v={mv} G={gname:<6s} EV[{mev:.2f},{xev:.2f}] O<={xo:.2f} p>={mp:.2f} -> {r['bets']:3d}b {r['sr']:5.1f}% {r['pnl']:+6.2f}u ({r['roi']:+6.2f}%) DD={r['dd']:4.2f} F={r['folds']}")

    best_bt_cfgs = []
    bt_panels = {"StructDC_Pure": [sdc_bt_preds[best_rho_bt]]}
    for comb in itertools.combinations(elig_bt[:6], 4):
        fams = {c.split("-")[0] for c in comb}
        if len(fams) >= 3:
            bt_panels["+".join(comb)] = [bt_models[c] for c in comb]

    for pname, plist in bt_panels.items():
        mv_opts = [1] if len(plist) == 1 else [3, 4]
        for mv in mv_opts:
            for gname, gmask in gates.items():
                for min_ev in [1.03, 1.04, 1.05]:
                    for max_ev in [1.12, 1.15, 1.25]:
                        for max_o in [2.15, 2.30, 2.50]:
                            for min_p in [0.46, 0.50]:
                                res = eval_consensus_panel(plist, y_bt_v, o_by_v, o_bn_v, gmask, mv, min_ev, max_ev, 1.50, max_o, min_p)
                                if res["bets"] >= 20 and res["pos_folds"] == 3 and res["pnl"] > 0:
                                    score = res["pnl"] - 0.5 * res["dd"]
                                    best_bt_cfgs.append((score, pname, mv, gname, min_ev, max_ev, max_o, min_p, res))

    best_bt_cfgs.sort(key=lambda x: x[0], reverse=True)
    print(f"  BTTS   qualifying 3/3-fold configs: {len(best_bt_cfgs)}")
    for item in best_bt_cfgs[:8]:
        sc, pname, mv, gname, mev, xev, xo, mp, r = item
        print(f"    {pname[:46]:<46s} v={mv} G={gname:<6s} EV[{mev:.2f},{xev:.2f}] O<={xo:.2f} p>={mp:.2f} -> {r['bets']:3d}b {r['sr']:5.1f}% {r['pnl']:+6.2f}u ({r['roi']:+6.2f}%) DD={r['dd']:4.2f} F={r['folds']}")

    out_summary = {
        "market_val900": {
            "ou25_n": int(m_ov.sum()), "ou25_brier": round(mkt_ov_br, 5), "ou25_ll": round(mkt_ov_ll, 5),
            "btts_n": int(m_bt.sum()), "btts_brier": round(mkt_bt_br, 5), "btts_ll": round(mkt_bt_ll, 5),
        },
        "best_rho_tot": best_rho_tot,
        "best_rho_bt": best_rho_bt,
        "top4_tot_ml": top4_tot_ml,
        "top4_bt_ml": top4_bt_ml,
        "top_totals_configs": [
            {"panel": x[1], "min_votes": x[2], "gate": x[3], "min_ev": x[4], "max_ev": x[5], "max_odds": x[6], "min_prob": x[7], "metrics": x[8]}
            for x in best_tot_cfgs[:5]
        ],
        "top_btts_configs": [
            {"panel": x[1], "min_votes": x[2], "gate": x[3], "min_ev": x[4], "max_ev": x[5], "max_odds": x[6], "min_prob": x[7], "metrics": x[8]}
            for x in best_bt_cfgs[:5]
        ],
    }
    out_path = VNEXT_DATA_DIR / "val900_tournament_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(f"\nSaved 900-Val tournament results -> {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
