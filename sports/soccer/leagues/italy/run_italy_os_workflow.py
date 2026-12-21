"""
sports/soccer/leagues/italy/run_italy_os_workflow.py
========================================================================================
Master Quantitative Operating System Workflow — Italy Serie A & Italy Serie B
========================================================================================
1. Creates canonical league workspaces:
     - sports/soccer/leagues/italy/serie_a/{data,models,reports,research,scripts}
     - sports/soccer/leagues/italy/serie_b/{data,models,reports,research,scripts}
2. Extracts read-only slices from `sports/soccer/data/soccer_historical.csv` and runs
   `data_sanitizer.py` (canonical deduplication, purity filter, odds sanitization).
3. Partitions strictly 3-way: Train -> Validation (300) -> Blind Test (300).
4. Cycles through ALL prediction model families & hyperparameter grids STRICTLY on
   Validation (`val_slate.csv`, ZERO test-set snooping!):
     - Time-Decayed Dixon-Coles MLE: xi x l2_reg grid
     - Opponent-Adjusted UniversalDomainTracker + HistGBDT Poisson Regressors grid
     - Opponent-Adjusted UniversalDomainTracker + HistGBDT Direct Binary Classifiers
     - Opponent-Adjusted UniversalDomainTracker + L2 Logistic Regression (Elo/Form)
     - Validation-Optimal Ensemble Blend (DC MLE + GBDT + Linear) + Platt Calibration
5. Evaluates the Validation Champion ONCE on the blind `test_slate_300.csv` under
   Unified Policy A Staking Rules (Odds >= 1.50, Flat 1.0u, Zero Imputation).
6. Generates canonical 3-sheet Master Excel Audit Workbooks (`workbook_standardizer.py`),
   Interactive Dual-Chart Equity Visualizers (`visualizer_builder.py`), Model Tournament
   CSV, Actionable Bet Ledger CSV, and League READMEs.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.preprocessing import StandardScaler

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.clean_walkforward_auditor import extract_tracker_features
from sports.soccer.engine.data_sanitizer import sanitize_league_dataset
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.probability_gates import (
    calculate_portfolio_metrics,
    evaluate_btts_bet,
    evaluate_double_chance_bet,
    evaluate_totals_bet,
)
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    calculate_dutch_1x2,
    devig_power_odds,
    extract_1x2_from_matrix,
)
from sports.soccer.engine.universal_tracker import UNIVERSAL_FEATURE_COLS, UniversalDomainTracker
from sports.soccer.engine.visualizer_builder import build_interactive_visualizer_html
from sports.soccer.engine.workbook_standardizer import build_canonical_audit_workbook

CENTRAL_CSV = WORKSPACE_ROOT / "sports/soccer/data/soccer_historical.csv"
ITALY_ROOT = WORKSPACE_ROOT / "sports/soccer/leagues/italy"

ITALY_SPECS = {
    "serie_a": {
        "display": "Italy Serie A",
        "comp_name": "Serie A",
        "tier": "Tier 1 Core Marquee (Rank #17)",
        "dir": ITALY_ROOT / "serie_a",
        "clean_csv": "serie_a_clean.csv",
        "wb_name": "serie_a_season_audit_300_matches.xlsx",
        "html_name": "serie_a_interactive_equity_visualizer.html",
        "league_size": 20,
    },
    "serie_b": {
        "display": "Italy Serie B",
        "comp_name": "Serie B",
        "tier": "Tier 2 High-Integrity Secondary (Rank #46)",
        "dir": ITALY_ROOT / "serie_b",
        "clean_csv": "serie_b_clean.csv",
        "wb_name": "serie_b_season_audit_300_matches.xlsx",
        "html_name": "serie_b_interactive_equity_visualizer.html",
        "league_size": 20,
    },
}


def _safe_float(v) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else np.nan
    except Exception:
        return np.nan


def _rolling_dc_mle(
    df_all: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    xi: float,
    l2_reg: float,
    refit_step: int = 30,
) -> Tuple[pd.DataFrame, float]:
    preds = []
    last_rho = -0.10
    for block_start in range(start_idx, end_idx, refit_step):
        block_end = min(block_start + refit_step, end_idx)
        hist = df_all.iloc[max(0, block_start - 2200) : block_start]
        dc = TimeDecayedDixonColesMLE(xi=xi, l2_reg=l2_reg)
        dc.fit(
            home_teams=hist["HomeTeam"].values,
            away_teams=hist["AwayTeam"].values,
            hg=hist["FT_HomeScore"].values.astype(int),
            ag=hist["FT_AwayScore"].values.astype(int),
            dates=hist["Date_Clean"],
        )
        last_rho = float(dc.rho_)
        block_df = df_all.iloc[block_start:block_end]
        for _, r in block_df.iterrows():
            preds.append(dc.predict_match(r["HomeTeam"], r["AwayTeam"]))
    return pd.DataFrame(preds), last_rho


def _platt_calibrate(p_val: np.ndarray, y_val: np.ndarray, p_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slope-Protected Temperature Scaling (ZERO Platt slope collapse!).
    Fits ONLY a single temperature scalar T in [0.65, 1.50] on Validation Log-Loss:
        p_cal = sigmoid(logit(p) / T)
    Preserves exact probability ranking, full spread, and prevents 300-match validation
    noise from flattening BTTS or Over 2.5 into a constant line.
    """
    pv = np.clip(p_val, 1e-4, 1 - 1e-4)
    pt = np.clip(p_test, 1e-4, 1 - 1e-4)
    if len(np.unique(y_val)) < 2:
        return pv, pt
    zv = logit(pv)
    zt = logit(pt)
    base_ll = float(log_loss(y_val, pv))
    best_t, best_ll = 1.0, base_ll
    for t_val in np.linspace(0.70, 1.45, 31):
        cand = np.clip(expit(zv / t_val), 1e-4, 1 - 1e-4)
        ll = float(log_loss(y_val, cand))
        if ll < best_ll - 1e-4:
            best_ll = ll
            best_t = float(t_val)
    return (
        np.clip(expit(zv / best_t), 1e-4, 1 - 1e-4),
        np.clip(expit(zt / best_t), 1e-4, 1 - 1e-4),
    )


def _market_calibration_scorecard(test_df: pd.DataFrame, p1x, px2, pov, pbtts) -> Tuple[List[List], Dict]:
    c_rows = []
    cal_dict = {}
    y1x = (test_df["FT_HomeScore"].values >= test_df["FT_AwayScore"].values).astype(int)
    yx2 = (test_df["FT_AwayScore"].values >= test_df["FT_HomeScore"].values).astype(int)
    yov = ((test_df["FT_HomeScore"].values + test_df["FT_AwayScore"].values) >= 3).astype(int)
    ybtts = ((test_df["FT_HomeScore"].values >= 1) & (test_df["FT_AwayScore"].values >= 1)).astype(int)

    # Market implied probabilities
    mkt_1x, mkt_x2, mkt_ov, mkt_btts = [], [], [], []
    for _, r in test_df.iterrows():
        o1, ox, o2 = _safe_float(r.get("FT_HomeOdds")), _safe_float(r.get("FT_DrawOdds")), _safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p = devig_power_odds([o1, ox, o2])
            mkt_1x.append(p[0] + p[1])
            mkt_x2.append(p[1] + p[2])
        else:
            mkt_1x.append(np.nan)
            mkt_x2.append(np.nan)

        oo, ou = _safe_float(r.get("OU25_Over")), _safe_float(r.get("OU25_Under"))
        if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01:
            mkt_ov.append(devig_power_odds([oo, ou])[0])
        else:
            mkt_ov.append(np.nan)

        by, bn = _safe_float(r.get("BTTS_Yes")), _safe_float(r.get("BTTS_No"))
        if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01:
            mkt_btts.append(devig_power_odds([by, bn])[0])
        else:
            mkt_btts.append(np.nan)

    for label, y, pm, pk in [
        ("Double Chance 1X", y1x, np.asarray(p1x), np.asarray(mkt_1x)),
        ("Double Chance X2", yx2, np.asarray(px2), np.asarray(mkt_x2)),
        ("Totals Over 2.5",  yov, np.asarray(pov), np.asarray(mkt_ov)),
        ("BTTS Yes",         ybtts, np.asarray(pbtts), np.asarray(mkt_btts)),
    ]:
        m = np.isfinite(pk) & np.isfinite(pm)
        n_m = int(m.sum())
        if n_m < 20:
            continue
        bm_mod = float(brier_score_loss(y[m], pm[m]))
        bm_mkt = float(brier_score_loss(y[m], pk[m]))
        ll_mod = float(log_loss(y[m], np.clip(pm[m], 1e-4, 1 - 1e-4)))
        ll_mkt = float(log_loss(y[m], np.clip(pk[m], 1e-4, 1 - 1e-4)))
        beats = (bm_mod < bm_mkt) and (ll_mod < ll_mkt)
        cal_dict[label] = {
            "n": n_m,
            "brier_mod": round(bm_mod, 4),
            "brier_mkt": round(bm_mkt, 4),
            "ll_mod": round(ll_mod, 4),
            "ll_mkt": round(ll_mkt, 4),
            "beats": bool(beats),
        }
        c_rows.append([
            label,
            n_m,
            f"{bm_mod:.4f}",
            f"{bm_mkt:.4f}",
            f"{ll_mod:.4f}",
            f"{ll_mkt:.4f}",
            "PASS (Beats Market)" if beats else "NO (Market Sharper)",
        ])
    return c_rows, cal_dict


def run_italy_league(league_key: str, raw_italy_df: pd.DataFrame) -> Dict:
    spec = ITALY_SPECS[league_key]
    ldir = spec["dir"]
    data_dir = ldir / "data"
    reports_dir = ldir / "reports"
    for sub in ("data", "models", "reports", "research", "scripts"):
        (ldir / sub).mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 105)
    print(f"🏛️  OPERATING SYSTEM WORKFLOW: {spec['display']} | {spec['tier']}")
    print("=" * 105)

    # 1. Extract & Sanitize
    sub_raw = raw_italy_df[raw_italy_df["Competition"] == spec["comp_name"]].copy()
    clean_df, san_stats = sanitize_league_dataset(sub_raw, league_key=league_key)
    clean_df = clean_df.dropna(subset=["FT_HomeScore", "FT_AwayScore"]).reset_index(drop=True)
    clean_df.to_csv(data_dir / spec["clean_csv"], index=False)

    n = len(clean_df)
    val_size = 300
    test_size = 300
    val_start = n - val_size - test_size
    test_start = n - test_size

    train_df = clean_df.iloc[:val_start].copy().reset_index(drop=True)
    val_df = clean_df.iloc[val_start:test_start].copy().reset_index(drop=True)
    test_df = clean_df.iloc[test_start:].copy().reset_index(drop=True)

    train_df.to_csv(data_dir / "train_slate.csv", index=False)
    val_df.to_csv(data_dir / "val_slate.csv", index=False)
    test_df.to_csv(data_dir / "test_slate_300.csv", index=False)

    print(
        f"  [1/5] Sanitized {n:,} matches (dups_dropped={san_stats['dups_dropped']}, "
        f"ou25_nulled={san_stats['ou25_nulled']}, btts_nulled={san_stats['btts_nulled']})"
    )
    print(
        f"        3-Way Split: Train={len(train_df):,} | Val={len(val_df)} "
        f"({val_df['Date'].iloc[0]} -> {val_df['Date'].iloc[-1]}) | "
        f"Blind Test={len(test_df)} ({test_df['Date'].iloc[0]} -> {test_df['Date'].iloc[-1]})"
    )

    # 2. Build Opponent-Adjusted UniversalDomainTracker Features (strictly chronological)
    print("  [2/5] Computing Opponent-Adjusted UniversalDomainTracker features (Elo + EWMA + Law 4 Rest)...")
    X_all = extract_tracker_features(clean_df, league_size=spec["league_size"])
    X_tr, X_va, X_te = X_all[:val_start], X_all[val_start:test_start], X_all[test_start:]

    y_h_tr, y_a_tr = train_df["FT_HomeScore"].values.astype(float), train_df["FT_AwayScore"].values.astype(float)
    y_h_va, y_a_va = val_df["FT_HomeScore"].values.astype(float), val_df["FT_AwayScore"].values.astype(float)
    y_h_te, y_a_te = test_df["FT_HomeScore"].values.astype(float), test_df["FT_AwayScore"].values.astype(float)

    y1x_tr = (y_h_tr >= y_a_tr).astype(int)
    yx2_tr = (y_a_tr >= y_h_tr).astype(int)
    yov_tr = ((y_h_tr + y_a_tr) >= 3).astype(int)
    ybtts_tr = ((y_h_tr >= 1) & (y_a_tr >= 1)).astype(int)

    y1x_va = (y_h_va >= y_a_va).astype(int)
    yx2_va = (y_a_va >= y_h_va).astype(int)
    yov_va = ((y_h_va + y_a_va) >= 3).astype(int)
    ybtts_va = ((y_h_va >= 1) & (y_a_va >= 1)).astype(int)

    # 3. Validation-Only Multi-Model & Parameter Sweep Tournament
    print("  [3/5] Running Validation-Only Multi-Model & Parameter Tournament (ZERO Test Snooping)...")
    tournament_rows = []

    # 3A. Dixon-Coles MLE Grid (xi x l2_reg) on Validation
    dc_grid = [(0.0010, 1.2), (0.0018, 1.8), (0.0030, 1.8), (0.0018, 3.0)]
    best_dc_cfg = None
    best_dc_val_ll = 999.0
    best_dc_val_df = None
    best_dc_rho = -0.10

    for xi, l2 in dc_grid:
        dc_va_df, rho_v = _rolling_dc_mle(clean_df, val_start, test_start, xi=xi, l2_reg=l2, refit_step=30)
        ll_1x = float(log_loss(y1x_va, np.clip(dc_va_df["p_1x"].values, 1e-4, 1 - 1e-4)))
        ll_x2 = float(log_loss(yx2_va, np.clip(dc_va_df["p_x2"].values, 1e-4, 1 - 1e-4)))
        ll_ov = float(log_loss(yov_va, np.clip(dc_va_df["p_over25"].values, 1e-4, 1 - 1e-4)))
        ll_bt = float(log_loss(ybtts_va, np.clip(dc_va_df["p_btts_yes"].values, 1e-4, 1 - 1e-4)))
        avg_ll = (ll_1x + ll_x2 + ll_ov + ll_bt) / 4.0
        tournament_rows.append({
            "Model_Family": "Dixon-Coles MLE",
            "Params": f"xi={xi}, l2={l2}, rho={rho_v:+.3f}",
            "Val_LL_1X": round(ll_1x, 5), "Val_LL_X2": round(ll_x2, 5),
            "Val_LL_OU25": round(ll_ov, 5), "Val_LL_BTTS": round(ll_bt, 5),
            "Val_Avg_LL": round(avg_ll, 5),
        })
        if avg_ll < best_dc_val_ll:
            best_dc_val_ll = avg_ll
            best_dc_cfg = (xi, l2)
            best_dc_val_df = dc_va_df
            best_dc_rho = rho_v

    # Compute winning DC MLE on Blind Test (strictly expanding past window)
    dc_te_df, final_rho = _rolling_dc_mle(
        clean_df, test_start, n, xi=best_dc_cfg[0], l2_reg=best_dc_cfg[1], refit_step=30
    )

    # 3B. HistGBDT Poisson Regressor Grid (with exponential recency weights so 2022-2026 tempo dominates 2004 catenaccio)
    tr_days_ago = np.maximum(0.0, (train_df["Date_Clean"].max() - train_df["Date_Clean"]).dt.days.values.astype(float))
    sw_tr = np.exp(-0.0010 * tr_days_ago)
    sw_tr = sw_tr / np.mean(sw_tr)

    trva_dates = pd.concat([train_df["Date_Clean"], val_df["Date_Clean"]], ignore_index=True)
    trva_days_ago = np.maximum(0.0, (trva_dates.max() - trva_dates).dt.days.values.astype(float))
    sw_trva = np.exp(-0.0010 * trva_days_ago)
    sw_trva = sw_trva / np.mean(sw_trva)

    gbdt_grid = [
        (3, 0.03, 2.0, 200),
        (3, 0.05, 5.0, 180),
        (4, 0.03, 5.0, 180),
    ]
    best_gbdt_cfg = None
    best_gbdt_val_ll = 999.0
    best_gbdt_val_preds = None
    best_gbdt_te_preds = None

    for md, lr_v, l2_v, n_it in gbdt_grid:
        mh = HistGradientBoostingRegressor(loss="poisson", max_depth=md, learning_rate=lr_v, l2_regularization=l2_v, max_iter=n_it, random_state=42)
        ma = HistGradientBoostingRegressor(loss="poisson", max_depth=md, learning_rate=lr_v, l2_regularization=l2_v, max_iter=n_it, random_state=42)
        mh.fit(X_tr, y_h_tr, sample_weight=sw_tr)
        ma.fit(X_tr, y_a_tr, sample_weight=sw_tr)

        def _rates_to_probs(lh_arr, la_arr, rho_val):
            out = {"p_1x": [], "p_x2": [], "p_over25": [], "p_btts_yes": [], "lh": lh_arr, "la": la_arr}
            for lh, la in zip(lh_arr, la_arr):
                mat = build_dixon_coles_matrix(float(np.clip(lh, 0.15, 4.5)), float(np.clip(la, 0.15, 4.5)), rho=rho_val, max_goals=8)
                _, _, _, p1x, px2 = extract_1x2_from_matrix(mat)
                xi_g, yi_g = np.indices(mat.shape)
                out["p_1x"].append(p1x)
                out["p_x2"].append(px2)
                out["p_over25"].append(float(mat[(xi_g + yi_g) > 2.5].sum()))
                out["p_btts_yes"].append(float(mat[(xi_g >= 1) & (yi_g >= 1)].sum()))
            return {k: np.asarray(v) for k, v in out.items()}

        va_p = _rates_to_probs(mh.predict(X_va), ma.predict(X_va), best_dc_rho)
        ll_1x = float(log_loss(y1x_va, np.clip(va_p["p_1x"], 1e-4, 1 - 1e-4)))
        ll_x2 = float(log_loss(yx2_va, np.clip(va_p["p_x2"], 1e-4, 1 - 1e-4)))
        ll_ov = float(log_loss(yov_va, np.clip(va_p["p_over25"], 1e-4, 1 - 1e-4)))
        ll_bt = float(log_loss(ybtts_va, np.clip(va_p["p_btts_yes"], 1e-4, 1 - 1e-4)))
        avg_ll = (ll_1x + ll_x2 + ll_ov + ll_bt) / 4.0
        tournament_rows.append({
            "Model_Family": "HistGBDT Poisson",
            "Params": f"depth={md}, lr={lr_v}, l2={l2_v}",
            "Val_LL_1X": round(ll_1x, 5), "Val_LL_X2": round(ll_x2, 5),
            "Val_LL_OU25": round(ll_ov, 5), "Val_LL_BTTS": round(ll_bt, 5),
            "Val_Avg_LL": round(avg_ll, 5),
        })
        if avg_ll < best_gbdt_val_ll:
            best_gbdt_val_ll = avg_ll
            best_gbdt_cfg = (md, lr_v, l2_v, n_it)
            best_gbdt_val_preds = va_p
            # Refit on Train+Val before predicting Test (strictly zero test leakage, recency-weighted)
            X_trva = np.vstack([X_tr, X_va])
            mh.fit(X_trva, np.concatenate([y_h_tr, y_h_va]), sample_weight=sw_trva)
            ma.fit(X_trva, np.concatenate([y_a_tr, y_a_va]), sample_weight=sw_trva)
            best_gbdt_te_preds = _rates_to_probs(mh.predict(X_te), ma.predict(X_te), final_rho)

    # 3C. HistGBDT Direct Binary Classifiers (recency-weighted)
    clf_va, clf_te = {}, {}
    X_trva = np.vstack([X_tr, X_va])
    for key, ytr, yva in [("p_1x", y1x_tr, y1x_va), ("p_x2", yx2_tr, yx2_va), ("p_over25", yov_tr, yov_va), ("p_btts_yes", ybtts_tr, ybtts_va)]:
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, l2_regularization=5.0, max_iter=150, random_state=42)
        clf.fit(X_tr, ytr, sample_weight=sw_tr)
        clf_va[key] = np.clip(clf.predict_proba(X_va)[:, 1], 1e-4, 1 - 1e-4)
        clf.fit(X_trva, np.concatenate([ytr, yva]), sample_weight=sw_trva)
        clf_te[key] = np.clip(clf.predict_proba(X_te)[:, 1], 1e-4, 1 - 1e-4)
    ll_c = [
        float(log_loss(y1x_va, clf_va["p_1x"])),
        float(log_loss(yx2_va, clf_va["p_x2"])),
        float(log_loss(yov_va, clf_va["p_over25"])),
        float(log_loss(ybtts_va, clf_va["p_btts_yes"])),
    ]
    tournament_rows.append({
        "Model_Family": "HistGBDT Direct Clf",
        "Params": "depth=3, lr=0.03, l2=5.0",
        "Val_LL_1X": round(ll_c[0], 5), "Val_LL_X2": round(ll_c[1], 5),
        "Val_LL_OU25": round(ll_c[2], 5), "Val_LL_BTTS": round(ll_c[3], 5),
        "Val_Avg_LL": round(float(np.mean(ll_c)), 5),
    })

    # 3D. L2 Logistic Regression (Elo/Form Linear)
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    Xs_va = scaler.transform(X_va)
    Xs_trva = scaler.fit_transform(X_trva)
    Xs_te = scaler.transform(X_te)
    lr_va, lr_te = {}, {}
    for key, ytr, yva in [("p_1x", y1x_tr, y1x_va), ("p_x2", yx2_tr, yx2_va), ("p_over25", yov_tr, yov_va), ("p_btts_yes", ybtts_tr, ybtts_va)]:
        best_c, best_ll_lr, best_pv = 0.1, 999.0, None
        for c_val in (0.02, 0.1, 0.5):
            m = LogisticRegression(C=c_val, max_iter=500)
            m.fit(Xs_tr, ytr, sample_weight=sw_tr)
            pv = np.clip(m.predict_proba(Xs_va)[:, 1], 1e-4, 1 - 1e-4)
            lv = float(log_loss(yva, pv))
            if lv < best_ll_lr:
                best_ll_lr, best_c, best_pv = lv, c_val, pv
        lr_va[key] = best_pv
        m_full = LogisticRegression(C=best_c, max_iter=500)
        m_full.fit(Xs_trva, np.concatenate([ytr, yva]), sample_weight=sw_trva)
        lr_te[key] = np.clip(m_full.predict_proba(Xs_te)[:, 1], 1e-4, 1 - 1e-4)
    ll_lr = [
        float(log_loss(y1x_va, lr_va["p_1x"])),
        float(log_loss(yx2_va, lr_va["p_x2"])),
        float(log_loss(yov_va, lr_va["p_over25"])),
        float(log_loss(ybtts_va, lr_va["p_btts_yes"])),
    ]
    tournament_rows.append({
        "Model_Family": "Elo/Form Logistic",
        "Params": "L2-tuned on Val",
        "Val_LL_1X": round(ll_lr[0], 5), "Val_LL_X2": round(ll_lr[1], 5),
        "Val_LL_OU25": round(ll_lr[2], 5), "Val_LL_BTTS": round(ll_lr[3], 5),
        "Val_Avg_LL": round(float(np.mean(ll_lr)), 5),
    })

    # 3E. Validation-Optimal 3-Way Ensemble Blend (DC MLE + HistGBDT Poisson + Elo Logistic)
    best_weights = (0.65, 0.25, 0.10)
    best_ens_ll = 999.0
    for w_dc in [0.0, 0.25, 0.45, 0.65, 0.80, 1.0]:
        for w_gb in [0.0, 0.20, 0.35, 0.50, 1.0]:
            w_lr = round(1.0 - w_dc - w_gb, 4)
            if w_lr < -1e-6 or w_lr > 1.0 + 1e-6:
                continue
            w_lr = max(0.0, w_lr)
            lls = []
            for key, yva in [("p_1x", y1x_va), ("p_x2", yx2_va), ("p_over25", yov_va), ("p_btts_yes", ybtts_va)]:
                p_b = expit(
                    w_dc * logit(np.clip(best_dc_val_df[key].values, 1e-4, 1 - 1e-4))
                    + w_gb * logit(np.clip(best_gbdt_val_preds[key], 1e-4, 1 - 1e-4))
                    + w_lr * logit(np.clip(lr_va[key], 1e-4, 1 - 1e-4))
                )
                lls.append(float(log_loss(yva, np.clip(p_b, 1e-4, 1 - 1e-4))))
            avg_l = float(np.mean(lls))
            if avg_l < best_ens_ll:
                best_ens_ll = avg_l
                best_weights = (w_dc, w_gb, w_lr)

    w_dc, w_gb, w_lr = best_weights
    ens_va, ens_te = {}, {}
    for key, yva in [("p_1x", y1x_va), ("p_x2", yx2_va), ("p_over25", yov_va), ("p_btts_yes", ybtts_va)]:
        pv_raw = expit(
            w_dc * logit(np.clip(best_dc_val_df[key].values, 1e-4, 1 - 1e-4))
            + w_gb * logit(np.clip(best_gbdt_val_preds[key], 1e-4, 1 - 1e-4))
            + w_lr * logit(np.clip(lr_va[key], 1e-4, 1 - 1e-4))
        )
        pt_raw = expit(
            w_dc * logit(np.clip(dc_te_df[key].values, 1e-4, 1 - 1e-4))
            + w_gb * logit(np.clip(best_gbdt_te_preds[key], 1e-4, 1 - 1e-4))
            + w_lr * logit(np.clip(lr_te[key], 1e-4, 1 - 1e-4))
        )
        ens_va[key], ens_te[key] = _platt_calibrate(pv_raw, yva, pt_raw)

    ll_ens = [
        float(log_loss(y1x_va, ens_va["p_1x"])),
        float(log_loss(yx2_va, ens_va["p_x2"])),
        float(log_loss(yov_va, ens_va["p_over25"])),
        float(log_loss(ybtts_va, ens_va["p_btts_yes"])),
    ]
    tournament_rows.append({
        "Model_Family": "CHAMPION ENSEMBLE (Platt)",
        "Params": f"DC={int(w_dc*100)}% + GBDT={int(w_gb*100)}% + Logit={int(w_lr*100)}%",
        "Val_LL_1X": round(ll_ens[0], 5), "Val_LL_X2": round(ll_ens[1], 5),
        "Val_LL_OU25": round(ll_ens[2], 5), "Val_LL_BTTS": round(ll_ens[3], 5),
        "Val_Avg_LL": round(float(np.mean(ll_ens)), 5),
    })

    tourn_df = pd.DataFrame(tournament_rows).sort_values("Val_Avg_LL").reset_index(drop=True)
    tourn_df.to_csv(reports_dir / "model_tournament_validation.csv", index=False)
    print(tourn_df.to_string(index=False))

    # 4. Blind 300-Match Out-of-Sample Evaluation (Unified Policy A: Odds >= 1.50, Flat 1.0u)
    print("\n  [4/5] Evaluating Validation Champion ONCE on Blind test_slate_300.csv (Policy A >= 1.50)...")
    test_lh = w_dc * dc_te_df["lambda_h"].values + (1.0 - w_dc) * best_gbdt_te_preds["lh"]
    test_la = w_dc * dc_te_df["lambda_a"].values + (1.0 - w_dc) * best_gbdt_te_preds["la"]

    s1_p, s1_k, s1_r = [], [], []
    s2_p, s2_k, s2_r = [], [], []
    s3_p, s3_k, s3_r = [], [], []
    records = []
    tickets = []

    for i, (_, r) in enumerate(test_df.iterrows()):
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h = int(r["HT_HomeScore"]) if pd.notna(r.get("HT_HomeScore")) else None
        ht_a = int(r["HT_AwayScore"]) if pd.notna(r.get("HT_AwayScore")) else None

        p_1x = float(ens_te["p_1x"][i])
        p_x2 = float(ens_te["p_x2"][i])
        p_ov = float(ens_te["p_over25"][i])
        p_un = 1.0 - p_ov
        p_by = float(ens_te["p_btts_yes"][i])
        p_bn = 1.0 - p_by

        o1, ox, o2 = _safe_float(r.get("FT_HomeOdds")), _safe_float(r.get("FT_DrawOdds")), _safe_float(r.get("FT_AwayOdds"))
        dc_1x_odd = _safe_float(r.get("DC_FT_1X"))
        dc_x2_odd = _safe_float(r.get("DC_FT_X2"))
        if not math.isfinite(dc_1x_odd) and math.isfinite(o1) and math.isfinite(ox) and o1 > 1.01 and ox > 1.01:
            dc_1x_odd = float(calculate_dutch_1x2(o1, ox)[0])
        if not math.isfinite(dc_x2_odd) and math.isfinite(o2) and math.isfinite(ox) and o2 > 1.01 and ox > 1.01:
            dc_x2_odd = float(calculate_dutch_1x2(o2, ox)[0])

        ou_o, ou_u = _safe_float(r.get("OU25_Over")), _safe_float(r.get("OU25_Under"))
        bt_y, bt_n = _safe_float(r.get("BTTS_Yes")), _safe_float(r.get("BTTS_No"))

        # Stream 1: Double Chance
        d1 = evaluate_double_chance_bet(
            p_1x, p_x2, dc_1x_odd, dc_x2_odd,
            home_score=hg, away_score=ag, prob_floor=0.50, min_ev_ratio=1.04, min_odds=1.50
        )
        # Stream 2: Totals O/U 2.5
        d2 = evaluate_totals_bet(
            p_ov, p_un, ou_o, ou_u,
            actual_goals=hg + ag, prob_floor=0.45, min_ev_ratio=1.05, min_odds=1.50
        )
        # Stream 3: BTTS
        d3 = evaluate_btts_bet(
            p_by, p_bn, bt_y, bt_n,
            home_score=hg, away_score=ag, prob_floor=0.52, min_ev_ratio=1.05, min_odds=1.50
        )

        s1_p.append(d1["pnl"]); s1_k.append(d1["pick"]); s1_r.append(d1["result"])
        s2_p.append(d2["pnl"]); s2_k.append(d2["pick"]); s2_r.append(d2["result"])
        s3_p.append(d3["pnl"]); s3_k.append(d3["pick"]); s3_r.append(d3["result"])

        dt_str = r["Date_Clean"].strftime("%Y-%m-%d") if pd.notna(r.get("Date_Clean")) else str(r["Date"])
        match_str = f"{r['HomeTeam']} vs {r['AwayTeam']}"
        for s_name, d in [("Double Chance", d1), ("Totals O/U 2.5", d2), ("BTTS", d3)]:
            if d["pick"] != "PASS":
                tickets.append({
                    "League": spec["display"], "Date": dt_str, "Match": match_str,
                    "Stream": s_name, "Pick": d["pick"], "Odds": round(d["odds"], 3),
                    "Model_Prob": round(d["prob"], 4), "EV_Ratio": round(d["ev_ratio"], 4),
                    "Stake_Units": 1.0, "Result": d["result"], "PnL": round(d["pnl"], 2),
                })

        records.append({
            "date": dt_str, "home": str(r["HomeTeam"]), "away": str(r["AwayTeam"]),
            "xg_h": float(test_lh[i]), "xg_a": float(test_la[i]),
            "ft_h": hg, "ft_a": ag, "ht_h": ht_h, "ht_a": ht_a,
            "p_over25": p_ov, "p_under25": p_un,
            "p_btts": p_by, "p_1x": p_1x, "p_x2": p_x2,
            "odd_1x": dc_1x_odd, "odd_x2": dc_x2_odd,
            "opt_a_bet": d1["pick"], "opt_a_res": d1["result"], "opt_a_pnl": d1["pnl"] if d1["pick"] != "PASS" else None,
            "opt_b_bet": d2["pick"], "opt_b_res": d2["result"], "opt_b_pnl": d2["pnl"] if d2["pick"] != "PASS" else None,
            "opt_c_bet": d3["pick"], "opt_c_res": d3["result"], "opt_c_pnl": d3["pnl"] if d3["pick"] != "PASS" else None,
        })

    c_rows, cal_dict = _market_calibration_scorecard(
        test_df, ens_te["p_1x"], ens_te["p_x2"], ens_te["p_over25"], ens_te["p_btts_yes"]
    )
    m1 = calculate_portfolio_metrics(s1_p, s1_k, s1_r)
    m2 = calculate_portfolio_metrics(s2_p, s2_k, s2_r)
    m3 = calculate_portfolio_metrics(s3_p, s3_k, s3_r)

    flat_pnls = [s1_p[i] + s2_p[i] + s3_p[i] for i in range(len(test_df))]
    cum_f = np.cumsum(flat_pnls)
    max_dd = float(np.max(np.maximum.accumulate(cum_f) - cum_f)) if len(cum_f) else 0.0
    tot_b = m1["bets"] + m2["bets"] + m3["bets"]
    tot_w = m1["wins"] + m2["wins"] + m3["wins"]
    tot_pnl = round(m1["net_profit"] + m2["net_profit"] + m3["net_profit"], 2)
    tot_sr = round((tot_w / tot_b * 100.0) if tot_b else 0.0, 2)
    tot_roi = round((tot_pnl / tot_b * 100.0) if tot_b else 0.0, 2)

    all_bet_pnls = [t["PnL"] for t in tickets]
    t_stat, p_val = stats.ttest_1samp(all_bet_pnls, 0.0) if len(all_bet_pnls) > 1 else (0.0, 1.0)
    mae_h = round(float(mean_absolute_error(y_h_te, test_lh)), 3)
    mae_a = round(float(mean_absolute_error(y_a_te, test_la)), 3)

    summary_rows = [
        ["Stream 1: Double Chance (P>=0.50, EV>=1.04, Odds>=1.50)", m1["bets"], m1["wins"], f"{m1['strike_rate']:.2f}%", f"{m1['bets']:.1f}u", f"{m1['net_profit']:+.2f}u", f"{m1['roi']:+.2f}%", f"{m1['max_drawdown']:.2f}u"],
        ["Stream 2: Totals O/U 2.5 (P>=0.45, EV>=1.05, Odds>=1.50)", m2["bets"], m2["wins"], f"{m2['strike_rate']:.2f}%", f"{m2['bets']:.1f}u", f"{m2['net_profit']:+.2f}u", f"{m2['roi']:+.2f}%", f"{m2['max_drawdown']:.2f}u"],
        ["Stream 3: BTTS Yes/No (P>=0.52, EV>=1.05, Odds>=1.50)", m3["bets"], m3["wins"], f"{m3['strike_rate']:.2f}%", f"{m3['bets']:.1f}u", f"{m3['net_profit']:+.2f}u", f"{m3['roi']:+.2f}%", f"{m3['max_drawdown']:.2f}u"],
        ["TOTAL CLEAN 300-MATCH PORTFOLIO (ZERO SNOOPING)", tot_b, tot_w, f"{tot_sr:.2f}%", f"{tot_b:.1f}u", f"{tot_pnl:+.2f}u", f"{tot_roi:+.2f}%", f"{max_dd:.2f}u"],
    ]

    # 5. Generate Canonical Template Master Excel Workbook + Interactive HTML Visualizer
    print("  [5/5] Generating Canonical 3-Sheet Master Excel Workbook & Interactive HTML Visualizer...")
    wb_path = reports_dir / spec["wb_name"]
    build_canonical_audit_workbook(
        records=records,
        output_path=wb_path,
        league_display=spec["display"],
        summary_rows=summary_rows,
        calibration_rows=c_rows,
        dixon_coles_rho=final_rho,
    )
    pd.DataFrame(tickets).to_csv(reports_dir / "backtest_300_actionable_bets.csv", index=False)

    cum_tot = [round(float(x), 2) for x in np.cumsum(flat_pnls)]
    cum_s1 = [round(float(x), 2) for x in np.cumsum(s1_p)]
    cum_s2 = [round(float(x), 2) for x in np.cumsum(s2_p)]
    cum_s3 = [round(float(x), 2) for x in np.cumsum(s3_p)]
    pk = np.maximum.accumulate(cum_tot)
    dd_curve = [round(float(-(pk[i] - cum_tot[i])), 2) for i in range(len(cum_tot))]
    pnl_col = "#10b981" if tot_pnl >= 0 else "#ef4444"

    html_path = reports_dir / spec["html_name"]
    build_interactive_visualizer_html(
        title=f"{spec['display']} — Clean Zero-Snooping Audit Visualizer",
        subtitle=f"Sanitized 300-Match Blind Holdout ({test_df['Date'].iloc[0]} -> {test_df['Date'].iloc[-1]}) | Multi-Model Tournament Champion | Unified Policy A (Odds >= 1.50)",
        badge_text=f"CLEAN AUDIT ({tot_pnl:+.2f}u | {tot_roi:+.2f}% ROI)",
        kpi_cards=[
            {"title": "Clean Net Profit", "value": f"{tot_pnl:+.2f}u", "sub": f"{tot_roi:+.2f}% ROI across {tot_b} tickets (p={p_val:.3f})", "color": pnl_col},
            {"title": "Strike Rate", "value": f"{tot_sr:.2f}%", "sub": f"{tot_w} Wins / {tot_b - tot_w} Losses", "color": "#38bdf8"},
            {"title": "Max Drawdown", "value": f"{max_dd:.2f}u", "sub": "300-Match Blind Holdout", "color": "#ef4444"},
            {"title": "Champion Blend", "value": f"DC {int(w_dc*100)}% / GB {int(w_gb*100)}% / LR {int(w_lr*100)}%", "sub": f"DC MLE xi={best_dc_cfg[0]}, l2={best_dc_cfg[1]}, rho={final_rho:+.3f}", "color": "#a855f7"},
        ],
        equity_datasets=[
            {"label": "Master Clean Portfolio", "data": cum_tot, "borderColor": pnl_col, "backgroundColor": "rgba(16, 185, 129, 0.08)", "borderWidth": 3.0, "fill": True, "tension": 0.2},
            {"label": "Stream 1: Double Chance", "data": cum_s1, "borderColor": "#38bdf8", "borderWidth": 1.8, "borderDash": [5, 4], "fill": False, "tension": 0.2},
            {"label": "Stream 2: Totals O/U 2.5", "data": cum_s2, "borderColor": "#f59e0b", "borderWidth": 1.8, "borderDash": [3, 3], "fill": False, "tension": 0.2},
            {"label": "Stream 3: BTTS", "data": cum_s3, "borderColor": "#ec4899", "borderWidth": 1.8, "borderDash": [2, 2], "fill": False, "tension": 0.2},
        ],
        drawdown_datasets=[
            {"label": "Underwater Drawdown (u)", "data": dd_curve, "borderColor": "#ef4444", "backgroundColor": "rgba(239, 68, 68, 0.25)", "borderWidth": 2.0, "fill": True, "tension": 0.2},
        ],
        table_rows=[
            {"stream": "Stream 1: Double Chance", "engine": "Champion Ensemble (P>=0.50, EV>=1.04)", "bets": m1["bets"], "wins": m1["wins"], "sr": f"{m1['strike_rate']:.2f}%", "staked": f"{m1['bets']:.1f}u", "pnl": f"{m1['net_profit']:+.2f}u", "roi": f"{m1['roi']:+.2f}%", "dd": f"{m1['max_drawdown']:.2f}u", "color": "#38bdf8"},
            {"stream": "Stream 2: Totals O/U 2.5", "engine": "Champion Ensemble (P>=0.45, EV>=1.05)", "bets": m2["bets"], "wins": m2["wins"], "sr": f"{m2['strike_rate']:.2f}%", "staked": f"{m2['bets']:.1f}u", "pnl": f"{m2['net_profit']:+.2f}u", "roi": f"{m2['roi']:+.2f}%", "dd": f"{m2['max_drawdown']:.2f}u", "color": "#f59e0b"},
            {"stream": "Stream 3: BTTS", "engine": "Champion Ensemble (P>=0.52, EV>=1.05)", "bets": m3["bets"], "wins": m3["wins"], "sr": f"{m3['strike_rate']:.2f}%", "staked": f"{m3['bets']:.1f}u", "pnl": f"{m3['net_profit']:+.2f}u", "roi": f"{m3['roi']:+.2f}%", "dd": f"{m3['max_drawdown']:.2f}u", "color": "#ec4899"},
            {"stream": "TOTAL CLEAN PORTFOLIO", "engine": "Zero Snooping | Sanitized Odds | Policy A >= 1.50", "bets": tot_b, "wins": tot_w, "sr": f"{tot_sr:.2f}%", "staked": f"{tot_b:.1f}u", "pnl": f"{tot_pnl:+.2f}u", "roi": f"{tot_roi:+.2f}%", "dd": f"{max_dd:.2f}u", "color": pnl_col, "weight": "bold"},
        ],
        labels=[f"M{i+1}" for i in range(len(test_df))],
        policy_text="Zero Snooping 3-Way Walk-Forward | Canonical Deduplicated & Odds-Sanitized Dataset | Strict Flat 1.0u | Policy A Hard Floor (Odds >= 1.50) | Zero Imputation",
        output_path=html_path,
    )

    beats_cnt = sum(1 for v in cal_dict.values() if v["beats"])
    readme_txt = f"""# {spec['display']} — Quantitative Syndicate Workspace
- **Gatekeeper Tier**: {spec['tier']}
- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
- **Source**: `sports/soccer/data/soccer_historical.csv` (Read-Only Sanitized Slice)
- **Clean Matches**: `{n:,}` (`Train={len(train_df):,}` | `Val=300` | `Blind Test=300`: `{test_df['Date'].iloc[0]}` → `{test_df['Date'].iloc[-1]}`)
- **Validation Champion**: `DC MLE ({int(w_dc*100)}%, xi={best_dc_cfg[0]}, l2={best_dc_cfg[1]}, rho={final_rho:+.3f}) + HistGBDT Poisson ({int(w_gb*100)}%) + Elo/Form Logistic ({int(w_lr*100)}%)` + Validation Platt Calibration
- **Blind 300-Match Result (Policy A, Odds >= 1.50)**: `{tot_b}` bets | `{tot_w}` wins (`{tot_sr:.2f}%`) | **`{tot_pnl:+.2f}u`** (`{tot_roi:+.2f}%` ROI) | Max DD `{max_dd:.2f}u` | Goals MAE `{mae_h}/{mae_a}` | Law 11 Market-Beating: **`{beats_cnt}/{len(cal_dict)}`**
- **Reports**:
  - Master Excel Workbook: `reports/{spec['wb_name']}`
  - Interactive Visualizer: `reports/{spec['html_name']}`
  - Validation Model Tournament: `reports/model_tournament_validation.csv`
  - Actionable Bets Ledger: `reports/backtest_300_actionable_bets.csv`
"""
    (ldir / "README.md").write_text(readme_txt, encoding="utf-8")

    return {
        "league_key": league_key,
        "display": spec["display"],
        "tier": spec["tier"],
        "clean_rows": n,
        "test_start": str(test_df["Date"].iloc[0]),
        "test_end": str(test_df["Date"].iloc[-1]),
        "champion_dc_cfg": {"xi": best_dc_cfg[0], "l2": best_dc_cfg[1], "rho": round(final_rho, 4)},
        "champion_blend": {"w_dc": w_dc, "w_gbdt": w_gb, "w_logit": w_lr},
        "mae_h": mae_h, "mae_a": mae_a,
        "streams": {"dc": m1, "totals": m2, "btts": m3},
        "total": {"bets": tot_b, "wins": tot_w, "strike_rate": tot_sr, "net_profit": tot_pnl, "roi": tot_roi, "max_drawdown": round(max_dd, 2), "t_stat": round(float(t_stat), 3), "p_value": round(float(p_val), 4)},
        "calibration": cal_dict,
        "beats_market_count": f"{beats_cnt}/{len(cal_dict)}",
        "workbook": str(wb_path),
        "visualizer": str(html_path),
    }


def main():
    print("Loading read-only Italy slice from soccer_historical.csv...")
    raw_italy = pl.scan_csv(str(CENTRAL_CSV), infer_schema_length=1000, ignore_errors=True).filter(
        (pl.col("Country") == "Italy") & (pl.col("Competition").is_in(["Serie A", "Serie B"]))
    ).collect().to_pandas()

    results = {}
    for lk in ("serie_a", "serie_b"):
        results[lk] = run_italy_league(lk, raw_italy)

    out_json = ITALY_ROOT / "italy_os_audit_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n" + "=" * 105)
    print("🏁 ITALY SERIE A & SERIE B OPERATING SYSTEM WORKFLOW COMPLETE")
    print("=" * 105)
    for lk, r in results.items():
        t = r["total"]
        print(
            f"  {r['display']:16s} | Bets={t['bets']:3d} | SR={t['strike_rate']:5.2f}% | "
            f"PnL={t['net_profit']:+7.2f}u ({t['roi']:+6.2f}%) | MaxDD={t['max_drawdown']:5.2f}u | "
            f"Law11={r['beats_market_count']} | WB={r['workbook']}"
        )
    print(f"\nSummary JSON: {out_json}")


if __name__ == "__main__":
    main()
