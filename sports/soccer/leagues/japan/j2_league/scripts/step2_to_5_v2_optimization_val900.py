"""
sports/soccer/leagues/japan/j2_league/scripts/step2_to_5_v2_optimization_val900.py
========================================================================================
Japan J2 League v2 — Sequential Optimization of:
  - Step 2: Over/Under 2.5 Probabilities (X99_J2_V2 + StructDC(1X2+BTTS) blend)
  - Step 3: BTTS Yes/No Probabilities & Consensus (X99_J2_V2 Factorized + StructDC(1X2+OU2.5))
  - Step 4: High-SR / Low-DD Bet Selection (Anti-Adverse-Selection EV Band + Prob Floor
            + Odds Cap + Cross-Market Disagreement Guard + Orthogonal K=4 Consensus)
  - Step 5: Opposite-Winner Flip Reduction (FavThr x GapThr x Winner-Shock Guard)
100% STRICTLY ON 3-FOLD EXPANDING 900-VAL (ZERO PEEKING AT test_slate_300.csv!).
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
from typing import Dict, List

import numpy as np
import pandas as pd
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
    fit_temperature_scaler,
    safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import (
    devig_power_odds,
    extract_1x2_from_matrix,
    harmonize_scoreline_matrix,
)
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    DATA_DIR,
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


def cal_metrics(p: np.ndarray, y: np.ndarray, mkt: np.ndarray):
    mk = np.isfinite(mkt)
    pm, ym, km = np.clip(p[mk], 1e-4, 1 - 1e-4), y[mk], np.clip(mkt[mk], 1e-4, 1 - 1e-4)
    bm, bk = float(brier_score_loss(ym, pm)), float(brier_score_loss(ym, km))
    lm, lk = float(log_loss(ym, pm)), float(log_loss(ym, km))
    i_y, i_n = np.argsort(pm)[::-1][:40], np.argsort(pm)[:40]
    return {
        "brier": round(bm, 5), "diff_bps": round((bm - bk) * 10000.0, 1),
        "ll": round(lm, 5), "l11": bool(bm < bk and lm < lk),
        "t40_y": round(100.0 * float(ym[i_y].mean()), 1),
        "t40_n": round(100.0 * float((1 - ym[i_n]).mean()), 1),
    }


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J2 LEAGUE v2 — SEQUENTIAL OPTIMIZATION (STEPS 2-5 STRICTLY ON 900-VAL)")
    print("=" * 124)

    clean_df = load_or_build_j2_clean(force_rebuild=False)
    _, X57, X75, X99 = build_or_load_j2_v2_features(force_rebuild=False)
    early_all = compute_j2_early_season_mask(clean_df, min_games=4)

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    early_val = early_all[n - 1200 : test_start]

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1, y_a1 = (y_h >= 1).astype(int), (y_a >= 1).astype(int)
    y_val_ov, y_val_bt = y_ov[n - 1200 : test_start], y_bt[n - 1200 : test_start]

    # Pre-match Cross-Market Structural DC
    p_bt_sdc_all, lh_ou, la_ou, mkt_ov_fill = solve_structural_btts_from_1x2_ou25(clean_df, rho=-0.06)
    p_ov_sdc_all, lh_bt, la_bt, mkt_bt_fill = solve_structural_totals_from_1x2_btts(clean_df, rho=-0.06)
    p_ov_sdc_val = p_ov_sdc_all[n - 1200 : test_start]
    p_bt_sdc_val = p_bt_sdc_all[n - 1200 : test_start]

    # Market reference on 900-Val
    oo_val = pd.to_numeric(val_df["OU25_Over"], errors="coerce").to_numpy(dtype=float)
    ou_val = pd.to_numeric(val_df["OU25_Under"], errors="coerce").to_numpy(dtype=float)
    by_val = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").to_numpy(dtype=float)
    bn_val = pd.to_numeric(val_df["BTTS_No"], errors="coerce").to_numpy(dtype=float)

    mkt_ov_val = np.array([devig_power_odds([oo_val[i], ou_val[i]])[0] if (math.isfinite(oo_val[i]) and math.isfinite(ou_val[i]) and oo_val[i] > 1.01 and ou_val[i] > 1.01) else np.nan for i in range(900)])
    mkt_bt_val = np.array([devig_power_odds([by_val[i], bn_val[i]])[0] if (math.isfinite(by_val[i]) and math.isfinite(bn_val[i]) and by_val[i] > 1.01 and bn_val[i] > 1.01) else np.nan for i in range(900)])

    # ---- FIT NEW X99_J2_V2 MODELS ACROSS 3 EXPANDING FOLDS ----
    tot_v2_raw: Dict[str, list] = {}
    bt_v2_raw: Dict[str, list] = {}

    for fi, (fs, fe) in enumerate(val_folds):
        ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
        w15 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=1.5)
        w25 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=2.5)
        w40 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=4.0)
        Xtr, Xva = X99[:fs], X99[fs:fe]

        # Totals X99 models (diverse families + half-lives)
        for hl_tag, w in [("hl1.5", w15), ("hl2.5", w25), ("hl4.0", w40)]:
            # XGB-Poisson
            xh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(Xtr, y_h[:fs], sample_weight=w)
            xa = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(Xtr, y_a[:fs], sample_weight=w)
            pr = lambdas_to_probs(xh.predict(Xva), xa.predict(Xva), rho=-0.06)
            tot_v2_raw.setdefault(f"XGBPois_X99_{hl_tag}", []).append(pr["p_over25"])
            bt_v2_raw.setdefault(f"XGBPoisBT_X99_{hl_tag}", []).append(pr["p_btts_yes"])

            # LGB-Poisson
            lh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(Xtr, y_h[:fs], sample_weight=w)
            la = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(Xtr, y_a[:fs], sample_weight=w)
            pr = lambdas_to_probs(lh.predict(Xva), la.predict(Xva), rho=-0.06)
            tot_v2_raw.setdefault(f"LGBPois_X99_{hl_tag}", []).append(pr["p_over25"])
            bt_v2_raw.setdefault(f"LGBPoisBT_X99_{hl_tag}", []).append(pr["p_btts_yes"])

            # Cat-Poisson
            ch = CatBoostRegressor(loss_function="Poisson", iterations=240, depth=3, learning_rate=0.025, l2_leaf_reg=20.0, random_seed=42, verbose=0, thread_count=4).fit(Xtr, y_h[:fs], sample_weight=w)
            ca = CatBoostRegressor(loss_function="Poisson", iterations=240, depth=3, learning_rate=0.025, l2_leaf_reg=20.0, random_seed=43, verbose=0, thread_count=4).fit(Xtr, y_a[:fs], sample_weight=w)
            pr = lambdas_to_probs(ch.predict(Xva), ca.predict(Xva), rho=-0.06)
            tot_v2_raw.setdefault(f"CatPois_X99_{hl_tag}", []).append(pr["p_over25"])
            bt_v2_raw.setdefault(f"CatPoisBT_X99_{hl_tag}", []).append(pr["p_btts_yes"])

            # Totals Binary
            m_hb = HistGradientBoostingClassifier(max_iter=160, max_depth=2, min_samples_leaf=50, learning_rate=0.025, l2_regularization=20.0, random_state=42).fit(Xtr, y_ov[:fs], sample_weight=w)
            tot_v2_raw.setdefault(f"HistGB_X99_{hl_tag}", []).append(m_hb.predict_proba(Xva)[:, 1])

            m_xb = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(Xtr, y_ov[:fs], sample_weight=w)
            tot_v2_raw.setdefault(f"XGBBin_X99_{hl_tag}", []).append(m_xb.predict_proba(Xva)[:, 1])

            m_lb = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=45, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(Xtr, y_ov[:fs], sample_weight=w)
            tot_v2_raw.setdefault(f"LGBBin_X99_{hl_tag}", []).append(m_lb.predict_proba(Xva)[:, 1])

            m_rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=35, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, y_ov[:fs], sample_weight=w)
            tot_v2_raw.setdefault(f"RF_X99_{hl_tag}", []).append(m_rf.predict_proba(Xva)[:, 1])

            m_en = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.4, C=0.03, max_iter=500)).fit(Xtr, y_ov[:fs], logisticregression__sample_weight=w)
            tot_v2_raw.setdefault(f"ENet_X99_{hl_tag}", []).append(m_en.predict_proba(Xva)[:, 1])

            # BTTS Factorized P(H>=1)*P(A>=1) on X99
            cfh = CatBoostClassifier(iterations=220, depth=2, learning_rate=0.025, l2_leaf_reg=18.0, random_seed=42, verbose=0, thread_count=4).fit(Xtr, y_h1[:fs], sample_weight=w)
            cfa = CatBoostClassifier(iterations=220, depth=2, learning_rate=0.025, l2_leaf_reg=18.0, random_seed=43, verbose=0, thread_count=4).fit(Xtr, y_a1[:fs], sample_weight=w)
            bt_v2_raw.setdefault(f"CatFact_X99_{hl_tag}", []).append(cfh.predict_proba(Xva)[:, 1] * cfa.predict_proba(Xva)[:, 1])

            xfh = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(Xtr, y_h1[:fs], sample_weight=w)
            xfa = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(Xtr, y_a1[:fs], sample_weight=w)
            bt_v2_raw.setdefault(f"XGBFact_X99_{hl_tag}", []).append(xfh.predict_proba(Xva)[:, 1] * xfa.predict_proba(Xva)[:, 1])

            rfh = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, y_h1[:fs], sample_weight=w)
            rfa = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(Xtr, y_a1[:fs], sample_weight=w)
            bt_v2_raw.setdefault(f"RFFact_X99_{hl_tag}", []).append(rfh.predict_proba(Xva)[:, 1] * rfa.predict_proba(Xva)[:, 1])

            efh = ExtraTreesClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, y_h1[:fs], sample_weight=w)
            efa = ExtraTreesClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(Xtr, y_a1[:fs], sample_weight=w)
            bt_v2_raw.setdefault(f"ETFact_X99_{hl_tag}", []).append(efh.predict_proba(Xva)[:, 1] * efa.predict_proba(Xva)[:, 1])

            lfh = make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=500)).fit(Xtr, y_h1[:fs], logisticregression__sample_weight=w)
            lfa = make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=500)).fit(Xtr, y_a1[:fs], logisticregression__sample_weight=w)
            bt_v2_raw.setdefault(f"LogFact_X99_{hl_tag}", []).append(lfh.predict_proba(Xva)[:, 1] * lfa.predict_proba(Xva)[:, 1])

    # Load previous v1 candidates too so we can combine best of X57/X75/X99!
    npz_v1 = np.load(DATA_DIR / "j2_val900_candidates.npz")
    tot_all_cal = {k.replace("TOT__", ""): npz_v1[k] for k in npz_v1.files if k.startswith("TOT__")}
    bt_all_cal = {k.replace("BT__", ""): npz_v1[k] for k in npz_v1.files if k.startswith("BT__")}

    for k, lst in tot_v2_raw.items():
        pr = np.concatenate(lst)
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_ov), 0.70, 1.45))
        tot_all_cal[k] = apply_temperature_scaler(pr, t_opt)
    for k, lst in bt_v2_raw.items():
        pr = np.concatenate(lst)
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.70, 1.45))
        bt_all_cal[k] = apply_temperature_scaler(pr, t_opt)

    # Save merged v2 candidates
    np.savez_compressed(
        DATA_DIR / "j2_val900_candidates_v2.npz",
        **{f"TOT__{k}": v for k, v in tot_all_cal.items()},
        **{f"BT__{k}": v for k, v in bt_all_cal.items()},
    )

    # ---- STEP 2: TOTALS DISPLAY PROBABILITY BLEND OPTIMIZATION (900-VAL) ----
    print("\n" + "=" * 124)
    print("STEP 2: OVER/UNDER 2.5 PROBABILITY CALIBRATION & BLEND (900-VAL)")
    print("=" * 124)
    tot_sorted = sorted([(cal_metrics(v, y_val_ov, mkt_ov_val), k) for k, v in tot_all_cal.items()], key=lambda x: x[0]["diff_bps"])
    print("  Top 8 Non-Cross-Market Totals Models (Brier):")
    for cm, k in tot_sorted[:8]:
        print(f"    {k:<32} | Brier {cm['brier']:.5f} ({cm['diff_bps']:+5.1f}b) | T40 O={cm['t40_y']:4.1f}% U={cm['t40_n']:4.1f}%")
    p_tot_ml_top4 = np.mean([tot_all_cal[k] for _, k in tot_sorted[:4]], axis=0)
    t_ov_sdc = float(np.clip(fit_temperature_scaler(p_ov_sdc_val, y_val_ov), 0.70, 1.45))
    p_ov_sdc_cal = apply_temperature_scaler(p_ov_sdc_val, t_ov_sdc)
    print("\n  Sweep w * StructDC(1X2+BTTS) + (1-w) * Top4_ML_Totals (ZERO OU2.5 odds!):")
    best_ov_blend = None
    for w in [0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]:
        pb = w * p_ov_sdc_cal + (1.0 - w) * p_tot_ml_top4
        cm = cal_metrics(pb, y_val_ov, mkt_ov_val)
        print(f"    w={w:.2f} | Brier {cm['brier']:.5f} ({cm['diff_bps']:+5.1f}b) {'L11' if cm['l11'] else '   '} | LL {cm['ll']:.5f} | T40 O={cm['t40_y']:4.1f}% U={cm['t40_n']:4.1f}%")
        if best_ov_blend is None or cm["brier"] < best_ov_blend[0]["brier"]:
            best_ov_blend = (cm, w, pb)

    # ---- STEP 3: BTTS DISPLAY PROBABILITY BLEND OPTIMIZATION (900-VAL) ----
    print("\n" + "=" * 124)
    print("STEP 3: BTTS YES/NO PROBABILITY CALIBRATION & BLEND (900-VAL)")
    print("=" * 124)
    bt_sorted = sorted([(cal_metrics(v, y_val_bt, mkt_bt_val), k) for k, v in bt_all_cal.items()], key=lambda x: x[0]["diff_bps"])
    print("  Top 8 Non-Cross-Market BTTS Models (Brier):")
    for cm, k in bt_sorted[:8]:
        print(f"    {k:<32} | Brier {cm['brier']:.5f} ({cm['diff_bps']:+5.1f}b) {'L11' if cm['l11'] else '   '} | T40 Y={cm['t40_y']:4.1f}% N={cm['t40_n']:4.1f}%")
    p_bt_ml_top4 = np.mean([bt_all_cal[k] for _, k in bt_sorted[:4]], axis=0)
    t_bt_sdc = float(np.clip(fit_temperature_scaler(p_bt_sdc_val, y_val_bt), 0.70, 1.45))
    p_bt_sdc_cal = apply_temperature_scaler(p_bt_sdc_val, t_bt_sdc)
    print("\n  Sweep w * StructDC(1X2+OU2.5) + (1-w) * Top4_ML_BTTS (ZERO BTTS odds!):")
    best_bt_blend = None
    for w in [0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]:
        pb = w * p_bt_sdc_cal + (1.0 - w) * p_bt_ml_top4
        cm = cal_metrics(pb, y_val_bt, mkt_bt_val)
        print(f"    w={w:.2f} | Brier {cm['brier']:.5f} ({cm['diff_bps']:+5.1f}b) {'L11' if cm['l11'] else '   '} | LL {cm['ll']:.5f} | T40 Y={cm['t40_y']:4.1f}% N={cm['t40_n']:4.1f}%")
        if best_bt_blend is None or cm["brier"] < best_bt_blend[0]["brier"]:
            best_bt_blend = (cm, w, pb)

    # ---- STEP 4: HIGH-SR / LOW-DD ANTI-ADVERSE-SELECTION BET SELECTION (900-VAL) ----
    print("\n" + "=" * 124)
    print("STEP 4: OVERHAULING BET SELECTION ON 900-VAL (HIGH SR, LOW DD, ANTI-ADVERSE-SELECTION EV BAND)")
    print("=" * 124)

    def optimize_bet_selection(cands_dict, y_true, oy, on, p_sdc_ref, mkt_name):
        # Build orthogonal top-14 pool across distinct families (best Brier + best EV[1.05..1.14] PnL)
        valid = (~early_val) & np.isfinite(oy) & np.isfinite(on) & (oy > 1.01) & (on > 1.01)
        pnl_y = np.where(y_true == 1, oy - 1.0, -1.0)
        pnl_n = np.where(y_true == 0, on - 1.0, -1.0)

        scored = []
        for k, p in cands_dict.items():
            py, pn = p, 1.0 - p
            ey = np.where(valid & (oy >= 1.50) & (py >= 0.50), py * oy, -1.0)
            en = np.where(valid & (on >= 1.50) & (pn >= 0.50), pn * on, -1.0)
            ty = (ey >= 1.05) & (ey <= 1.14) & (ey >= en)
            tn = (en >= 1.05) & (en <= 1.14) & (en > ey)
            mp = np.where(ty, pnl_y, np.where(tn, pnl_n, 0.0))
            scored.append((float(mp.sum()), cal_metrics(p, y_true, mkt_ov_val if mkt_name == "TOTALS" else mkt_bt_val)["diff_bps"], k))

        pool_set = set()
        seen_p, seen_b = set(), set()
        for pnl_s, bps_s, k in sorted(scored, key=lambda x: -x[0]):
            fam = k.split("_")[0]
            if fam not in seen_p:
                pool_set.add(k); seen_p.add(fam)
        for pnl_s, bps_s, k in sorted(scored, key=lambda x: x[1]):
            fam = k.split("_")[0]
            if fam not in seen_b:
                pool_set.add(k); seen_b.add(fam)
        pool = sorted(pool_set)
        fams = [m.split("_")[0] for m in pool]
        P_mat = np.array([cands_dict[m] for m in pool])

        # Sweep bet-selection rules strictly on 900-Val
        best_configs = []
        rule_grid = [
            # (p_floor, min_ev, max_ev, max_odds, sdc_align_tol)
            (0.48, 1.05, 1.12, 2.35, 9.99),
            (0.50, 1.05, 1.12, 2.35, 9.99),
            (0.50, 1.05, 1.15, 2.40, 9.99),
            (0.52, 1.05, 1.12, 2.30, 9.99),
            (0.52, 1.05, 1.15, 2.40, 9.99),
            (0.50, 1.05, 1.12, 2.35, 0.06),  # Cross-Market StructDC agreement within 6%!
            (0.50, 1.05, 1.15, 2.40, 0.05),  # Cross-Market StructDC agreement within 5%!
            (0.52, 1.05, 1.15, 2.40, 0.06),
            (0.50, 1.05, 9.99, 2.30, 0.05),  # No hard EV cap, purely StructDC alignment!
        ]
        for p_fl, min_ev, max_ev, max_odd, sdc_tol in rule_grid:
            vy_m = np.zeros((len(pool), 900), dtype=np.int8)
            vn_m = np.zeros((len(pool), 900), dtype=np.int8)
            for mi in range(len(pool)):
                py = P_mat[mi]; pn = 1.0 - py
                ok_y = valid & (oy >= 1.50) & (oy <= max_odd) & (py >= p_fl) & ((py - p_sdc_ref) <= sdc_tol)
                ok_n = valid & (on >= 1.50) & (on <= max_odd) & (pn >= p_fl) & ((pn - (1.0 - p_sdc_ref)) <= sdc_tol)
                ey = np.where(ok_y, py * oy, -1.0)
                en = np.where(ok_n, pn * on, -1.0)
                vy_m[mi] = ((ey >= min_ev) & (ey <= max_ev) & (ey >= en)).astype(np.int8)
                vn_m[mi] = ((en >= min_ev) & (en <= max_ev) & (en > ey)).astype(np.int8)

            for idxs in itertools.combinations(range(len(pool)), 4):
                if len(set(fams[j] for j in idxs)) < 4:
                    continue
                vy = vy_m[list(idxs)].sum(axis=0)
                vn = vn_m[list(idxs)].sum(axis=0)
                for tier, thr in [("Opt A (4/4)", 4), ("Opt B (3+/4)", 3)]:
                    ty = (vy >= thr) & (vy > vn)
                    tn = (vn >= thr) & (vn > vy)
                    bets = int(ty.sum() + tn.sum())
                    if bets < 24:
                        continue
                    mp = np.where(ty, pnl_y, np.where(tn, pnl_n, 0.0))
                    f1, f2, f3 = float(mp[:300].sum()), float(mp[300:600].sum()), float(mp[600:].sum())
                    if not (f1 > 0 and f2 > 0 and f3 > 0):
                        continue
                    wins = int((ty & (y_true == 1)).sum() + (tn & (y_true == 0)).sum())
                    sr = 100.0 * wins / bets
                    if sr < 55.0:
                        continue
                    net = f1 + f2 + f3
                    roi = 100.0 * net / bets
                    cum = np.cumsum(mp[ty | tn])
                    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
                    calmar = net / max(1.0, dd)
                    best_configs.append({
                        "tier": tier, "p_fl": p_fl, "min_ev": min_ev, "max_ev": max_ev, "max_odd": max_odd, "sdc_tol": sdc_tol,
                        "bets": bets, "wins": wins, "sr": round(sr, 2), "pnl": round(net, 2), "roi": round(roi, 2),
                        "dd": round(dd, 2), "calmar": round(calmar, 2), "folds": [round(f1, 2), round(f2, 2), round(f3, 2)],
                        "models": [pool[j] for j in idxs],
                    })

        best_configs.sort(key=lambda r: (r["calmar"], r["roi"], r["sr"], r["pnl"]), reverse=True)
        print(f"\n  === TOP 10 {mkt_name} HIGH-SR (>=55%), 3/3-FOLD-POSITIVE CONFIGS ON 900-VAL ===")
        seen_m = set()
        shown = 0
        for r in best_configs:
            sig = (r["tier"], r["p_fl"], r["max_ev"], r["max_odd"], r["sdc_tol"])
            if sig in seen_m:
                continue
            seen_m.add(sig)
            print(
                f"    {r['tier']:12s} p>={r['p_fl']:.2f} EV[{r['min_ev']:.2f},{r['max_ev']:.2f}] Odd<={r['max_odd']:.2f} SDC<={r['sdc_tol']:.2f} | "
                f"{r['bets']:3d}b {r['sr']:5.1f}% SR | {r['pnl']:+6.2f}u ({r['roi']:+6.2f}% ROI) DD {r['dd']:4.2f}u Calmar {r['calmar']:5.2f} | {r['folds']}"
            )
            print(f"      Models: {r['models']}")
            shown += 1
            if shown >= 10:
                break
        return best_configs[:15]

    top_tot_v2 = optimize_bet_selection(tot_all_cal, y_val_ov, oo_val, ou_val, best_ov_blend[2], "TOTALS")
    top_bt_v2 = optimize_bet_selection(bt_all_cal, y_val_bt, by_val, bn_val, best_bt_blend[2], "BTTS")

    # ---- STEP 5: SLASH OPPOSITE-WINNER FLIPS ON 900-VAL ----
    print("\n" + "=" * 124)
    print("STEP 5: SLASHING OPPOSITE-WINNER FLIPS (FavThr x GapThr x Winner-Shock Guard ON 900-VAL)")
    print("=" * 124)
    p_ov_disp = best_ov_blend[2]
    p_bt_disp = best_bt_blend[2]
    dc_tvd_val = X99[n - 1200 : test_start, 75 + 9]  # dc_1x2_tvd pre-match shock
    hg_val = val_df["FT_HomeScore"].values.astype(int)
    ag_val = val_df["FT_AwayScore"].values.astype(int)

    val_mats, val_meta = [], []
    for i in range(900):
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
        val_mats.append(mat_h)
        val_meta.append((p1, px, p2, p1x_m, px2_m, p_ov_cons, xg_h, xg_a))

    for fav_thr in [0.48, 0.50, 0.52, 0.54]:
        for gap_thr in [0.16, 0.20, 0.24]:
            flips = exact = dir_h = contr = 0
            u_scores = set()
            for i in range(900):
                mat_h = val_mats[i]
                p1, px, p2, p1x_m, px2_m, p_ov_cons, xg_h, xg_a = val_meta[i]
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
                if (not is_draw) and max(p1, p2) >= 0.52 and abs(xg_h - xg_a) >= 0.65: extra &= (np.abs(xi - yi) >= 2)
                bh, ba = 1, 1
                for msk in [win_mask & dir_mask & tot_mask & bt_mask & extra, win_mask & dir_mask & tot_mask & bt_mask, win_mask & dir_mask & tot_mask, win_mask & dir_mask, dir_mask]:
                    if np.any(msk):
                        bh, ba = np.unravel_index(int(np.argmax(np.where(msk, mat_h, -1.0))), mat_h.shape)
                        break
                u_scores.add(f"{bh}-{ba}")
                if (p1x_m > px2_m and bh < ba) or (px2_m > p1x_m and ba < bh): contr += 1
                if (bh > ba and hg_val[i] < ag_val[i]) or (bh < ba and hg_val[i] > ag_val[i]): flips += 1
                if bh == hg_val[i] and ba == ag_val[i]: exact += 1
                if np.sign(bh - ba) == np.sign(hg_val[i] - ag_val[i]): dir_h += 1
            print(f"  FavThr={fav_thr:.2f} GapThr={gap_thr:.2f} | Flips={flips:2d}/900 ({flips/9:4.1f}%, ~{flips/3:.0f}/300) | Dir={dir_h:3d}/900 ({dir_h/9:4.1f}%) | Exact={exact:2d}/900 ({exact/9:4.1f}%) | Unique={len(u_scores):2d} | Contr={contr}")

    out = {
        "best_ov_blend_w": best_ov_blend[1], "best_ov_blend_metrics": best_ov_blend[0],
        "best_bt_blend_w": best_bt_blend[1], "best_bt_blend_metrics": best_bt_blend[0],
        "top_tot_v2": top_tot_v2, "top_bt_v2": top_bt_v2,
    }
    (REPORTS_DIR / "step2_to_5_v2_val900.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n✅ Saved step2_to_5_v2_val900.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
