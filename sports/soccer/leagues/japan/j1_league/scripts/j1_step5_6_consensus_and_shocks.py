"""
sports/soccer/leagues/japan/j1_league/scripts/j1_step5_6_consensus_and_shocks.py
========================================================================================
Japan J1 League — Steps 5 & 6: Orthogonal K4/K5 Consensus Panel Selection,
3D Market Shock Tuning & Val-Driven Discipline Gates (900-Val ONLY, ZERO Test Peeking)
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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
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
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    compute_3d_market_shocks,
    devig_power_odds,
    is_counter_tempo_totals_bet,
)
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import (
    REPORTS_DIR,
    build_j1_feature_matrices,
    compute_j1_early_season_mask,
    compute_rolling_l20_goals,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j1_clean,
)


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


def score_eval_list(evals, tier_flag: str, mask_allow=None):
    pnls = np.zeros(len(evals), dtype=float)
    bets, wins = 0, 0
    for i, ev in enumerate(evals):
        if ev[tier_flag] and (mask_allow is None or mask_allow[i]):
            bets += 1
            wins += int(ev["result"] == "WON")
            pnls[i] = float(ev["pnl"])
    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    net = float(pnls.sum())
    f1, f2, f3 = float(pnls[:300].sum()), float(pnls[300:600].sum()), float(pnls[600:].sum())
    calmar = net / max(1.0, dd)
    return {
        "bets": bets, "wins": wins,
        "sr": round(100.0 * wins / bets, 1) if bets else 0.0,
        "pnl": round(net, 2),
        "roi": round(100.0 * net / bets, 2) if bets else 0.0,
        "dd": round(dd, 2),
        "calmar": round(calmar, 3),
        "folds": [round(f1, 2), round(f2, 2), round(f3, 2)],
        "pos_folds": int(f1 > 0) + int(f2 > 0) + int(f3 > 0),
    }


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J1 LEAGUE — STEPS 5 & 6: ORTHOGONAL K4/K5 CONSENSUS, 3D SHOCKS & GATES (900-VAL ONLY)")
    print("=" * 124)

    clean_df = load_or_build_j1_clean(force_rebuild=False)
    X47, X57, X75 = build_j1_feature_matrices(clean_df)
    early_all = compute_j1_early_season_mask(clean_df, min_games=4)
    lg_g20_all = compute_rolling_l20_goals(clean_df)

    n = len(clean_df)
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)
    early_val = early_all[n - 1200 : n - 300]
    lg_g20_val = lg_g20_all[n - 1200 : n - 300]

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)
    y_val_ov = y_ov[n - 1200 : n - 300]
    y_val_bt = y_bt[n - 1200 : n - 300]

    oo = pd.to_numeric(val_df["OU25_Over"], errors="coerce").to_numpy(dtype=float)
    ou = pd.to_numeric(val_df["OU25_Under"], errors="coerce").to_numpy(dtype=float)
    by = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").to_numpy(dtype=float)
    bn = pd.to_numeric(val_df["BTTS_No"], errors="coerce").to_numpy(dtype=float)
    mkt_ov = np.array([devig_power_odds([oo[i], ou[i]])[0] if (math.isfinite(oo[i]) and math.isfinite(ou[i]) and oo[i] > 1.01 and ou[i] > 1.01) else np.nan for i in range(len(val_df))])
    mkt_bt = np.array([devig_power_odds([by[i], bn[i]])[0] if (math.isfinite(by[i]) and math.isfinite(bn[i]) and by[i] > 1.01 and bn[i] > 1.01) else np.nan for i in range(len(val_df))])

    # ---- FIT ALL 7 TUNED TOTALS SPECIALISTS & 7 TUNED BTTS SPECIALISTS ON 3-FOLD 900-VAL ----
    tot_raw: Dict[str, List[np.ndarray]] = {}
    bt_raw: Dict[str, List[np.ndarray]] = {}
    dc_1x_l, dc_x2_l, dc_ov_l = [], [], []

    for fi, (fs, fe) in enumerate(val_folds, 1):
        print(f"  Fitting Fold {fi}/3 [{fs}:{fe}]...")
        w20 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.0)
        w25 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.5)
        w30 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=3.0)

        X75_tr, X75_va = X75[:fs], X75[fs:fe]
        X57_tr, X57_va = X57[:fs], X57[fs:fe]
        sc57 = StandardScaler(); X57s_tr, X57s_va = sc57.fit_transform(X57_tr), sc57.transform(X57_va)

        # DC anchor for 3D shocks
        _, _, d1x, dx2, dov, rho_f = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
        dc_1x_l.append(d1x); dc_x2_l.append(dx2); dc_ov_l.append(dov)

        # === TOTALS POOL (7 Tuned Orthogonal Specialists) ===
        # 1. LGB-Pois-X75 (Law 11 PASS -2.0 bps)
        m1h = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, min_child_samples=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=4.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X75_tr, y_h[:fs], sample_weight=w20)
        m1a = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, min_child_samples=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=4.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X75_tr, y_a[:fs], sample_weight=w20)
        tot_raw.setdefault("LGB-Pois-X75", []).append(lambdas_to_probs(m1h.predict(X75_va), m1a.predict(X75_va), rho=rho_f)["p_over25"])

        # 2. XGB-Pois-X75 (+6.0 bps)
        m2h = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, min_child_weight=10, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=6.0, reg_alpha=1.0, random_state=42, n_jobs=4).fit(X75_tr, y_h[:fs], sample_weight=w20)
        m2a = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, min_child_weight=10, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=6.0, reg_alpha=1.0, random_state=43, n_jobs=4).fit(X75_tr, y_a[:fs], sample_weight=w20)
        tot_raw.setdefault("XGB-Pois-X75", []).append(lambdas_to_probs(m2h.predict(X75_va), m2a.predict(X75_va), rho=rho_f)["p_over25"])

        # 3. HistGBDT-X75 (+6.5 bps, +14.88u)
        m3 = HistGradientBoostingClassifier(max_iter=160, max_depth=2, min_samples_leaf=45, learning_rate=0.025, l2_regularization=15.0, random_state=42).fit(X75_tr, y_ov[:fs], sample_weight=w20)
        tot_raw.setdefault("HistGBDT-X75", []).append(m3.predict_proba(X75_va)[:, 1])

        # 4. LGB-Bin-X75 (+13.48u)
        m4 = lgb.LGBMClassifier(n_estimators=180, max_depth=3, num_leaves=8, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=12.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X75_tr, y_ov[:fs], sample_weight=w20)
        tot_raw.setdefault("LGB-Bin-X75", []).append(m4.predict_proba(X75_va)[:, 1])

        # 5. LGB-Pois-X57 (3/3 positive folds in Part A)
        m5h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=3, num_leaves=7, min_child_samples=35, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, random_state=42, n_jobs=4, verbose=-1).fit(X57_tr, y_h[:fs], sample_weight=w20)
        m5a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=3, num_leaves=7, min_child_samples=35, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, random_state=43, n_jobs=4, verbose=-1).fit(X57_tr, y_a[:fs], sample_weight=w20)
        tot_raw.setdefault("LGB-Pois-X57", []).append(lambdas_to_probs(m5h.predict(X57_va), m5a.predict(X57_va), rho=rho_f)["p_over25"])

        # 6. ElasticNet-X57 (Linear orthogonal anchor from Part A 3/3 positive folds)
        m6 = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.35, C=0.03, max_iter=350, random_state=42).fit(X57s_tr, y_ov[:fs], sample_weight=w20)
        tot_raw.setdefault("ElasticNet-X57", []).append(m6.predict_proba(X57s_va)[:, 1])

        # 7. HistGBDT-X57
        m7 = HistGradientBoostingClassifier(max_iter=160, max_depth=2, min_samples_leaf=45, learning_rate=0.025, l2_regularization=15.0, random_state=42).fit(X57_tr, y_ov[:fs], sample_weight=w20)
        tot_raw.setdefault("HistGBDT-X57", []).append(m7.predict_proba(X57_va)[:, 1])

        # === BTTS POOL (7 Tuned Orthogonal Specialists on X57_1X2) ===
        # 1. LGB-Bin-hl3 (+14.55u, 3/3 pos folds)
        b1 = lgb.LGBMClassifier(n_estimators=180, max_depth=3, num_leaves=8, min_child_samples=30, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=8.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X57_tr, y_bt[:fs], sample_weight=w30)
        bt_raw.setdefault("LGB-Bin", []).append(b1.predict_proba(X57_va)[:, 1])

        # 2. Cat-Fact-BTTS (+13.63u, Factorized P(H>=1)*P(A>=1))
        b2h = CatBoostClassifier(iterations=220, depth=4, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=42, verbose=0, thread_count=4).fit(X57_tr, y_h1[:fs], sample_weight=w30)
        b2a = CatBoostClassifier(iterations=220, depth=4, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=43, verbose=0, thread_count=4).fit(X57_tr, y_a1[:fs], sample_weight=w30)
        bt_raw.setdefault("Cat-Fact-BTTS", []).append(b2h.predict_proba(X57_va)[:, 1] * b2a.predict_proba(X57_va)[:, 1])

        # 3. ET-Fact-BTTS (+21.6b, +2.86u, Factorized)
        b3h = ExtraTreesClassifier(n_estimators=300, max_depth=7, min_samples_leaf=40, max_features="sqrt", random_state=42, n_jobs=4).fit(X57_tr, y_h1[:fs], sample_weight=w30)
        b3a = ExtraTreesClassifier(n_estimators=300, max_depth=7, min_samples_leaf=40, max_features="sqrt", random_state=43, n_jobs=4).fit(X57_tr, y_a1[:fs], sample_weight=w30)
        bt_raw.setdefault("ET-Fact-BTTS", []).append(b3h.predict_proba(X57_va)[:, 1] * b3a.predict_proba(X57_va)[:, 1])

        # 4. HistGBDT-hl2.5 (+7.97u)
        b4 = HistGradientBoostingClassifier(max_iter=180, max_depth=3, learning_rate=0.03, min_samples_leaf=25, l2_regularization=5.0, random_state=42).fit(X57_tr, y_bt[:fs], sample_weight=w25)
        bt_raw.setdefault("HistGBDT", []).append(b4.predict_proba(X57_va)[:, 1])

        # 5. RandomForest-hl2.5 (+1.78u, low DD 11.74u)
        b5 = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4).fit(X57_tr, y_bt[:fs], sample_weight=w25)
        bt_raw.setdefault("RandomForest", []).append(b5.predict_proba(X57_va)[:, 1])

        # 6. LGB-Fact-BTTS (+0.92u, Factorized)
        b6h = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, random_state=42, n_jobs=4, verbose=-1).fit(X57_tr, y_h1[:fs], sample_weight=w25)
        b6a = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, random_state=43, n_jobs=4, verbose=-1).fit(X57_tr, y_a1[:fs], sample_weight=w25)
        bt_raw.setdefault("LGB-Fact-BTTS", []).append(b6h.predict_proba(X57_va)[:, 1] * b6a.predict_proba(X57_va)[:, 1])

        # 7. XGB-Pois-BTTS (+17.8b count model orthogonal anchor)
        b7h = xgb.XGBRegressor(objective="count:poisson", n_estimators=180, max_depth=2, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=42, n_jobs=4).fit(X57_tr, y_h[:fs], sample_weight=w30)
        b7a = xgb.XGBRegressor(objective="count:poisson", n_estimators=180, max_depth=2, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=43, n_jobs=4).fit(X57_tr, y_a[:fs], sample_weight=w30)
        bt_raw.setdefault("XGB-Pois-BTTS", []).append(lambdas_to_probs(b7h.predict(X57_va), b7a.predict(X57_va), rho=rho_f)["p_btts_yes"])

    dc_1x_all = np.concatenate(dc_1x_l)
    dc_x2_all = np.concatenate(dc_x2_l)
    dc_ov_all = np.concatenate(dc_ov_l)

    # Temperature calibrate every model strictly on 900-Val
    tot_cal = {}
    for m, arrs in tot_raw.items():
        pr = np.concatenate(arrs)
        t = float(np.clip(fit_temperature_scaler(pr, y_val_ov), 0.70, 1.45))
        tot_cal[m] = {"p_over25": apply_temperature_scaler(pr, t)}

    bt_cal = {}
    for m, arrs in bt_raw.items():
        pr = np.concatenate(arrs)
        t = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.70, 1.45))
        bt_cal[m] = {"p_btts_yes": apply_temperature_scaler(pr, t)}

    # ---- STEP 5A: EVALUATE ALL K=4 & K=5 TOTALS PANELS ON 900-VAL ----
    print("\n" + "=" * 124)
    print("🏆 STEP 5A: TOP TOTALS K=4 & K=5 ORTHOGONAL CONSENSUS PANELS (900-VAL)")
    print("=" * 124)
    tot_names = list(tot_cal.keys())
    tot_candidates = []
    mk_ov = np.isfinite(mkt_ov)
    bk_ov = float(brier_score_loss(y_val_ov[mk_ov], mkt_ov[mk_ov]))
    lk_ov = float(log_loss(y_val_ov[mk_ov], np.clip(mkt_ov[mk_ov], 1e-4, 1 - 1e-4)))

    for k in [4, 5]:
        for combo in itertools.combinations(tot_names, k):
            p_ens = np.mean([tot_cal[m]["p_over25"] for m in combo], axis=0)
            bm = float(brier_score_loss(y_val_ov[mk_ov], p_ens[mk_ov]))
            lm = float(log_loss(y_val_ov[mk_ov], np.clip(p_ens[mk_ov], 1e-4, 1 - 1e-4)))
            bps = (bm - bk_ov) * 10000.0
            l11 = (bm < bk_ov) and (lm < lk_ov)
            panel = make_panel_config(f"K{k}_Tot", list(combo))
            res = evaluate_panel_across_slate(val_df, panel, {m: tot_cal[m] for m in combo}, active_markets=("totals",))
            ev_list = res["per_market_evals"]["totals"]
            for tier_flag, tlbl in [("in_opt_a", "Opt A"), ("in_opt_b", "Opt B"), ("in_opt_c", "Opt C")]:
                st = score_eval_list(ev_list, tier_flag)
                if st["bets"] >= 60:
                    tot_candidates.append({
                        "k": k, "models": list(combo), "tier": tier_flag, "tlbl": tlbl,
                        "bps": round(bps, 1), "law11": l11, **st
                    })

    tot_candidates.sort(key=lambda x: (x["pos_folds"] == 3, x["calmar"], x["roi"]), reverse=True)
    for c in tot_candidates[:12]:
        print(f"  K{c['k']} {c['tlbl']:5s} | {c['bps']:+5.1f}b {'L11' if c['law11'] else '   '} | {c['bets']:>3}b {c['sr']:4.1f}% | {c['pnl']:+6.2f}u ({c['roi']:+5.2f}%) | DD {c['dd']:5.2f}u | Calmar {c['calmar']:5.2f} | {c['folds']} | {'+'.join(c['models'])}")

    # ---- STEP 5B: EVALUATE ALL K=4 & K=5 BTTS PANELS ON 900-VAL ----
    print("\n" + "=" * 124)
    print("🏆 STEP 5B: TOP BTTS K=4 & K=5 ORTHOGONAL CONSENSUS PANELS (900-VAL)")
    print("=" * 124)
    bt_names = list(bt_cal.keys())
    bt_candidates = []
    mk_bt = np.isfinite(mkt_bt)
    bk_bt = float(brier_score_loss(y_val_bt[mk_bt], mkt_bt[mk_bt]))
    lk_bt = float(log_loss(y_val_bt[mk_bt], np.clip(mkt_bt[mk_bt], 1e-4, 1 - 1e-4)))

    for k in [4, 5]:
        for combo in itertools.combinations(bt_names, k):
            p_ens = np.mean([bt_cal[m]["p_btts_yes"] for m in combo], axis=0)
            bm = float(brier_score_loss(y_val_bt[mk_bt], p_ens[mk_bt]))
            lm = float(log_loss(y_val_bt[mk_bt], np.clip(p_ens[mk_bt], 1e-4, 1 - 1e-4)))
            bps = (bm - bk_bt) * 10000.0
            l11 = (bm < bk_bt) and (lm < lk_bt)
            panel = make_panel_config(f"K{k}_BTTS", list(combo))
            res = evaluate_panel_across_slate(val_df, panel, {m: bt_cal[m] for m in combo}, active_markets=("btts",))
            ev_list = res["per_market_evals"]["btts"]
            for tier_flag, tlbl in [("in_opt_a", "Opt A"), ("in_opt_b", "Opt B"), ("in_opt_c", "Opt C")]:
                st = score_eval_list(ev_list, tier_flag)
                if st["bets"] >= 60:
                    bt_candidates.append({
                        "k": k, "models": list(combo), "tier": tier_flag, "tlbl": tlbl,
                        "bps": round(bps, 1), "law11": l11, **st
                    })

    bt_candidates.sort(key=lambda x: (x["pos_folds"] == 3, x["calmar"], x["roi"]), reverse=True)
    for c in bt_candidates[:12]:
        print(f"  K{c['k']} {c['tlbl']:5s} | {c['bps']:+5.1f}b {'L11' if c['law11'] else '   '} | {c['bets']:>3}b {c['sr']:4.1f}% | {c['pnl']:+6.2f}u ({c['roi']:+5.2f}%) | DD {c['dd']:5.2f}u | Calmar {c['calmar']:5.2f} | {c['folds']} | {'+'.join(c['models'])}")

    # ---- STEP 6: 3D MARKET SHOCK DIAGNOSTICS & VAL-DRIVEN DISCIPLINE GATES ON TOP CHAMPIONS ----
    best_tot = tot_candidates[0]
    best_bt = bt_candidates[0]
    p_ov_val = np.mean([tot_cal[m]["p_over25"] for m in best_tot["models"]], axis=0)
    p_bt_val = np.mean([bt_cal[m]["p_btts_yes"] for m in best_bt["models"]], axis=0)

    val_tot_ev = evaluate_panel_across_slate(
        val_df, make_panel_config("BestTot", best_tot["models"]),
        {m: tot_cal[m] for m in best_tot["models"]}, active_markets=("totals",)
    )["per_market_evals"]["totals"]
    val_bt_ev = evaluate_panel_across_slate(
        val_df, make_panel_config("BestBT", best_bt["models"]),
        {m: bt_cal[m] for m in best_bt["models"]}, active_markets=("btts",)
    )["per_market_evals"]["btts"]

    shocks_val = compute_3d_market_shocks(val_df, dc_1x_all, dc_x2_all, dc_ov_all, p_bt_val)

    # Test Consensus Tempo Shock vs Raw Tempo Shock correlation with actual O2.5 & Total Goals on 900-Val
    tot_goals_val = val_df["FT_HomeScore"].values.astype(float) + val_df["FT_AwayScore"].values.astype(float)
    raw_ts = np.array([safe_float(s["tempo_shock"]) for s in shocks_val])
    cons_ts = np.full(len(val_df), np.nan)
    btts_edge_sh = np.full(len(val_df), np.nan)
    for i in range(len(val_df)):
        if math.isfinite(mkt_ov[i]):
            cons_ts[i] = np.clip((0.5 * (mkt_ov[i] + p_ov_val[i]) - 0.496) / 0.12 * 10.0, -10.0, 10.0)
        if math.isfinite(mkt_bt[i]):
            btts_edge_sh[i] = np.clip((p_bt_val[i] - mkt_bt[i]) / 0.12 * 10.0, -10.0, 10.0)

    m1 = np.isfinite(raw_ts); m2 = np.isfinite(cons_ts)
    r_raw = float(np.corrcoef(raw_ts[m1], tot_goals_val[m1])[0, 1])
    r_cons = float(np.corrcoef(cons_ts[m2], tot_goals_val[m2])[0, 1])
    r_ov_raw = float(np.corrcoef(raw_ts[m1], y_val_ov[m1])[0, 1])
    r_ov_cons = float(np.corrcoef(cons_ts[m2], y_val_ov[m2])[0, 1])
    print("\n" + "=" * 124)
    print("⚡ STEP 6: 3D MARKET SHOCK DIAGNOSTICS & VAL-DRIVEN DISCIPLINE GATES (900-VAL)")
    print("=" * 124)
    print(f"  Tempo Shock Correlation w/ Actual Goals: Raw={r_raw:+.4f} vs Consensus={r_cons:+.4f} | w/ O2.5: Raw={r_ov_raw:+.4f} vs Consensus={r_ov_cons:+.4f}")

    # Check high vs low consensus tempo shock hit rates
    hi_m = m2 & (cons_ts >= 3.0); lo_m = m2 & (cons_ts <= -3.0)
    print(f"  Consensus Tempo Shock >= +3.0 (n={hi_m.sum()}): Actual O2.5 = {100*y_val_ov[hi_m].mean():.1f}% (AvgG={tot_goals_val[hi_m].mean():.2f})")
    print(f"  Consensus Tempo Shock <= -3.0 (n={lo_m.sum()}): Actual O2.5 = {100*y_val_ov[lo_m].mean():.1f}% (AvgG={tot_goals_val[lo_m].mean():.2f})")

    # Audit every candidate gate strictly on 900-Val
    t_flag, b_flag = best_tot["tier"], best_bt["tier"]
    print(f"\n  Baseline Totals ({best_tot['tlbl']}): {best_tot['bets']}b {best_tot['sr']}% SR | {best_tot['pnl']:+.2f}u ({best_tot['roi']:+.2f}%) | DD {best_tot['dd']:.2f}u")
    print(f"  Baseline BTTS   ({best_bt['tlbl']}): {best_bt['bets']}b {best_bt['sr']}% SR | {best_bt['pnl']:+.2f}u ({best_bt['roi']:+.2f}%) | DD {best_bt['dd']:.2f}u")

    gate_tests = [
        ("MW 1-4 Early Season (Totals)", [not early_val[i] for i in range(len(val_df))], "tot"),
        ("MW 1-4 Early Season (BTTS)", [not early_val[i] for i in range(len(val_df))], "bt"),
        ("Fav-Flipped Gate (Totals)", [shocks_val[i]["shock_alert"] != "Favorite Flipped" for i in range(len(val_df))], "tot"),
        ("Fav-Flipped Gate (BTTS)", [shocks_val[i]["shock_alert"] != "Favorite Flipped" for i in range(len(val_df))], "bt"),
        ("Counter-Tempo Gate (Totals)", [not is_counter_tempo_totals_bet(val_tot_ev[i], shocks_val[i]["shock_alert"]) for i in range(len(val_df))], "tot"),
        ("High-Tempo Under >=2.75 (Tot)", [not (("Under 2.5" in val_tot_ev[i]["pick_tagged"]) and lg_g20_val[i] >= 2.75) for i in range(len(val_df))], "tot"),
        ("High-Tempo Under >=2.85 (Tot)", [not (("Under 2.5" in val_tot_ev[i]["pick_tagged"]) and lg_g20_val[i] >= 2.85) for i in range(len(val_df))], "tot"),
        ("Winner Shock >= 6.5 (Totals)", [not (math.isfinite(safe_float(shocks_val[i]["winner_shock"])) and safe_float(shocks_val[i]["winner_shock"]) >= 6.5) for i in range(len(val_df))], "tot"),
        ("Winner Shock >= 6.5 (BTTS)", [not (math.isfinite(safe_float(shocks_val[i]["winner_shock"])) and safe_float(shocks_val[i]["winner_shock"]) >= 6.5) for i in range(len(val_df))], "bt"),
    ]
    print("\n  Gate Ablation on 900-Val:")
    for glbl, allow, kind in gate_tests:
        if kind == "tot":
            st = score_eval_list(val_tot_ev, t_flag, allow)
            diff = st["pnl"] - best_tot["pnl"]
        else:
            st = score_eval_list(val_bt_ev, b_flag, allow)
            diff = st["pnl"] - best_bt["pnl"]
        print(f"    {glbl:<32} -> {st['bets']:>3}b {st['sr']:4.1f}% | {st['pnl']:+6.2f}u (d={diff:+5.2f}u) | ROI {st['roi']:+5.2f}% | DD {st['dd']:5.2f}u | Calmar {st['calmar']:5.2f}")

    out = {
        "top_totals_panels": tot_candidates[:10],
        "top_btts_panels": bt_candidates[:10],
        "tempo_shock_r_goals": {"raw": round(r_raw, 4), "consensus": round(r_cons, 4)},
        "tempo_shock_r_o25": {"raw": round(r_ov_raw, 4), "consensus": round(r_ov_cons, 4)},
    }
    out_path = REPORTS_DIR / "step5_6_consensus_and_shocks_val900.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n✅ Saved Step 5 & 6 results to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
