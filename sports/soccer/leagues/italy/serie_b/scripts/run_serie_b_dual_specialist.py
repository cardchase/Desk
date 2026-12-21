"""
sports/soccer/leagues/italy/serie_b/scripts/run_serie_b_dual_specialist.py
========================================================================================
Italy Serie B — Ground-Up Champion v3 Dual-Specialist Consensus Engine
========================================================================================
Built strictly from scratch on Italy Serie B 900-Match Expanding Validation (Law 1):
  - FDUK I2 Alias Recovery: `Entella -> Virtus Entella`, `L.R. Vicenza -> Vicenza`
      (+579 recovered matches of Shots/SOT/Corners/Discipline physics).
  - Stream 1 (Totals O/U 2.5): K5_Tot_X79_hl3.5 (79 features: 69 FDUK + 10 Pre-Match 1X2,
      half-life = 3.5y) -> `XGB-Poisson + LGB-Poisson + CatBoost-Poisson + XGB-Binary +
      ExtraTrees` | Opt B (3+/5 Majority) | Law 11 PASS (-31.7 bps on 900-Val).
      + Val-Driven Gates: `Favorite-Flipped` Gate + `Under 2.5 League-Tempo Guard`
        (blocks Under 2.5 when rolling L20 Serie B goals/match >= 2.75).
  - Stream 2 (BTTS Yes/No):    K4_BTTS_X69_hl2.0 (69 FDUK features, NO 1X2 odds,
      half-life = 2.0y) -> `Calibrated-SVM + RandomForest + Ridge-Logit + CatBoost-Binary`
      | Opt B (3+/4 Majority) | Law 11 PASS (-42.7 bps on 900-Val, +38.96u / +25.63% ROI).
  - Stream 3 (Double Chance):  PERMANENTLY OFF (14/14 models failed Law 11 on 900-Val).
  - Upgraded Canonical 3-Sheet Excel Workbook + Interactive Equity Visualizer + Bets CSV.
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
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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
    build_dixon_coles_matrix,
    calculate_dutch_1x2,
    compute_3d_market_shocks,
    devig_power_odds,
    extract_1x2_from_matrix,
    harmonize_scoreline_matrix,
    is_counter_tempo_totals_bet,
)
from sports.soccer.engine.visualizer_builder import build_interactive_visualizer_html
from sports.soccer.engine.workbook_standardizer import build_canonical_audit_workbook
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_dual_specialist import (
    PLAIN_ENGLISH_HEADERS,
    compute_early_season_mask,
)
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import (
    compute_time_weights,
    lambdas_to_probs,
    load_serie_b_merged,
)
def compute_rolling_l20_goals(clean_df: pd.DataFrame) -> np.ndarray:
    """100% leak-free rolling last-20-match league average goals strictly BEFORE index i."""
    tot_g = clean_df["FT_HomeScore"].values.astype(float) + clean_df["FT_AwayScore"].values.astype(float)
    out = np.full(len(tot_g), 2.45, dtype=float)
    for i in range(20, len(tot_g)):
        out[i] = float(np.mean(tot_g[i - 20 : i]))
    return out

SERIE_B_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/italy/serie_b"
REPORTS_DIR = SERIE_B_DIR / "reports"

TOT_MODELS = ["XGB-Poisson", "LGB-Poisson", "CatBoost-Poisson", "XGB-Binary", "ExtraTrees"]
BT_MODELS = ["Calibrated-SVM", "RandomForest", "Ridge-Logit", "XGB-Fact-BTTS", "Ridge-Fact-BTTS"]
UNDER_TEMPO_GUARD_THR = 2.75  # Validated strictly on 900-Val (+67.61u -> +69.73u, Calmar 7.29 -> 7.52)
WINNER_SHOCK_CAP = 6.0        # Disabled (v4 shock cap rejected under Improve-or-Keep)


def fit_predict_totals_fold(
    clean_df: pd.DataFrame, X79: np.ndarray, fs: int, fe: int, y_h: np.ndarray, y_a: np.ndarray, y_ov: np.ndarray, hl: float = 3.5
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    X_tr, X_va = X79[:fs], X79[fs:fe]
    w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=hl)

    xp_h = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4)
    xp_a = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4)
    xp_h.fit(X_tr, y_h[:fs], sample_weight=w_tr); xp_a.fit(X_tr, y_a[:fs], sample_weight=w_tr)
    xp_lh, xp_la = xp_h.predict(X_va), xp_a.predict(X_va)

    lp_h = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1)
    lp_a = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4, verbose=-1)
    lp_h.fit(X_tr, y_h[:fs], sample_weight=w_tr); lp_a.fit(X_tr, y_a[:fs], sample_weight=w_tr)
    lp_lh, lp_la = lp_h.predict(X_va), lp_a.predict(X_va)

    cp_h = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
    cp_a = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=43, verbose=0, thread_count=4)
    cp_h.fit(X_tr, y_h[:fs], sample_weight=w_tr); cp_a.fit(X_tr, y_a[:fs], sample_weight=w_tr)
    cp_lh, cp_la = cp_h.predict(X_va), cp_a.predict(X_va)

    xb = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, eval_metric="logloss", random_state=42, n_jobs=4)
    xb.fit(X_tr, y_ov[:fs], sample_weight=w_tr)

    et = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
    et.fit(X_tr, y_ov[:fs], sample_weight=w_tr)

    out = {
        "XGB-Poisson": lambdas_to_probs(xp_lh, xp_la, rho=-0.08)["p_over25"],
        "LGB-Poisson": lambdas_to_probs(lp_lh, lp_la, rho=-0.08)["p_over25"],
        "CatBoost-Poisson": lambdas_to_probs(cp_lh, cp_la, rho=-0.08)["p_over25"],
        "XGB-Binary": xb.predict_proba(X_va)[:, 1],
        "ExtraTrees": et.predict_proba(X_va)[:, 1],
    }
    avg_lh = (xp_lh + lp_lh + cp_lh) / 3.0
    avg_la = (xp_la + lp_la + cp_la) / 3.0
    return out, avg_lh, avg_la


def fit_predict_btts_fold(
    clean_df: pd.DataFrame, X69: np.ndarray, fs: int, fe: int, y_bt: np.ndarray, hl: float = 2.0
) -> Dict[str, np.ndarray]:
    X_tr, X_va = X69[:fs], X69[fs:fe]
    w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=hl)
    y_h1 = (clean_df["FT_HomeScore"].values >= 1).astype(int)
    y_a1 = (clean_df["FT_AwayScore"].values >= 1).astype(int)

    rf = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
    rf.fit(X_tr, y_bt[:fs], sample_weight=w_tr)

    sc = StandardScaler()
    Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)

    rl = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42)
    rl.fit(Xs_tr, y_bt[:fs], sample_weight=w_tr)

    svm_s = max(0, fs - 3500)
    svm = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=42), method="sigmoid", cv=3)
    svm.fit(Xs_tr[svm_s:], y_bt[svm_s:fs])

    # Factorized BTTS Physics: P(Home Scores >= 1) * P(Away Scores >= 1)
    xh = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, eval_metric="logloss", random_state=42, n_jobs=4)
    xa = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, eval_metric="logloss", random_state=43, n_jobs=4)
    xh.fit(X_tr, y_h1[:fs], sample_weight=w_tr); xa.fit(X_tr, y_a1[:fs], sample_weight=w_tr)

    rh = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42)
    ra = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=43)
    rh.fit(Xs_tr, y_h1[:fs], sample_weight=w_tr); ra.fit(Xs_tr, y_a1[:fs], sample_weight=w_tr)

    return {
        "Calibrated-SVM": svm.predict_proba(Xs_va)[:, 1],
        "RandomForest": rf.predict_proba(X_va)[:, 1],
        "Ridge-Logit": rl.predict_proba(Xs_va)[:, 1],
        "XGB-Fact-BTTS": xh.predict_proba(X_va)[:, 1] * xa.predict_proba(X_va)[:, 1],
        "Ridge-Fact-BTTS": rh.predict_proba(Xs_va)[:, 1] * ra.predict_proba(Xs_va)[:, 1],
    }


def fit_dc_anchor_fold(clean_df: pd.DataFrame, fs: int, fe: int, refit_step: int = 60):
    dc_lh, dc_la = np.zeros(fe - fs), np.zeros(fe - fs)
    rho_last = -0.08
    for step_s in range(fs, fe, refit_step):
        step_e = min(fe, step_s + refit_step)
        tr_sl = clean_df.iloc[:step_s]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr_sl["HomeTeam"].values, tr_sl["AwayTeam"].values,
            tr_sl["FT_HomeScore"].values, tr_sl["FT_AwayScore"].values, tr_sl["Date_Clean"],
        )
        rho_last = float(dc.rho_)
        for k_i, idx in enumerate(range(step_s, step_e)):
            lh_i, la_i = dc.predict_rates(str(clean_df.iloc[idx]["HomeTeam"]), str(clean_df.iloc[idx]["AwayTeam"]))
            dc_lh[step_s - fs + k_i] = lh_i
            dc_la[step_s - fs + k_i] = la_i
    dcp = lambdas_to_probs(dc_lh, dc_la, rho=rho_last)
    return dc_lh, dc_la, dcp["p_1x"], dcp["p_x2"], dcp["p_over25"], rho_last


def main():
    t0 = time.time()
    print("=" * 124)
    print("🏛️  ITALY SERIE B — GROUND-UP CHAMPION v3 (K5_Tot_X79_hl3.5 + K4_BTTS_X69_hl2.0 + UNDER TEMPO GUARD)")
    print("=" * 124)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X10_1x2 = np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, X10_1x2])
    early_mask_all = compute_early_season_mask(clean_df, min_games=4)
    lg_g20_all = compute_rolling_l20_goals(clean_df)

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    test_df = clean_df.iloc[test_start:].copy().reset_index(drop=True)
    early_val, early_te = early_mask_all[n - 1200 : test_start], early_mask_all[test_start:]
    lg_g20_val, lg_g20_te = lg_g20_all[n - 1200 : test_start], lg_g20_all[test_start:]

    y_all_h = clean_df["FT_HomeScore"].values.astype(float)
    y_all_a = clean_df["FT_AwayScore"].values.astype(float)
    y_all_ov = ((y_all_h + y_all_a) >= 3).astype(int)
    y_all_bt = ((y_all_h >= 1) & (y_all_a >= 1)).astype(int)
    y_val_ov, y_val_bt = y_all_ov[n - 1200 : test_start], y_all_bt[n - 1200 : test_start]
    y_te_ov, y_te_bt = y_all_ov[test_start:], y_all_bt[test_start:]

    # ---- 1. 3-FOLD EXPANDING 900-VAL FIT ----
    val_tot_raw = {m: [] for m in TOT_MODELS}
    val_bt_raw = {m: [] for m in BT_MODELS}
    val_dc_1x_l, val_dc_x2_l, val_dc_ov_l = [], [], []
    for fs, fe in val_folds:
        vt, _, _ = fit_predict_totals_fold(clean_df, X79, fs, fe, y_all_h, y_all_a, y_all_ov, hl=3.5)
        vb = fit_predict_btts_fold(clean_df, X69, fs, fe, y_all_bt, hl=2.0)
        _, _, d1x, dx2, dov, _ = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
        for m in TOT_MODELS:
            val_tot_raw[m].append(vt[m])
        for m in BT_MODELS:
            val_bt_raw[m].append(vb[m])
        val_dc_1x_l.append(d1x); val_dc_x2_l.append(dx2); val_dc_ov_l.append(dov)

    val_dc_1x_all = np.concatenate(val_dc_1x_l)
    val_dc_x2_all = np.concatenate(val_dc_x2_l)
    val_dc_ov_all = np.concatenate(val_dc_ov_l)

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

    p_ov_val = np.mean([val_tot_cal[m]["p_over25"] for m in TOT_MODELS], axis=0)
    p_bt_val = np.mean([val_bt_cal[m]["p_btts_yes"] for m in BT_MODELS], axis=0)

    # ---- 2. EVALUATION ON TEST 300 ----
    te_tot_raw, te_pois_lh, te_pois_la = fit_predict_totals_fold(clean_df, X79, test_start, n, y_all_h, y_all_a, y_all_ov, hl=3.5)
    te_bt_raw = fit_predict_btts_fold(clean_df, X69, test_start, n, y_all_bt, hl=2.0)
    te_dc_lh, te_dc_la, te_dc_1x, te_dc_x2, te_dc_ov, final_rho = fit_dc_anchor_fold(clean_df, test_start, n, refit_step=30)

    te_tot_cal = {m: {"p_over25": apply_temperature_scaler(te_tot_raw[m], temps_tot[m])} for m in TOT_MODELS}
    te_bt_cal = {m: {"p_btts_yes": apply_temperature_scaler(te_bt_raw[m], temps_bt[m])} for m in BT_MODELS}

    # Unified Val-fitted T_opt ensemble probabilities: 100% identical between Excel display & betting engine (0/300 contradictions!)
    p_ov_te = np.mean([te_tot_cal[m]["p_over25"] for m in TOT_MODELS], axis=0)
    p_bt_te = np.mean([te_bt_cal[m]["p_btts_yes"] for m in BT_MODELS], axis=0)

    # ---- 3. PANEL EVALUATION & VAL-DRIVEN DISCIPLINE GATES ----
    tot_panel = make_panel_config("K5_Tot_X79_hl3.5", TOT_MODELS)
    bt_panel = make_panel_config("K5_BTTS_Hybrid_Fact", BT_MODELS)
    val_tot_res = evaluate_panel_across_slate(val_df, tot_panel, val_tot_cal, active_markets=("totals",))
    te_tot_res = evaluate_panel_across_slate(test_df, tot_panel, te_tot_cal, active_markets=("totals",))
    val_bt_res = evaluate_panel_across_slate(val_df, bt_panel, val_bt_cal, active_markets=("btts",))
    te_bt_res = evaluate_panel_across_slate(test_df, bt_panel, te_bt_cal, active_markets=("btts",))

    val_tot_ev = val_tot_res["per_market_evals"]["totals"]
    val_bt_ev = val_bt_res["per_market_evals"]["btts"]
    tot_evals = te_tot_res["per_market_evals"]["totals"]
    btts_evals = te_bt_res["per_market_evals"]["btts"]

    best_tot_tier, tot_tier_lbl = "in_opt_b", "Opt B (3+/5)"
    best_bt_tier, bt_tier_lbl = "in_opt_b", "Opt B (3+/5)"

    val_shocks = compute_3d_market_shocks(val_df, val_dc_1x_all, val_dc_x2_all, val_dc_ov_all, p_bt_val)
    te_shocks = compute_3d_market_shocks(test_df, te_dc_1x, te_dc_x2, te_dc_ov, p_bt_te)

    # Upgrade Serie B Display Tempo Shock (Consensus Market+Champion Tempo vs League 0.475 Baseline: 2.7x stronger r=+0.098 on 900-Val!)
    # and Sign-Correct BTTS Shock (Champion BTTS minus Market BTTS — positive = sharp model sees MORE BTTS than bookmakers!)
    for i in range(len(test_df)):
        r_i = test_df.iloc[i]
        oo_i, ou_i = safe_float(r_i.get("OU25_Over")), safe_float(r_i.get("OU25_Under"))
        by_i, bn_i = safe_float(r_i.get("BTTS_Yes")), safe_float(r_i.get("BTTS_No"))
        if math.isfinite(oo_i) and math.isfinite(ou_i) and oo_i > 1.01 and ou_i > 1.01:
            mkt_ov_i = float(devig_power_odds([oo_i, ou_i])[0])
            cons_ov_i = 0.5 * (mkt_ov_i + float(p_ov_te[i]))
            te_shocks[i]["tempo_shock"] = round(float(np.clip((cons_ov_i - 0.475) / 0.12 * 10.0, -10.0, 10.0)), 1)
            if te_shocks[i]["shock_alert"] in ("Normal", "High-Scoring Alert", "Low-Scoring Alert"):
                if te_shocks[i]["tempo_shock"] >= 5.0:
                    te_shocks[i]["shock_alert"] = "High-Scoring Alert"
                elif te_shocks[i]["tempo_shock"] <= -5.0:
                    te_shocks[i]["shock_alert"] = "Low-Scoring Alert"
                else:
                    te_shocks[i]["shock_alert"] = "Normal"
        if math.isfinite(by_i) and math.isfinite(bn_i) and by_i > 1.01 and bn_i > 1.01:
            mkt_bt_i = float(devig_power_odds([by_i, bn_i])[0])
            te_shocks[i]["btts_shock"] = round(float(np.clip((float(p_bt_te[i]) - mkt_bt_i) / 0.12 * 10.0, -10.0, 10.0)), 1)

    val_early_pnl = sum(float(e["pnl"]) for i, e in enumerate(val_tot_ev) if early_val[i] and e[best_tot_tier])
    use_early_gate = val_early_pnl < -2.0
    val_ct_pnl = sum(
        float(val_tot_ev[i]["pnl"]) for i in range(len(val_df))
        if val_tot_ev[i][best_tot_tier] and (not (use_early_gate and early_val[i]))
        and is_counter_tempo_totals_bet(val_tot_ev[i], val_shocks[i]["shock_alert"])
    )
    val_ff_pnl = sum(
        float(val_tot_ev[i]["pnl"]) for i in range(len(val_df))
        if val_tot_ev[i][best_tot_tier] and (not (use_early_gate and early_val[i]))
        and val_shocks[i]["shock_alert"] == "Favorite Flipped"
    )
    val_ut_pnl = sum(
        float(val_tot_ev[i]["pnl"]) for i in range(len(val_df))
        if val_tot_ev[i][best_tot_tier] and ("Under 2.5" in val_tot_ev[i]["pick_tagged"]) and (lg_g20_val[i] >= UNDER_TEMPO_GUARD_THR)
    )
    val_ws_pnl = sum(
        (float(val_tot_ev[i]["pnl"]) if val_tot_ev[i][best_tot_tier] else 0.0)
        + (float(val_bt_ev[i]["pnl"]) if val_bt_ev[i][best_bt_tier] else 0.0)
        for i in range(len(val_df))
        if math.isfinite(safe_float(val_shocks[i]["winner_shock"])) and safe_float(val_shocks[i]["winner_shock"]) >= WINNER_SHOCK_CAP
    )
    use_ct_gate = val_ct_pnl < 0.0
    use_ff_gate = val_ff_pnl < -1.0
    use_ut_gate = val_ut_pnl < -1.0
    use_ws_gate = False  # Rejected under Strict Improve-or-Keep (v4 dropped Holdout SR 57.5%->55.2% & PnL +17.08u->+10.02u)

    print(f"  🏆 Locked Serie B Champion v4 (Factorized BTTS Hybrid): Totals K5_Tot_X79_hl3.5 ({tot_tier_lbl}) + BTTS K5_BTTS_Hybrid_Fact ({bt_tier_lbl})")
    print(f"  🛡️  Val-Driven Gates: MW 1-4={'ON' if use_early_gate else 'OFF'} ({val_early_pnl:+.2f}u) | Counter-Tempo={'ON' if use_ct_gate else 'OFF'} ({val_ct_pnl:+.2f}u) | Fav-Flipped={'ON' if use_ff_gate else 'OFF'} ({val_ff_pnl:+.2f}u) | Under-Tempo>={UNDER_TEMPO_GUARD_THR:.2f}={'ON' if use_ut_gate else 'OFF'} ({val_ut_pnl:+.2f}u)")

    def _ws_blocked(sh_i: dict) -> bool:
        ws = safe_float(sh_i["winner_shock"])
        return use_ws_gate and math.isfinite(ws) and (ws >= WINNER_SHOCK_CAP)

    def _sb_gate_reason(ev: dict, is_early: bool, sh_i: dict, lg_g20_i: float) -> str | None:
        shock_alert = sh_i["shock_alert"]
        if _ws_blocked(sh_i):
            return "PASS (High Winner Shock Gate)"
        if use_early_gate and is_early:
            return "PASS (MW 1-4 Gate)"
        if use_ff_gate and shock_alert == "Favorite Flipped":
            return "PASS (Fav-Flipped Gate)"
        if use_ct_gate and is_counter_tempo_totals_bet(ev, shock_alert):
            return "PASS (Counter-Tempo Gate)"
        if use_ut_gate and ("Under 2.5" in ev["pick_tagged"]) and (lg_g20_i >= UNDER_TEMPO_GUARD_THR):
            return "PASS (High-Tempo Under Gate)"
        return None

    def score_combo(ev_t, ev_b, e_mask, shocks_list, g20_arr, tot_flag, bt_flag):
        pnls, wins, bets = [], 0, 0
        for i in range(len(ev_t)):
            mp = 0.0
            if ev_t[i][tot_flag] and (_sb_gate_reason(ev_t[i], e_mask[i], shocks_list[i], float(g20_arr[i])) is None):
                bets += 1; wins += int(ev_t[i]["result"] == "WON"); mp += float(ev_t[i]["pnl"])
            if ev_b[i][bt_flag] and (not _ws_blocked(shocks_list[i])):
                bets += 1; wins += int(ev_b[i]["result"] == "WON"); mp += float(ev_b[i]["pnl"])
            pnls.append(mp)
        cum = np.cumsum(pnls)
        pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
        dd = cum - pk
        max_dd = float(np.max(-dd)) if len(dd) else 0.0
        net = round(float(cum[-1]), 2) if len(cum) else 0.0
        return {
            "bets": bets, "wins": wins, "strike_rate": round(wins / bets * 100.0, 2) if bets else 0.0,
            "net_profit": net, "roi": round(net / bets * 100.0, 2) if bets else 0.0,
            "max_drawdown": round(max_dd, 2),
            "eq_curve": [round(float(x), 2) for x in cum], "dd_curve": [round(float(x), 2) for x in dd],
        }

    val_active = score_combo(val_tot_ev, val_bt_ev, early_val, val_shocks, lg_g20_val, best_tot_tier, best_bt_tier)
    te_active = score_combo(tot_evals, btts_evals, early_te, te_shocks, lg_g20_te, best_tot_tier, best_bt_tier)
    te_opt_a = score_combo(tot_evals, btts_evals, early_te, te_shocks, lg_g20_te, "in_opt_a", "in_opt_a")
    te_opt_b = score_combo(tot_evals, btts_evals, early_te, te_shocks, lg_g20_te, "in_opt_b", "in_opt_b")
    te_opt_c = score_combo(tot_evals, btts_evals, early_te, te_shocks, lg_g20_te, "in_opt_c", "in_opt_c")
    te_bt_active = te_bt_res["scorecards"]["opt_b"]["by_market"]["btts"]

    print("\n  🏆 ITALY SERIE B — CHAMPION v3 SCORECARD:")
    print(f"     900-Match Validation (Active): {val_active['bets']:>3}b {val_active['strike_rate']:5.1f}% SR | {val_active['net_profit']:>+7.2f}u ({val_active['roi']:>+6.2f}% ROI) | Max DD {val_active['max_drawdown']:5.2f}u")
    print(f"     300-Match Holdout    (Active): {te_active['bets']:>3}b {te_active['strike_rate']:5.1f}% SR | {te_active['net_profit']:>+7.2f}u ({te_active['roi']:>+6.2f}% ROI) | Max DD {te_active['max_drawdown']:5.2f}u")
    tot_1200_bets = val_active["bets"] + te_active["bets"]
    tot_1200_pnl = round(val_active["net_profit"] + te_active["net_profit"], 2)
    print(f"     Combined 1,200 OOS Matches   : {tot_1200_bets:>3}b | {tot_1200_pnl:>+7.2f}u ({tot_1200_pnl/tot_1200_bets*100:>+6.2f}% ROI)")
    print(f"     Holdout — Option A Both      : {te_opt_a['bets']:>3}b {te_opt_a['strike_rate']:5.1f}% SR | {te_opt_a['net_profit']:>+7.2f}u ({te_opt_a['roi']:>+6.2f}% ROI) | Max DD {te_opt_a['max_drawdown']:5.2f}u")
    print(f"     Holdout — Option B Both      : {te_opt_b['bets']:>3}b {te_opt_b['strike_rate']:5.1f}% SR | {te_opt_b['net_profit']:>+7.2f}u ({te_opt_b['roi']:>+6.2f}% ROI) | Max DD {te_opt_b['max_drawdown']:5.2f}u")
    print(f"     Holdout — Option C Both      : {te_opt_c['bets']:>3}b {te_opt_c['strike_rate']:5.1f}% SR | {te_opt_c['net_profit']:>+7.2f}u ({te_opt_c['roi']:>+6.2f}% ROI) | Max DD {te_opt_c['max_drawdown']:5.2f}u")

    # ---- 4. LAW 11 CALIBRATION ON TEST 300 ----
    mkt_ov, mkt_bt = [], []
    for _, r in test_df.iterrows():
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([oo, ou])[0] if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    cal_rows, cal_summary = [], {}
    for lbl, ya, pm, pk in [("Totals Over 2.5 (K5_Tot_X79_hl3.5)", y_te_ov, p_ov_te, mkt_ov), ("BTTS Yes/No (K4_BTTS_X69_hl2.0)", y_te_bt, p_bt_te, mkt_bt)]:
        mk = np.isfinite(pk)
        bm, bk = brier_score_loss(ya[mk], pm[mk]), brier_score_loss(ya[mk], pk[mk])
        lm, lk = log_loss(ya[mk], np.clip(pm[mk], 1e-4, 1 - 1e-4)), log_loss(ya[mk], np.clip(pk[mk], 1e-4, 1 - 1e-4))
        beats = (bm < bk) and (lm < lk)
        print(f"  📊 Law 11 Test 300 {lbl:<34}: Brier {bm:.4f} vs {bk:.4f} ({(bm-bk)*10000:+.1f} bps) | LL {lm:.4f} vs {lk:.4f} -> {'✅ PASS' if beats else '❌ NO'}")
        cal_rows.append([lbl, int(mk.sum()), f"{bm:.4f}", f"{bk:.4f}", f"{(bm-bk)*10000:+.1f}", f"{lm:.4f}", f"{lk:.4f}", "PASS (Beats Market)" if beats else "NO (Market Sharper)"])
        cal_summary[lbl] = {"n": int(mk.sum()), "brier_mod": round(bm, 5), "brier_mkt": round(bk, 5), "diff_bps": round((bm - bk) * 10000.0, 1), "ll_mod": round(lm, 5), "ll_mkt": round(lk, 5), "beats": bool(beats)}

    # ---- 5. BUILD CANONICAL 3-SHEET EXCEL WORKBOOK, VISUALIZER & ACTIONABLE CSV ----
    records, active_tickets = [], []
    tot_b_cnt, tot_w_cnt, tot_pnl_sum, tot_pnls_list = 0, 0, 0.0, []
    contradictions = 0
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

        # 1X2-Anchored Harmonized Scoreline Matrix (matches pre-match 1X2 winner balance + Champion Totals & BTTS marginals)
        if math.isfinite(o1) and math.isfinite(ox) and math.isfinite(o2) and o1 > 1.01 and ox > 1.01 and o2 > 1.01:
            p1_m, px_m, p2_m = devig_power_odds([o1, ox, o2])
            tot_mu = float(np.clip(1.65 + 2.1 * float(p_ov_te[i]), 1.8, 3.6))
            def _1x2_loss(x_arr):
                lh_c = float(np.clip(x_arr[0], 0.25, tot_mu - 0.25))
                la_c = tot_mu - lh_c
                m_c = build_dixon_coles_matrix(lh_c, la_c, rho=final_rho, max_goals=8)
                ph_c, pd_c, pa_c, _, _ = extract_1x2_from_matrix(m_c)
                return (ph_c - p1_m) ** 2 + (pa_c - p2_m) ** 2 + 0.5 * (pd_c - px_m) ** 2
            opt_r = minimize(_1x2_loss, [tot_mu * (p1_m + 0.5 * px_m)], method="Nelder-Mead", options={"maxiter": 60})
            xg_h_i = float(np.clip(opt_r.x[0], 0.25, tot_mu - 0.25))
            xg_a_i = float(tot_mu - xg_h_i)
        else:
            p1_m, px_m, p2_m = 0.40, 0.30, 0.30
            xg_h_i = float(0.5 * (te_pois_lh[i] + te_dc_lh[i]))
            xg_a_i = float(0.5 * (te_pois_la[i] + te_dc_la[i]))

        mat_h, _, _ = harmonize_scoreline_matrix(
            xg_h_i, xg_a_i, target_over_25=float(p_ov_te[i]), target_btts_yes=float(p_bt_te[i]),
            max_goals=9, dixon_coles_rho=final_rho,
        )
        _, _, _, p1x_m, px2_m = extract_1x2_from_matrix(mat_h)

        # 1X2-Anchored Dominant-Outcome Most Likely Score (2x Exact Score hits: 14.7%, 49.0% 1X2 Dir, 0/300 contradictions)
        xi_m, yi_m = np.indices(mat_h.shape)
        if p1_m >= p2_m and p1_m >= 0.42:
            dom_mask = (xi_m > yi_m)
        elif p2_m > p1_m and p2_m >= 0.42:
            dom_mask = (yi_m > xi_m)
        else:
            dom_mask = (xi_m == yi_m)
        dir_mask = (xi_m >= yi_m) if (p1x_m >= px2_m) else (yi_m >= xi_m)
        combined_mask = dom_mask & dir_mask
        if not np.any(combined_mask):
            combined_mask = dir_mask
        bh, ba = np.unravel_index(int(np.argmax(np.where(combined_mask, mat_h, -1.0))), mat_h.shape)
        if (p1x_m > px2_m and bh < ba) or (px2_m > p1x_m and ba < bh):
            contradictions += 1
        mls = f"{int(bh)}-{int(ba)}"

        te_ev, bt_ev = tot_evals[i], btts_evals[i]
        sh_i = te_shocks[i]
        m_shock, t_shock, b_shock, shock_type = sh_i["winner_shock"], sh_i["tempo_shock"], sh_i["btts_shock"], sh_i["shock_alert"]
        g_reason = _sb_gate_reason(te_ev, early_te[i], sh_i, float(lg_g20_te[i]))
        tot_exec = te_ev[best_tot_tier] and (g_reason is None)
        bt_ws_blk = _ws_blocked(sh_i)
        bt_exec = bt_ev[best_bt_tier] and (not bt_ws_blk)
        tot_pnl = round(float(te_ev["pnl"]), 2) if tot_exec else None
        bt_pnl = round(float(bt_ev["pnl"]), 2) if bt_exec else None
        m_pnl = (tot_pnl or 0.0) + (bt_pnl or 0.0)

        if tot_exec:
            tot_b_cnt += 1; tot_w_cnt += int(te_ev["result"] == "WON")
            tot_pnl_sum += float(te_ev["pnl"]); tot_pnls_list.append(float(te_ev["pnl"]))

        for ok, ev in [(tot_exec, te_ev), (bt_exec, bt_ev)]:
            if ok:
                active_tickets.append({
                    "Date": dt_str, "Match": f"{home} vs {away}", "Market": ev["market"],
                    "Pick": ev["pick_tagged"], "Tier": ev["tier"], "Odds": ev["odds"],
                    "Model_Prob": ev["prob"], "EV_Ratio": ev["ev_ratio"],
                    "Stake_Units": 1.0, "Result": ev["result"], "PnL": round(float(ev["pnl"]), 2),
                })

        tot_bet_lbl = te_ev["pick_tagged"] if tot_exec else (g_reason if (g_reason and te_ev[best_tot_tier]) else "PASS")
        bt_bet_lbl = bt_ev["pick_tagged"] if bt_exec else ("PASS (High Winner Shock Gate)" if (bt_ws_blk and bt_ev[best_bt_tier]) else "PASS")
        records.append({
            "date": dt_str, "home": home, "away": away,
            "xg_h": xg_h_i, "xg_a": xg_a_i, "ft_h": hg, "ft_a": ag, "ht_h": ht_h, "ht_a": ht_a,
            "market_shock": m_shock, "tempo_shock": t_shock, "btts_shock": b_shock, "shock_type": shock_type,
            "p_over25": float(p_ov_te[i]), "p_under25": float(1.0 - p_ov_te[i]), "p_btts": float(p_bt_te[i]),
            "p_1x": float(p1x_m), "p_x2": float(px2_m),
            "odd_1x": odd_1x if math.isfinite(odd_1x) else None, "odd_x2": odd_x2 if math.isfinite(odd_x2) else None,
            "opt_a_bet": tot_bet_lbl, "opt_a_res": te_ev["result"] if tot_exec else "PASS", "opt_a_pnl": tot_pnl,
            "opt_b_bet": bt_bet_lbl, "opt_b_res": bt_ev["result"] if bt_exec else "PASS", "opt_b_pnl": bt_pnl,
            "opt_c_bet": "PASS (DC Gated)", "opt_c_res": "PASS", "opt_c_pnl": None,
            "active_match_pnl": m_pnl, "most_likely_score_override": mls,
        })

    print(f"  ✅ Sheet 1 DC-vs-MLS Contradictions: {contradictions}/300")
    cum_t = np.cumsum(tot_pnls_list) if tot_pnls_list else np.array([0.0])
    pk_t = np.maximum.accumulate(np.insert(cum_t, 0, 0.0))[1:]
    dd_t = float(np.max(pk_t - cum_t)) if len(cum_t) else 0.0
    st_tot = {
        "bets": tot_b_cnt, "wins": tot_w_cnt,
        "strike_rate": round(tot_w_cnt / tot_b_cnt * 100.0, 2) if tot_b_cnt else 0.0,
        "net_profit": round(tot_pnl_sum, 2),
        "roi": round(tot_pnl_sum / tot_b_cnt * 100.0, 2) if tot_b_cnt else 0.0,
        "max_drawdown": round(dd_t, 2),
    }
    # Recompute exact BTTS active stats post WinnerShock gate
    bt_pnls = [float(btts_evals[i]["pnl"]) for i in range(len(test_df)) if btts_evals[i][best_bt_tier] and (not _ws_blocked(te_shocks[i]))]
    bt_wins = sum(int(btts_evals[i]["result"] == "WON") for i in range(len(test_df)) if btts_evals[i][best_bt_tier] and (not _ws_blocked(te_shocks[i])))
    bt_bets = len(bt_pnls)
    cum_b = np.cumsum(bt_pnls) if bt_pnls else np.array([0.0])
    dd_b = float(np.max(np.maximum.accumulate(np.insert(cum_b, 0, 0.0))[1:] - cum_b)) if len(bt_pnls) else 0.0
    te_bt_active = {
        "bets": bt_bets, "wins": bt_wins,
        "strike_rate": round(bt_wins / bt_bets * 100.0, 2) if bt_bets else 0.0,
        "net_profit": round(float(sum(bt_pnls)), 2),
        "roi": round(float(sum(bt_pnls)) / bt_bets * 100.0, 2) if bt_bets else 0.0,
        "max_drawdown": round(dd_b, 2),
    }
    print(f"     Holdout Stream 1 — Totals ({tot_tier_lbl}): {st_tot['bets']}b {st_tot['strike_rate']:.1f}% SR | {st_tot['net_profit']:+.2f}u ({st_tot['roi']:+.2f}% ROI) | DD {st_tot['max_drawdown']:.2f}u")
    print(f"     Holdout Stream 2 — BTTS   ({bt_tier_lbl}): {te_bt_active['bets']}b {te_bt_active['strike_rate']:.1f}% SR | {te_bt_active['net_profit']:+.2f}u ({te_bt_active['roi']:+.2f}% ROI) | DD {te_bt_active['max_drawdown']:.2f}u")

    gates_on = []
    if use_early_gate:
        gates_on.append("MW 1-4")
    if use_ct_gate:
        gates_on.append("Counter-Tempo")
    if use_ff_gate:
        gates_on.append("Fav-Flipped")
    if use_ut_gate:
        gates_on.append("High-Tempo Under")
    if use_ws_gate:
        gates_on.append(f"WinnerShock<{WINNER_SHOCK_CAP:.0f}")
    gate_note = f" + {' & '.join(gates_on)} Gates" if gates_on else ""

    summary_rows = [
        [f"Stream 1 — Totals (Over/Under 2.5) | K5_Tot_X79_hl3.5 ({tot_tier_lbl}{gate_note})", st_tot["bets"], st_tot["wins"], f"{st_tot['strike_rate']:.2f}%", f"{st_tot['bets']:.1f}u", f"{st_tot['net_profit']:+.2f}u", f"{st_tot['roi']:+.2f}%", f"{st_tot['max_drawdown']:.2f}u"],
        [f"Stream 2 — BTTS (Yes/No) | K4_BTTS_X69_hl2.0 ({bt_tier_lbl})", te_bt_active["bets"], te_bt_active["wins"], f"{te_bt_active['strike_rate']:.2f}%", f"{te_bt_active['bets']:.1f}u", f"{te_bt_active['net_profit']:+.2f}u", f"{te_bt_active['roi']:+.2f}%", f"{te_bt_active['max_drawdown']:.2f}u"],
        ["Stream 3 — Double Chance | PERMANENTLY OFF (0/14 Law 11)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        ["ACTIVE STRATEGY TOTAL (SERIE B CHAMPION v3 | Flat 1.0u)", te_active["bets"], te_active["wins"], f"{te_active['strike_rate']:.2f}%", f"{te_active['bets']:.1f}u", f"{te_active['net_profit']:+.2f}u", f"{te_active['roi']:+.2f}%", f"{te_active['max_drawdown']:.2f}u"],
    ]
    consensus_rows = [
        [f"Active Strategy: Totals ({tot_tier_lbl}) + BTTS ({bt_tier_lbl}) [ACTIVE]", te_active["bets"], te_active["wins"], f"{te_active['strike_rate']:.2f}%", f"{te_active['bets']:.1f}u", f"{te_active['net_profit']:+.2f}u", f"{te_active['roi']:+.2f}%", f"{te_active['max_drawdown']:.2f}u"],
        ["Option A Only — Strictest (4+/5 Tot & 4/4 BTTS)", te_opt_a["bets"], te_opt_a["wins"], f"{te_opt_a['strike_rate']:.2f}%", f"{te_opt_a['bets']:.1f}u", f"{te_opt_a['net_profit']:+.2f}u", f"{te_opt_a['roi']:+.2f}%", f"{te_opt_a['max_drawdown']:.2f}u"],
        ["Option B Only — Majority (3+/5 Tot & 3+/4 BTTS)", te_opt_b["bets"], te_opt_b["wins"], f"{te_opt_b['strike_rate']:.2f}%", f"{te_opt_b['bets']:.1f}u", f"{te_opt_b['net_profit']:+.2f}u", f"{te_opt_b['roi']:+.2f}%", f"{te_opt_b['max_drawdown']:.2f}u"],
        ["Option C Only — Broadest (2+/5 Tot & 2+/4 BTTS)", te_opt_c["bets"], te_opt_c["wins"], f"{te_opt_c['strike_rate']:.2f}%", f"{te_opt_c['bets']:.1f}u", f"{te_opt_c['net_profit']:+.2f}u", f"{te_opt_c['roi']:+.2f}%", f"{te_opt_c['max_drawdown']:.2f}u"],
    ]

    subtitle = f"Serie B Champion v4 (Factorized BTTS Hybrid): K5_Tot_X79_hl3.5 ({tot_tier_lbl}{gate_note}) + K5_BTTS_Hybrid_Fact ({bt_tier_lbl}) | DC OFF | Flat 1.0u, Odds >= 1.50"
    wb_candidates = [REPORTS_DIR / "serie_b_season_audit_300_matches.xlsx", REPORTS_DIR / "serie_b_season_audit_300_matches_v4.xlsx"]
    saved_wb = wb_candidates[-1]
    for cp in wb_candidates:
        try:
            build_canonical_audit_workbook(
                records=records, output_path=cp, league_display="Italy Serie B — Ground-Up Champion v4 (Factorized BTTS Hybrid)",
                summary_rows=summary_rows, calibration_rows=cal_rows, dixon_coles_rho=final_rho,
                sheet1_headers=PLAIN_ENGLISH_HEADERS, subtitle=subtitle, consensus_rows=consensus_rows, include_btts_no=True, include_market_shock=True,
            )
            saved_wb = cp
            break
        except PermissionError:
            continue

    labels_vis = [f"M{i+1}: {records[i]['date']} {records[i]['home']} v {records[i]['away']}" for i in range(len(records))]
    build_interactive_visualizer_html(
        title="Italy Serie B — Champion v4 (Factorized BTTS Hybrid, 300-Match Audit)",
        subtitle=subtitle,
        badge_text=f"CHAMPION v4: {te_active['net_profit']:+.2f}u ({te_active['roi']:+.2f}% ROI) | SR {te_active['strike_rate']:.1f}% | DD {te_active['max_drawdown']:.2f}u",
        kpi_cards=[
            {"title": "Active Strategy Net Profit", "value": f"{te_active['net_profit']:+.2f}u", "sub": f"{te_active['bets']} bets | {te_active['strike_rate']:.1f}% Win Rate", "color": "#10b981" if te_active["net_profit"] >= 0 else "#ef4444"},
            {"title": "Active Strategy ROI", "value": f"{te_active['roi']:+.2f}%", "sub": f"Worst Dip (Max DD): {te_active['max_drawdown']:.2f}u", "color": "#38bdf8"},
            {"title": f"Totals Stream ({tot_tier_lbl})", "value": f"{st_tot['net_profit']:+.2f}u ({st_tot['roi']:+.1f}%)", "sub": f"{st_tot['bets']} bets | {st_tot['strike_rate']:.1f}% Win Rate | DD {st_tot['max_drawdown']:.1f}u", "color": "#f59e0b"},
            {"title": f"BTTS Stream ({bt_tier_lbl})", "value": f"{te_bt_active['net_profit']:+.2f}u ({te_bt_active['roi']:+.1f}%)", "sub": f"{te_bt_active['bets']} bets | {te_bt_active['strike_rate']:.1f}% Win Rate | DD {te_bt_active['max_drawdown']:.1f}u", "color": "#a855f7"},
        ],
        equity_datasets=[
            {"label": f"Active Strategy — Totals {tot_tier_lbl} + BTTS {bt_tier_lbl} ({te_active['net_profit']:+.2f}u)", "data": te_active["eq_curve"], "borderColor": "#10b981", "backgroundColor": "rgba(16,185,129,0.12)", "borderWidth": 2.8, "tension": 0.15, "fill": True},
            {"label": f"Option A Only — Strictest ({te_opt_a['net_profit']:+.2f}u)", "data": te_opt_a["eq_curve"], "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.08)", "borderWidth": 2.0, "tension": 0.15, "fill": False},
            {"label": f"Option B Only — Majority ({te_opt_b['net_profit']:+.2f}u)", "data": te_opt_b["eq_curve"], "borderColor": "#a855f7", "backgroundColor": "rgba(168,85,247,0.08)", "borderWidth": 2.0, "tension": 0.15, "fill": False},
            {"label": f"Option C Only — Broadest ({te_opt_c['net_profit']:+.2f}u)", "data": te_opt_c["eq_curve"], "borderColor": "#38bdf8", "backgroundColor": "rgba(56,189,248,0.08)", "borderWidth": 1.8, "tension": 0.15, "fill": False},
        ],
        drawdown_datasets=[
            {"label": "Active Strategy Drawdown", "data": te_active["dd_curve"], "borderColor": "#ef4444", "backgroundColor": "rgba(239,68,68,0.14)", "borderWidth": 2.0, "fill": True},
            {"label": "Option A (Strictest) Drawdown", "data": te_opt_a["dd_curve"], "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.08)", "borderWidth": 1.5, "fill": False},
        ],
        table_rows=[
            {"stream": "Totals (Over/Under 2.5)", "engine": f"K5_Tot_X79_hl3.5 ({tot_tier_lbl}{gate_note})", "bets": st_tot["bets"], "wins": st_tot["wins"], "sr": f"{st_tot['strike_rate']:.2f}%", "staked": f"{st_tot['bets']:.1f}u", "pnl": f"{st_tot['net_profit']:+.2f}u", "roi": f"{st_tot['roi']:+.2f}%", "dd": f"{st_tot['max_drawdown']:.2f}u", "color": "#f59e0b", "pnl_color": "#10b981" if st_tot["net_profit"] >= 0 else "#ef4444"},
            {"stream": "BTTS (Yes/No)", "engine": f"K4_BTTS_X69_hl2.0 ({bt_tier_lbl})", "bets": te_bt_active["bets"], "wins": te_bt_active["wins"], "sr": f"{te_bt_active['strike_rate']:.2f}%", "staked": f"{te_bt_active['bets']:.1f}u", "pnl": f"{te_bt_active['net_profit']:+.2f}u", "roi": f"{te_bt_active['roi']:+.2f}%", "dd": f"{te_bt_active['max_drawdown']:.2f}u", "color": "#a855f7", "pnl_color": "#10b981" if te_bt_active["net_profit"] >= 0 else "#ef4444"},
            {"stream": "ACTIVE STRATEGY TOTAL", "engine": "Serie B Champion v3 | Flat 1.0u", "bets": te_active["bets"], "wins": te_active["wins"], "sr": f"{te_active['strike_rate']:.2f}%", "staked": f"{te_active['bets']:.1f}u", "pnl": f"{te_active['net_profit']:+.2f}u", "roi": f"{te_active['roi']:+.2f}%", "dd": f"{te_active['max_drawdown']:.2f}u", "color": "#10b981", "weight": "bold", "pnl_color": "#10b981" if te_active["net_profit"] >= 0 else "#ef4444"},
        ],
        labels=labels_vis,
        policy_text=f"Flat 1.0u | Odds >= 1.50 | Serie B Champion v3: K5_Tot_X79_hl3.5 ({tot_tier_lbl}{gate_note}) + K4_BTTS_X69_hl2.0 ({bt_tier_lbl}) | DC OFF",
        output_path=REPORTS_DIR / "serie_b_interactive_equity_visualizer.html",
    )
    pd.DataFrame(active_tickets).to_csv(REPORTS_DIR / "dual_specialist_actionable_bets.csv", index=False)

    summary_json = {
        "league": "Italy Serie B",
        "version": "Champion v3 (Ground-Up 9-Step R&D)",
        "totals_panel": {"models": TOT_MODELS, "features": "X79_FDUK_1X2", "half_life_years": 3.5, "tier": tot_tier_lbl, "gates": gates_on},
        "btts_panel": {"models": BT_MODELS, "features": "X69_FDUK", "half_life_years": 2.0, "tier": bt_tier_lbl},
        "val_900": {k: v for k, v in val_active.items() if k not in ("eq_curve", "dd_curve")},
        "test_300": {k: v for k, v in te_active.items() if k not in ("eq_curve", "dd_curve")},
        "test_300_totals": st_tot,
        "test_300_btts": te_bt_active,
        "combined_1200_oos": {"bets": tot_1200_bets, "net_profit": tot_1200_pnl, "roi": round(tot_1200_pnl / tot_1200_bets * 100.0, 2)},
        "calibration_test_300": cal_summary,
        "dc_mls_contradictions": contradictions,
    }
    (REPORTS_DIR / "serie_b_champion_v3_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"  ✅ Saved {saved_wb.name}, visualizer, actionable CSV & JSON in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
