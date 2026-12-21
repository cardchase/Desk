"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step4_consensus_panels.py
========================================================================================
Step 4 — Italy Serie B Orthogonal Consensus Panel Permutations & Combinations (900-VAL)
========================================================================================
ZERO TEST SNOOPING (Law 1): test_slate_300.csv is NEVER touched!
Systematically benchmarks K=4 and K=5 orthogonal panels across Opt A / B / C on 900-Val,
checking 3-Fold Chronological Stability (Fold 1, Fold 2, Fold 3), Law 11 Brier vs Market,
ROI %, Net PnL, Max DD, and Profit/DD (Calmar) ratio.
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
    DEFAULT_MARKET_GATES,
    MarketGate,
    apply_temperature_scaler,
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
    safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_backward_consensus import build_clean_47_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import (
    compute_time_weights,
    lambdas_to_probs,
    load_serie_b_merged,
)

REPORTS_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/italy/serie_b/reports"


def fit_pool_totals(clean_df: pd.DataFrame, X: np.ndarray, val_folds: list, y_h, y_a, y_ov, hl: float) -> Dict[str, np.ndarray]:
    models = ["XGB-Poisson", "LGB-Poisson", "CatBoost-Poisson", "XGB-Binary", "ExtraTrees", "RandomForest", "Ridge-Logit"]
    out = {m: [] for m in models}
    for fs, fe in val_folds:
        X_tr, X_va = X[:fs], X[fs:fe]
        w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=hl)

        xp_h = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4)
        xp_a = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4)
        xp_h.fit(X_tr, y_h[:fs], sample_weight=w_tr); xp_a.fit(X_tr, y_a[:fs], sample_weight=w_tr)
        out["XGB-Poisson"].append(lambdas_to_probs(xp_h.predict(X_va), xp_a.predict(X_va), rho=-0.08)["p_over25"])

        lp_h = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1)
        lp_a = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4, verbose=-1)
        lp_h.fit(X_tr, y_h[:fs], sample_weight=w_tr); lp_a.fit(X_tr, y_a[:fs], sample_weight=w_tr)
        out["LGB-Poisson"].append(lambdas_to_probs(lp_h.predict(X_va), lp_a.predict(X_va), rho=-0.08)["p_over25"])

        cp_h = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
        cp_a = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=43, verbose=0, thread_count=4)
        cp_h.fit(X_tr, y_h[:fs], sample_weight=w_tr); cp_a.fit(X_tr, y_a[:fs], sample_weight=w_tr)
        out["CatBoost-Poisson"].append(lambdas_to_probs(cp_h.predict(X_va), cp_a.predict(X_va), rho=-0.08)["p_over25"])

        xb = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, eval_metric="logloss", random_state=42, n_jobs=4)
        xb.fit(X_tr, y_ov[:fs], sample_weight=w_tr)
        out["XGB-Binary"].append(xb.predict_proba(X_va)[:, 1])

        et = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        et.fit(X_tr, y_ov[:fs], sample_weight=w_tr)
        out["ExtraTrees"].append(et.predict_proba(X_va)[:, 1])

        rf = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        rf.fit(X_tr, y_ov[:fs], sample_weight=w_tr)
        out["RandomForest"].append(rf.predict_proba(X_va)[:, 1])

        sc = StandardScaler()
        Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)
        rl = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42)
        rl.fit(Xs_tr, y_ov[:fs], sample_weight=w_tr)
        out["Ridge-Logit"].append(rl.predict_proba(Xs_va)[:, 1])

    return {m: np.concatenate(v) for m, v in out.items()}


def fit_pool_btts(clean_df: pd.DataFrame, X: np.ndarray, val_folds: list, y_bt, hl: float) -> Dict[str, np.ndarray]:
    models = ["Calibrated-SVM", "ExtraTrees", "RandomForest", "Ridge-Logit", "ElasticNet", "XGB-Binary", "CatBoost-Binary", "LGB-Binary"]
    out = {m: [] for m in models}
    for fs, fe in val_folds:
        X_tr, X_va = X[:fs], X[fs:fe]
        w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=hl)

        et = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        et.fit(X_tr, y_bt[:fs], sample_weight=w_tr)
        out["ExtraTrees"].append(et.predict_proba(X_va)[:, 1])

        rf = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        rf.fit(X_tr, y_bt[:fs], sample_weight=w_tr)
        out["RandomForest"].append(rf.predict_proba(X_va)[:, 1])

        xb = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, eval_metric="logloss", random_state=42, n_jobs=4)
        xb.fit(X_tr, y_bt[:fs], sample_weight=w_tr)
        out["XGB-Binary"].append(xb.predict_proba(X_va)[:, 1])

        cb = CatBoostClassifier(loss_function="Logloss", iterations=260, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
        cb.fit(X_tr, y_bt[:fs], sample_weight=w_tr)
        out["CatBoost-Binary"].append(cb.predict_proba(X_va)[:, 1])

        lb = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1)
        lb.fit(X_tr, y_bt[:fs], sample_weight=w_tr)
        out["LGB-Binary"].append(lb.predict_proba(X_va)[:, 1])

        sc = StandardScaler()
        Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)

        rl = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42)
        rl.fit(Xs_tr, y_bt[:fs], sample_weight=w_tr)
        out["Ridge-Logit"].append(rl.predict_proba(Xs_va)[:, 1])

        en = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.35, C=0.08, max_iter=350, random_state=42)
        en.fit(Xs_tr, y_bt[:fs], sample_weight=w_tr)
        out["ElasticNet"].append(en.predict_proba(Xs_va)[:, 1])

        svm_s = max(0, fs - 3500)
        svm = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=42), method="sigmoid", cv=3)
        svm.fit(Xs_tr[svm_s:], y_bt[svm_s:fs])
        out["Calibrated-SVM"].append(svm.predict_proba(Xs_va)[:, 1])

    return {m: np.concatenate(v) for m, v in out.items()}


def search_panels(
    stream_name: str,
    market_key: str,
    pkey: str,
    val_df: pd.DataFrame,
    raw_pool: Dict[str, np.ndarray],
    y_val: np.ndarray,
    mkt_p: np.ndarray,
    gates_override: Dict[str, MarketGate] | None = None,
) -> pd.DataFrame:
    mk = np.isfinite(mkt_p)
    bk = brier_score_loss(y_val[mk], mkt_p[mk])
    lk = log_loss(y_val[mk], np.clip(mkt_p[mk], 1e-4, 1 - 1e-4))

    # Calibrate each model strictly on 900-Val with slope-protected temperature scaling
    cal_pool = {}
    for m, pr in raw_pool.items():
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val), 0.70, 1.45))
        cal_pool[m] = {pkey: apply_temperature_scaler(pr, t_opt)}

    model_names = list(raw_pool.keys())
    rows = []
    for k in [4, 5]:
        for combo in itertools.combinations(model_names, k):
            combo_list = list(combo)
            panel = make_panel_config(f"K{k}_{'+'.join(combo_list)}", combo_list)
            res = evaluate_panel_across_slate(
                val_df, panel, cal_pool,
                active_markets=(market_key,),
                gates=gates_override or DEFAULT_MARKET_GATES,
            )
            p_ens = np.mean([cal_pool[m][pkey] for m in combo_list], axis=0)
            bm = brier_score_loss(y_val[mk], p_ens[mk])
            lm = log_loss(y_val[mk], np.clip(p_ens[mk], 1e-4, 1 - 1e-4))
            diff_bps = (bm - bk) * 10000.0
            beats = (bm < bk) and (lm < lk)

            evals = res["per_market_evals"][market_key]
            for tier_key, flag in [("opt_a", "in_opt_a"), ("opt_b", "in_opt_b"), ("opt_c", "in_opt_c")]:
                sc = res["scorecards"][tier_key]["by_market"][market_key]
                # Compute 3-fold stability (0..300, 300..600, 600..900)
                f_pnls = []
                for f_i in range(3):
                    fp = sum(float(e["pnl"]) for e in evals[f_i * 300 : (f_i + 1) * 300] if e[flag])
                    f_pnls.append(round(fp, 2))
                pos_folds = sum(1 for x in f_pnls if x > 0)
                calmar = sc["net_profit"] / max(1.0, sc["max_drawdown"])
                rows.append({
                    "Stream": stream_name, "K": k, "Tier": tier_key.upper(),
                    "Models": " + ".join(combo_list),
                    "Brier_Diff_bps": round(diff_bps, 1), "Law11": beats,
                    "Bets": sc["bets"], "SR": sc["strike_rate"],
                    "PnL": sc["net_profit"], "ROI": sc["roi"], "Max_DD": sc["max_drawdown"],
                    "Calmar": round(calmar, 2),
                    "F1_PnL": f_pnls[0], "F2_PnL": f_pnls[1], "F3_PnL": f_pnls[2],
                    "Pos_Folds": pos_folds,
                })
    df_out = pd.DataFrame(rows)
    return df_out


def main():
    t0 = time.time()
    print("=" * 130)
    print("🏛️  STEP 4: ITALY SERIE B — K=4 / K=5 ORTHOGONAL CONSENSUS PANEL OPTIMIZATION (STRICTLY 900-VAL)")
    print("=" * 130)

    clean_df, merged_df = load_serie_b_merged()
    X47 = np.nan_to_num(build_clean_47_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X10_1x2 = np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, X10_1x2])

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)

    y_all_h = clean_df["FT_HomeScore"].values.astype(float)
    y_all_a = clean_df["FT_AwayScore"].values.astype(float)
    y_all_ov = ((y_all_h + y_all_a) >= 3).astype(int)
    y_all_bt = ((y_all_h >= 1) & (y_all_a >= 1)).astype(int)
    y_val_ov = y_all_ov[n - 1200 : test_start]
    y_val_bt = y_all_bt[n - 1200 : test_start]

    mkt_ov, mkt_bt = [], []
    for _, r in val_df.iterrows():
        ov, un = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([ov, un])[0] if math.isfinite(ov) and math.isfinite(un) and ov > 1.01 and un > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    # Fit candidate pools strictly on 900-Val
    print("\n  [1/4] Fitting Totals Pool A: X79_FDUK_1X2 (hl=3.5y)...")
    tot_x79 = fit_pool_totals(clean_df, X79, val_folds, y_all_h, y_all_a, y_all_ov, hl=3.5)
    print("  [2/4] Fitting Totals Pool B: X69_FDUK (hl=3.5y)...")
    tot_x69 = fit_pool_totals(clean_df, X69, val_folds, y_all_h, y_all_a, y_all_ov, hl=3.5)
    print("  [3/4] Fitting BTTS Pool A: X69_FDUK (hl=2.0y)...")
    bt_x69 = fit_pool_btts(clean_df, X69, val_folds, y_all_bt, hl=2.0)
    print("  [4/4] Fitting BTTS Pool B: X47_Clean (hl=1.5y)...")
    bt_x47 = fit_pool_btts(clean_df, X47, val_folds, y_all_bt, hl=1.5)

    all_dfs = []
    for lbl, pool in [("Totals_X79_hl3.5", tot_x79), ("Totals_X69_hl3.5", tot_x69)]:
        df_r = search_panels(lbl, "totals", "p_over25", val_df, pool, y_val_ov, mkt_ov)
        all_dfs.append(df_r)
        top = df_r[(df_r["Law11"]) & (df_r["Bets"] >= 80)].sort_values(["Pos_Folds", "Calmar", "ROI"], ascending=False).head(8)
        print(f"\n  🏆 TOP 8 PANELS — {lbl} (Law 11 PASS, Bets >= 80, Sorted by 3-Fold Stability -> Calmar -> ROI):")
        for _, r in top.iterrows():
            print(f"     {r['Tier']:<5} K={r['K']} | {r['Brier_Diff_bps']:+5.1f} bps | {int(r['Bets']):3d}b {r['SR']:5.1f}% | {r['PnL']:+6.2f}u ({r['ROI']:+5.1f}%) | DD {r['Max_DD']:5.2f}u (Calmar {r['Calmar']:4.2f}) | Folds [{r['F1_PnL']:+.1f}, {r['F2_PnL']:+.1f}, {r['F3_PnL']:+.1f}] | {r['Models']}")

    for lbl, pool in [("BTTS_X69_hl2.0", bt_x69), ("BTTS_X47_hl1.5", bt_x47)]:
        df_r = search_panels(lbl, "btts", "p_btts_yes", val_df, pool, y_val_bt, mkt_bt)
        all_dfs.append(df_r)
        top = df_r[(df_r["Law11"]) & (df_r["Bets"] >= 80)].sort_values(["Pos_Folds", "Calmar", "ROI"], ascending=False).head(8)
        print(f"\n  🏆 TOP 8 PANELS — {lbl} (Law 11 PASS, Bets >= 80, Sorted by 3-Fold Stability -> Calmar -> ROI):")
        for _, r in top.iterrows():
            print(f"     {r['Tier']:<5} K={r['K']} | {r['Brier_Diff_bps']:+5.1f} bps | {int(r['Bets']):3d}b {r['SR']:5.1f}% | {r['PnL']:+6.2f}u ({r['ROI']:+5.1f}%) | DD {r['Max_DD']:5.2f}u (Calmar {r['Calmar']:4.2f}) | Folds [{r['F1_PnL']:+.1f}, {r['F2_PnL']:+.1f}, {r['F3_PnL']:+.1f}] | {r['Models']}")

    full_df = pd.concat(all_dfs, ignore_index=True)
    out_csv = REPORTS_DIR / "rnd_step4_consensus_panels_val900.csv"
    full_df.to_csv(out_csv, index=False)

    # Also run Gate Sensitivity Sweep (min_ev_ratio & prob_floor) on the #1 Totals and #1 BTTS panel strictly on 900-Val!
    best_tot_row = full_df[full_df["Stream"].str.startswith("Totals") & full_df["Law11"] & (full_df["Bets"] >= 80)].sort_values(["Pos_Folds", "Calmar", "ROI"], ascending=False).iloc[0]
    best_bt_row = full_df[full_df["Stream"].str.startswith("BTTS") & full_df["Law11"] & (full_df["Bets"] >= 80)].sort_values(["Pos_Folds", "Calmar", "ROI"], ascending=False).iloc[0]

    print("\n  --- GATE SENSITIVITY SWEEP ON #1 VAL PANELS (900-VAL ONLY, 3-FOLD STABILITY CHECK) ---")
    tot_pool_best = tot_x79 if best_tot_row["Stream"] == "Totals_X79_hl3.5" else tot_x69
    bt_pool_best = bt_x69 if best_bt_row["Stream"] == "BTTS_X69_hl2.0" else bt_x47
    tot_m_list = best_tot_row["Models"].split(" + ")
    bt_m_list = best_bt_row["Models"].split(" + ")
    tot_t_key = best_tot_row["Tier"].lower()
    bt_t_key = best_bt_row["Tier"].lower()

    tot_cal_b = {m: {"p_over25": apply_temperature_scaler(tot_pool_best[m], float(np.clip(fit_temperature_scaler(tot_pool_best[m], y_val_ov), 0.70, 1.45)))} for m in tot_m_list}
    bt_cal_b = {m: {"p_btts_yes": apply_temperature_scaler(bt_pool_best[m], float(np.clip(fit_temperature_scaler(bt_pool_best[m], y_val_bt), 0.70, 1.45)))} for m in bt_m_list}

    print(f"  [Totals #1: {best_tot_row['Stream']} | {best_tot_row['Tier']} | {best_tot_row['Models']}]")
    for ev_r in [1.03, 1.05, 1.07, 1.09]:
        for pf in [0.45, 0.48, 0.50, 0.52]:
            g = dict(DEFAULT_MARKET_GATES)
            g["totals"] = MarketGate("totals", "Totals O/U 2.5", "Over 2.5", "Under 2.5", prob_floor=pf, min_ev_ratio=ev_r, min_odds=1.50)
            res = evaluate_panel_across_slate(val_df, make_panel_config("BestTot", tot_m_list), tot_cal_b, active_markets=("totals",), gates=g)
            sc = res["scorecards"][tot_t_key]["by_market"]["totals"]
            evs = res["per_market_evals"]["totals"]
            fl = f"in_{tot_t_key}"
            fps = [round(sum(float(e["pnl"]) for e in evs[i*300:(i+1)*300] if e[fl]), 1) for i in range(3)]
            calmar = sc["net_profit"] / max(1.0, sc["max_drawdown"])
            if sc["bets"] >= 60:
                print(f"     EV>={ev_r:.2f} P>={pf:.2f} | {sc['bets']:3d}b {sc['strike_rate']:5.1f}% | {sc['net_profit']:+6.2f}u ({sc['roi']:+5.1f}%) | DD {sc['max_drawdown']:5.2f}u (Calmar {calmar:4.2f}) | Folds {fps}")

    print(f"\n  [BTTS #1: {best_bt_row['Stream']} | {best_bt_row['Tier']} | {best_bt_row['Models']}]")
    for ev_r in [1.03, 1.05, 1.07, 1.09]:
        for pf in [0.50, 0.52, 0.54, 0.56]:
            g = dict(DEFAULT_MARKET_GATES)
            g["btts"] = MarketGate("btts", "BTTS", "BTTS Yes", "BTTS No", prob_floor=pf, min_ev_ratio=ev_r, min_odds=1.50)
            res = evaluate_panel_across_slate(val_df, make_panel_config("BestBT", bt_m_list), bt_cal_b, active_markets=("btts",), gates=g)
            sc = res["scorecards"][bt_t_key]["by_market"]["btts"]
            evs = res["per_market_evals"]["btts"]
            fl = f"in_{bt_t_key}"
            fps = [round(sum(float(e["pnl"]) for e in evs[i*300:(i+1)*300] if e[fl]), 1) for i in range(3)]
            calmar = sc["net_profit"] / max(1.0, sc["max_drawdown"])
            if sc["bets"] >= 60:
                print(f"     EV>={ev_r:.2f} P>={pf:.2f} | {sc['bets']:3d}b {sc['strike_rate']:5.1f}% | {sc['net_profit']:+6.2f}u ({sc['roi']:+5.1f}%) | DD {sc['max_drawdown']:5.2f}u (Calmar {calmar:4.2f}) | Folds {fps}")

    print(f"\n  ✅ Saved Step 4 Consensus Panel Optimization to {out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
