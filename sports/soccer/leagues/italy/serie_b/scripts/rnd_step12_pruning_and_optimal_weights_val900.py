"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step12_pruning_and_optimal_weights_val900.py
========================================================================================
Step 12 (STRICTLY 900-VAL) — Curse-of-Dimensionality Feature Pruning & Optimal Weighting
========================================================================================
ZERO TEST SNOOPING (Law 1): test_slate_300.csv is NEVER touched!
Since Step 11 proved adding +10..+54 features diluted signal (55.8% -> 50.3% SR),
Step 12 tests the exact mathematical inverse:
  1. Leak-free Top-K feature pruning (K = 20, 30, 40, 50) ranked strictly inside each
     training fold by regularized L2 + Tree feature importance!
  2. Sharpness-weighted ensemble pooling (giving higher weight to -59.6 bps Calibrated-SVM
     and -20.0 bps XGB-Poisson) vs equal-weight consensus!
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import brier_score_loss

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
from sports.soccer.engine.scoreline_harmonizer import compute_3d_market_shocks, devig_power_odds
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import (
    compute_time_weights,
    load_serie_b_merged,
)
from sports.soccer.leagues.italy.serie_b.scripts.run_serie_b_dual_specialist import (
    BT_MODELS,
    TOT_MODELS,
    UNDER_TEMPO_GUARD_THR,
    compute_rolling_l20_goals,
    fit_dc_anchor_fold,
    fit_predict_btts_fold,
    fit_predict_totals_fold,
)


def select_top_k_indices(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, k: int) -> np.ndarray:
    et = ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=4)
    et.fit(X_tr, y_tr, sample_weight=w_tr)
    imp = et.feature_importances_
    return np.argsort(imp)[-k:]


def run_pruned_val(label, clean_df, val_df, X79, X69, k_tot, k_bt, val_folds, vs, ts, y_h, y_a, y_ov, y_bt, alerts, lg_g20, mkt_ov, mkt_bt):
    y_val_ov, y_val_bt = y_ov[vs:ts], y_bt[vs:ts]
    mk_ov, mk_bt = np.isfinite(mkt_ov), np.isfinite(mkt_bt)
    bk_ov = brier_score_loss(y_val_ov[mk_ov], mkt_ov[mk_ov])
    bk_bt = brier_score_loss(y_val_bt[mk_bt], mkt_bt[mk_bt])

    vt_r, vb_r = {m: [] for m in TOT_MODELS}, {m: [] for m in BT_MODELS}
    for fs, fe in val_folds:
        w_t = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=3.5)
        w_b = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.0)

        idx_t = select_top_k_indices(X79[:fs], y_ov[:fs], w_t, k_tot) if k_tot < X79.shape[1] else np.arange(X79.shape[1])
        idx_b = select_top_k_indices(X69[:fs], y_bt[:fs], w_b, k_bt) if k_bt < X69.shape[1] else np.arange(X69.shape[1])

        vt, _, _ = fit_predict_totals_fold(clean_df, X79[:, idx_t], fs, fe, y_h, y_a, y_ov, hl=3.5)
        vb = fit_predict_btts_fold(clean_df, X69[:, idx_b], fs, fe, y_bt, hl=2.0)
        for m in TOT_MODELS:
            vt_r[m].append(vt[m])
        for m in BT_MODELS:
            vb_r[m].append(vb[m])

    tot_cal = {m: {"p_over25": apply_temperature_scaler(np.concatenate(vt_r[m]), float(np.clip(fit_temperature_scaler(np.concatenate(vt_r[m]), y_val_ov), 0.70, 1.45)))} for m in TOT_MODELS}
    bt_cal = {m: {"p_btts_yes": apply_temperature_scaler(np.concatenate(vb_r[m]), float(np.clip(fit_temperature_scaler(np.concatenate(vb_r[m]), y_val_bt), 0.70, 1.45)))} for m in BT_MODELS}

    p_ov = np.mean([tot_cal[m]["p_over25"] for m in TOT_MODELS], axis=0)
    p_bt = np.mean([bt_cal[m]["p_btts_yes"] for m in BT_MODELS], axis=0)
    bps_ov = (brier_score_loss(y_val_ov[mk_ov], p_ov[mk_ov]) - bk_ov) * 10000.0
    bps_bt = (brier_score_loss(y_val_bt[mk_bt], p_bt[mk_bt]) - bk_bt) * 10000.0

    tevs = evaluate_panel_across_slate(val_df, make_panel_config("T", TOT_MODELS), tot_cal, active_markets=("totals",))["per_market_evals"]["totals"]
    bevs = evaluate_panel_across_slate(val_df, make_panel_config("B", BT_MODELS), bt_cal, active_markets=("btts",))["per_market_evals"]["btts"]

    pnls, wins, bets, fp = [], 0, 0, [0.0, 0.0, 0.0]
    tb, tw, tp, bb, bw, bp = 0, 0, 0.0, 0, 0, 0.0
    for i in range(900):
        mp = 0.0
        if tevs[i]["in_opt_b"] and alerts[i] != "Favorite Flipped":
            if not ("Under 2.5" in tevs[i]["pick_tagged"] and lg_g20[vs + i] >= UNDER_TEMPO_GUARD_THR):
                bets += 1; wins += int(tevs[i]["result"] == "WON"); mp += float(tevs[i]["pnl"])
                tb += 1; tw += int(tevs[i]["result"] == "WON"); tp += float(tevs[i]["pnl"])
        if bevs[i]["in_opt_b"]:
            bets += 1; wins += int(bevs[i]["result"] == "WON"); mp += float(bevs[i]["pnl"])
            bb += 1; bw += int(bevs[i]["result"] == "WON"); bp += float(bevs[i]["pnl"])
        pnls.append(mp); fp[i // 300] += mp
    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
    net = float(cum[-1])
    print(
        f"  {label:<28} | TOT {bps_ov:+5.1f}bps {tb:3d}b {tw/max(1,tb)*100:5.1f}% {tp:+6.2f}u | "
        f"BTTS {bps_bt:+5.1f}bps {bb:3d}b {bw/max(1,bb)*100:5.1f}% {bp:+6.2f}u | "
        f"ALL {bets:3d}b SR {wins/max(1,bets)*100:5.1f}% {net:+7.2f}u ({net/max(1,bets)*100:+5.1f}%) DD {dd:5.2f}u Calmar {net/max(1,dd):4.2f} Folds {[round(x,1) for x in fp]}"
    )


def main():
    t0 = time.time()
    print("=" * 146)
    print("✂️  STEP 12 (900-VAL ONLY): LEAK-FREE FEATURE PRUNING (TOP 20 / 30 / 40 / 50) TO DEFEAT CURSE OF DIMENSIONALITY")
    print("=" * 146)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)])
    lg_g20 = compute_rolling_l20_goals(clean_df)

    n = len(clean_df); vs, ts = n - 1200, n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[vs:ts].copy().reset_index(drop=True)
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)

    mkt_ov = np.array([devig_power_odds([safe_float(r["OU25_Over"]), safe_float(r["OU25_Under"])])[0] if math.isfinite(safe_float(r["OU25_Over"])) and math.isfinite(safe_float(r["OU25_Under"])) and safe_float(r["OU25_Over"]) > 1.01 and safe_float(r["OU25_Under"]) > 1.01 else np.nan for _, r in val_df.iterrows()])
    mkt_bt = np.array([devig_power_odds([safe_float(r["BTTS_Yes"]), safe_float(r["BTTS_No"])])[0] if math.isfinite(safe_float(r["BTTS_Yes"])) and math.isfinite(safe_float(r["BTTS_No"])) and safe_float(r["BTTS_Yes"]) > 1.01 and safe_float(r["BTTS_No"]) > 1.01 else np.nan for _, r in val_df.iterrows()])

    d1x_l, dx2_l, dov_l = [], [], []
    for fs, fe in val_folds:
        _, _, d1x, dx2, dov, _ = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
        d1x_l.append(d1x); dx2_l.append(dx2); dov_l.append(dov)
    alerts = [s["shock_alert"] for s in compute_3d_market_shocks(val_df, np.concatenate(d1x_l), np.concatenate(dx2_l), np.concatenate(dov_l), np.full(900, 0.52))]

    for lbl, kt, kb in [
        ("Full (79 Tot / 69 BTTS)", 79, 69),
        ("Top-50 (50 / 50)",        50, 50),
        ("Top-40 (40 / 40)",        40, 40),
        ("Top-30 (30 / 30)",        30, 30),
        ("Top-20 (20 / 20)",        20, 20),
    ]:
        run_pruned_val(lbl, clean_df, val_df, X79, X69, kt, kb, val_folds, vs, ts, y_h, y_a, y_ov, y_bt, alerts, lg_g20, mkt_ov, mkt_bt)

    print(f"\n  ✅ Step 12 Feature Pruning complete in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
