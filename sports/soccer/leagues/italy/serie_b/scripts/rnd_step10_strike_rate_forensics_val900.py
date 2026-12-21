"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step10_strike_rate_forensics_val900.py
========================================================================================
Step 10 (STRICTLY 900-VAL) — Reverse-Engineering Losing Bets to Maximize Strike Rate
========================================================================================
ZERO TEST SNOOPING: test_slate_300.csv is NEVER touched!
Audits every WON vs LOST Champion v3 bet on 900-Val across 6 physical dimensions:
  1. Odds Zone (1.50-1.85 / 1.85-2.10 / 2.10-2.35 / 2.35+)
  2. Ensemble Probability Conviction & Adverse-Selection EV Cap (1.05-1.10 / 1.10-1.18 / 1.18+)
  3. Inter-Model Dispersion (p_std: tight vs wide disagreement)
  4. 3D Market Shock Magnitude (Winner Shock, Tempo Shock, BTTS Shock)
  5. Cross-Stream Physics Alignment (Totals Over/Under vs BTTS Yes/No coherence)
  6. Pick Side (Over 2.5 vs Under 2.5 vs BTTS Yes vs BTTS No)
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
from sports.soccer.engine.scoreline_harmonizer import compute_3d_market_shocks
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import load_serie_b_merged
from sports.soccer.leagues.italy.serie_b.scripts.run_serie_b_dual_specialist import (
    BT_MODELS,
    TOT_MODELS,
    UNDER_TEMPO_GUARD_THR,
    compute_rolling_l20_goals,
    fit_dc_anchor_fold,
    fit_predict_btts_fold,
    fit_predict_totals_fold,
)


def print_bucket_table(df: pd.DataFrame, col: str, bins: list, labels: list, title: str):
    print(f"\n  --- {title} ---")
    d = df.copy()
    d["bucket"] = pd.cut(d[col], bins=bins, labels=labels, include_lowest=True)
    for lbl in labels:
        sub = d[d["bucket"] == lbl]
        if len(sub) == 0:
            continue
        b = len(sub)
        w = int(sub["won"].sum())
        pnl = float(sub["pnl"].sum())
        sr = w / b * 100.0
        roi = pnl / b * 100.0
        avg_o = float(sub["odds"].mean())
        print(f"    {str(lbl):<18}: {b:3d}b | SR {sr:5.1f}% | PnL {pnl:+7.2f}u ({roi:+6.1f}% ROI) | AvgOdds {avg_o:.2f}")


def main():
    t0 = time.time()
    print("=" * 120)
    print("🔬 STEP 10 (900-VAL ONLY): REVERSE-ENGINEERING LOSING BETS FOR MAXIMUM STRIKE RATE & ROI")
    print("=" * 120)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)])
    lg_g20 = compute_rolling_l20_goals(clean_df)

    n = len(clean_df)
    vs, ts = n - 1200, n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[vs:ts].copy().reset_index(drop=True)
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_val_ov, y_val_bt = y_ov[vs:ts], y_bt[vs:ts]

    val_tot_raw = {m: [] for m in TOT_MODELS}
    val_bt_raw = {m: [] for m in BT_MODELS}
    d1x_l, dx2_l, dov_l = [], [], []
    for fs, fe in val_folds:
        vt, _, _ = fit_predict_totals_fold(clean_df, X79, fs, fe, y_h, y_a, y_ov, hl=3.5)
        vb = fit_predict_btts_fold(clean_df, X69, fs, fe, y_bt, hl=2.0)
        _, _, d1x, dx2, dov, _ = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
        for m in TOT_MODELS:
            val_tot_raw[m].append(vt[m])
        for m in BT_MODELS:
            val_bt_raw[m].append(vb[m])
        d1x_l.append(d1x); dx2_l.append(dx2); dov_l.append(dov)

    tot_cal = {m: {"p_over25": apply_temperature_scaler(np.concatenate(val_tot_raw[m]), float(np.clip(fit_temperature_scaler(np.concatenate(val_tot_raw[m]), y_val_ov), 0.70, 1.45)))} for m in TOT_MODELS}
    bt_cal = {m: {"p_btts_yes": apply_temperature_scaler(np.concatenate(val_bt_raw[m]), float(np.clip(fit_temperature_scaler(np.concatenate(val_bt_raw[m]), y_val_bt), 0.70, 1.45)))} for m in BT_MODELS}

    p_ov_v = np.mean([tot_cal[m]["p_over25"] for m in TOT_MODELS], axis=0)
    p_bt_v = np.mean([bt_cal[m]["p_btts_yes"] for m in BT_MODELS], axis=0)
    shocks = compute_3d_market_shocks(val_df, np.concatenate(d1x_l), np.concatenate(dx2_l), np.concatenate(dov_l), p_bt_v)

    tevs = evaluate_panel_across_slate(val_df, make_panel_config("T", TOT_MODELS), tot_cal, active_markets=("totals",))["per_market_evals"]["totals"]
    bevs = evaluate_panel_across_slate(val_df, make_panel_config("B", BT_MODELS), bt_cal, active_markets=("btts",))["per_market_evals"]["btts"]

    rows = []
    for i in range(900):
        sh = shocks[i]
        # Totals Opt B active (post v3 gates)
        te = tevs[i]
        if te["in_opt_b"] and sh["shock_alert"] != "Favorite Flipped":
            is_u = "Under 2.5" in te["pick_tagged"]
            if not (is_u and lg_g20[vs + i] >= UNDER_TEMPO_GUARD_THR):
                rows.append({
                    "i": i, "fold": i // 300 + 1, "market": "Totals",
                    "side": "Under 2.5" if is_u else "Over 2.5",
                    "odds": float(te["odds"]), "prob": float(te["prob"]), "ev": float(te["ev_ratio"]),
                    "p_std": float(te["p_std"]), "won": int(te["result"] == "WON"), "pnl": float(te["pnl"]),
                    "w_shock": safe_float(sh["winner_shock"]), "t_shock": safe_float(sh["tempo_shock"]), "b_shock": safe_float(sh["btts_shock"]),
                    "other_prob": float(1.0 - p_bt_v[i]) if is_u else float(p_bt_v[i]),
                    "both_fire": int(bevs[i]["in_opt_b"]),
                })
        # BTTS Opt B active
        be = bevs[i]
        if be["in_opt_b"]:
            is_no = "BTTS No" in be["pick_tagged"]
            rows.append({
                "i": i, "fold": i // 300 + 1, "market": "BTTS",
                "side": "BTTS No" if is_no else "BTTS Yes",
                "odds": float(be["odds"]), "prob": float(be["prob"]), "ev": float(be["ev_ratio"]),
                "p_std": float(be["p_std"]), "won": int(be["result"] == "WON"), "pnl": float(be["pnl"]),
                "w_shock": safe_float(sh["winner_shock"]), "t_shock": safe_float(sh["tempo_shock"]), "b_shock": safe_float(sh["btts_shock"]),
                "other_prob": float(1.0 - p_ov_v[i]) if is_no else float(p_ov_v[i]),
                "both_fire": int(tevs[i]["in_opt_b"]),
            })

    df = pd.DataFrame(rows)
    for mkt in ["Totals", "BTTS"]:
        sub = df[df["market"] == mkt]
        print(f"\n  ==================== {mkt.upper()} (N={len(sub)} | SR={sub['won'].mean()*100:.1f}% | PnL={sub['pnl'].sum():+.2f}u | ROI={sub['pnl'].sum()/len(sub)*100:+.1f}%) ====================")
        print_bucket_table(sub, "odds", [1.50, 1.85, 2.05, 2.25, 2.50, 9.99], ["1.50-1.85", "1.85-2.05", "2.05-2.25", "2.25-2.50", "2.50+"], "1. Odds Zone")
        print_bucket_table(sub, "prob", [0.44, 0.48, 0.52, 0.55, 0.60, 1.0], ["45-48%", "48-52%", "52-55%", "55-60%", "60%+"], "2. Model Probability Conviction")
        print_bucket_table(sub, "ev", [1.05, 1.09, 1.14, 1.20, 9.99], ["1.05-1.09", "1.09-1.14", "1.14-1.20", "1.20+ (Extreme)"], "3. EV Ratio (Adverse Selection Check)")
        print_bucket_table(sub, "p_std", [0.0, 0.02, 0.035, 0.05, 1.0], ["<0.020 Tight", "0.020-0.035", "0.035-0.050", "0.050+ Wide"], "4. Inter-Model Dispersion (p_std)")
        print_bucket_table(sub, "w_shock", [0.0, 2.5, 5.0, 7.5, 10.1], ["0.0-2.5 Calm", "2.5-5.0 Mild", "5.0-7.5 High", "7.5-10 Extreme"], "5. Winner Shock Magnitude")
        print_bucket_table(sub, "other_prob", [0.0, 0.46, 0.50, 0.54, 1.0], ["<46% Contra", "46-50% Weak", "50-54% Align", "54%+ Strong"], "6. Cross-Stream Coherence (Other Market Prob)")

    print(f"\n  ✅ Step 10 Strike Rate Forensics complete in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
