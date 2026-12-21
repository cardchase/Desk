"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step5_step6_calibration_and_shocks_val900.py
========================================================================================
Steps 5 & 6 — Italy Serie B 4-Column Calibration, Conviction & 3D Market Shock Gates
========================================================================================
STRICTLY 900-MATCH VALIDATION (ZERO TEST SNOOPING — test_slate_300.csv untouched!).
Audits:
  - Step 5: 4-Column calibration buckets, Top-50 vs Bottom-50 conviction hit rates,
            Law 11 Brier/Log-Loss vs Market (and K5_BTTS_X69 vs Structural DC-1X2).
  - Step 6: Full 3D Market Shock breakdown by Shock Alert label & Val-driven discipline
            gates (MW 1-4, Counter-Tempo, Favorite Flipped, Blowout Alert) for Totals & BTTS,
            plus combined portfolio Calmar/DD/ROI check across Totals tiers.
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
from sklearn.metrics import brier_score_loss, log_loss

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
    apply_temperature_scaler,
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
    safe_float,
)
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    apply_logit_intercept,
    compute_3d_market_shocks,
    compute_structural_1x2_btts_array,
    devig_power_odds,
    fit_val_logit_intercept,
    is_counter_tempo_totals_bet,
)
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_dual_specialist import compute_early_season_mask
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import (
    lambdas_to_probs,
    load_serie_b_merged,
)
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step4_consensus_panels import (
    fit_pool_btts,
    fit_pool_totals,
)

TOT_MODELS = ["XGB-Poisson", "LGB-Poisson", "CatBoost-Poisson", "XGB-Binary", "ExtraTrees"]
BT_MODELS = ["Calibrated-SVM", "ExtraTrees", "RandomForest", "Ridge-Logit", "ElasticNet"]


def audit_column(name: str, p: np.ndarray, y: np.ndarray, p_mkt: np.ndarray):
    mk = np.isfinite(p_mkt)
    bm = brier_score_loss(y[mk], p[mk])
    bk = brier_score_loss(y[mk], p_mkt[mk])
    lm = log_loss(y[mk], np.clip(p[mk], 1e-4, 1 - 1e-4))
    lk = log_loss(y[mk], np.clip(p_mkt[mk], 1e-4, 1 - 1e-4))
    order = np.argsort(p)
    bot50 = y[order[:50]].mean() * 100.0
    top50 = y[order[-50:]].mean() * 100.0
    print(f"\n  [{name}] Brier {bm:.4f} vs Mkt {bk:.4f} ({(bm-bk)*10000:+.1f} bps) | LL {lm:.4f} vs {lk:.4f} | Bot-50: {bot50:5.1f}% -> Top-50: {top50:5.1f}% (Spread {top50-bot50:+.1f}%)")
    bins = [(0.0, 0.42), (0.42, 0.48), (0.48, 0.54), (0.54, 0.60), (0.60, 1.01)]
    b_strs = []
    for lo, hi in bins:
        m = (p >= lo) & (p < hi)
        if m.sum() >= 5:
            b_strs.append(f"[{int(lo*100)}-{int(hi*100)}%: n={int(m.sum())} pred={p[m].mean()*100:.1f}% act={y[m].mean()*100:.1f}%]")
    print("    Buckets: " + " | ".join(b_strs))


def score_events(evals: list, flag: str, mask_keep: np.ndarray):
    pnls, wins, bets = [], 0, 0
    f_pnls = [0.0, 0.0, 0.0]
    for i, e in enumerate(evals):
        if e[flag] and mask_keep[i]:
            bets += 1
            wins += int(e["result"] == "WON")
            p = float(e["pnl"])
            pnls.append(p)
            f_pnls[i // 300] += p
    if bets == 0:
        return {"bets": 0, "sr": 0.0, "pnl": 0.0, "roi": 0.0, "dd": 0.0, "calmar": 0.0, "folds": [0.0, 0.0, 0.0]}
    cum = np.cumsum(pnls)
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum))
    net = float(cum[-1])
    return {
        "bets": bets, "sr": round(wins / bets * 100.0, 2),
        "pnl": round(net, 2), "roi": round(net / bets * 100.0, 2),
        "dd": round(dd, 2), "calmar": round(net / max(1.0, dd), 2),
        "folds": [round(x, 1) for x in f_pnls],
    }


def main():
    t0 = time.time()
    print("=" * 124)
    print("🏛️  STEPS 5 & 6: ITALY SERIE B — 4-COLUMN CALIBRATION, CONVICTION & 3D MARKET SHOCK GATES (STRICTLY 900-VAL)")
    print("=" * 124)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X10_1x2 = np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, X10_1x2])
    early_mask_all = compute_early_season_mask(clean_df, min_games=4)

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    early_val = early_mask_all[n - 1200 : test_start]

    y_all_h = clean_df["FT_HomeScore"].values.astype(float)
    y_all_a = clean_df["FT_AwayScore"].values.astype(float)
    y_all_ov = ((y_all_h + y_all_a) >= 3).astype(int)
    y_all_bt = ((y_all_h >= 1) & (y_all_a >= 1)).astype(int)
    y_val_ov = y_all_ov[n - 1200 : test_start]
    y_val_bt = y_all_bt[n - 1200 : test_start]

    # Fit Champion pools on 900-Val
    tot_raw = fit_pool_totals(clean_df, X79, val_folds, y_all_h, y_all_a, y_all_ov, hl=3.5)
    bt_raw = fit_pool_btts(clean_df, X69, val_folds, y_all_bt, hl=2.0)

    # Also fit Dixon-Coles MLE on 900-Val for 3D Market Shock historical anchor
    val_lh, val_la = [], []
    val_dc_1x, val_dc_x2, val_dc_ov = [], [], []
    rho_last = -0.08
    for fs, fe in val_folds:
        dc_lh_f, dc_la_f = np.zeros(fe - fs), np.zeros(fe - fs)
        for step_s in range(fs, fe, 60):
            step_e = min(fe, step_s + 60)
            tr_sl = clean_df.iloc[:step_s]
            dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
                tr_sl["HomeTeam"].values, tr_sl["AwayTeam"].values,
                tr_sl["FT_HomeScore"].values, tr_sl["FT_AwayScore"].values, tr_sl["Date_Clean"],
            )
            rho_last = float(dc.rho_)
            for k_i, idx in enumerate(range(step_s, step_e)):
                lh_i, la_i = dc.predict_rates(str(clean_df.iloc[idx]["HomeTeam"]), str(clean_df.iloc[idx]["AwayTeam"]))
                dc_lh_f[step_s - fs + k_i] = lh_i
                dc_la_f[step_s - fs + k_i] = la_i
        dcp = lambdas_to_probs(dc_lh_f, dc_la_f, rho=rho_last)
        val_lh.append(dc_lh_f); val_la.append(dc_la_f)
        val_dc_1x.append(dcp["p_1x"]); val_dc_x2.append(dcp["p_x2"]); val_dc_ov.append(dcp["p_over25"])
    val_lh_all = np.concatenate(val_lh); val_la_all = np.concatenate(val_la)
    val_dc_1x_all = np.concatenate(val_dc_1x); val_dc_x2_all = np.concatenate(val_dc_x2); val_dc_ov_all = np.concatenate(val_dc_ov)

    # Calibrate each model
    tot_cal = {m: {"p_over25": apply_temperature_scaler(tot_raw[m], float(np.clip(fit_temperature_scaler(tot_raw[m], y_val_ov), 0.70, 1.45)))} for m in TOT_MODELS}
    bt_cal = {m: {"p_btts_yes": apply_temperature_scaler(bt_raw[m], float(np.clip(fit_temperature_scaler(bt_raw[m], y_val_bt), 0.70, 1.45)))} for m in BT_MODELS}

    p_ov_ens = np.mean([tot_cal[m]["p_over25"] for m in TOT_MODELS], axis=0)
    p_bt_ens = np.mean([bt_cal[m]["p_btts_yes"] for m in BT_MODELS], axis=0)

    # Compare K5_BTTS_X69 ensemble vs 1X2-Implied Structural DC BTTS
    val_struct_bt = compute_structural_1x2_btts_array(val_df, val_lh_all, val_la_all, rho=rho_last)
    dz_bt = fit_val_logit_intercept(val_struct_bt, y_val_bt)
    p_bt_struct = np.clip(apply_logit_intercept(val_struct_bt, dz_bt), 0.05, 0.95)

    mkt_ov, mkt_bt = [], []
    for _, r in val_df.iterrows():
        ov, un = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([ov, un])[0] if math.isfinite(ov) and math.isfinite(un) and ov > 1.01 and un > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    print("\n  ================ STEP 5: 4-COLUMN CALIBRATION & CONVICTION AUDIT (900-VAL) ================")
    audit_column("Over 2.5 Prob % (K5_Tot_X79)", p_ov_ens, y_val_ov, mkt_ov)
    audit_column("Under 2.5 Prob % (K5_Tot_X79)", 1.0 - p_ov_ens, 1 - y_val_ov, 1.0 - mkt_ov)
    audit_column("BTTS Yes Prob % (K5_BTTS_X69)", p_bt_ens, y_val_bt, mkt_bt)
    audit_column("BTTS No Prob % (K5_BTTS_X69)", 1.0 - p_bt_ens, 1 - y_val_bt, 1.0 - mkt_bt)
    audit_column("BTTS Yes Prob % (Structural DC-1X2)", p_bt_struct, y_val_bt, mkt_bt)

    # Evaluate panels on 900-Val
    tot_panel = make_panel_config("K5_Tot_X79", TOT_MODELS)
    bt_panel = make_panel_config("K5_BTTS_X69", BT_MODELS)
    tot_res = evaluate_panel_across_slate(val_df, tot_panel, tot_cal, active_markets=("totals",))
    bt_res = evaluate_panel_across_slate(val_df, bt_panel, bt_cal, active_markets=("btts",))
    tot_evals = tot_res["per_market_evals"]["totals"]
    bt_evals = bt_res["per_market_evals"]["btts"]

    # Step 6: 3D Market Shock Audit
    val_shocks = compute_3d_market_shocks(val_df, val_dc_1x_all, val_dc_x2_all, val_dc_ov_all, p_bt_ens)
    alerts = np.array([s["shock_alert"] for s in val_shocks])

    print("\n  ================ STEP 6: 3D MARKET SHOCK BREAKDOWN ON 900-VAL BETS ================")
    for stream_lbl, evs, flag in [("TOTALS (Opt C: 2+/5)", tot_evals, "in_opt_c"), ("TOTALS (Opt B: 3+/5)", tot_evals, "in_opt_b"), ("BTTS (Opt A: 4+/5)", bt_evals, "in_opt_a")]:
        print(f"\n  --- {stream_lbl} by Shock Alert ---")
        for al in sorted(set(alerts)):
            m = (alerts == al)
            sc = score_events(evs, flag, m)
            if sc["bets"] > 0:
                print(f"    {al:<22}: {sc['bets']:3d}b {sc['sr']:5.1f}% SR | {sc['pnl']:+7.2f}u ({sc['roi']:+6.1f}% ROI) | DD {sc['dd']:5.2f}u")
        # Early season MW 1-4
        sc_e = score_events(evs, flag, early_val)
        print(f"    {'Early Season (MW 1-4)':<22}: {sc_e['bets']:3d}b {sc_e['sr']:5.1f}% SR | {sc_e['pnl']:+7.2f}u ({sc_e['roi']:+6.1f}% ROI) | DD {sc_e['dd']:5.2f}u")
        if "TOTALS" in stream_lbl:
            ct_m = np.array([is_counter_tempo_totals_bet(evs[i], alerts[i]) for i in range(len(evs))])
            sc_ct = score_events(evs, flag, ct_m)
            print(f"    {'Counter-Tempo Totals':<22}: {sc_ct['bets']:3d}b {sc_ct['sr']:5.1f}% SR | {sc_ct['pnl']:+7.2f}u ({sc_ct['roi']:+6.1f}% ROI) | DD {sc_ct['dd']:5.2f}u")

    # Test Combined Portfolio across Totals Tiers (Opt A / Opt B / Opt C) + BTTS Opt A + Val-driven gates
    print("\n  ================ COMBINED 900-VAL PORTFOLIO COMPARISON (TOTALS + BTTS OPT A) ================")
    for tot_flag, tot_lbl in [("in_opt_a", "Tot Opt A (4+/5)"), ("in_opt_b", "Tot Opt B (3+/5)"), ("in_opt_c", "Tot Opt C (2+/5)")]:
        for gate_lbl, drop_fn in [
            ("No Gates", lambda i, e, al: False),
            ("Drop Fav-Flipped (Tot)", lambda i, e, al: al == "Favorite Flipped"),
            ("Drop MW1-4 + Fav-Flipped (Tot)", lambda i, e, al: bool(early_val[i]) or (al == "Favorite Flipped")),
            ("Drop Counter-Tempo + Fav-Flipped (Tot)", lambda i, e, al: is_counter_tempo_totals_bet(e, al) or (al == "Favorite Flipped")),
        ]:
            pnls, wins, bets = [], 0, 0
            f_pnls = [0.0, 0.0, 0.0]
            for i in range(len(val_df)):
                mp = 0.0
                if tot_evals[i][tot_flag] and not drop_fn(i, tot_evals[i], alerts[i]):
                    bets += 1; wins += int(tot_evals[i]["result"] == "WON"); mp += float(tot_evals[i]["pnl"])
                if bt_evals[i]["in_opt_a"]:
                    bets += 1; wins += int(bt_evals[i]["result"] == "WON"); mp += float(bt_evals[i]["pnl"])
                pnls.append(mp)
                f_pnls[i // 300] += mp
            cum = np.cumsum(pnls)
            pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
            dd = float(np.max(pk - cum))
            net = float(cum[-1])
            calmar = net / max(1.0, dd)
            print(f"  {tot_lbl:<18} | {gate_lbl:<38} | {bets:3d}b {wins/bets*100:5.1f}% | {net:+7.2f}u ({net/bets*100:+5.1f}% ROI) | DD {dd:5.2f}u (Calmar {calmar:4.2f}) | Folds {[round(x,1) for x in f_pnls]}")

    print(f"\n  ✅ Steps 5 & 6 Audit finished in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
