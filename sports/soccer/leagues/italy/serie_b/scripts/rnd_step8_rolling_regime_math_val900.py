"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step8_rolling_regime_math_val900.py
========================================================================================
Italy Serie B — Dynamic Rolling Refit (45-Match) + League-Tempo & Momentum Physics
========================================================================================
STRICTLY EVALUATED ON 900-VAL FIRST (Law 1 — ZERO TEST SNOOPING)!
Tests three first-principles mathematical upgrades:
  1. Rolling 45-match chronological retraining of ALL ML models (instead of freezing
     models for 300 matches across season boundaries & regime shifts).
  2. +14 Zero-Leakage Dynamic Regime & Momentum Features:
       - League-wide rolling goals/match (L20, L50, L120) & tempo acceleration (L20 - L120)
       - League-wide rolling Over 2.5% & BTTS% (L20, L50) & drift vs L120
       - Team fast-vs-slow goal momentum slopes (Home & Away attack/defense trend)
       - Season phase (matches played in current season / 380) & calendar month sin/cos
  3. Per-side (Over vs Under, BTTS Yes vs No) calibration & stability audit on 900-Val.
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict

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
    apply_temperature_scaler,
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
    safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import load_serie_b_merged
from sports.soccer.leagues.italy.serie_b.scripts.run_serie_b_dual_specialist import (
    BT_MODELS,
    TOT_MODELS,
    fit_predict_btts_fold,
    fit_predict_totals_fold,
)


def build_dynamic_regime_features(clean_df: pd.DataFrame) -> np.ndarray:
    """
    Constructs 14 100% leak-free chronological league-regime & team-momentum features.
    Strictly uses only matches BEFORE index i.
    """
    n = len(clean_df)
    hg = clean_df["FT_HomeScore"].values.astype(float)
    ag = clean_df["FT_AwayScore"].values.astype(float)
    tot_g = hg + ag
    ov25 = (tot_g >= 3).astype(float)
    btts = ((hg >= 1) & (ag >= 1)).astype(float)
    dates = pd.to_datetime(clean_df["Date_Clean"])
    homes = clean_df["HomeTeam"].astype(str).values
    aways = clean_df["AwayTeam"].astype(str).values

    # Fast vs slow team goal EWMA for momentum slopes
    tm_fast: Dict[str, list] = {}  # [gf, ga]
    tm_slow: Dict[str, list] = {}
    a_f, a_s = 0.28, 0.08

    rows = np.zeros((n, 14), dtype=float)
    season_match_cnt = 0
    prev_dt = dates.iloc[0]

    for i in range(n):
        dt = dates.iloc[i]
        if (dt - prev_dt).days > 45:
            season_match_cnt = 0
        prev_dt = dt

        # League rolling windows strictly BEFORE i
        if i >= 20:
            lg_g20 = float(np.mean(tot_g[i - 20 : i]))
            lg_ov20 = float(np.mean(ov25[i - 20 : i]))
            lg_bt20 = float(np.mean(btts[i - 20 : i]))
        else:
            lg_g20, lg_ov20, lg_bt20 = 2.45, 0.47, 0.52

        if i >= 50:
            lg_g50 = float(np.mean(tot_g[i - 50 : i]))
            lg_ov50 = float(np.mean(ov25[i - 50 : i]))
            lg_bt50 = float(np.mean(btts[i - 50 : i]))
        else:
            lg_g50, lg_ov50, lg_bt50 = 2.45, 0.47, 0.52

        if i >= 120:
            lg_g120 = float(np.mean(tot_g[i - 120 : i]))
            lg_ov120 = float(np.mean(ov25[i - 120 : i]))
            lg_bt120 = float(np.mean(btts[i - 120 : i]))
        else:
            lg_g120, lg_ov120, lg_bt120 = 2.45, 0.47, 0.52

        ht, at = homes[i], aways[i]
        hf = tm_fast.setdefault(ht, [1.25, 1.20])
        hs = tm_slow.setdefault(ht, [1.25, 1.20])
        af = tm_fast.setdefault(at, [1.20, 1.25])
        as_ = tm_slow.setdefault(at, [1.20, 1.25])

        # Team momentum slopes (fast - slow)
        h_att_mom = hf[0] - hs[0]
        h_def_mom = hf[1] - hs[1]
        a_att_mom = af[0] - as_[0]
        a_def_mom = af[1] - as_[1]

        # Season phase & calendar cycle
        phase = min(1.2, season_match_cnt / 380.0)
        m_ang = 2.0 * math.pi * (dt.month / 12.0)

        rows[i] = [
            lg_g20, lg_g50, lg_g20 - lg_g120,
            lg_ov20, lg_ov50, lg_ov20 - lg_ov120,
            lg_bt20, lg_bt50, lg_bt20 - lg_bt120,
            (h_att_mom + a_def_mom) + (a_att_mom + h_def_mom),  # Combined match goal momentum
            (h_att_mom + a_att_mom),                            # Combined attack acceleration
            phase, math.sin(m_ang), math.cos(m_ang),
        ]

        # Post-match updates
        season_match_cnt += 1
        hf[0] = (1 - a_f) * hf[0] + a_f * hg[i]
        hf[1] = (1 - a_f) * hf[1] + a_f * ag[i]
        hs[0] = (1 - a_s) * hs[0] + a_s * hg[i]
        hs[1] = (1 - a_s) * hs[1] + a_s * ag[i]
        af[0] = (1 - a_f) * af[0] + a_f * ag[i]
        af[1] = (1 - a_f) * af[1] + a_f * hg[i]
        as_[0] = (1 - a_s) * as_[0] + a_s * ag[i]
        as_[1] = (1 - a_s) * as_[1] + a_s * hg[i]

    return rows


def run_rolling_val(clean_df, X_tot, X_bt, val_start, val_end, refit_step, y_h, y_a, y_ov, y_bt, hl_tot=3.5, hl_bt=2.0):
    tot_raw = {m: [] for m in TOT_MODELS}
    bt_raw = {m: [] for m in BT_MODELS}
    for s in range(val_start, val_end, refit_step):
        e = min(val_end, s + refit_step)
        vt, _, _ = fit_predict_totals_fold(clean_df, X_tot, s, e, y_h, y_a, y_ov, hl=hl_tot)
        vb = fit_predict_btts_fold(clean_df, X_bt, s, e, y_bt, hl=hl_bt)
        for m in TOT_MODELS:
            tot_raw[m].append(vt[m])
        for m in BT_MODELS:
            bt_raw[m].append(vb[m])
    return (
        {m: np.concatenate(v) for m, v in tot_raw.items()},
        {m: np.concatenate(v) for m, v in bt_raw.items()},
    )


def eval_experiment(label, val_df, tot_raw, bt_raw, y_val_ov, y_val_bt, mkt_ov, mkt_bt):
    mk_ov, mk_bt = np.isfinite(mkt_ov), np.isfinite(mkt_bt)
    bk_ov = brier_score_loss(y_val_ov[mk_ov], mkt_ov[mk_ov])
    bk_bt = brier_score_loss(y_val_bt[mk_bt], mkt_bt[mk_bt])

    tot_cal = {m: {"p_over25": apply_temperature_scaler(tot_raw[m], float(np.clip(fit_temperature_scaler(tot_raw[m], y_val_ov), 0.70, 1.45)))} for m in TOT_MODELS}
    bt_cal = {m: {"p_btts_yes": apply_temperature_scaler(bt_raw[m], float(np.clip(fit_temperature_scaler(bt_raw[m], y_val_bt), 0.70, 1.45)))} for m in BT_MODELS}

    p_ov = np.mean([tot_cal[m]["p_over25"] for m in TOT_MODELS], axis=0)
    p_bt = np.mean([bt_cal[m]["p_btts_yes"] for m in BT_MODELS], axis=0)
    bps_ov = (brier_score_loss(y_val_ov[mk_ov], p_ov[mk_ov]) - bk_ov) * 10000.0
    bps_bt = (brier_score_loss(y_val_bt[mk_bt], p_bt[mk_bt]) - bk_bt) * 10000.0

    tot_res = evaluate_panel_across_slate(val_df, make_panel_config("Tot", TOT_MODELS), tot_cal, active_markets=("totals",))
    bt_res = evaluate_panel_across_slate(val_df, make_panel_config("BT", BT_MODELS), bt_cal, active_markets=("btts",))

    t_b = tot_res["scorecards"]["opt_b"]["by_market"]["totals"]
    b_a = bt_res["scorecards"]["opt_a"]["by_market"]["btts"]

    # Combined Opt B Tot + Opt A BTTS
    tevs, bevs = tot_res["per_market_evals"]["totals"], bt_res["per_market_evals"]["btts"]
    pnls, wins, bets, f_pnls = [], 0, 0, [0.0, 0.0, 0.0]
    side_stats = {"Over 2.5": [0, 0, 0.0], "Under 2.5": [0, 0, 0.0], "BTTS Yes": [0, 0, 0.0], "BTTS No": [0, 0, 0.0]}
    for i in range(len(val_df)):
        mp = 0.0
        if tevs[i]["in_opt_b"]:
            bets += 1; wins += int(tevs[i]["result"] == "WON"); mp += float(tevs[i]["pnl"])
            sd = "Over 2.5" if "Over 2.5" in tevs[i]["pick_tagged"] else "Under 2.5"
            side_stats[sd][0] += 1; side_stats[sd][1] += int(tevs[i]["result"] == "WON"); side_stats[sd][2] += float(tevs[i]["pnl"])
        if bevs[i]["in_opt_a"]:
            bets += 1; wins += int(bevs[i]["result"] == "WON"); mp += float(bevs[i]["pnl"])
            sd = "BTTS Yes" if "BTTS Yes" in bevs[i]["pick_tagged"] else "BTTS No"
            side_stats[sd][0] += 1; side_stats[sd][1] += int(bevs[i]["result"] == "WON"); side_stats[sd][2] += float(bevs[i]["pnl"])
        pnls.append(mp); f_pnls[i // 300] += mp
    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
    net = float(cum[-1])

    print(f"\n  [{label}]")
    print(f"    Totals (Opt B): {bps_ov:+5.1f} bps | {t_b['bets']:3d}b {t_b['strike_rate']:5.1f}% | {t_b['net_profit']:+6.2f}u ({t_b['roi']:+5.1f}%) | DD {t_b['max_drawdown']:5.2f}u")
    print(f"    BTTS   (Opt A): {bps_bt:+5.1f} bps | {b_a['bets']:3d}b {b_a['strike_rate']:5.1f}% | {b_a['net_profit']:+6.2f}u ({b_a['roi']:+5.1f}%) | DD {b_a['max_drawdown']:5.2f}u")
    print(f"    COMBINED 900V : {bets:3d}b {wins/bets*100:5.1f}% | {net:+6.2f}u ({net/bets*100:+5.1f}% ROI) | DD {dd:5.2f}u (Calmar {net/max(1,dd):4.2f}) | Folds {[round(x,1) for x in f_pnls]}")
    print("    By Side       : " + " | ".join(f"{k}: {v[0]}b {v[1]/max(1,v[0])*100:.1f}% {v[2]:+.2f}u" for k, v in side_stats.items()))


def main():
    t0 = time.time()
    print("=" * 124)
    print("🏛️  STEP 8 (900-VAL): ROLLING 45-MATCH REFIT + DYNAMIC LEAGUE-TEMPO & MOMENTUM PHYSICS")
    print("=" * 124)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X10_1x2 = np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, X10_1x2])
    X14_dyn = np.nan_to_num(build_dynamic_regime_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X93 = np.hstack([X79, X14_dyn])
    X83 = np.hstack([X69, X14_dyn])

    n = len(clean_df)
    val_start, test_start = n - 1200, n - 300
    val_df = clean_df.iloc[val_start:test_start].copy().reset_index(drop=True)
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_val_ov, y_val_bt = y_ov[val_start:test_start], y_bt[val_start:test_start]

    mkt_ov, mkt_bt = [], []
    for _, r in val_df.iterrows():
        ov, un = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([ov, un])[0] if math.isfinite(ov) and math.isfinite(un) and ov > 1.01 and un > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    # 1. Baseline (300-match frozen folds)
    t_b, b_b = run_rolling_val(clean_df, X79, X69, val_start, test_start, 300, y_h, y_a, y_ov, y_bt)
    eval_experiment("BASELINE: Frozen 300-Match Folds (X79 + X69)", val_df, t_b, b_b, y_val_ov, y_val_bt, mkt_ov, mkt_bt)

    # 2. Rolling 45-Match Refit (same features X79 + X69)
    t_r, b_r = run_rolling_val(clean_df, X79, X69, val_start, test_start, 45, y_h, y_a, y_ov, y_bt)
    eval_experiment("EXP A: Rolling 45-Match Refit (X79 + X69)", val_df, t_r, b_r, y_val_ov, y_val_bt, mkt_ov, mkt_bt)

    # 3. Rolling 45-Match Refit + 14 Dynamic League-Tempo & Momentum Features (X93 + X83)
    t_d, b_d = run_rolling_val(clean_df, X93, X83, val_start, test_start, 45, y_h, y_a, y_ov, y_bt)
    eval_experiment("EXP B: Rolling 45-Match Refit + Dynamic Tempo/Momentum (X93 + X83)", val_df, t_d, b_d, y_val_ov, y_val_bt, mkt_ov, mkt_bt)

    print(f"\n  ✅ Step 8 900-Val Audit complete in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
