"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step9_x93_and_btts_upgrade_val900.py
========================================================================================
Step 9 (900-VAL ONLY) — Isolate X93 Dynamic Tempo/Momentum Features (Stable Folds)
+ League-Tempo Under Guard + High-Yield BTTS Consensus Comparison
========================================================================================
STRICTLY 900-VAL (ZERO TEST SNOOPING)!
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import load_serie_b_merged
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step8_rolling_regime_math_val900 import (
    build_dynamic_regime_features,
    eval_experiment,
    run_rolling_val,
)
from sports.soccer.leagues.italy.serie_b.scripts.run_serie_b_dual_specialist import (
    BT_MODELS,
    TOT_MODELS,
)


def main():
    t0 = time.time()
    print("=" * 124)
    print("🏛️  STEP 9 (900-VAL): ISOLATE X93 DYNAMIC TEMPO/MOMENTUM (STABLE 300-FOLD & 150-FOLD) + UNDER TEMPO GUARD")
    print("=" * 124)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X10_1x2 = np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, X10_1x2])
    X14_dyn = np.nan_to_num(build_dynamic_regime_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    X93 = np.hstack([X79, X14_dyn])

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

    # 1. X93 Totals + X69 BTTS with stable 300-match folds
    t_300, b_300 = run_rolling_val(clean_df, X93, X69, val_start, test_start, 300, y_h, y_a, y_ov, y_bt)
    eval_experiment("EXP C: X93 Totals + X69 BTTS (Stable 300-Match Folds)", val_df, t_300, b_300, y_val_ov, y_val_bt, mkt_ov, mkt_bt)

    # 2. X93 Totals + X69 BTTS with 150-match semi-annual refit (refits mid-season & summer!)
    t_150, b_150 = run_rolling_val(clean_df, X93, X69, val_start, test_start, 150, y_h, y_a, y_ov, y_bt)
    eval_experiment("EXP D: X93 Totals + X69 BTTS (150-Match Semi-Annual Refit)", val_df, t_150, b_150, y_val_ov, y_val_bt, mkt_ov, mkt_bt)

    # 3. Check League-Tempo Under Guard on 900-Val (block Under 2.5 when L20 league goals > 2.65 or L20 Over2.5 > 55%)
    dyn_val = X14_dyn[val_start:test_start]
    lg_g20 = dyn_val[:, 0]
    lg_ov20 = dyn_val[:, 3]
    tot_cal = {m: {"p_over25": apply_temperature_scaler(t_300[m], float(np.clip(fit_temperature_scaler(t_300[m], y_val_ov), 0.70, 1.45)))} for m in TOT_MODELS}
    tot_res = evaluate_panel_across_slate(val_df, make_panel_config("Tot", TOT_MODELS), tot_cal, active_markets=("totals",))
    tevs = tot_res["per_market_evals"]["totals"]

    print("\n  --- UNDER 2.5 LEAGUE-TEMPO GUARD CHECK ON 900-VAL (X93 300-Fold) ---")
    for g_thr in [2.55, 2.65, 2.75, 9.99]:
        pnls, wins, bets = [], 0, 0
        for i, e in enumerate(tevs):
            if not e["in_opt_b"]:
                continue
            is_under = "Under 2.5" in e["pick_tagged"]
            if is_under and lg_g20[i] >= g_thr:
                continue
            bets += 1; wins += int(e["result"] == "WON"); pnls.append(float(e["pnl"]))
        cum = np.cumsum(pnls)
        dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
        net = float(cum[-1])
        print(f"    Block Under when L20_Goals >= {g_thr:.2f}: {bets:3d}b {wins/bets*100:5.1f}% | {net:+6.2f}u ({net/bets*100:+5.1f}% ROI) | DD {dd:5.2f}u")

    print(f"\n  ✅ Step 9 finished in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
