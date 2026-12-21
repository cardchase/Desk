"""
sports/soccer/leagues/japan/j2_league/scripts/step1_v2_forensics_val900.py
========================================================================================
Japan J2 League v2 — Step 1: Forensic Diagnosis of v1 Bet Selection & Feature Gaps
Strictly on 900-Val (ZERO access to test_slate_300.csv).
========================================================================================
"""

from __future__ import annotations
import json, math, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
if sys.platform == "win32":
    try: sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception: pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import (
    DEFAULT_MARKET_GATES, MarketGate, evaluate_panel_across_slate, make_panel_config,
)
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    DATA_DIR, compute_j2_early_season_mask, load_or_build_j2_clean,
)

clean_df = load_or_build_j2_clean(force_rebuild=False)
n = len(clean_df)
val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)
early_val = compute_j2_early_season_mask(clean_df, min_games=4)[n - 1200 : n - 300]

npz = np.load(DATA_DIR / "j2_val900_candidates.npz")
tot_models = ["HistGB_X57_hl1.2_d2_l20", "LGBBin_X57_hl3.5_d2_l15", "RF_X75_hl2.0_d5_m35", "XGBBin_X75_hl1.2_d2_l15"]
bt_models = ["CatFact_X57_hl3.0_d2_l15", "ETFact_X75_hl1.2_d5_m30", "RFFact_X57_hl1.2_d5_m30", "XGBFact_X57_hl4.5_d2_m30_l15"]

tot_cal = {m: {"p_over25": npz[f"TOT__{m}"]} for m in tot_models}
bt_cal = {m: {"p_btts_yes": npz[f"BT__{m}"]} for m in bt_models}

tot_ev = evaluate_panel_across_slate(val_df, make_panel_config("K4_Tot_J2", tot_models), tot_cal, active_markets=("totals",))["per_market_evals"]["totals"]
bt_ev = evaluate_panel_across_slate(val_df, make_panel_config("K4_BTTS_J2", bt_models), bt_cal, active_markets=("btts",))["per_market_evals"]["btts"]

def breakdown(ev_list, name):
    rows = []
    for i, e in enumerate(ev_list):
        if early_val[i] or not e["in_opt_b"]:
            continue
        rows.append({
            "fold": min(2, i // 300) + 1,
            "tier": "4/4 Unanimous" if e["in_opt_a"] else "3/4 Split",
            "side": e["side"],
            "odds": float(e["odds"]),
            "prob": float(e["prob"]),
            "ev": float(e["ev_ratio"]),
            "won": int(e["result"] == "WON"),
            "pnl": float(e["pnl"]),
        })
    df_b = pd.DataFrame(rows)
    print(f"\n{'='*100}\nFORENSIC BREAKDOWN ON 900-VAL: {name} (N={len(df_b)} bets)\n{'='*100}")
    if df_b.empty:
        return
    for col, bins in [
        ("tier", None),
        ("side", None),
        ("odds", [1.50, 1.80, 2.05, 2.35, 3.00, 10.0]),
        ("prob", [0.45, 0.50, 0.53, 0.56, 0.60, 1.0]),
        ("ev", [1.05, 1.08, 1.12, 1.18, 5.0]),
    ]:
        print(f"\n  By {col.upper()}:")
        if bins is None:
            grp = df_b.groupby(col)
        else:
            grp = df_b.groupby(pd.cut(df_b[col], bins=bins, right=False), observed=False)
        for k, g in grp:
            if len(g) == 0: continue
            f_pnls = [round(float(g[g["fold"] == f]["pnl"].sum()), 2) for f in (1, 2, 3)]
            print(f"    {str(k):<18} | {len(g):3d}b | SR={g['won'].mean()*100:5.1f}% | PnL={g['pnl'].sum():+7.2f}u | ROI={g['pnl'].sum()/len(g)*100:+6.2f}% | Folds={f_pnls}")

breakdown(tot_ev, "TOTALS K4_Tot_J2 (Opt B + MW 1-4)")
breakdown(bt_ev, "BTTS K4_BTTS_J2 (Opt B + MW 1-4)")
