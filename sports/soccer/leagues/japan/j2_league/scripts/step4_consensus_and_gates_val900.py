"""
sports/soccer/leagues/japan/j2_league/scripts/step4_consensus_and_gates_val900.py
========================================================================================
Japan J2 League — Step 4: Fast Vectorized Orthogonal Consensus & Gate Audit (900-Val)
========================================================================================
Strictly on 900-Val (ZERO access to test_slate_300.csv):
  1. Precomputes exact per-model consensus vote matrices matching `consensus_engine.py`
     (Flat 1.0u, Odds >= 1.50, EV >= 1.05 / prob >= 0.50).
  2. Exhaustively searches ALL orthogonal K=4 and K=5 panels across Opt A / Opt B in seconds.
  3. Verifies top panels with canonical `evaluate_panel_across_slate` and runs full 3D Shock
     + Discipline Gate ablation strictly on 900-Val.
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
    evaluate_panel_across_slate,
    make_panel_config,
)
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    compute_3d_market_shocks,
    devig_power_odds,
)
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    DATA_DIR,
    REPORTS_DIR,
    compute_j2_early_season_mask,
    compute_rolling_l20_goals,
    lambdas_to_probs,
    load_or_build_j2_clean,
)


def family_of(name: str) -> str:
    return name.split("_")[0]


def score_evals(evals, tier_flag: str, block_mask: np.ndarray | None = None):
    pnls = []
    fold_pnls = [0.0, 0.0, 0.0]
    bets = wins = 0
    for i, ev in enumerate(evals):
        if block_mask is not None and block_mask[i]:
            continue
        if ev[tier_flag]:
            bets += 1
            wins += int(ev["result"] == "WON")
            p = float(ev["pnl"])
            pnls.append(p)
            fold_pnls[min(2, i // 300)] += p
    cum = np.cumsum(pnls) if bets else np.array([0.0])
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    net = float(cum[-1]) if bets else 0.0
    roi = (100.0 * net / bets) if bets else 0.0
    calmar = net / max(1.0, dd)
    pos_folds = sum(1 for fp in fold_pnls if fp > 0)
    return {
        "bets": bets, "wins": wins,
        "sr": round(100.0 * wins / bets, 2) if bets else 0.0,
        "pnl": round(net, 2), "roi": round(roi, 2),
        "dd": round(dd, 2), "calmar": round(calmar, 2),
        "pos_folds": pos_folds, "folds": [round(fp, 2) for fp in fold_pnls],
    }


def fast_search_panels(val_df, cands: Dict[str, np.ndarray], grid_rows: List[Dict], market: str, y_true: np.ndarray, col_y: str, col_n: str):
    # Top 1 per family by Brier + Top 1 per family by PnL (clean orthogonal pool ~16-20 models)
    pool_set = set()
    seen_b, seen_p = set(), set()
    for r in sorted(grid_rows, key=lambda x: x["diff_bps"]):
        f = family_of(r["model"])
        if f not in seen_b:
            pool_set.add(r["model"]); seen_b.add(f)
    for r in sorted(grid_rows, key=lambda x: (-x["pnl"], x["dd"])):
        f = family_of(r["model"])
        if f not in seen_p:
            pool_set.add(r["model"]); seen_p.add(f)
    # Also add top 3 overall by PnL & top 3 overall by Brier
    for r in sorted(grid_rows, key=lambda x: x["diff_bps"])[:3]:
        pool_set.add(r["model"])
    for r in sorted(grid_rows, key=lambda x: (-x["pnl"], x["dd"]))[:3]:
        pool_set.add(r["model"])

    pool = sorted(pool_set)
    print(f"\n[{market.upper()}] Orthogonal candidate pool ({len(pool)} models):")
    for m in pool:
        print(f"  - {m}")

    n = len(val_df)
    oy = pd.to_numeric(val_df[col_y], errors="coerce").to_numpy(dtype=float)
    on = pd.to_numeric(val_df[col_n], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(oy) & np.isfinite(on) & (oy > 1.01) & (on > 1.01)
    mkt_p = np.full(n, np.nan)
    for i in range(n):
        if valid[i]:
            mkt_p[i] = devig_power_odds([oy[i], on[i]])[0]
    bk = float(brier_score_loss(y_true[valid], mkt_p[valid]))
    lk = float(log_loss(y_true[valid], np.clip(mkt_p[valid], 1e-4, 1 - 1e-4)))

    # Precompute vote matrices: +1 for YES vote, -1 for NO vote, 0 for PASS
    # Matching consensus_engine.py: totals prob_floor=0.45, btts prob_floor=0.52, min_odds=1.50, min_ev_ratio=1.05
    p_floor = 0.45 if market == "totals" else 0.52
    P_mat = np.array([cands[m] for m in pool])  # (M, N)
    votes_y = np.zeros((len(pool), n), dtype=np.int8)
    votes_n = np.zeros((len(pool), n), dtype=np.int8)
    pnl_y = np.where(y_true == 1, oy - 1.0, -1.0)
    pnl_n = np.where(y_true == 0, on - 1.0, -1.0)

    for mi in range(len(pool)):
        py = P_mat[mi]
        pn = 1.0 - py
        ev_y = np.where(valid & (oy >= 1.50) & (py >= p_floor), py * oy, -1.0)
        ev_n = np.where(valid & (on >= 1.50) & (pn >= p_floor), pn * on, -1.0)
        votes_y[mi] = ((ev_y >= 1.05) & (ev_y >= ev_n)).astype(np.int8)
        votes_n[mi] = ((ev_n >= 1.05) & (ev_n > ev_y)).astype(np.int8)

    fams = [family_of(m) for m in pool]
    fast_top = []

    for k in [4, 5]:
        thr_a = k
        thr_b = k - 1
        for idxs in itertools.combinations(range(len(pool)), k):
            if len(set(fams[j] for j in idxs)) < k:
                continue
            vy = votes_y[list(idxs)].sum(axis=0)
            vn = votes_n[list(idxs)].sum(axis=0)
            for tier_lbl, thr in [("Opt A", thr_a), ("Opt B", thr_b)]:
                take_y = (vy >= thr) & (vy > vn)
                take_n = (vn >= thr) & (vn > vy)
                bets = int(take_y.sum() + take_n.sum())
                if bets < 25:
                    continue
                mp = np.where(take_y, pnl_y, np.where(take_n, pnl_n, 0.0))
                f1, f2, f3 = float(mp[:300].sum()), float(mp[300:600].sum()), float(mp[600:].sum())
                net = f1 + f2 + f3
                pos_folds = int(f1 > 0) + int(f2 > 0) + int(f3 > 0)
                if net < -5.0 and pos_folds < 2:
                    continue
                cum = np.cumsum(mp[take_y | take_n])
                dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
                calmar = net / max(1.0, dd)
                roi = 100.0 * net / bets
                fast_top.append((pos_folds == 3, net > 0, calmar, roi, net, k, tier_lbl, idxs))

    fast_top.sort(reverse=True)
    # Verify top 25 with exact canonical evaluate_panel_across_slate
    prob_key = "p_over25" if market == "totals" else "p_btts_yes"
    verified = []
    seen_key = set()
    for item in fast_top[:40]:
        _, _, _, _, _, k, tier_lbl, idxs = item
        comb = [pool[j] for j in idxs]
        sig = (k, tier_lbl, tuple(comb))
        if sig in seen_key:
            continue
        seen_key.add(sig)
        p_mean = np.mean([cands[m] for m in comb], axis=0)
        bm = float(brier_score_loss(y_true[valid], np.clip(p_mean[valid], 1e-4, 1 - 1e-4)))
        lm = float(log_loss(y_true[valid], np.clip(p_mean[valid], 1e-4, 1 - 1e-4)))
        diff_bps = round((bm - bk) * 10000.0, 1)
        l11 = bool(bm < bk and lm < lk)
        panel = make_panel_config(f"K{k}_{market}", comb)
        ev = evaluate_panel_across_slate(val_df, panel, {m: {prob_key: cands[m]} for m in comb}, active_markets=(market,))["per_market_evals"][market]
        flag = "in_opt_a" if tier_lbl == "Opt A" else "in_opt_b"
        st = score_evals(ev, flag)
        verified.append({
            "k": k, "tier": tier_lbl, "flag": flag, "models": comb,
            "brier": round(bm, 5), "diff_bps": diff_bps, "law11": l11, **st,
        })

    verified.sort(key=lambda r: (r["pos_folds"] == 3, r["pnl"] > 0, r["calmar"], r["roi"], r["pnl"]), reverse=True)
    print(f"\n=== TOP 15 {market.upper()} ORTHOGONAL PANELS (CANONICAL VERIFIED ON 900-VAL) ===")
    for r in verified[:15]:
        print(
            f"  K={r['k']} {r['tier']:5s} | Brier {r['brier']:.4f} ({r['diff_bps']:+5.1f}b) {'L11' if r['law11'] else '   '} | "
            f"{r['bets']:3d}b {r['sr']:5.1f}% | {r['pnl']:+7.2f}u ({r['roi']:+6.2f}%) DD {r['dd']:5.2f} Calmar {r['calmar']:5.2f} | "
            f"{r['pos_folds']}/3 {r['folds']}"
        )
        print(f"    Models: {r['models']}")
    return verified


def audit_gates(val_df, ev, flag: str, shocks, early_mask, l20_goals, label: str):
    base = score_evals(ev, flag)
    print(f"\n=== DISCIPLINE GATE ABLATION ON 900-VAL ({label}) ===")
    print(f"  {'BASE (No Gate)':<28} | {base['bets']:3d}b {base['sr']:5.1f}% | {base['pnl']:+7.2f}u ({base['roi']:+6.2f}%) DD {base['dd']:5.2f} Calmar {base['calmar']:5.2f} | {base['pos_folds']}/3 {base['folds']}")

    gates = {
        "Early-Season (MW 1-4)": early_mask,
        "Favorite Flipped": np.array([s["shock_alert"] == "Favorite Flipped" for s in shocks]),
        "Blowout Alert": np.array([s["shock_alert"] == "Blowout Alert" for s in shocks]),
        "Winner Shock >= 7.0": np.array([(s["winner_shock"] is not None) and (s["winner_shock"] >= 7.0) for s in shocks]),
        "Winner Shock >= 5.5": np.array([(s["winner_shock"] is not None) and (s["winner_shock"] >= 5.5) for s in shocks]),
        "High-Tempo Under (L20>=2.75)": np.array([(ev[i].get("side") == "Under 2.5") and (l20_goals[i] >= 2.75) for i in range(len(ev))]),
        "Low-Tempo Over (L20<=2.25)": np.array([(ev[i].get("side") == "Over 2.5") and (l20_goals[i] <= 2.25) for i in range(len(ev))]),
        "Counter-Tempo Shock": np.array([
            ((ev[i].get("side") == "Over 2.5") and (s_t is not None) and (s_t <= -4.0)) or
            ((ev[i].get("side") == "Under 2.5") and (s_t is not None) and (s_t >= 4.0))
            for i, s_t in enumerate([s["tempo_shock"] for s in shocks])
        ]),
    }
    for gname, gmask in gates.items():
        st = score_evals(ev, flag, block_mask=gmask)
        delta_pnl = st["pnl"] - base["pnl"]
        delta_dd = st["dd"] - base["dd"]
        tag = "✅ KEEP?" if (delta_pnl > 0.5 and st["calmar"] > base["calmar"]) else "   drop"
        print(f"  {gname:<28} | {st['bets']:3d}b {st['sr']:5.1f}% | {st['pnl']:+7.2f}u ({st['roi']:+6.2f}%) DD {st['dd']:5.2f} Calmar {st['calmar']:5.2f} | {st['pos_folds']}/3 {st['folds']} | dPnL={delta_pnl:+.2f} dDD={delta_dd:+.2f} {tag}")


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J2 LEAGUE — STEP 4: VECTORIZED ORTHOGONAL CONSENSUS & GATE AUDIT (900-VAL ONLY)")
    print("=" * 124)

    clean_df = load_or_build_j2_clean(force_rebuild=False)
    n = len(clean_df)
    test_start = n - 300
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_val_ov = ((y_h + y_a) >= 3).astype(int)[n - 1200 : test_start]
    y_val_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)[n - 1200 : test_start]

    npz = np.load(DATA_DIR / "j2_val900_candidates.npz")
    tot_cands = {k.replace("TOT__", ""): npz[k] for k in npz.files if k.startswith("TOT__")}
    bt_cands = {k.replace("BT__", ""): npz[k] for k in npz.files if k.startswith("BT__")}
    grid_meta = json.loads((REPORTS_DIR / "step3_grid_val900.json").read_text(encoding="utf-8"))

    tot_res = fast_search_panels(val_df, tot_cands, grid_meta["totals"], "totals", y_val_ov, "OU25_Over", "OU25_Under")
    bt_res = fast_search_panels(val_df, bt_cands, grid_meta["btts"], "btts", y_val_bt, "BTTS_Yes", "BTTS_No")

    # 3D Market Shocks on 900-Val
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    dc_1x_l, dc_x2_l, dc_ov_l = [], [], []
    for fs, fe in val_folds:
        dc_lh, dc_la = np.zeros(fe - fs), np.zeros(fe - fs)
        rho_f = -0.06
        for ss in range(fs, fe, 60):
            se = min(fe, ss + 60)
            tr_sl = clean_df.iloc[:ss]
            dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
                tr_sl["HomeTeam"].values, tr_sl["AwayTeam"].values,
                tr_sl["FT_HomeScore"].values, tr_sl["FT_AwayScore"].values, tr_sl["Date_Clean"],
            )
            rho_f = float(dc.rho_)
            for ki, idx in enumerate(range(ss, se)):
                dc_lh[ss - fs + ki], dc_la[ss - fs + ki] = dc.predict_rates(
                    str(clean_df.iloc[idx]["HomeTeam"]), str(clean_df.iloc[idx]["AwayTeam"])
                )
        dcp = lambdas_to_probs(dc_lh, dc_la, rho=rho_f)
        dc_1x_l.append(dcp["p_1x"]); dc_x2_l.append(dcp["p_x2"]); dc_ov_l.append(dcp["p_over25"])

    early_val = compute_j2_early_season_mask(clean_df, min_games=4)[n - 1200 : test_start]
    l20_val = compute_rolling_l20_goals(clean_df)[n - 1200 : test_start]
    p_bt_best = np.mean([bt_cands[m] for m in bt_res[0]["models"]], axis=0) if bt_res else np.full(900, 0.50)
    shocks_val = compute_3d_market_shocks(val_df, np.concatenate(dc_1x_l), np.concatenate(dc_x2_l), np.concatenate(dc_ov_l), p_bt_best)

    if tot_res:
        top_t = tot_res[0]
        panel_t = make_panel_config("Top_Tot", top_t["models"])
        ev_t = evaluate_panel_across_slate(val_df, panel_t, {m: {"p_over25": tot_cands[m]} for m in top_t["models"]}, active_markets=("totals",))["per_market_evals"]["totals"]
        audit_gates(val_df, ev_t, top_t["flag"], shocks_val, early_val, l20_val, f"Totals {top_t['tier']} K={top_t['k']}")

    if bt_res:
        top_b = bt_res[0]
        panel_b = make_panel_config("Top_BT", top_b["models"])
        ev_b = evaluate_panel_across_slate(val_df, panel_b, {m: {"p_btts_yes": bt_cands[m]} for m in top_b["models"]}, active_markets=("btts",))["per_market_evals"]["btts"]
        audit_gates(val_df, ev_b, top_b["flag"], shocks_val, early_val, l20_val, f"BTTS {top_b['tier']} K={top_b['k']}")

    (REPORTS_DIR / "step4_consensus_val900.json").write_text(
        json.dumps({"totals_top20": tot_res[:20], "btts_top20": bt_res[:20]}, indent=2), encoding="utf-8"
    )
    print(f"\n✅ Saved step4_consensus_val900.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
