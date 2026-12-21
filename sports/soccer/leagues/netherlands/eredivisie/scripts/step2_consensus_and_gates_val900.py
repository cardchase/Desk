"""
sports/soccer/leagues/netherlands/eredivisie/scripts/step2_consensus_and_gates_val900.py
========================================================================================
Netherlands Eredivisie — Step 4: Orthogonal Consensus Panels, Anti-Adverse-Selection
EV Bands & Discipline Gates (Strictly 100% on 900-Val, ZERO Test-300 Touch!)
========================================================================================
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import apply_temperature_scaler, fit_temperature_scaler
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import build_dixon_coles_matrix, devig_power_odds, extract_1x2_from_matrix
from sports.soccer.leagues.netherlands.eredivisie.scripts.eredivisie_data_and_features import (
    DATA_DIR,
    REPORTS_DIR,
    build_or_load_eredivisie_features,
    compute_early_season_mask,
    compute_min_prior_games,
    compute_rolling_l20_goals,
)


def oof_temp_calibrate(p_raw: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    p_cal = np.zeros_like(p_raw, dtype=float)
    for k in range(3):
        s, e = k * 300, (k + 1) * 300
        tr = np.r_[0:s, e:900]
        T = fit_temperature_scaler(p_raw[tr], y_true[tr])
        p_cal[s:e] = apply_temperature_scaler(p_raw[s:e], T)
    return p_cal


def score_consensus_panel(
    cal_preds: List[np.ndarray],
    y_true: np.ndarray,
    odds_yes: np.ndarray,
    odds_no: np.ndarray,
    min_agree: int,
    ev_min: float = 1.03,
    ev_max: Optional[float] = None,
    min_p: float = 0.50,
    min_odds: float = 1.50,
    max_odds: Optional[float] = None,
    block_mask: Optional[np.ndarray] = None,
) -> Dict:
    k_models = len(cal_preds)
    mat = np.vstack(cal_preds)  # (K, 900)
    p_ens = np.mean(mat, axis=0)

    bets, wins, pnl = 0, 0, 0.0
    peak, max_dd = 0.0, 0.0
    fold_pnls = [0.0, 0.0, 0.0]
    fold_bets = [0, 0, 0]
    yes_b, yes_w, yes_pnl = 0, 0, 0.0
    no_b, no_w, no_pnl = 0, 0, 0.0

    for i in range(900):
        if block_mask is not None and block_mask[i]:
            continue
        oy, on = odds_yes[i], odds_no[i]
        if not (math.isfinite(oy) and math.isfinite(on) and oy > 1.01 and on > 1.01):
            continue

        # Count votes for Yes and No
        votes_y = 0
        votes_n = 0
        for m in range(k_models):
            py = float(mat[m, i])
            pn = 1.0 - py
            ey = py * oy if (oy >= min_odds and (max_odds is None or oy <= max_odds) and py >= min_p) else 0.0
            en = pn * on if (on >= min_odds and (max_odds is None or on <= max_odds) and pn >= min_p) else 0.0
            if ey >= ev_min and ey >= en:
                votes_y += 1
            elif en >= ev_min and en > ey:
                votes_n += 1

        side = None
        if votes_y >= min_agree and votes_y > votes_n:
            ens_ev = float(p_ens[i]) * oy
            if ens_ev >= ev_min and (ev_max is None or ens_ev <= ev_max) and float(p_ens[i]) >= min_p:
                side = "Y"
        elif votes_n >= min_agree and votes_n > votes_y:
            ens_ev = (1.0 - float(p_ens[i])) * on
            if ens_ev >= ev_min and (ev_max is None or ens_ev <= ev_max) and (1.0 - float(p_ens[i])) >= min_p:
                side = "N"

        if side == "Y":
            bets += 1
            w = 1 if y_true[i] == 1 else 0
            wins += w
            pr = (oy - 1.0) if w else -1.0
            pnl += pr
            fold_pnls[i // 300] += pr
            fold_bets[i // 300] += 1
            yes_b += 1; yes_w += w; yes_pnl += pr
        elif side == "N":
            bets += 1
            w = 1 if y_true[i] == 0 else 0
            wins += w
            pr = (on - 1.0) if w else -1.0
            pnl += pr
            fold_pnls[i // 300] += pr
            fold_bets[i // 300] += 1
            no_b += 1; no_w += w; no_pnl += pr

        if side is not None:
            if pnl > peak:
                peak = pnl
            dd = peak - pnl
            if dd > max_dd:
                max_dd = dd

    sr = (wins / bets * 100.0) if bets else 0.0
    roi = (pnl / bets * 100.0) if bets else 0.0
    calmar = (pnl / max_dd) if max_dd > 0.01 else (pnl if pnl > 0 else 0.0)
    pos_folds = sum(1 for fp in fold_pnls if fp > 0)
    return {
        "bets": bets, "wins": wins, "sr": round(sr, 1),
        "pnl": round(pnl, 2), "roi": round(roi, 2),
        "max_dd": round(max_dd, 2), "calmar": round(calmar, 2),
        "pos_folds": pos_folds,
        "fold_pnls": [round(x, 2) for x in fold_pnls],
        "fold_bets": fold_bets,
        "yes_stats": f"{yes_b}b/{round(yes_w/yes_b*100,1) if yes_b else 0}%/{yes_pnl:+.2f}u",
        "no_stats": f"{no_b}b/{round(no_w/no_b*100,1) if no_b else 0}%/{no_pnl:+.2f}u",
    }


def main():
    clean_df, _, _, _, _ = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    val_start, val_end = n - 1200, n - 300
    val_df = clean_df.iloc[val_start:val_end].reset_index(drop=True)

    y_h = val_df["FT_HomeScore"].values.astype(float)
    y_a = val_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)

    ou_o = pd.to_numeric(val_df["OU25_Over"], errors="coerce").values
    ou_u = pd.to_numeric(val_df["OU25_Under"], errors="coerce").values
    bt_y = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").values
    bt_n = pd.to_numeric(val_df["BTTS_No"], errors="coerce").values

    # Discipline gate masks on 900-Val
    mw14_mask = compute_early_season_mask(clean_df, min_games=4)[val_start:val_end]
    prior15_mask = (compute_min_prior_games(clean_df)[val_start:val_end] < 15)
    l20_g = compute_rolling_l20_goals(clean_df)[val_start:val_end]

    # Favorite-Flipped mask (Market 1X2 favorite != Historical DC MLE favorite)
    fav_flipped = np.zeros(900, dtype=bool)
    for k in range(3):
        fs = val_start + k * 300
        fe = fs + 300
        tr_dc = clean_df.iloc[max(0, fs - 2200) : fs]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr_dc["HomeTeam"].values, tr_dc["AwayTeam"].values,
            tr_dc["FT_HomeScore"].values, tr_dc["FT_AwayScore"].values, tr_dc["Date_Clean"],
        )
        for j, idx in enumerate(range(fs, fe)):
            r = clean_df.iloc[idx]
            lh, la = dc.predict_rates(str(r["HomeTeam"]), str(r["AwayTeam"]))
            mat = build_dixon_coles_matrix(lh, la, rho=float(dc.rho_), max_goals=9)
            h1, _, h2, _, _ = extract_1x2_from_matrix(mat)
            o1, ox, o2 = pd.to_numeric(r["FT_HomeOdds"], errors="coerce"), pd.to_numeric(r["FT_DrawOdds"], errors="coerce"), pd.to_numeric(r["FT_AwayOdds"], errors="coerce")
            if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
                m1, _, m2 = devig_power_odds([o1, ox, o2])
                if (h1 > h2 and m2 > m1 and abs(m1 - m2) >= 0.08) or (h2 > h1 and m1 > m2 and abs(m1 - m2) >= 0.08):
                    fav_flipped[k * 300 + j] = True

    preds = np.load(DATA_DIR / "val900_tournament_preds.npz")
    tot_cal = {k[5:]: oof_temp_calibrate(preds[k], y_ov) for k in preds.files if k.startswith("tot__")}
    bt_cal = {k[4:]: oof_temp_calibrate(preds[k], y_bt) for k in preds.files if k.startswith("bt__")}

    # =========================================================================
    # 1. ORTHOGONAL TOTALS PANELS (K=5 & K=4)
    # =========================================================================
    tot_panels = {
        "K5_Tot_A (SVM+ENet+LGBPois+XGBPois+ET)": [
            "SVM-X75", "ENet-X57-hl3.5", "LGBPois-X75-hl3.5", "XGBPois-X57-hl3.5", "ET-X99-hl3.5"
        ],
        "K5_Tot_B (SVM99+ENet75_1.2+LGBPois99+XGBPois99+ET75)": [
            "SVM-X99", "ENet-X75-hl1.2", "LGBPois-X99-hl3.5", "XGBPois-X99-hl3.5", "ET-X75-hl3.5"
        ],
        "K5_Tot_C (SVM75+ENet75_1.2+LGBPois75+XGBPois57+ET99)": [
            "SVM-X75", "ENet-X75-hl1.2", "LGBPois-X75-hl3.5", "XGBPois-X57-hl3.5", "ET-X99-hl3.5"
        ],
        "K4_Tot_D (SVM75+ENet57+LGBPois75+ET99)": [
            "SVM-X75", "ENet-X57-hl3.5", "LGBPois-X75-hl3.5", "ET-X99-hl3.5"
        ],
        "K4_Tot_E (SVM75+ENet75_1.2+LGBPois99+XGBPois57)": [
            "SVM-X75", "ENet-X75-hl1.2", "LGBPois-X99-hl3.5", "XGBPois-X57-hl3.5"
        ],
    }

    print("=== TOTALS ORTHOGONAL CONSENSUS SWEEP (900-VAL) ===")
    best_tot = []
    for pname, mlist in tot_panels.items():
        cals = [tot_cal[m] for m in mlist]
        k = len(mlist)
        for min_ag in ([3, 4] if k == 5 else [3, 4]):
            for ev_min in (1.02, 1.03, 1.04, 1.05):
                for ev_max in (None, 1.15, 1.20, 1.25):
                    for min_p in (0.45, 0.50, 0.52):
                        for max_odds in (None, 2.20, 2.40):
                            r = score_consensus_panel(cals, y_ov, ou_o, ou_u, min_ag, ev_min, ev_max, min_p, 1.50, max_odds)
                            if r["bets"] >= 60 and r["pos_folds"] == 3:
                                best_tot.append((r["pnl"], r["roi"], r["calmar"], pname, min_ag, ev_min, ev_max, min_p, max_odds, r))

    best_tot.sort(key=lambda x: (-x[0], -x[2]))
    print("Top 12 Totals by PnL (3/3 positive folds, >=60 bets):")
    for row in best_tot[:12]:
        _, _, _, pn, ma, emin, emax, mp, mo, r = row
        print(f"  {pn[:24]:24s} | {ma}/{len(tot_panels[pn])} EV[{emin},{emax}] p>={mp} o<={mo} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['max_dd']:4.2f} Cal={r['calmar']:4.2f} F={r['fold_pnls']} | Ov:{r['yes_stats']} Un:{r['no_stats']}")

    best_tot_roi = sorted([x for x in best_tot if x[9]["bets"] >= 100], key=lambda x: (-x[2], -x[1]))
    print("\nTop 8 Totals by Calmar (>=100 bets, 3/3 folds):")
    for row in best_tot_roi[:8]:
        _, _, _, pn, ma, emin, emax, mp, mo, r = row
        print(f"  {pn[:24]:24s} | {ma}/{len(tot_panels[pn])} EV[{emin},{emax}] p>={mp} o<={mo} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['max_dd']:4.2f} Cal={r['calmar']:4.2f} F={r['fold_pnls']}")

    # =========================================================================
    # 2. ORTHOGONAL BTTS PANELS (K=5 & K=4)
    # =========================================================================
    bt_panels = {
        "K5_BT_A (CatBin47+XGBFact57+ETFact99+ENet57_1.2+SVM57)": [
            "CatBin-X47-hl2.0", "XGBFact-X57-hl2.0", "ETFact-X99-hl3.5", "ENet-X57-hl1.2", "SVM-X57"
        ],
        "K5_BT_B (CatBin47+XGBFact57+ETFact75+ENet57_3.5+SVM99)": [
            "CatBin-X47-hl2.0", "XGBFact-X57-hl2.0", "ETFact-X75-hl3.5", "ENet-X57-hl3.5", "SVM-X99"
        ],
        "K5_BT_C (CatBin47+XGBFact57+ETFact57+ENet57_1.2+LGBPois57)": [
            "CatBin-X47-hl2.0", "XGBFact-X57-hl2.0", "ETFact-X57-hl3.5", "ENet-X57-hl1.2", "LGBPois-X57-hl3.5"
        ],
        "K4_BT_D (CatBin47+XGBFact57+ETFact99+ENet57_1.2)": [
            "CatBin-X47-hl2.0", "XGBFact-X57-hl2.0", "ETFact-X99-hl3.5", "ENet-X57-hl1.2"
        ],
        "K4_BT_E (XGBFact57+ETFact99+ENet57_1.2+SVM57)": [
            "XGBFact-X57-hl2.0", "ETFact-X99-hl3.5", "ENet-X57-hl1.2", "SVM-X57"
        ],
    }

    print("\n=== BTTS ORTHOGONAL CONSENSUS SWEEP (900-VAL) ===")
    best_bt = []
    for pname, mlist in bt_panels.items():
        cals = [bt_cal[m] for m in mlist]
        k = len(mlist)
        for min_ag in ([3, 4] if k == 5 else [2, 3, 4]):
            for ev_min in (1.02, 1.03, 1.04, 1.05):
                for ev_max in (None, 1.15, 1.20, 1.25):
                    for min_p in (0.45, 0.50, 0.52):
                        for max_odds in (None, 2.20, 2.40):
                            r = score_consensus_panel(cals, y_bt, bt_y, bt_n, min_ag, ev_min, ev_max, min_p, 1.50, max_odds)
                            if r["bets"] >= 45 and r["pos_folds"] == 3:
                                best_bt.append((r["pnl"], r["roi"], r["calmar"], pname, min_ag, ev_min, ev_max, min_p, max_odds, r))

    best_bt.sort(key=lambda x: (-x[0], -x[2]))
    print("Top 12 BTTS by PnL (3/3 positive folds, >=45 bets):")
    for row in best_bt[:12]:
        _, _, _, pn, ma, emin, emax, mp, mo, r = row
        print(f"  {pn[:24]:24s} | {ma}/{len(bt_panels[pn])} EV[{emin},{emax}] p>={mp} o<={mo} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['max_dd']:4.2f} Cal={r['calmar']:4.2f} F={r['fold_pnls']} | Y:{r['yes_stats']} N:{r['no_stats']}")

    best_bt_cal = sorted([x for x in best_bt if x[9]["bets"] >= 70], key=lambda x: (-x[2], -x[1]))
    print("\nTop 8 BTTS by Calmar (>=70 bets, 3/3 folds):")
    for row in best_bt_cal[:8]:
        _, _, _, pn, ma, emin, emax, mp, mo, r = row
        print(f"  {pn[:24]:24s} | {ma}/{len(bt_panels[pn])} EV[{emin},{emax}] p>={mp} o<={mo} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['max_dd']:4.2f} Cal={r['calmar']:4.2f} F={r['fold_pnls']}")

    # =========================================================================
    # 3. DISCIPLINE GATE ABLATION ON TOP TOTALS & TOP BTTS CANDIDATES (900-VAL)
    # =========================================================================
    print("\n=== DISCIPLINE GATE ABLATION (900-VAL) ===")
    gates = {
        "None": np.zeros(900, dtype=bool),
        "MW1-4": mw14_mask,
        "FavFlipped": fav_flipped,
        "Prior<15": prior15_mask,
        "MW1-4+FavFlip": mw14_mask | fav_flipped,
        "MW1-4+Prior15": mw14_mask | prior15_mask,
        "FavFlip+Prior15": fav_flipped | prior15_mask,
        "All3": mw14_mask | fav_flipped | prior15_mask,
    }
    if best_tot:
        _, _, _, pn, ma, emin, emax, mp, mo, _ = best_tot[0]
        print(f"Totals Winner ({pn}, {ma}/{len(tot_panels[pn])}, EV[{emin},{emax}], p>={mp}, o<={mo}):")
        cals = [tot_cal[m] for m in tot_panels[pn]]
        for gname, gmask in gates.items():
            r = score_consensus_panel(cals, y_ov, ou_o, ou_u, ma, emin, emax, mp, 1.50, mo, block_mask=gmask)
            print(f"  Gate {gname:16s} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['max_dd']:4.2f} Cal={r['calmar']:4.2f} F={r['fold_pnls']}")

    if best_bt:
        _, _, _, pn, ma, emin, emax, mp, mo, _ = best_bt[0]
        print(f"\nBTTS Winner ({pn}, {ma}/{len(bt_panels[pn])}, EV[{emin},{emax}], p>={mp}, o<={mo}):")
        cals = [bt_cal[m] for m in bt_panels[pn]]
        for gname, gmask in gates.items():
            r = score_consensus_panel(cals, y_bt, bt_y, bt_n, ma, emin, emax, mp, 1.50, mo, block_mask=gmask)
            print(f"  Gate {gname:16s} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['max_dd']:4.2f} Cal={r['calmar']:4.2f} F={r['fold_pnls']}")


if __name__ == "__main__":
    main()
