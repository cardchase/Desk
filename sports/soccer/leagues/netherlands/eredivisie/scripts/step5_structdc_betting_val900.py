"""
sports/soccer/leagues/netherlands/eredivisie/scripts/step5_structdc_betting_val900.py
========================================================================================
Netherlands Eredivisie — Strictly 900-Val Test of Law 11 Cross-Market Structural DC
Betting Engine (Replacing flat std=0.02 SVM/ENet models that blindly bet low-tempo traps!)
========================================================================================
Tests strictly on 900-Val (`[5466:6366]`, ZERO Test-300 touch!):
  - Totals: StructDC(1X2+BTTS, rho=+0.04) [ZERO OU2.5 odds!] + High-Std Poisson/ML models
    (both pure blend betting AND consensus voting)
  - BTTS  : StructDC(1X2+OU2.5, rho=-0.16) [ZERO BTTS odds!] + High-Std Factorized/ML models
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import apply_temperature_scaler, fit_temperature_scaler
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.netherlands.eredivisie.scripts.eredivisie_data_and_features import (
    DATA_DIR,
    build_or_load_eredivisie_features,
)
from sports.soccer.leagues.netherlands.eredivisie.scripts.step3_cross_market_and_map_val900 import (
    solve_ere_structural_btts,
    solve_ere_structural_totals,
)


def oof_temp(p_raw: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.zeros_like(p_raw, dtype=float)
    for k in range(3):
        s, e = k * 300, (k + 1) * 300
        tr = np.r_[0:s, e:900]
        T = float(np.clip(fit_temperature_scaler(p_raw[tr], y[tr]), 0.70, 1.45))
        out[s:e] = apply_temperature_scaler(p_raw[s:e], T)
    return out


def eval_prob_stream(p: np.ndarray, y: np.ndarray, oy: np.ndarray, on: np.ndarray, ev_min: float, ev_max: Optional[float], min_p: float, min_o: float, max_o: Optional[float]):
    bets = wins = 0
    pnl = peak = dd = 0.0
    fp = [0.0, 0.0, 0.0]
    yb = yw = nb = nw = 0
    yp = np_ = 0.0
    for i in range(len(y)):
        if not (math.isfinite(oy[i]) and math.isfinite(on[i]) and oy[i] > 1.01 and on[i] > 1.01):
            continue
        py = float(p[i]); pn = 1.0 - py
        ey = py * oy[i] if (oy[i] >= min_o and (max_o is None or oy[i] <= max_o) and py >= min_p) else 0.0
        en = pn * on[i] if (on[i] >= min_o and (max_o is None or on[i] <= max_o) and pn >= min_p) else 0.0
        side = None
        if ey >= ev_min and ey >= en and (ev_max is None or ey <= ev_max):
            side = "Y"
        elif en >= ev_min and en > ey and (ev_max is None or en <= ev_max):
            side = "N"
        if side == "Y":
            bets += 1; w = int(y[i] == 1); wins += w; pr = (oy[i] - 1.0) if w else -1.0
            pnl += pr; fp[i // 300] += pr; yb += 1; yw += w; yp += pr
        elif side == "N":
            bets += 1; w = int(y[i] == 0); wins += w; pr = (on[i] - 1.0) if w else -1.0
            pnl += pr; fp[i // 300] += pr; nb += 1; nw += w; np_ += pr
        if side is not None:
            peak = max(peak, pnl); dd = max(dd, peak - pnl)
    return {
        "bets": bets, "wins": wins, "sr": round(100 * wins / bets, 1) if bets else 0.0,
        "pnl": round(pnl, 2), "roi": round(100 * pnl / bets, 2) if bets else 0.0,
        "dd": round(dd, 2), "pos_f": sum(1 for x in fp if x > 0), "fp": [round(x, 2) for x in fp],
        "y_str": f"{yb}b/{round(100*yw/yb,1) if yb else 0}%/{yp:+.2f}u",
        "n_str": f"{nb}b/{round(100*nw/nb,1) if nb else 0}%/{np_:+.2f}u",
    }


def main():
    t0 = time.time()
    clean_df, _, _, _, _ = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    vs, ve = n - 1200, n - 300
    val_df = clean_df.iloc[vs:ve].reset_index(drop=True)

    y_h = val_df["FT_HomeScore"].values.astype(float)
    y_a = val_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)

    o25, u25 = pd.to_numeric(val_df["OU25_Over"], errors="coerce").values, pd.to_numeric(val_df["OU25_Under"], errors="coerce").values
    by, bn = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").values, pd.to_numeric(val_df["BTTS_No"], errors="coerce").values

    preds = np.load(DATA_DIR / "val900_tournament_preds.npz")
    tot_ml = np.mean([
        oof_temp(preds["tot__ENet-X57-hl3.5"], y_ov),
        oof_temp(preds["tot__LGBPois-X57-hl3.5"], y_ov),
        oof_temp(preds["tot__XGBPois-X57-hl3.5"], y_ov),
        oof_temp(preds["tot__ET-X99-hl3.5"], y_ov),
    ], axis=0)
    bt_ml = np.mean([
        oof_temp(preds["bt__CatBin-X47-hl2.0"], y_bt),
        oof_temp(preds["bt__XGBFact-X57-hl2.0"], y_bt),
        oof_temp(preds["bt__ETFact-X99-hl3.5"], y_bt),
        oof_temp(preds["bt__ETFact-X75-hl3.5"], y_bt),
    ], axis=0)

    s_tot = solve_ere_structural_totals(val_df, tot_ml, rho=0.04)
    s_bt = solve_ere_structural_btts(val_df, bt_ml, rho=-0.16)

    print(f"Std check: tot_ml={tot_ml.std():.4f}, s_tot={s_tot.std():.4f} | bt_ml={bt_ml.std():.4f}, s_bt={s_bt.std():.4f}")

    print("\n=== TOTALS: StructDC(1X2+BTTS) + High-Std ML BLENDS ON 900-VAL ===")
    for w_s in (0.0, 0.35, 0.50, 0.70, 0.85, 1.0):
        p = w_s * s_tot + (1.0 - w_s) * tot_ml
        for ev_min in (1.02, 1.03, 1.04, 1.05):
            for ev_max in (None, 1.15):
                for max_o in (2.20, 2.50, None):
                    r = eval_prob_stream(p, y_ov, o25, u25, ev_min, ev_max, 0.45, 1.50, max_o)
                    if r["bets"] >= 40 and r["pos_f"] == 3 and r["pnl"] >= 10.0:
                        print(f"  w_s={w_s:.2f} EV[{ev_min},{str(ev_max):4s}] o<={str(max_o):4s} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['dd']:4.2f} F={r['fp']} | Ov:{r['y_str']} Un:{r['n_str']}")

    print("\n=== BTTS: StructDC(1X2+OU2.5) + High-Std ML BLENDS ON 900-VAL ===")
    for w_s in (0.0, 0.35, 0.50, 0.70, 0.85, 1.0):
        p = w_s * s_bt + (1.0 - w_s) * bt_ml
        for ev_min in (1.02, 1.03, 1.04, 1.05):
            for ev_max in (None, 1.15):
                for max_o in (2.20, 2.40, None):
                    r = eval_prob_stream(p, y_bt, by, bn, ev_min, ev_max, 0.45, 1.50, max_o)
                    if r["bets"] >= 40 and r["pos_f"] == 3 and r["pnl"] >= 10.0:
                        print(f"  w_s={w_s:.2f} EV[{ev_min},{str(ev_max):4s}] o<={str(max_o):4s} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['dd']:4.2f} F={r['fp']} | Y:{r['y_str']} N:{r['n_str']}")

    print(f"\n[Done in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
