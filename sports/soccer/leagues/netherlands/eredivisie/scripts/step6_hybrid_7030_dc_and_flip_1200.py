"""
sports/soccer/leagues/netherlands/eredivisie/scripts/step6_hybrid_7030_dc_and_flip_1200.py
========================================================================================
Netherlands Eredivisie — 1,200 OOS (900-Val + 300-Test) Evaluation of:
  1. Hybrid (70% 1X2 Odds + 30% Pure Dynamics) Attack Threat Balance Bar & Double Chance
     (1X / X2) Calibration + Flat-1.0u EV Profitability (Odds >= 1.50).
  2. Deep Forensic Audit of the `FLIP` Disagreement Zone (44%–60% Hybrid Bar):
     - What actually happens in `FLIP` vs `AGREE` matches across all 1,200 OOS matches?
     - When `|1X2 - Dyn|` is SMALL (1–10%) vs LARGE (>=15%), who wins — Market or Dynamics?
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
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss, log_loss
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import safe_float
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    calculate_dutch_1x2,
    devig_power_odds,
    extract_1x2_from_matrix,
)
from sports.soccer.leagues.netherlands.eredivisie.scripts.eredivisie_data_and_features import (
    build_or_load_eredivisie_features,
    compute_time_weights,
)
from sports.soccer.leagues.netherlands.eredivisie.scripts.run_eredivisie_champion import (
    ERE_BASE_OV25,
    fit_dc_anchor_fold,
)
from sports.soccer.leagues.netherlands.eredivisie.scripts.step3_cross_market_and_map_val900 import (
    invert_poisson_over25,
)


def main():
    t0 = time.time()
    clean_df, X47, _, _, _ = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    start_1200 = n - 1200
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)

    cur_lh = np.zeros(1200)
    cur_la = np.zeros(1200)
    dyn_lh = np.zeros(1200)
    dyn_la = np.zeros(1200)
    hyb_p1x = np.zeros(1200)
    hyb_px2 = np.zeros(1200)
    mkt_p1x = np.full(1200, np.nan)
    mkt_px2 = np.full(1200, np.nan)
    odd_1x = np.full(1200, np.nan)
    odd_x2 = np.full(1200, np.nan)

    # Expanding 4 x 300 folds (Folds 0,1,2 = 900-Val; Fold 3 = 300-Test)
    for k in range(4):
        fs = start_1200 + k * 300
        fe = fs + 300
        dc_lh, dc_la, _, _, _, rho_f = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=40)

        ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
        w25 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=2.5)
        mh_l = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X47[:fs], y_h[:fs], sample_weight=w25)
        ma_l = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X47[:fs], y_a[:fs], sample_weight=w25)
        mh_x = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X47[:fs], y_h[:fs], sample_weight=w25)
        ma_x = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X47[:fs], y_a[:fs], sample_weight=w25)
        ml_lh = 0.5 * (mh_l.predict(X47[fs:fe]) + mh_x.predict(X47[fs:fe]))
        ml_la = 0.5 * (ma_l.predict(X47[fs:fe]) + ma_x.predict(X47[fs:fe]))

        dlh = np.clip(0.5 * dc_lh + 0.5 * ml_lh, 0.20, 4.50)
        dla = np.clip(0.5 * dc_la + 0.5 * ml_la, 0.20, 4.50)

        for j in range(300):
            ii = k * 300 + j
            r = clean_df.iloc[fs + j]
            dyn_lh[ii], dyn_la[ii] = dlh[j], dla[j]
            o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
            oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
            d1x, dx2 = safe_float(r.get("DC_FT_1X")), safe_float(r.get("DC_FT_X2"))
            if not math.isfinite(d1x) and math.isfinite(o1) and math.isfinite(ox):
                d1x, _, _ = calculate_dutch_1x2(o1, ox)
            if not math.isfinite(dx2) and math.isfinite(o2) and math.isfinite(ox):
                dx2, _, _ = calculate_dutch_1x2(o2, ox)
            odd_1x[ii], odd_x2[ii] = d1x, dx2

            if all(math.isfinite(v) and v > 1.01 for v in (o1, ox, o2)):
                p1, px, p2 = devig_power_odds([o1, ox, o2])
                mkt_p1x[ii], mkt_px2[ii] = p1 + px, p2 + px
                pov_m = devig_power_odds([oo, ou])[0] if (math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01) else ERE_BASE_OV25
                tot_mu = float(np.clip(invert_poisson_over25(pov_m), 1.60, 5.20))
                def _loss(x):
                    lh_c = float(np.clip(x[0], 0.20, tot_mu - 0.20)); la_c = tot_mu - lh_c
                    mc = build_dixon_coles_matrix(lh_c, la_c, rho=rho_f, max_goals=9)
                    ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
                    return (ph - p1) ** 2 + (pa - p2) ** 2 + 0.5 * (pd_ - px) ** 2
                opt = minimize(_loss, [tot_mu * (p1 + 0.5 * px)], method="Nelder-Mead", options={"maxiter": 50})
                cur_lh[ii] = float(np.clip(opt.x[0], 0.20, tot_mu - 0.20))
                cur_la[ii] = float(tot_mu - cur_lh[ii])
            else:
                cur_lh[ii], cur_la[ii] = dlh[j], dla[j]

            hlh = 0.70 * cur_lh[ii] + 0.30 * dyn_lh[ii]
            hla = 0.70 * cur_la[ii] + 0.30 * dyn_la[ii]
            mat_h = build_dixon_coles_matrix(hlh, hla, rho=rho_f, max_goals=9)
            _, _, _, v1x, vx2 = extract_1x2_from_matrix(mat_h)
            hyb_p1x[ii], hyb_px2[ii] = v1x, vx2

    hyb_lh = 0.70 * cur_lh + 0.30 * dyn_lh
    hyb_la = 0.70 * cur_la + 0.30 * dyn_la
    yh_12 = y_h[start_1200:]
    ya_12 = y_a[start_1200:]
    y_1x = (yh_12 >= ya_12).astype(int)
    y_x2 = (ya_12 >= yh_12).astype(int)

    print("=== 1. 3-WAY ATTACK BAR ACCURACY ACROSS 900-VAL, 300-TEST, & 1,200 OOS ===")
    for sl_name, sl in [("900-Val", slice(0, 900)), ("300-Test", slice(900, 1200)), ("1,200 OOS", slice(0, 1200))]:
        print(f"\n--- {sl_name} ---")
        for mname, lh, la in [("Current (1X2 Odds)", cur_lh[sl], cur_la[sl]), ("Pure Dyn (Zero Odds)", dyn_lh[sl], dyn_la[sl]), ("Hybrid (70/30)", hyb_lh[sl], hyb_la[sl])]:
            sh = lh / np.maximum(0.01, lh + la)
            yh_s, ya_s = yh_12[sl], ya_12[sl]
            nd = (yh_s != ya_s)
            fw = 100.0 * np.mean(((sh >= 0.50) & (yh_s > ya_s))[nd] | ((sh < 0.50) & (ya_s > yh_s))[nd])
            fdc = 100.0 * np.mean(((sh >= 0.50) & (yh_s >= ya_s)) | ((sh < 0.50) & (ya_s >= yh_s)))
            r_gd = float(np.corrcoef(lh - la, yh_s - ya_s)[0, 1])
            print(f"  {mname:22s} | r={r_gd:.4f} | FavWin(NonDr)={fw:5.1f}% | FavDC={fdc:5.1f}%")

    print("\n=== 2. HYBRID (70/30) DOUBLE CHANCE (1X / X2) CALIBRATION & PROFITABILITY ===")
    for sl_name, sl in [("900-Val", slice(0, 900)), ("300-Test", slice(900, 1200)), ("1,200 OOS", slice(0, 1200))]:
        mk = np.isfinite(mkt_p1x[sl]) & np.isfinite(odd_1x[sl]) & np.isfinite(odd_x2[sl])
        b1x_m = brier_score_loss(y_1x[sl][mk], hyb_p1x[sl][mk])
        b1x_k = brier_score_loss(y_1x[sl][mk], mkt_p1x[sl][mk])
        bx2_m = brier_score_loss(y_x2[sl][mk], hyb_px2[sl][mk])
        bx2_k = brier_score_loss(y_x2[sl][mk], mkt_px2[sl][mk])
        print(f"\n--- {sl_name} (n={int(mk.sum())}) ---")
        print(f"  1X Brier: Hybrid={b1x_m:.5f} vs Mkt={b1x_k:.5f} ({(b1x_m-b1x_k)*10000:+.1f} bps) | X2 Brier: Hybrid={bx2_m:.5f} vs Mkt={bx2_k:.5f} ({(bx2_m-bx2_k)*10000:+.1f} bps)")
        for ev_min in (1.02, 1.03, 1.05):
            for mode in ("All Matches", "Exclude FLIP", "Only FLIP"):
                bets = wins = 0; pnl = peak = dd = 0.0
                for idx in range(sl.start, sl.stop):
                    if not (math.isfinite(odd_1x[idx]) and math.isfinite(odd_x2[idx])): continue
                    is_fl = (cur_lh[idx] >= cur_la[idx]) != (dyn_lh[idx] >= dyn_la[idx])
                    if mode == "Exclude FLIP" and is_fl: continue
                    if mode == "Only FLIP" and not is_fl: continue
                    e1 = hyb_p1x[idx] * odd_1x[idx] if odd_1x[idx] >= 1.50 else 0.0
                    e2 = hyb_px2[idx] * odd_x2[idx] if odd_x2[idx] >= 1.50 else 0.0
                    if e1 >= ev_min and e1 >= e2:
                        bets += 1; w = int(y_1x[idx] == 1); wins += w; pnl += (odd_1x[idx] - 1.0) if w else -1.0
                    elif e2 >= ev_min and e2 > e1:
                        bets += 1; w = int(y_x2[idx] == 1); wins += w; pnl += (odd_x2[idx] - 1.0) if w else -1.0
                    peak = max(peak, pnl); dd = max(dd, peak - pnl)
                if bets > 0:
                    print(f"  EV>={ev_min:.2f} | {mode:13s} | {bets:3d}b {100*wins/bets:5.1f}%SR | {pnl:+6.2f}u ({100*pnl/bets:+5.1f}% ROI) | DD={dd:4.2f}u")

    print("\n=== 3. FLIP DISAGREEMENT ZONE FORENSIC BREAKDOWN (1,200 OOS) ===")
    dis = (cur_lh >= cur_la) != (dyn_lh >= dyn_la)
    s_cur = cur_lh / np.maximum(0.01, cur_lh + cur_la) * 100.0
    s_dyn = dyn_lh / np.maximum(0.01, dyn_lh + dyn_la) * 100.0
    abs_diff = np.abs(s_cur - s_dyn)
    for lbl, mask in [
        ("ALL FLIPs (1,200 OOS)", dis),
        ("Small FLIP (|Diff| < 12%)", dis & (abs_diff < 12)),
        ("Large FLIP (|Diff| >= 12%)", dis & (abs_diff >= 12)),
        ("AGREE Matches (1,200 OOS)", ~dis),
    ]:
        n_m = int(mask.sum())
        cw = int(np.sum(mask & (((cur_lh >= cur_la) & (yh_12 > ya_12)) | ((cur_lh < cur_la) & (ya_12 > yh_12)))))
        dw = int(np.sum(mask & (((dyn_lh >= dyn_la) & (yh_12 > ya_12)) | ((dyn_lh < dyn_la) & (ya_12 > yh_12)))))
        dr = int(np.sum(mask & (yh_12 == ya_12)))
        print(f"  {lbl:28s}: n={n_m:4d} | 1X2-Side={100*cw/max(1,n_m):4.1f}% | Dyn-Side={100*dw/max(1,n_m):4.1f}% | Draw={100*dr/max(1,n_m):4.1f}%")

    print(f"\n[Done in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
