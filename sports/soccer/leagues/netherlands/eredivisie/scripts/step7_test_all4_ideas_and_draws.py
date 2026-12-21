"""
sports/soccer/leagues/netherlands/eredivisie/scripts/step7_test_all4_ideas_and_draws.py
========================================================================================
Netherlands Eredivisie — Full 1,200 OOS (900-Val + 300-Test) Test of All 4 Ideas +
Direct Draw & Double-Chance Leverage inside `Small FLIP` & `Large FLIP`
========================================================================================
Tests strictly on 900-Val first, then evaluates on 300-Test & 1,200 OOS:
  - Idea 1: Shock-Adaptive Dynamic Blending (`w_dyn = 0.22 * exp(-|diff|/10)` -> ~20% on
            small gaps, decaying to ~5% on >=12% Large FLIPs!)
  - Idea 2: Market-Prior Residual ML (`logit(P_1X2) + fast_residual` on venue/momentum/
            rest/streak features — testing 1X, X2, AND straight Draw calibration & PnL!)
  - Idea 3: Small-FLIP & Large-FLIP Draw + Underdog-DC + Market-DC Leverage:
            * Straight Draw (`FT_DrawOdds`) in Small FLIP vs Large FLIP vs AGREE
            * Underdog Double Chance in Small FLIP
            * Market-Side Double Chance in Large FLIP (73.7% DC hit rate!)
            * Draw-boosted scoreline projection in Small FLIP
  - Idea 4: 2-Part Visual Signal (`Shock-Adaptive Bar` + `Market Info Shock` / `Coin-Flip
            / Draw Risk` / `Agree` Flag)

Outputs:
  - `reports/eredivisie_4ideas_flip_and_draw_audit.xlsx` (Sheet 1 side-by-side 300 matches
    + Sheet 2 full 900-Val / 300-Test / 1,200 OOS scorecard!)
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
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
from sports.soccer.engine.workbook_standardizer import generate_balance_bar
from sports.soccer.leagues.netherlands.eredivisie.scripts.eredivisie_data_and_features import (
    REPORTS_DIR,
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
    clean_df, X47, X57, X75, X99 = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    start_1200 = n - 1200
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_hw = (y_h > y_a).astype(int)
    y_dr = (y_h == y_a).astype(int)
    y_aw = (y_a > y_h).astype(int)

    # Fast-reacting orthogonal features from X99 (venue, 5g momentum, streaks, rest, Elo-Mkt shock)
    # X75 cols 57..75 (18 ere features) + X99 cols 85..99 (14 venue/CS/rest features) = 32 fast features
    X_fast = np.hstack([X75[:, 57:75], X99[:, 85:99]]).astype(np.float32)

    # Precompute devigged 1X2 across full dataset for Idea 2 (Market-Prior Residual ML)
    p1_all = np.full(n, 0.45)
    px_all = np.full(n, 0.24)
    p2_all = np.full(n, 0.31)
    has_1x2_all = np.zeros(n, dtype=bool)
    for i, r in clean_df.iterrows():
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(v) and v > 1.01 for v in (o1, ox, o2)):
            p1_all[i], px_all[i], p2_all[i] = devig_power_odds([o1, ox, o2])
            has_1x2_all[i] = True

    cur_lh, cur_la = np.zeros(1200), np.zeros(1200)
    dyn_lh, dyn_la = np.zeros(1200), np.zeros(1200)
    adp_lh, adp_la = np.zeros(1200), np.zeros(1200)  # Idea 1: Shock-Adaptive
    res_lh, res_la = np.zeros(1200), np.zeros(1200)  # Idea 2: Market-Prior Residual
    res_p1, res_px, res_p2 = np.zeros(1200), np.zeros(1200), np.zeros(1200)
    odd_1, odd_x, odd_2 = np.full(1200, np.nan), np.full(1200, np.nan), np.full(1200, np.nan)
    odd_1x, odd_x2 = np.full(1200, np.nan), np.full(1200, np.nan)
    mkt_p1, mkt_px, mkt_p2 = np.full(1200, np.nan), np.full(1200, np.nan), np.full(1200, np.nan)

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
        dlh = np.clip(0.5 * dc_lh + 0.5 * 0.5 * (mh_l.predict(X47[fs:fe]) + mh_x.predict(X47[fs:fe])), 0.20, 4.50)
        dla = np.clip(0.5 * dc_la + 0.5 * 0.5 * (ma_l.predict(X47[fs:fe]) + ma_x.predict(X47[fs:fe])), 0.20, 4.50)

        # Idea 2: Market-Prior Residual ML (heavily regularized logistic on [logit(p_mkt), X_fast])
        tr_ok = has_1x2_all[:fs]
        X_tr_res = np.hstack([
            logit(np.clip(p1_all[:fs][tr_ok], 0.02, 0.98))[:, None],
            logit(np.clip(px_all[:fs][tr_ok], 0.02, 0.98))[:, None],
            logit(np.clip(p2_all[:fs][tr_ok], 0.02, 0.98))[:, None],
            X_fast[:fs][tr_ok],
        ])
        X_te_res = np.hstack([
            logit(np.clip(p1_all[fs:fe], 0.02, 0.98))[:, None],
            logit(np.clip(px_all[fs:fe], 0.02, 0.98))[:, None],
            logit(np.clip(p2_all[fs:fe], 0.02, 0.98))[:, None],
            X_fast[fs:fe],
        ])
        w_tr = w25[tr_ok]
        m_r1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.015, max_iter=400)).fit(X_tr_res, y_hw[:fs][tr_ok], logisticregression__sample_weight=w_tr)
        m_rx = make_pipeline(StandardScaler(), LogisticRegression(C=0.015, max_iter=400)).fit(X_tr_res, y_dr[:fs][tr_ok], logisticregression__sample_weight=w_tr)
        m_r2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.015, max_iter=400)).fit(X_tr_res, y_aw[:fs][tr_ok], logisticregression__sample_weight=w_tr)

        pr1 = m_r1.predict_proba(X_te_res)[:, 1]
        prx = m_rx.predict_proba(X_te_res)[:, 1]
        pr2 = m_r2.predict_proba(X_te_res)[:, 1]
        # Shrink 50% toward market prior so we never overfit residuals, then normalize
        pr1 = 0.5 * p1_all[fs:fe] + 0.5 * pr1
        prx = 0.5 * px_all[fs:fe] + 0.5 * prx
        pr2 = 0.5 * p2_all[fs:fe] + 0.5 * pr2
        s_pr = np.maximum(1e-6, pr1 + prx + pr2)
        pr1 /= s_pr; prx /= s_pr; pr2 /= s_pr

        for j in range(300):
            ii = k * 300 + j
            r = clean_df.iloc[fs + j]
            dyn_lh[ii], dyn_la[ii] = dlh[j], dla[j]
            res_p1[ii], res_px[ii], res_p2[ii] = pr1[j], prx[j], pr2[j]

            o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
            oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
            odd_1[ii], odd_x[ii], odd_2[ii] = o1, ox, o2
            d1x, dx2 = safe_float(r.get("DC_FT_1X")), safe_float(r.get("DC_FT_X2"))
            if not math.isfinite(d1x) and math.isfinite(o1) and math.isfinite(ox): d1x, _, _ = calculate_dutch_1x2(o1, ox)
            if not math.isfinite(dx2) and math.isfinite(o2) and math.isfinite(ox): dx2, _, _ = calculate_dutch_1x2(o2, ox)
            odd_1x[ii], odd_x2[ii] = d1x, dx2

            pov_m = devig_power_odds([oo, ou])[0] if (math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01) else ERE_BASE_OV25
            tot_mu = float(np.clip(invert_poisson_over25(pov_m), 1.60, 5.20))

            if all(math.isfinite(v) and v > 1.01 for v in (o1, ox, o2)):
                p1, px, p2 = devig_power_odds([o1, ox, o2])
                mkt_p1[ii], mkt_px[ii], mkt_p2[ii] = p1, px, p2
                def _loss(x):
                    lh_c = float(np.clip(x[0], 0.20, tot_mu - 0.20)); la_c = tot_mu - lh_c
                    mc = build_dixon_coles_matrix(lh_c, la_c, rho=rho_f, max_goals=9)
                    ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
                    return (ph - p1) ** 2 + (pa - p2) ** 2 + 0.5 * (pd_ - px) ** 2
                opt = minimize(_loss, [tot_mu * (p1 + 0.5 * px)], method="Nelder-Mead", options={"maxiter": 45})
                cur_lh[ii] = float(np.clip(opt.x[0], 0.20, tot_mu - 0.20))
                cur_la[ii] = float(tot_mu - cur_lh[ii])
            else:
                cur_lh[ii], cur_la[ii] = dlh[j], dla[j]

            # Idea 1: Shock-Adaptive weight w_dyn = 0.25 * exp(-|share_cur - share_dyn| / 10.0)
            sc = cur_lh[ii] / max(0.01, cur_lh[ii] + cur_la[ii]) * 100.0
            sd = dyn_lh[ii] / max(0.01, dyn_lh[ii] + dyn_la[ii]) * 100.0
            w_dyn = float(np.clip(0.25 * math.exp(-abs(sc - sd) / 10.0), 0.04, 0.25))
            adp_lh[ii] = (1.0 - w_dyn) * cur_lh[ii] + w_dyn * dyn_lh[ii]
            adp_la[ii] = (1.0 - w_dyn) * cur_la[ii] + w_dyn * dyn_la[ii]

            # Idea 2: Residual-anchored λH, λA
            sh_res = float(np.clip(res_p1[ii] + 0.5 * res_px[ii], 0.15, 0.85))
            res_lh[ii] = tot_mu * sh_res
            res_la[ii] = tot_mu * (1.0 - sh_res)

    yh = y_h[start_1200:]
    ya = y_a[start_1200:]
    ydr = (yh == ya).astype(int)
    s_cur = cur_lh / np.maximum(0.01, cur_lh + cur_la) * 100.0
    s_dyn = dyn_lh / np.maximum(0.01, dyn_lh + dyn_la) * 100.0
    abs_diff = np.abs(s_cur - s_dyn)
    is_flip = (cur_lh >= cur_la) != (dyn_lh >= dyn_la)
    small_flip = is_flip & (abs_diff < 12.0)
    large_flip = is_flip & (abs_diff >= 12.0)
    agree = ~is_flip

    # =========================================================================
    # SCORECARD 1: ATTACK BAR ACCURACY (ALL 4 MODELS ACROSS 900-VAL, 300-TEST, 1200 OOS)
    # =========================================================================
    print("=== 1. ATTACK BALANCE BAR ACCURACY: CURRENT vs IDEA 1 (SHOCK-ADAPTIVE) vs IDEA 2 (RESIDUAL) ===")
    sc_bar_rows = []
    for sl_name, sl in [("900-Val", slice(0, 900)), ("300-Test", slice(900, 1200)), ("1,200 OOS", slice(0, 1200))]:
        print(f"\n--- {sl_name} ---")
        for mname, lh, la in [
            ("Current (1X2 Odds)", cur_lh[sl], cur_la[sl]),
            ("Pure Dyn (Zero Odds)", dyn_lh[sl], dyn_la[sl]),
            ("Idea 1: Shock-Adaptive", adp_lh[sl], adp_la[sl]),
            ("Idea 2: Mkt-Prior Residual", res_lh[sl], res_la[sl]),
        ]:
            sh = lh / np.maximum(0.01, lh + la)
            yh_s, ya_s = yh[sl], ya[sl]
            nd = (yh_s != ya_s)
            fw = 100.0 * np.mean(((sh >= 0.50) & (yh_s > ya_s))[nd] | ((sh < 0.50) & (ya_s > yh_s))[nd])
            fdc = 100.0 * np.mean(((sh >= 0.50) & (yh_s >= ya_s)) | ((sh < 0.50) & (ya_s >= yh_s)))
            tot_a = yh_s + ya_s
            act_sh = np.where(tot_a > 0, yh_s / np.maximum(1.0, tot_a), 0.50)
            smae = float(np.mean(np.abs(sh - act_sh)) * 100.0)
            r_gd = float(np.corrcoef(lh - la, yh_s - ya_s)[0, 1])
            print(f"  {mname:26s} | ShareMAE={smae:5.2f}% | r={r_gd:.4f} | FavWin(NonDr)={fw:5.1f}% | FavDC={fdc:5.1f}%")
            sc_bar_rows.append([sl_name, mname, round(smae, 2), round(r_gd, 4), round(fw, 1), round(fdc, 1)])

    # =========================================================================
    # SCORECARD 2: IDEA 2 (RESIDUAL) DRAW & 1X2 BRIER CALIBRATION
    # =========================================================================
    print("\n=== 2. IDEA 2 (MARKET-PRIOR RESIDUAL) CALIBRATION vs CLOSING MARKET ===")
    for sl_name, sl in [("900-Val", slice(0, 900)), ("300-Test", slice(900, 1200)), ("1,200 OOS", slice(0, 1200))]:
        mk = np.isfinite(mkt_px[sl])
        bd_m = brier_score_loss(ydr[sl][mk], res_px[sl][mk])
        bd_k = brier_score_loss(ydr[sl][mk], mkt_px[sl][mk])
        b1_m = brier_score_loss((yh[sl] > ya[sl]).astype(int)[mk], res_p1[sl][mk])
        b1_k = brier_score_loss((yh[sl] > ya[sl]).astype(int)[mk], mkt_p1[sl][mk])
        print(f"  {sl_name:10s} | Draw Brier: Res={bd_m:.5f} vs Mkt={bd_k:.5f} ({(bd_m-bd_k)*10000:+.1f} bps) | Home Brier: Res={b1_m:.5f} vs Mkt={b1_k:.5f} ({(b1_m-b1_k)*10000:+.1f} bps)")

    # =========================================================================
    # SCORECARD 3: IDEA 3 — LEVERAGING DRAWS & DC IN SMALL FLIP vs LARGE FLIP!
    # =========================================================================
    print("\n=== 3. IDEA 3: STRAIGHT DRAW & DOUBLE CHANCE PROFITABILITY BY FLIP REGIME (FLAT 1.0u) ===")
    sc_pnl_rows = []
    def eval_strat(title: str, mask: np.ndarray, bet_type: str):
        out_str = []
        row_data = [title]
        for sl_name, sl in [("900-Val", slice(0, 900)), ("300-Test", slice(900, 1200)), ("1,200 OOS", slice(0, 1200))]:
            bets = wins = 0; pnl = peak = dd = 0.0
            for idx in range(sl.start, sl.stop):
                if not mask[idx]: continue
                if bet_type == "DRAW":
                    ox_i = odd_x[idx]
                    if not (math.isfinite(ox_i) and ox_i >= 1.50): continue
                    bets += 1; w = int(ydr[idx] == 1); wins += w; pnl += (ox_i - 1.0) if w else -1.0
                elif bet_type == "DOG_DC":
                    # Underdog = Dyn side (opposite of 1X2 side)
                    is_h_dog = (cur_lh[idx] < cur_la[idx])
                    o_dc = odd_1x[idx] if is_h_dog else odd_x2[idx]
                    if not (math.isfinite(o_dc) and o_dc >= 1.50): continue
                    w = int(yh[idx] >= ya[idx]) if is_h_dog else int(ya[idx] >= yh[idx])
                    bets += 1; wins += w; pnl += (o_dc - 1.0) if w else -1.0
                elif bet_type == "MKT_DC":
                    # Market side = 1X2 side
                    is_h_mkt = (cur_lh[idx] >= cur_la[idx])
                    o_dc = odd_1x[idx] if is_h_mkt else odd_x2[idx]
                    if not (math.isfinite(o_dc) and o_dc >= 1.50): continue
                    w = int(yh[idx] >= ya[idx]) if is_h_mkt else int(ya[idx] >= yh[idx])
                    bets += 1; wins += w; pnl += (o_dc - 1.0) if w else -1.0
                elif bet_type == "MKT_1X2":
                    is_h_mkt = (cur_lh[idx] >= cur_la[idx])
                    o_w = odd_1[idx] if is_h_mkt else odd_2[idx]
                    if not (math.isfinite(o_w) and o_w >= 1.50): continue
                    w = int(yh[idx] > ya[idx]) if is_h_mkt else int(ya[idx] > yh[idx])
                    bets += 1; wins += w; pnl += (o_w - 1.0) if w else -1.0
                elif bet_type == "RES_DRAW":
                    ox_i = odd_x[idx]
                    if not (math.isfinite(ox_i) and ox_i >= 1.50): continue
                    if res_px[idx] * ox_i < 1.03: continue
                    bets += 1; w = int(ydr[idx] == 1); wins += w; pnl += (ox_i - 1.0) if w else -1.0
                peak = max(peak, pnl); dd = max(dd, peak - pnl)
            sr = (100 * wins / bets) if bets else 0.0
            roi = (100 * pnl / bets) if bets else 0.0
            s = f"{bets:3d}b {sr:4.1f}% {pnl:+6.2f}u ({roi:+5.1f}%)"
            out_str.append(f"{sl_name}: {s}")
            row_data.append(s)
        print(f"  {title:34s} | " + " | ".join(out_str))
        sc_pnl_rows.append(row_data)

    eval_strat("Straight DRAW — Small FLIP", small_flip, "DRAW")
    eval_strat("Straight DRAW — Large FLIP", large_flip, "DRAW")
    eval_strat("Straight DRAW — ALL FLIPs", is_flip, "DRAW")
    eval_strat("Straight DRAW — AGREE", agree, "DRAW")
    eval_strat("Residual DRAW (EV>=1.03) — All", np.ones(1200, dtype=bool), "RES_DRAW")
    eval_strat("Residual DRAW (EV>=1.03) — FLIP", is_flip, "RES_DRAW")
    eval_strat("Underdog DC (Dyn) — Small FLIP", small_flip, "DOG_DC")
    eval_strat("Underdog DC (Dyn) — Large FLIP", large_flip, "DOG_DC")
    eval_strat("Market-Side DC — Large FLIP", large_flip, "MKT_DC")
    eval_strat("Market-Side 1X2 — Large FLIP", large_flip, "MKT_1X2")
    eval_strat("Market-Side 1X2 — Small FLIP", small_flip, "MKT_1X2")

    # =========================================================================
    # BUILD EXCEL COMPARISON WORKBOOK (300-MATCH BLIND HOLDOUT + FULL SCORECARD)
    # =========================================================================
    wb = Workbook()
    ws = wb.active
    ws.title = "4-Ideas & FLIP-Draw Comparison"
    headers = [
        "Match #", "Date", "Home Team", "Away Team",
        "Current Bar (1X2 Odds)",
        "Idea 1: Shock-Adaptive Bar",
        "Idea 2: Mkt-Prior Residual Bar",
        "1X2 vs Dyn Diff (%)",
        "Idea 4: Regime / Info-Shock Flag",
        "Mkt Draw %", "Res Draw %", "FT Draw Odds",
        "Small-FLIP Draw PnL", "Large-FLIP Mkt 1X2 PnL",
        "Actual Score", "Actual Result",
    ]
    ws.append(headers)
    hdr_fill = PatternFill("solid", fgColor="1E293B")
    hdr_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    for ci in range(1, len(headers) + 1):
        c = ws.cell(1, ci); c.fill = hdr_fill; c.font = hdr_font; c.alignment = Alignment(horizontal="center", wrap_text=True)

    f_cur = PatternFill("solid", fgColor="EFF6FF")
    f_i1 = PatternFill("solid", fgColor="ECFDF5")
    f_i2 = PatternFill("solid", fgColor="F5F3FF")
    f_sf = PatternFill("solid", fgColor="FEF3C7")
    f_lf = PatternFill("solid", fgColor="FEE2E2")
    f_win = PatternFill("solid", fgColor="DCFCE7")

    for j in range(300):
        ii = 900 + j
        r = clean_df.iloc[start_1200 + ii]
        dt_str = pd.to_datetime(r["Date_Clean"]).strftime("%Y-%m-%d")
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(yh[ii]), int(ya[ii])
        res_lbl = "Home" if hg > ag else ("Away" if ag > hg else "DRAW")

        b_cur = generate_balance_bar(cur_lh[ii], cur_la[ii])
        b_i1 = generate_balance_bar(adp_lh[ii], adp_la[ii])
        b_i2 = generate_balance_bar(res_lh[ii], res_la[ii])
        diff_i = int(round(s_cur[ii] - s_dyn[ii]))
        flag = "Market Info Shock (Large FLIP)" if large_flip[ii] else ("Coin-Flip / Draw Risk (Small FLIP)" if small_flip[ii] else "Agree")

        ox_i = odd_x[ii]
        sf_pnl = None
        if small_flip[ii] and math.isfinite(ox_i) and ox_i >= 1.50:
            sf_pnl = round((ox_i - 1.0) if hg == ag else -1.0, 2)
        lf_pnl = None
        if large_flip[ii]:
            is_hm = (cur_lh[ii] >= cur_la[ii])
            ow = odd_1[ii] if is_hm else odd_2[ii]
            if math.isfinite(ow) and ow >= 1.50:
                w = (hg > ag) if is_hm else (ag > hg)
                lf_pnl = round((ow - 1.0) if w else -1.0, 2)

        ws.append([
            j + 1, dt_str, ht, at,
            b_cur, b_i1, b_i2,
            f"{diff_i:+d}%", flag,
            f"{mkt_px[ii]*100:.1f}%" if math.isfinite(mkt_px[ii]) else "N/A",
            f"{res_px[ii]*100:.1f}%",
            round(ox_i, 2) if math.isfinite(ox_i) else None,
            sf_pnl, lf_pnl,
            f"{hg}-{ag}", res_lbl,
        ])
        rn = j + 2
        ws.cell(rn, 5).fill = f_cur; ws.cell(rn, 6).fill = f_i1; ws.cell(rn, 7).fill = f_i2
        for ci in (5, 6, 7):
            ws.cell(rn, ci).font = Font(name="Consolas", size=9); ws.cell(rn, ci).alignment = Alignment(horizontal="center")
        if large_flip[ii]:
            ws.cell(rn, 9).fill = f_lf; ws.cell(rn, 9).font = Font(name="Segoe UI", size=9, bold=True, color="991B1B")
        elif small_flip[ii]:
            ws.cell(rn, 9).fill = f_sf; ws.cell(rn, 9).font = Font(name="Segoe UI", size=9, bold=True, color="92400E")
        if res_lbl == "DRAW":
            ws.cell(rn, 16).fill = f_sf; ws.cell(rn, 16).font = Font(name="Segoe UI", size=10, bold=True)
        for ci in (1, 2, 8, 10, 11, 12, 13, 14, 15, 16):
            ws.cell(rn, ci).alignment = Alignment(horizontal="center")

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}301"
    for ci, w in enumerate([9, 12, 17, 17, 27, 27, 27, 15, 32, 12, 12, 13, 18, 20, 13, 13], 1):
        ws.column_dimensions[get_column_letter(ci)].width = w

    # Sheet 2: Full Quantitative Scorecard
    ws2 = wb.create_sheet("Scorecard (900-Val & 300-Test)")
    ws2.append(["1. Attack Balance Bar Accuracy Across 900-Val, 300-Test, & 1,200 OOS"])
    ws2.cell(1, 1).font = Font(name="Segoe UI", size=12, bold=True)
    ws2.append(["Window", "Model", "Goal-Share MAE (%)", "GD Corr (r)", "Fav Win % (Non-Draw)", "Fav Win/Draw % (All)"])
    for ci in range(1, 7): ws2.cell(2, ci).fill = hdr_fill; ws2.cell(2, ci).font = hdr_font
    for r in sc_bar_rows: ws2.append(r)

    ws2.append([])
    r_st = ws2.max_row + 1
    ws2.append(["2. Straight Draw, Double Chance & 1X2 Profitability by FLIP Regime (Flat 1.0u, Odds >= 1.50)"])
    ws2.cell(r_st, 1).font = Font(name="Segoe UI", size=12, bold=True)
    ws2.append(["Strategy / Regime", "900-Val", "300-Test", "1,200 OOS Combined"])
    for ci in range(1, 5): ws2.cell(r_st + 1, ci).fill = hdr_fill; ws2.cell(r_st + 1, ci).font = hdr_font
    for r in sc_pnl_rows: ws2.append(r)
    for ci, w in enumerate([36, 32, 32, 32, 22, 22], 1):
        ws2.column_dimensions[get_column_letter(ci)].width = w

    out_path = REPORTS_DIR / "eredivisie_4ideas_flip_and_draw_audit.xlsx"
    wb.save(out_path)
    print(f"\n  📦 Saved 4-Ideas & FLIP-Draw Audit Workbook to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
