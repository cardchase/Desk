"""
sports/soccer/leagues/netherlands/eredivisie/scripts/build_attack_balance_3way_comparison.py
========================================================================================
Netherlands Eredivisie — 3-Way Attack Threat Balance Bar Side-by-Side Comparison
========================================================================================
Compares three Attack Threat Balance Bar engines side-by-side on the 300-match blind
holdout (`test_slate_300.csv`):
  1. Current (1X2 Odds Anchored): λH, λA anchored to devigged closing 1X2 odds
  2. Pure Dynamics (ZERO Odds)  : 50% Time-Decayed Dixon-Coles MLE + 50% X47_Clean
                                  Poisson GBDTs (Elo/Pi/Glicko-2/EWMA/HT-SH — ZERO odds!)
  3. Hybrid (70% Odds + 30% Dyn): 0.70 * Current + 0.30 * Pure Dynamics

Outputs:
  - `reports/eredivisie_attack_balance_3way_comparison.xlsx`
    * Sheet 1 (`3-Way Balance Comparison`): All 3 bars side-by-side + Actual Score + Winner
    * Sheet 2 (`Quantitative Scorecard`)  : Side-by-side accuracy, Goal-Share MAE, xG MAE,
                                            and Disagreement Head-to-Head verdict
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
    fit_dc_anchor_fold,
)
from sports.soccer.leagues.netherlands.eredivisie.scripts.step3_cross_market_and_map_val900 import (
    invert_poisson_over25,
)


def main():
    t0 = time.time()
    clean_df, X47, _, _, _ = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    test_start = n - 300
    test_df = clean_df.iloc[test_start:].reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_te_h = y_h[test_start:]
    y_te_a = y_a[test_start:]

    # 1. Pure Historical Time-Decayed Dixon-Coles MLE (ZERO odds!)
    te_dc_lh, te_dc_la, _, _, _, final_rho = fit_dc_anchor_fold(clean_df, test_start, n, refit_step=30)

    # 2. Pure X47_Clean Poisson GBDTs (ZERO odds — strictly Elo/Pi/Glicko-2/EWMA/HT-SH dynamics!)
    ref_dt = clean_df.iloc[test_start - 1]["Date_Clean"]
    w25 = compute_time_weights(clean_df.iloc[:test_start]["Date_Clean"], ref_dt, half_life_years=2.5)
    mh_lgb = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X47[:test_start], y_h[:test_start], sample_weight=w25)
    ma_lgb = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X47[:test_start], y_a[:test_start], sample_weight=w25)
    mh_xgb = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X47[:test_start], y_h[:test_start], sample_weight=w25)
    ma_xgb = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X47[:test_start], y_a[:test_start], sample_weight=w25)

    ml_lh = 0.5 * (mh_lgb.predict(X47[test_start:]) + mh_xgb.predict(X47[test_start:]))
    ml_la = 0.5 * (ma_lgb.predict(X47[test_start:]) + ma_xgb.predict(X47[test_start:]))

    # Pure Underlying Dynamics (ZERO odds): 50% Time-Decayed Dixon-Coles MLE + 50% X47_Clean Poisson GBDT
    dyn_lh = np.clip(0.5 * te_dc_lh + 0.5 * ml_lh, 0.20, 4.50)
    dyn_la = np.clip(0.5 * te_dc_la + 0.5 * ml_la, 0.20, 4.50)

    # Read Current (1X2 Odds Anchored) Exp Goals H / A directly from the existing v2 audit workbook so it matches 100%!
    xl_v2 = pd.read_excel(REPORTS_DIR / "eredivisie_season_audit_300_matches.xlsx", sheet_name=0)
    cur_lh = pd.to_numeric(xl_v2["Exp Goals H (λH)"], errors="coerce").values.astype(float)
    cur_la = pd.to_numeric(xl_v2["Exp Goals A (λA)"], errors="coerce").values.astype(float)

    # Hybrid: 70% Current (1X2 Odds) + 30% Pure Underlying Dynamics (Zero Odds)
    hyb_lh = 0.70 * cur_lh + 0.30 * dyn_lh
    hyb_la = 0.70 * cur_la + 0.30 * dyn_la

    # Quantitative Evaluation across all 3 methods
    def eval_method(name: str, lh: np.ndarray, la: np.ndarray):
        share_h = lh / np.maximum(0.01, lh + la)
        # Actual goal share (0.50 for 0-0)
        tot_act = y_te_h + y_te_a
        act_share_h = np.where(tot_act > 0, y_te_h / np.maximum(1.0, tot_act), 0.50)
        share_mae = float(np.mean(np.abs(share_h - act_share_h)) * 100.0)
        xg_mae_h = float(np.mean(np.abs(lh - y_te_h)))
        xg_mae_a = float(np.mean(np.abs(la - y_te_a)))
        xg_mae_tot = float(np.mean(np.abs((lh + la) - tot_act)))

        # Directional accuracy (who is stronger: Home > 50% vs Away > 50%)
        pred_home_stronger = share_h >= 0.50
        # Non-draw matches: how often does the stronger bar side win?
        non_draw = (y_te_h != y_te_a)
        fav_win_nondraw = float(np.mean(
            ((pred_home_stronger) & (y_te_h > y_te_a))[non_draw] |
            ((~pred_home_stronger) & (y_te_a > y_te_h))[non_draw]
        ) * 100.0)
        # All 300 matches: how often does the stronger bar side win OR draw (Double Chance)?
        fav_win_or_draw = float(np.mean(
            ((pred_home_stronger) & (y_te_h >= y_te_a)) |
            ((~pred_home_stronger) & (y_te_a >= y_te_h))
        ) * 100.0)
        # Strong Favorite (>=60% bar share) straight win rate
        strong_mask = (share_h >= 0.60) | (share_h <= 0.40)
        strong_wins = int(np.sum(
            ((share_h >= 0.60) & (y_te_h > y_te_a)) | ((share_h <= 0.40) & (y_te_a > y_te_h))
        ))
        strong_n = int(strong_mask.sum())
        strong_sr = (100.0 * strong_wins / strong_n) if strong_n else 0.0
        # Correlation with actual goal difference
        corr_gd = float(np.corrcoef(lh - la, y_te_h - y_te_a)[0, 1])

        return {
            "Method": name,
            "xG MAE (H / A / Total)": f"{xg_mae_h:.3f} / {xg_mae_a:.3f} / {xg_mae_tot:.3f}",
            "Goal-Share MAE (%)": round(share_mae, 2),
            "GD Correlation (r)": round(corr_gd, 4),
            "Fav Win % (Non-Draw)": round(fav_win_nondraw, 1),
            "Fav Win/Draw % (All 300)": round(fav_win_or_draw, 1),
            "Strong Bar (>=60%) Win %": f"{strong_sr:.1f}% ({strong_wins}/{strong_n})",
        }

    m_cur = eval_method("1. Current (1X2 Odds Anchored)", cur_lh, cur_la)
    m_dyn = eval_method("2. Pure Dynamics (ZERO Odds)", dyn_lh, dyn_la)
    m_hyb = eval_method("3. Hybrid (70% Odds + 30% Dyn)", hyb_lh, hyb_la)

    # Disagreement Head-to-Head: Current (1X2) vs Pure Dynamics (Zero Odds)
    cur_h_dom = cur_lh >= cur_la
    dyn_h_dom = dyn_lh >= dyn_la
    disagree = (cur_h_dom != dyn_h_dom)
    n_dis = int(disagree.sum())
    cur_dis_w = int(np.sum(disagree & (((cur_h_dom) & (y_te_h > y_te_a)) | ((~cur_h_dom) & (y_te_a > y_te_h)))))
    dyn_dis_w = int(np.sum(disagree & (((dyn_h_dom) & (y_te_h > y_te_a)) | ((~dyn_h_dom) & (y_te_a > y_te_h)))))
    dis_draws = int(np.sum(disagree & (y_te_h == y_te_a)))

    print("=== 3-WAY ATTACK THREAT BALANCE BAR SCORECARD (BLIND 300-HOLDOUT) ===")
    for m in (m_cur, m_dyn, m_hyb):
        print(f"  {m['Method']:32s} | xG MAE={m['xG MAE (H / A / Total)']} | ShareMAE={m['Goal-Share MAE (%)']:5.2f}% | r={m['GD Correlation (r)']:.4f} | FavWin(NonDr)={m['Fav Win % (Non-Draw)']:4.1f}% | FavDC={m['Fav Win/Draw % (All 300)']:4.1f}% | Strong>=60%: {m['Strong Bar (>=60%) Win %']}")
    print(f"\n  ⚔️ Disagreement Head-to-Head ({n_dis}/300 matches where Current 1X2 != Pure Dynamics):")
    print(f"     Current (1X2 Odds) Won: {cur_dis_w}/{n_dis} ({100*cur_dis_w/max(1,n_dis):.1f}%) | Pure Dynamics Won: {dyn_dis_w}/{n_dis} ({100*dyn_dis_w/max(1,n_dis):.1f}%) | Draws: {dis_draws}/{n_dis} ({100*dis_draws/max(1,n_dis):.1f}%)")

    # Build Side-by-Side Excel Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "3-Way Balance Comparison"

    headers = [
        "Match #", "Date", "Home Team", "Away Team",
        "1. Current Bar (1X2 Odds)",
        "2. Zero-Odds Bar (Pure Dynamics)",
        "3. Hybrid Bar (70% Odds + 30% Dyn)",
        "1X2 vs Dyn Diff (%)",
        "Disagreement?",
        "Current λH - λA", "Pure Dyn λH - λA", "Hybrid λH - λA",
        "Actual Score", "Actual Winner",
    ]
    ws.append(headers)

    hdr_fill = PatternFill("solid", fgColor="1E293B")
    hdr_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    bar1_fill = PatternFill("solid", fgColor="EFF6FF")   # Soft blue for Current
    bar2_fill = PatternFill("solid", fgColor="FEF3C7")   # Soft amber for Zero-Odds
    bar3_fill = PatternFill("solid", fgColor="ECFDF5")   # Soft green for Hybrid
    dis_fill = PatternFill("solid", fgColor="FEE2E2")    # Soft red for Disagreement
    win_fill = PatternFill("solid", fgColor="DCFCE7")

    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(1, col_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for i in range(300):
        r = test_df.iloc[i]
        dt_str = pd.to_datetime(r["Date_Clean"]).strftime("%Y-%m-%d")
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(y_te_h[i]), int(y_te_a[i])
        act_win = ht if hg > ag else (at if ag > hg else "Draw")

        b1 = generate_balance_bar(cur_lh[i], cur_la[i])
        b2 = generate_balance_bar(dyn_lh[i], dyn_la[i])
        b3 = generate_balance_bar(hyb_lh[i], hyb_la[i])

        s1 = int(round(cur_lh[i] / max(0.01, cur_lh[i] + cur_la[i]) * 100))
        s2 = int(round(dyn_lh[i] / max(0.01, dyn_lh[i] + dyn_la[i]) * 100))
        diff_pct = s1 - s2
        is_dis = bool(disagree[i])
        dis_txt = "FLIP" if is_dis else "Agree"

        row_vals = [
            i + 1, dt_str, ht, at,
            b1, b2, b3,
            f"{diff_pct:+d}%", dis_txt,
            f"{cur_lh[i]:.2f} - {cur_la[i]:.2f}",
            f"{dyn_lh[i]:.2f} - {dyn_la[i]:.2f}",
            f"{hyb_lh[i]:.2f} - {hyb_la[i]:.2f}",
            f"{hg}-{ag}", act_win,
        ]
        ws.append(row_vals)
        rn = i + 2
        ws.cell(rn, 5).fill = bar1_fill
        ws.cell(rn, 6).fill = bar2_fill
        ws.cell(rn, 7).fill = bar3_fill
        for ci in (5, 6, 7):
            ws.cell(rn, ci).font = Font(name="Consolas", size=9)
            ws.cell(rn, ci).alignment = Alignment(horizontal="center")
        if is_dis:
            ws.cell(rn, 9).fill = dis_fill
            ws.cell(rn, 9).font = Font(name="Segoe UI", size=10, bold=True, color="991B1B")
        for ci in (1, 2, 8, 9, 10, 11, 12, 13, 14):
            ws.cell(rn, ci).alignment = Alignment(horizontal="center")

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{301}"
    widths = [9, 12, 18, 18, 28, 28, 28, 16, 14, 15, 15, 15, 13, 18]
    for ci, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(ci)].width = w

    # Sheet 2: Quantitative Scorecard
    ws2 = wb.create_sheet("Quantitative Scorecard")
    ws2.append(["Netherlands Eredivisie — 3-Way Attack Threat Balance Bar Scorecard (300-Match Blind Holdout)"])
    ws2.cell(1, 1).font = Font(name="Segoe UI", size=13, bold=True, color="0F172A")
    ws2.append([])
    sc_hdrs = list(m_cur.keys())
    ws2.append(sc_hdrs)
    for ci in range(1, len(sc_hdrs) + 1):
        c = ws2.cell(3, ci)
        c.fill = hdr_fill; c.font = hdr_font; c.alignment = Alignment(horizontal="center")
    for m in (m_cur, m_dyn, m_hyb):
        ws2.append(list(m.values()))
    ws2.append([])
    ws2.append(["Disagreement Head-to-Head (Current 1X2 Odds vs Pure Dynamics)", f"{n_dis} / 300 matches"])
    ws2.append(["Current (1X2 Odds) Side Won", f"{cur_dis_w} / {n_dis} ({100*cur_dis_w/max(1,n_dis):.1f}%)"])
    ws2.append(["Pure Dynamics (Zero Odds) Side Won", f"{dyn_dis_w} / {n_dis} ({100*dyn_dis_w/max(1,n_dis):.1f}%)"])
    ws2.append(["Match Ended in a Draw", f"{dis_draws} / {n_dis} ({100*dis_draws/max(1,n_dis):.1f}%)"])
    for ci, w in enumerate([34, 24, 18, 18, 22, 24, 24], 1):
        ws2.column_dimensions[get_column_letter(ci)].width = w

    out_path = REPORTS_DIR / "eredivisie_attack_balance_3way_comparison.xlsx"
    wb.save(out_path)
    print(f"\n  📦 Saved 3-Way Comparison Workbook to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
