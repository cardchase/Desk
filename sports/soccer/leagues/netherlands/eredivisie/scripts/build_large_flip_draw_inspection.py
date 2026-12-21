"""
sports/soccer/leagues/netherlands/eredivisie/scripts/build_large_flip_draw_inspection.py
========================================================================================
Separate Research Inspection Workbook for the Director:
  - Sheet 1 (`Latest-300 Positive PnL (+9.14u)`): The 14 Large FLIP (|1X2 - Dyn| >= 12%)
    matches in `test_slate_300.csv` where Straight Draw went 6/14 (42.9% SR, +9.14u).
  - Sheet 2 (`All 57 Large FLIPs (1200 OOS)`): Full chronological history across 900-Val
    (43b, -21.49u) + 300-Test (14b, +9.14u) = 57b, -12.35u (-21.7% ROI) with transparent
    warning banner.
========================================================================================
"""

from __future__ import annotations

import math
import sys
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
    ERE_BASE_OV25,
    fit_dc_anchor_fold,
)
from sports.soccer.leagues.netherlands.eredivisie.scripts.step3_cross_market_and_map_val900 import (
    invert_poisson_over25,
)


def main():
    clean_df, X47, _, _, _ = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    start_1200 = n - 1200
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)

    rows_all = []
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

        for j in range(300):
            idx = fs + j
            r = clean_df.iloc[idx]
            o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
            oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
            if not all(math.isfinite(v) and v > 1.01 for v in (o1, ox, o2)):
                continue
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            pov_m = devig_power_odds([oo, ou])[0] if (math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01) else ERE_BASE_OV25
            tot_mu = float(np.clip(invert_poisson_over25(pov_m), 1.60, 5.20))

            def _loss(x):
                lh_c = float(np.clip(x[0], 0.20, tot_mu - 0.20))
                la_c = tot_mu - lh_c
                mc = build_dixon_coles_matrix(lh_c, la_c, rho=rho_f, max_goals=9)
                ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
                return (ph - p1) ** 2 + (pa - p2) ** 2 + 0.5 * (pd_ - px) ** 2

            opt = minimize(_loss, [tot_mu * (p1 + 0.5 * px)], method="Nelder-Mead", options={"maxiter": 45})
            clh = float(np.clip(opt.x[0], 0.20, tot_mu - 0.20))
            cla = float(tot_mu - clh)

            is_flip = (clh >= cla) != (dlh[j] >= dla[j])
            sc = clh / max(0.01, clh + cla) * 100.0
            sd = dlh[j] / max(0.01, dlh[j] + dla[j]) * 100.0
            if is_flip and abs(sc - sd) >= 12.0:
                w_dyn = float(np.clip(0.25 * math.exp(-abs(sc - sd) / 10.0), 0.04, 0.25))
                alh = (1.0 - w_dyn) * clh + w_dyn * dlh[j]
                ala = (1.0 - w_dyn) * cla + w_dyn * dla[j]
                hg, ag = int(y_h[idx]), int(y_a[idx])
                won = (hg == ag)
                pnl = round((ox - 1.0) if won else -1.0, 2)
                rows_all.append({
                    "window": "300-Test (Latest)" if k == 3 else f"900-Val (Fold {k+1})",
                    "is_test": (k == 3),
                    "date": pd.to_datetime(r["Date_Clean"]).strftime("%Y-%m-%d"),
                    "home": str(r["HomeTeam"]), "away": str(r["AwayTeam"]),
                    "b_cur": generate_balance_bar(clh, cla),
                    "b_dyn": generate_balance_bar(dlh[j], dla[j]),
                    "b_adp": generate_balance_bar(alh, ala),
                    "diff": int(round(sc - sd)),
                    "odds_1x2": f"{o1:.2f} / {ox:.2f} / {o2:.2f}",
                    "draw_odds": round(ox, 2),
                    "mkt_draw_p": f"{px*100:.1f}%",
                    "score": f"{hg}-{ag}",
                    "res": "WIN" if won else "LOSS",
                    "pnl": pnl,
                })

    wb = Workbook()
    hdr_fill = PatternFill("solid", fgColor="1E293B")
    hdr_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    win_fill = PatternFill("solid", fgColor="DCFCE7")
    loss_fill = PatternFill("solid", fgColor="FEE2E2")
    warn_fill = PatternFill("solid", fgColor="FEF3C7")

    def populate_sheet(ws, rows, title_text, note_text):
        ws.append([title_text])
        ws.cell(1, 1).font = Font(name="Segoe UI", size=12, bold=True, color="0F172A")
        ws.append([note_text])
        ws.cell(2, 1).font = Font(name="Segoe UI", size=10, italic=True, color="92400E")
        ws.cell(2, 1).fill = warn_fill
        hdrs = [
            "#", "Window", "Date", "Home Team", "Away Team",
            "Current Bar (1X2 Odds)", "Zero-Odds Bar (Pure Dyn)", "Idea 1: Shock-Adaptive Bar",
            "1X2 vs Dyn Diff", "Closing 1 / X / 2", "Draw Odds", "Mkt Draw %",
            "Actual Score", "Result", "Match PnL (1u)", "Cumulative PnL",
        ]
        ws.append(hdrs)
        for ci in range(1, len(hdrs) + 1):
            c = ws.cell(3, ci)
            c.fill = hdr_fill; c.font = hdr_font; c.alignment = Alignment(horizontal="center", wrap_text=True)
        cum = 0.0
        wins = 0
        for idx_r, r in enumerate(rows, 1):
            cum = round(cum + r["pnl"], 2)
            if r["res"] == "WIN":
                wins += 1
            ws.append([
                idx_r, r["window"], r["date"], r["home"], r["away"],
                r["b_cur"], r["b_dyn"], r["b_adp"],
                f"{r['diff']:+d}%", r["odds_1x2"], r["draw_odds"], r["mkt_draw_p"],
                r["score"], r["res"], r["pnl"], cum,
            ])
            rn = idx_r + 3
            for ci in (6, 7, 8):
                ws.cell(rn, ci).font = Font(name="Consolas", size=9)
                ws.cell(rn, ci).alignment = Alignment(horizontal="center")
            ws.cell(rn, 14).fill = win_fill if r["res"] == "WIN" else loss_fill
            ws.cell(rn, 14).font = Font(name="Segoe UI", size=10, bold=True, color="166534" if r["res"] == "WIN" else "991B1B")
            for ci in (1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16):
                ws.cell(rn, ci).alignment = Alignment(horizontal="center")
        n_b = len(rows)
        sr = 100.0 * wins / n_b if n_b else 0.0
        roi = 100.0 * cum / n_b if n_b else 0.0
        ws.append([])
        ws.append(["TOTAL", f"{n_b} bets", "", "", "", "", "", "", "", "", "", "", f"{wins}/{n_b} wins", f"{sr:.1f}% SR", f"{cum:+.2f}u", f"{roi:+.1f}% ROI"])
        tr = ws.max_row
        for ci in range(1, len(hdrs) + 1):
            ws.cell(tr, ci).font = Font(name="Segoe UI", size=10, bold=True)
        ws.freeze_panes = "A4"
        ws.auto_filter.ref = f"A3:{get_column_letter(len(hdrs))}{n_b+3}"
        for ci, w in enumerate([6, 18, 12, 17, 17, 26, 26, 26, 14, 19, 11, 12, 13, 10, 14, 15], 1):
            ws.column_dimensions[get_column_letter(ci)].width = w
        return n_b, wins, cum, sr, roi

    ws1 = wb.active
    ws1.title = "Latest-300 Positive PnL (+9.14u)"
    test_rows = [r for r in rows_all if r["is_test"]]
    t_stats = populate_sheet(
        ws1, test_rows,
        "Netherlands Eredivisie — Large FLIP Straight Draw Inspection (Latest 300-Match Window: +9.14u / +65.3% ROI)",
        "RESEARCH INSPECTION ONLY (Latest-Window Positive PnL): 300-Test = 14b | 42.9% SR | +9.14u (+65.3% ROI). CAUTION: 900-Val was 43b | 14.0% SR | -21.49u (-50.0% ROI); 1,200 OOS = 57b | -12.35u (-21.7% ROI).",
    )

    ws2 = wb.create_sheet("All 57 Large FLIPs (1200 OOS)")
    a_stats = populate_sheet(
        ws2, rows_all,
        "Netherlands Eredivisie — Full 1,200 OOS Large FLIP Straight Draw History (900-Val + 300-Test)",
        "Full chronological history of all 57 Large FLIP (|1X2 - Dyn| >= 12%) matches across 1,200 OOS so you can compare the 900-Val drawdown (-21.49u) vs the 300-Test surge (+9.14u).",
    )

    out_path = REPORTS_DIR / "eredivisie_large_flip_draw_inspection_300.xlsx"
    wb.save(out_path)
    print(f"Saved: {out_path}")
    print(f"  Sheet 1 (Latest 300-Test): {t_stats[0]}b | {t_stats[1]} wins ({t_stats[3]:.1f}% SR) | {t_stats[2]:+.2f}u ({t_stats[4]:+.1f}% ROI)")
    print(f"  Sheet 2 (All 1,200 OOS)  : {a_stats[0]}b | {a_stats[1]} wins ({a_stats[3]:.1f}% SR) | {a_stats[2]:+.2f}u ({a_stats[4]:+.1f}% ROI)")


if __name__ == "__main__":
    main()
