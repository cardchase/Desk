"""
sports/soccer/engine/workbook_standardizer.py
========================================================================================
Institutional Universal Audit Workbook Standardizer (Audited & Repaired)
========================================================================================
Generates canonical 2-sheet (+ optional summary sheets) 300-match Excel workbooks
matching `sports/soccer/templates/template_league_season_audit_300_matches.xlsx`:

Fixes implemented in institutional repair:
1. ZERO FABRICATION: Never invents fake Half-Time scores when HT is missing (displays
   'N/A' and omits false emerald hit highlights).
2. ZERO IMPUTATION: Never invents fake `1.30`/`1.45` fallback DC odds when odds are missing.
3. TRUE DIXON-COLES MATRIX: Sheet 2 uses true Dixon-Coles (1997) bivariate Poisson
   (`rho` fitted via MLE, default `-0.10`) and properly harmonizes with Sheet 1 targets.
4. CLEAN API: Exposes `build_canonical_audit_workbook(...)` so clean walk-forward engines
   write directly into the standardized format without fragile legacy column-offset scraping.
========================================================================================
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule, CellIsRule

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    harmonize_scoreline_matrix,
)

# Styling Constants
NAVY_HEADER = "1B365D"
SLATE_HEADER = "1F4E79"
WHITE = "FFFFFF"
BORDER_GRAY = "D3D3D3"
CORNSILK = "FFF8DC"
EMERALD_HIT = "86EFAC"
DARK_NAVY_BLOCK = "0F172A"
SKY_BLUE_TEXT = "38BDF8"

font_header1 = Font(name="Segoe UI", size=10, bold=True, color=WHITE)
font_header2 = Font(name="Segoe UI", size=11, bold=True, color=WHITE)
font_data_regular = Font(name="Segoe UI", size=9)
font_data_bold = Font(name="Segoe UI", size=9, bold=True)
font_data_hit = Font(name="Segoe UI", size=9, bold=True, color="064E3B")

font_matrix_title = Font(name="Segoe UI", size=11, bold=True, color=SKY_BLUE_TEXT)
font_matrix_sub = Font(name="Segoe UI", size=10, bold=True)
font_matrix_hdr = Font(name="Segoe UI", size=10, bold=True)

fill_hdr1 = PatternFill(start_color=NAVY_HEADER, end_color=NAVY_HEADER, fill_type="solid")
fill_hdr2 = PatternFill(start_color=SLATE_HEADER, end_color=SLATE_HEADER, fill_type="solid")
fill_cornsilk = PatternFill(start_color=CORNSILK, end_color=CORNSILK, fill_type="solid")
fill_matrix_title = PatternFill(start_color=DARK_NAVY_BLOCK, end_color=DARK_NAVY_BLOCK, fill_type="solid")
fill_hit = PatternFill(start_color=EMERALD_HIT, end_color=EMERALD_HIT, fill_type="solid")
fill_pred_mls = PatternFill(start_color="FEF08A", end_color="FEF08A", fill_type="solid")
font_pred_mls = Font(name="Segoe UI", size=9, bold=True, color="854D0E")
fill_matrix_summary = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
font_matrix_summary = Font(name="Segoe UI", size=8, bold=True, color="1E293B")


def _fold_to_6x6(mat_full: np.ndarray) -> np.ndarray:
    """Folds tail goals >= 5 cleanly into index 5 ('5+') so the 6x6 matrix sums to exact 100.0%."""
    m6 = np.zeros((6, 6), dtype=float)
    m6[:5, :5] = mat_full[:5, :5]
    m6[5, :5] = mat_full[5:, :5].sum(axis=0)
    m6[:5, 5] = mat_full[:5, 5:].sum(axis=1)
    m6[5, 5] = mat_full[5:, 5:].sum()
    s = m6.sum()
    return m6 / s if s > 0 else m6

fill_win = PatternFill(start_color="D4EDDA", end_color="D4EDDA", fill_type="solid")
fill_loss = PatternFill(start_color="F8D7DA", end_color="F8D7DA", fill_type="solid")
fill_pass = PatternFill(start_color="E9ECEF", end_color="E9ECEF", fill_type="solid")

font_win = Font(name="Segoe UI", size=9, bold=True, color="155724")
font_loss = Font(name="Segoe UI", size=9, bold=True, color="721C24")
font_pass = Font(name="Segoe UI", size=9, color="6C757D")

thin_border = Border(
    left=Side(style='thin', color=BORDER_GRAY),
    right=Side(style='thin', color=BORDER_GRAY),
    top=Side(style='thin', color=BORDER_GRAY),
    bottom=Side(style='thin', color=BORDER_GRAY)
)

align_center = Alignment(horizontal="center", vertical="center")
align_left = Alignment(horizontal="left", vertical="center")

SHEET1_HEADERS = [
    "Match #", "Date", "Home Team", "Away Team", "Exp xG H (λH)", "Exp xG A (λA)",
    "Attack Threat Balance Bar", "Most Likely Score", "Actual Score",
    "Over 2.5 Prob %", "Under 2.5 Prob %", "BTTS Yes Prob %",
    "P(DC 1X)", "P(DC X2)", "Odds 1X", "Odds X2",
    "Option A Bet", "Option B Bet", "Option C Bet",
    "Option A Result", "Option B Result", "Option C Result",
    "Option A PnL", "Option B PnL", "Option C PnL", "Cumulative PnL"
]

PLAIN_ENGLISH_HEADERS = [
    "Match #", "Date", "Home Team", "Away Team", "Exp Goals H (λH)", "Exp Goals A (λA)",
    "Attack Threat Balance Bar", "Most Likely Score", "Actual Score",
    "Over 2.5 Prob %", "Under 2.5 Prob %", "BTTS Yes Prob %",
    "P(DC 1X)", "P(DC X2)", "Odds 1X", "Odds X2",
    "Totals Bet (O/U 2.5)", "BTTS Bet (Yes/No)", "Double Chance Bet",
    "Totals Result", "BTTS Result", "DC Result",
    "Totals PnL", "BTTS PnL", "DC PnL", "Running Total PnL"
]

_RES_NORM = {"WIN": "WON", "WON": "WON", "LOSS": "LOST", "LOST": "LOST", "PASS": "PASS", "PENDING": "PENDING"}

SHEET1_WIDTHS = {
    1: 8.5, 2: 11.5, 3: 18.0, 4: 18.0, 5: 14.0, 6: 14.0, 7: 26.0, 8: 16.5, 9: 13.0,
    10: 16.0, 11: 16.5, 12: 16.0, 13: 11.0, 14: 11.0, 15: 10.0, 16: 10.0,
    17: 18.0, 18: 18.0, 19: 18.0, 20: 14.0, 21: 14.0, 22: 14.0,
    23: 14.0, 24: 14.0, 25: 14.0, 26: 16.0
}


def generate_balance_bar(xg_h: float, xg_a: float) -> str:
    tot = max(0.01, float(xg_h) + float(xg_a))
    h_pct = int(round(float(xg_h) / tot * 100))
    a_pct = 100 - h_pct
    blocks_h = max(0, min(10, int(round(h_pct / 10))))
    blocks_a = 10 - blocks_h
    return f"◄ {h_pct}% [{'█' * blocks_h}|{'░' * blocks_a}] {a_pct}% ►"


def build_canonical_audit_workbook(
    records: list[dict],
    output_path: Path,
    league_display: str,
    summary_rows: list[list] | None = None,
    calibration_rows: list[list] | None = None,
    dixon_coles_rho: float = -0.08,
    dispersion: float = 0.0,
    sheet1_headers: list[str] | None = None,
    subtitle: str | None = None,
    consensus_rows: list[list] | None = None,
    walkforward_rows: list[list] | None = None,
    eyeball_rows: list[list] | None = None,
    include_btts_no: bool = False,
    include_market_shock: bool = False,
    include_adventurous_thriller: bool = True,
) -> float:
    """
    Builds a 100% compliant canonical audit workbook directly from structured match records.
    Every record dict must contain:
      date, home, away, xg_h, xg_a, ft_h, ft_a, ht_h (or None), ht_a (or None),
      p_over25, p_under25, p_btts, p_1x, p_x2, odd_1x (or None), odd_x2 (or None),
      opt_a_bet, opt_a_res, opt_a_pnl,
      opt_b_bet, opt_b_res, opt_b_pnl,
      opt_c_bet, opt_c_res, opt_c_pnl
    Optional: active_match_pnl, include_btts_no=True, include_market_shock=True (`market_shock` 0-10).
    """
    wb = openpyxl.Workbook()

    # Sheet 1: Scoreline Matrix & Totals
    ws1 = wb.active
    ws1.title = "Scoreline Matrix & Totals"

    base_h = list(sheet1_headers) if (sheet1_headers and len(sheet1_headers) == 26) else list(SHEET1_HEADERS)
    if include_market_shock:
        active_headers = (
            base_h[:7]
            + ["Shock Alert", "Winner Shock (0-10)"]
            + base_h[7:9]
            + ["Tempo Shock (-10..+10)"]
            + base_h[9:11]
            + ["BTTS Shock (-10..+10)"]
            + [base_h[11]]
            + (["BTTS No Prob %"] if include_btts_no else [])
            + base_h[12:]
        )
    else:
        active_headers = (
            base_h[:12] + (["BTTS No Prob %"] if include_btts_no else []) + base_h[12:]
        )

    if include_adventurous_thriller:
        active_headers = active_headers + ["Adventurous Thriller (4+ Goals)"]

    hdr1_cutoff = 12 + (1 if include_btts_no else 0) + (4 if include_market_shock else 0)
    for col_idx, h_text in enumerate(active_headers, 1):
        cell = ws1.cell(1, col_idx, h_text)
        cell.alignment = align_center
        cell.border = thin_border
        if col_idx <= hdr1_cutoff:
            cell.fill = fill_hdr1
            cell.font = font_header1
        else:
            cell.fill = fill_hdr2
            cell.font = font_header2
        ws1.column_dimensions[get_column_letter(col_idx)].width = 15.0
    ws1.row_dimensions[1].height = 28.0

    # Sheet 2: Dixon Coles Matrix (12 rows per match)
    ws2 = wb.create_sheet(title="Dixon Coles Matrix")
    ws2.column_dimensions['A'].width = 16.0
    for c in ['B', 'C', 'D', 'E', 'F', 'G', 'H']:
        ws2.column_dimensions[c].width = 9.5
    ws2.column_dimensions['I'].width = 3.5
    ws2.column_dimensions['J'].width = 16.0
    for c in ['K', 'L', 'M', 'N', 'O', 'P', 'Q']:
        ws2.column_dimensions[c].width = 9.5

    running_cum_pnl = 0.0

    for idx, rec in enumerate(records, start=1):
        r_row = idx + 1
        date_str = str(rec["date"])[:10]
        home_team = str(rec["home"])
        away_team = str(rec["away"])
        xg_h = float(rec["xg_h"])
        xg_a = float(rec["xg_a"])
        ft_h_val = int(rec["ft_h"])
        ft_a_val = int(rec["ft_a"])
        actual_ft_str = f"{ft_h_val}-{ft_a_val}"

        # ZERO FABRICATION: only show actual HT score if genuinely recorded
        ht_h_raw = rec.get("ht_h")
        ht_a_raw = rec.get("ht_a")
        has_ht = pd.notna(ht_h_raw) and pd.notna(ht_a_raw)
        if has_ht:
            ht_h_val, ht_a_val = int(ht_h_raw), int(ht_a_raw)
            actual_ht_str = f"{ht_h_val}-{ht_a_val}"
        else:
            ht_h_val, ht_a_val = None, None
            actual_ht_str = "N/A"

        over25_prob = float(rec["p_over25"]) * 100.0
        under25_prob = float(rec["p_under25"]) * 100.0
        btts_prob = float(rec["p_btts"]) * 100.0
        p_1x = float(rec["p_1x"])
        p_x2 = float(rec["p_x2"])

        # ZERO IMPUTATION: missing closing odds remain blank (None)
        odd_1x = round(float(rec["odd_1x"]), 2) if pd.notna(rec.get("odd_1x")) else None
        odd_x2 = round(float(rec["odd_x2"]), 2) if pd.notna(rec.get("odd_x2")) else None

        # True Dixon-Coles (+ optional NB overdispersion) matrix harmonized with calibrated O/U 2.5 and BTTS targets
        mat_ft_full, most_likely_score, _ = harmonize_scoreline_matrix(
            xg_h, xg_a,
            target_over_25=float(rec["p_over25"]),
            target_btts_yes=float(rec["p_btts"]),
            max_goals=9,
            dixon_coles_rho=dixon_coles_rho,
            dispersion=dispersion,
        )
        if rec.get("most_likely_score_override"):
            most_likely_score = str(rec["most_likely_score_override"])
        # Fold >=5 tail cleanly into 5+ so BOTH Full-Time and Half-Time 6x6 matrices sum to exact 100.0%
        mat_ft = _fold_to_6x6(mat_ft_full)
        mat_ft_ht_full = build_dixon_coles_matrix(0.446 * xg_h, 0.446 * xg_a, rho=dixon_coles_rho, max_goals=9, dispersion=dispersion)
        mat_ht = _fold_to_6x6(mat_ft_ht_full)

        # Parse predicted MLS coordinates for Amber Gold highlight inside the 6x6 matrix
        try:
            mls_h_val, mls_a_val = [min(5, int(x)) for x in str(most_likely_score).split("-")]
        except Exception:
            mls_h_val, mls_a_val = -1, -1

        # Extract matrix-implied 1X2, O2.5, BTTS & Top-3 scorelines for Row base_r+10 summary strip
        xi_f, yi_f = np.indices(mat_ft_full.shape)
        m_p_h = float(mat_ft_full[xi_f > yi_f].sum()) * 100.0
        m_p_d = float(mat_ft_full[xi_f == yi_f].sum()) * 100.0
        m_p_a = float(mat_ft_full[xi_f < yi_f].sum()) * 100.0
        m_p_o25 = float(mat_ft_full[(xi_f + yi_f) > 2.5].sum()) * 100.0
        m_p_bt = float(mat_ft_full[(xi_f >= 1) & (yi_f >= 1)].sum()) * 100.0
        flat_top3 = np.argsort(-mat_ft.ravel())[:3]
        top3_strs = [f"{int(k // 6)}-{int(k % 6)} ({mat_ft.ravel()[k]*100:.1f}%)" for k in flat_top3]

        prob_actual_ft = float(mat_ft[min(5, ft_h_val), min(5, ft_a_val)]) * 100.0
        prob_actual_ht = float(mat_ht[min(5, ht_h_val), min(5, ht_a_val)]) * 100.0 if has_ht else None

        opt_a_bet = str(rec.get("opt_a_bet", "PASS"))
        opt_a_res = _RES_NORM.get(str(rec.get("opt_a_res", "PASS")).strip().upper(), str(rec.get("opt_a_res", "PASS")))
        opt_a_pnl = round(float(rec["opt_a_pnl"]), 2) if rec.get("opt_a_pnl") is not None else None

        opt_b_bet = str(rec.get("opt_b_bet", "PASS"))
        opt_b_res = _RES_NORM.get(str(rec.get("opt_b_res", "PASS")).strip().upper(), str(rec.get("opt_b_res", "PASS")))
        opt_b_pnl = round(float(rec["opt_b_pnl"]), 2) if rec.get("opt_b_pnl") is not None else None

        opt_c_bet = str(rec.get("opt_c_bet", "PASS"))
        opt_c_res = _RES_NORM.get(str(rec.get("opt_c_res", "PASS")).strip().upper(), str(rec.get("opt_c_res", "PASS")))
        opt_c_pnl = round(float(rec["opt_c_pnl"]), 2) if rec.get("opt_c_pnl") is not None else None

        if rec.get("active_match_pnl") is not None:
            match_pnl = float(rec["active_match_pnl"])
        else:
            match_pnl = (opt_a_pnl or 0.0) + (opt_b_pnl or 0.0) + (opt_c_pnl or 0.0)
        running_cum_pnl += match_pnl

        btts_no_prob = 100.0 - btts_prob
        w_shock_val = round(float(rec["market_shock"]), 1) if pd.notna(rec.get("market_shock")) else None
        t_shock_val = round(float(rec["tempo_shock"]), 1) if pd.notna(rec.get("tempo_shock")) else None
        b_shock_val = round(float(rec["btts_shock"]), 1) if pd.notna(rec.get("btts_shock")) else None
        shock_type_val = str(rec.get("shock_type", "Normal")) if rec.get("shock_type") is not None else "Normal"
        row_vals = [
            idx, date_str, home_team, away_team,
            round(xg_h, 2), round(xg_a, 2),
            generate_balance_bar(xg_h, xg_a),
        ]
        if include_market_shock:
            row_vals.extend([
                shock_type_val, w_shock_val,
                most_likely_score, actual_ft_str,
                t_shock_val, round(over25_prob, 1), round(under25_prob, 1),
                b_shock_val, round(btts_prob, 1),
            ])
        else:
            row_vals.extend([
                most_likely_score, actual_ft_str,
                round(over25_prob, 1), round(under25_prob, 1), round(btts_prob, 1),
            ])
        if include_btts_no:
            row_vals.append(round(btts_no_prob, 1))
        row_vals.extend([
            round(p_1x, 3), round(p_x2, 3), odd_1x, odd_x2,
            opt_a_bet, opt_b_bet, opt_c_bet,
            opt_a_res, opt_b_res, opt_c_res,
            opt_a_pnl, opt_b_pnl, opt_c_pnl,
            round(running_cum_pnl, 2),
        ])
        if include_adventurous_thriller:
            p_4plus = float(mat_ft_full[(xi_f + yi_f) >= 4].sum()) * 100.0
            thr_cands = [
                (float(mat_ft_full[h_i, a_i]), f"{h_i}-{a_i}")
                for h_i in range(mat_ft_full.shape[0])
                for a_i in range(mat_ft_full.shape[1])
                if (h_i + a_i) >= 4
            ]
            thr_cands.sort(key=lambda x: -x[0])
            t1, t2 = thr_cands[0][1], thr_cands[1][1]
            if p_4plus >= 38.0:
                adv_str = f"🔥 {p_4plus:.0f}% 4+G → {t1} / {t2}"
            elif p_4plus >= 28.0:
                adv_str = f"⚡ {p_4plus:.0f}% 4+G → {t1} / {t2}"
            else:
                adv_str = f"Quiet ({p_4plus:.0f}% 4+G)"
            row_vals.append(adv_str)

        # Opposite-winner flag: MLS predicted Home win (h>a) while Actual was Away win (a>h), or vice versa
        try:
            _mh, _ma = [int(x) for x in str(most_likely_score).split("-")]
            _mls_sign = 1 if _mh > _ma else (-1 if _ma > _mh else 0)
        except Exception:
            _mls_sign = 0
        _act_sign = 1 if ft_h_val > ft_a_val else (-1 if ft_a_val > ft_h_val else 0)
        is_opposite_winner = (_mls_sign != 0) and (_act_sign != 0) and (_mls_sign != _act_sign)

        sh_m = 4 if include_market_shock else 0
        sh_b = 1 if include_btts_no else 0
        shift = sh_m + sh_b
        col_w_shock = 9 if include_market_shock else -1
        col_t_shock = 12 if include_market_shock else -1
        col_b_shock = 15 if include_market_shock else -1
        col_alert = 8 if include_market_shock else -1
        col_mls = 10 if include_market_shock else 8
        col_act = 11 if include_market_shock else 9

        for col_idx, val in enumerate(row_vals, 1):
            cell = ws1.cell(r_row, col_idx, val)
            cell.border = thin_border
            cell.font = font_data_regular
            cell.alignment = align_center

            if col_idx in [3, 4]:
                cell.alignment = align_left
            elif col_idx == col_w_shock:
                if isinstance(val, (int, float)):
                    cell.number_format = "0.0"
                    if val >= 7.5:
                        cell.fill = fill_loss
                        cell.font = font_loss
                    elif val >= 5.0:
                        cell.fill = fill_pred_mls
                        cell.font = font_pred_mls
            elif col_idx in [col_t_shock, col_b_shock]:
                if isinstance(val, (int, float)):
                    cell.number_format = "+0.0;-0.0;0.0"
                    if val >= 4.0:
                        cell.fill = fill_win
                        cell.font = font_win
                    elif val <= -4.0:
                        cell.fill = fill_pred_mls
                        cell.font = font_pred_mls
            elif col_idx == col_alert:
                if val not in ("Normal", "Routine Match"):
                    cell.font = font_data_bold
                    if any(k in str(val) for k in ("Blowout", "Flipped", "Heavy Favorite", "Bookie Flip")):
                        cell.fill = fill_loss
                        cell.font = font_loss
                    elif any(k in str(val) for k in ("High-Scoring", "Goal-Fest")):
                        cell.fill = fill_win
                        cell.font = font_win
                    else:
                        cell.fill = fill_pred_mls
                        cell.font = font_pred_mls
            elif include_adventurous_thriller and col_idx == len(row_vals):
                if str(val).startswith("🔥"):
                    cell.fill = fill_win
                    cell.font = font_win
                elif str(val).startswith("⚡"):
                    cell.fill = fill_pred_mls
                    cell.font = font_pred_mls
            elif col_idx in [col_mls, col_act]:
                if is_opposite_winner:
                    cell.fill = fill_loss
                    cell.font = font_loss
                else:
                    cell.font = font_data_bold
                    if col_idx == col_act:
                        cell.fill = fill_cornsilk
            elif col_idx in [17 + shift, 18 + shift, 19 + shift]:
                if val != "PASS":
                    cell.font = font_data_bold
            elif col_idx in [20 + shift, 21 + shift, 22 + shift]:
                if str(val).upper() in ("WON", "WIN"):
                    cell.fill = fill_win
                    cell.font = font_win
                elif str(val).upper() in ("LOST", "LOSS"):
                    cell.fill = fill_loss
                    cell.font = font_loss
                else:
                    cell.fill = fill_pass
                    cell.font = font_pass
            elif col_idx in [23 + shift, 24 + shift, 25 + shift, 26 + shift]:
                if isinstance(val, (int, float)):
                    cell.number_format = "+0.00;-0.00;0.00"
                    cell.font = font_data_bold

        # Sheet 2: 12-row Dixon-Coles Matrix block
        base_r = (idx - 1) * 12 + 1
        ht_badge = f"Actual HT: {actual_ht_str} 🎯" if has_ht else "Actual HT: N/A"
        title_text = f"⚽ Match #{idx} | {home_team} vs {away_team} ({date_str}) — Actual FT: {actual_ft_str} 🎯 | {ht_badge}"
        ws2.merge_cells(start_row=base_r, start_column=1, end_row=base_r, end_column=17)
        c_title = ws2.cell(base_r, 1, title_text)
        c_title.fill = fill_matrix_title
        c_title.font = font_matrix_title
        c_title.alignment = align_center
        ws2.row_dimensions[base_r].height = 24.0

        ht_sub = (
            f"HALF-TIME MATRIX (Exp: {0.446*xg_h:.2f} - {0.446*xg_a:.2f})  |  🎯 ACTUAL HT: {actual_ht_str} ({prob_actual_ht:.1f}%)"
            if has_ht
            else f"HALF-TIME MATRIX (Exp: {0.446*xg_h:.2f} - {0.446*xg_a:.2f})  |  ACTUAL HT: N/A"
        )
        ws2.cell(base_r + 1, 1, f"FULL-TIME MATRIX (Exp: {xg_h:.2f} - {xg_a:.2f})  |  🎯 ACTUAL FT: {actual_ft_str} ({prob_actual_ft:.1f}%)").font = font_matrix_sub
        ws2.cell(base_r + 1, 10, ht_sub).font = font_matrix_sub
        ws2.row_dimensions[base_r + 1].height = 18.0

        ws2.cell(base_r + 2, 1, f"{home_team} / {away_team}").font = font_matrix_hdr
        for g in range(6):
            g_lbl = "5+ Gls" if g == 5 else f"{g} Gls"
            ws2.cell(base_r + 2, g + 2, g_lbl).font = font_matrix_hdr
            ws2.cell(base_r + 2, g + 2).alignment = align_center
        ws2.cell(base_r + 2, 8, "Row Sum").font = font_matrix_hdr
        ws2.cell(base_r + 2, 8).alignment = align_center

        ws2.cell(base_r + 2, 10, f"{home_team} / {away_team}").font = font_matrix_hdr
        for g in range(6):
            g_lbl = "5+ Gls" if g == 5 else f"{g} Gls"
            ws2.cell(base_r + 2, g + 11, g_lbl).font = font_matrix_hdr
            ws2.cell(base_r + 2, g + 11).alignment = align_center
        ws2.cell(base_r + 2, 17, "Row Sum").font = font_matrix_hdr
        ws2.cell(base_r + 2, 17).alignment = align_center

        for h_g in range(6):
            curr_r = base_r + 3 + h_g
            hg_lbl = "5+ Goals" if h_g == 5 else f"{h_g} Goals"
            ws2.cell(curr_r, 1, hg_lbl).font = font_data_regular
            ws2.cell(curr_r, 10, hg_lbl).font = font_data_regular

            row_sum_ft = 0.0
            for a_g in range(6):
                p_val = float(mat_ft[h_g, a_g])
                row_sum_ft += p_val
                cell_ft = ws2.cell(curr_r, a_g + 2, p_val)
                cell_ft.number_format = "0.0%"
                cell_ft.alignment = align_center
                cell_ft.font = font_data_regular
                if h_g == min(5, ft_h_val) and a_g == min(5, ft_a_val):
                    cell_ft.fill = fill_hit
                    cell_ft.font = font_data_hit
                elif h_g == mls_h_val and a_g == mls_a_val:
                    cell_ft.fill = fill_pred_mls
                    cell_ft.font = font_pred_mls
            c_rsum_ft = ws2.cell(curr_r, 8, row_sum_ft)
            c_rsum_ft.number_format = "0.0%"
            c_rsum_ft.alignment = align_center
            c_rsum_ft.font = font_data_regular

            row_sum_ht = 0.0
            for a_g in range(6):
                p_val_ht = float(mat_ht[h_g, a_g])
                row_sum_ht += p_val_ht
                cell_ht = ws2.cell(curr_r, a_g + 11, p_val_ht)
                cell_ht.number_format = "0.0%"
                cell_ht.alignment = align_center
                cell_ht.font = font_data_regular
                if has_ht and h_g == ht_h_val and a_g == ht_a_val:
                    cell_ht.fill = fill_hit
                    cell_ht.font = font_data_hit
            c_rsum_ht = ws2.cell(curr_r, 17, row_sum_ht)
            c_rsum_ht.number_format = "0.0%"
            c_rsum_ht.alignment = align_center
            c_rsum_ht.font = font_data_regular

        sum_r = base_r + 9
        ws2.cell(sum_r, 1, "Col Sum").font = font_matrix_hdr
        for a_g in range(6):
            cell_c = ws2.cell(sum_r, a_g + 2, float(np.sum(mat_ft[:, a_g])))
            cell_c.number_format = "0.0%"
            cell_c.alignment = align_center
            cell_c.font = font_data_regular
        cell_tot_ft = ws2.cell(sum_r, 8, float(np.sum(mat_ft)))
        cell_tot_ft.number_format = "0.0%"
        cell_tot_ft.alignment = align_center
        cell_tot_ft.font = font_matrix_hdr

        ws2.cell(sum_r, 10, "Col Sum").font = font_matrix_hdr
        for a_g in range(6):
            cell_c = ws2.cell(sum_r, a_g + 11, float(np.sum(mat_ht[:, a_g])))
            cell_c.number_format = "0.0%"
            cell_c.alignment = align_center
            cell_c.font = font_data_regular
        cell_tot_ht = ws2.cell(sum_r, 17, float(np.sum(mat_ht)))
        cell_tot_ht.number_format = "0.0%"
        cell_tot_ht.alignment = align_center
        cell_tot_ht.font = font_matrix_hdr

        # Row base_r + 10: Institutional Matrix Summary Strip (1X2, O2.5, BTTS & Top-3 Most Likely Scores)
        info_r = base_r + 10
        ws2.merge_cells(start_row=info_r, start_column=1, end_row=info_r, end_column=8)
        c_info_l = ws2.cell(info_r, 1, f"Matrix Implied: Home {m_p_h:.1f}% | Draw {m_p_d:.1f}% | Away {m_p_a:.1f}%  •  O2.5 {m_p_o25:.1f}% | BTTS {m_p_bt:.1f}%")
        c_info_l.fill = fill_matrix_summary
        c_info_l.font = font_matrix_summary
        c_info_l.alignment = align_center

        ws2.merge_cells(start_row=info_r, start_column=10, end_row=info_r, end_column=17)
        c_info_r = ws2.cell(info_r, 10, f"Predicted MLS: {most_likely_score} (Gold) | Actual FT: {actual_ft_str} (Green) | Top 3: {' · '.join(top3_strs)}")
        c_info_r.fill = fill_matrix_summary
        c_info_r.font = font_matrix_summary
        c_info_r.alignment = align_center
        ws2.row_dimensions[info_r].height = 17.0

        g_start = base_r + 3
        g_end = base_r + 8

        if ft_h_val <= 5 and ft_a_val <= 5:
            hit_col_ft = get_column_letter(ft_a_val + 2)
            ws2.conditional_formatting.add(
                f"{hit_col_ft}{g_start + ft_h_val}",
                CellIsRule(operator='greaterThan', formula=['-1'], fill=fill_hit, font=font_data_hit, stopIfTrue=True)
            )
        if 0 <= mls_h_val <= 5 and 0 <= mls_a_val <= 5 and not (mls_h_val == min(5, ft_h_val) and mls_a_val == min(5, ft_a_val)):
            mls_col_ft = get_column_letter(mls_a_val + 2)
            ws2.conditional_formatting.add(
                f"{mls_col_ft}{g_start + mls_h_val}",
                CellIsRule(operator='greaterThan', formula=['-1'], fill=fill_pred_mls, font=font_pred_mls, stopIfTrue=True)
            )
        if has_ht and ht_h_val <= 5 and ht_a_val <= 5:
            hit_col_ht = get_column_letter(ht_a_val + 11)
            ws2.conditional_formatting.add(
                f"{hit_col_ht}{g_start + ht_h_val}",
                CellIsRule(operator='greaterThan', formula=['-1'], fill=fill_hit, font=font_data_hit, stopIfTrue=True)
            )

        cs_rule = ColorScaleRule(
            start_type='min', start_color='FFF8FAFC',
            mid_type='percentile', mid_value=50, mid_color='FF93C5FD',
            end_type='max', end_color='FF1E3A8A'
        )
        ws2.conditional_formatting.add(f"B{g_start}:G{g_end}", cs_rule)
        ws2.conditional_formatting.add(f"K{g_start}:P{g_end}", cs_rule)

    # Sheet 1 Quality-of-Life: Freeze Top Row, Enable Auto-Filter, and Auto-Fit Column Widths (zero truncation!)
    last_col_letter = get_column_letter(len(active_headers))
    last_data_row = len(records) + 1
    ws1.freeze_panes = "A2"
    if len(records) > 0:
        ws1.auto_filter.ref = f"A1:{last_col_letter}{last_data_row}"

    for col_idx in range(1, len(active_headers) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = len(str(active_headers[col_idx - 1] or ""))
        for r_i in range(2, last_data_row + 1):
            v = ws1.cell(r_i, col_idx).value
            if v is not None:
                s = f"{v:+.2f}" if isinstance(v, float) and col_idx >= (len(active_headers) - 3) else str(v)
                if len(s) > max_len:
                    max_len = len(s)
        # Extra padding for filter dropdown arrow on header row and Unicode bar glyphs
        ws1.column_dimensions[col_letter].width = min(max(max_len + 5.5, 11.5), 48.0)

    # Sheet 3: Executive Scorecard & Calibration vs Closing Market
    if summary_rows or calibration_rows or consensus_rows or walkforward_rows or eyeball_rows:
        ws3 = wb.create_sheet(title="Executive Scorecard")
        ws3["A1"] = f"{league_display.upper()} — ZERO-SNOOPING CLEAN AUDIT SCORECARD"
        ws3["A1"].font = Font(name="Segoe UI", size=13, bold=True, color=NAVY_HEADER)
        ws3["A2"] = subtitle or "Strict 3-Way Walk-Forward | Unified Single-Brain Engine | Sanitized Bleed-Free SSOT (Zero FDUK, Odds >= 1.50, EV >= 1.05)"
        ws3["A2"].font = Font(name="Segoe UI", size=9, italic=True, color="595959")

        curr_r = 4
        if summary_rows:
            n_sum_cols = len(summary_rows[0])
            base_hdrs = ["Market Stream", "Bets", "Wins", "Strike Rate %", "Units Staked", "Net Profit (u)", "ROI %", "Max DD (u)"]
            hdrs = base_hdrs + ["PnL t-stat", "PnL p-value"][: max(0, n_sum_cols - 8)]
            for c_idx, h in enumerate(hdrs, 1):
                cell = ws3.cell(curr_r, c_idx, h)
                cell.fill = fill_hdr1
                cell.font = font_header1
                cell.alignment = align_center
            for row in summary_rows:
                curr_r += 1
                for c_idx, val in enumerate(row, 1):
                    cell = ws3.cell(curr_r, c_idx, val)
                    cell.border = thin_border
                    cell.font = font_data_bold if "TOTAL" in str(row[0]).upper() else font_data_regular
                    cell.alignment = align_left if c_idx == 1 else align_center

        if walkforward_rows:
            curr_r += 3
            ws3.cell(curr_r - 1, 1, "CHRONOLOGICAL WALK-FORWARD FOLD STABILITY LEDGER (EXPANDING 3-FOLD VAL + BLIND 300-HOLDOUT)").font = font_data_bold
            hdrs_wf = ["Chronological Window", "Stream / Scope", "Bets", "Wins", "Strike Rate %", "Net Profit (u)", "ROI %", "Max DD (u)", "Fold Status"]
            for c_idx, h in enumerate(hdrs_wf, 1):
                cell = ws3.cell(curr_r, c_idx, h)
                cell.fill = fill_hdr1
                cell.font = font_header1
                cell.alignment = align_center
            for row in walkforward_rows:
                curr_r += 1
                for c_idx, val in enumerate(row, 1):
                    cell = ws3.cell(curr_r, c_idx, val)
                    cell.border = thin_border
                    cell.font = font_data_bold if any(k in str(row[0]).upper() for k in ("TOTAL", "HOLDOUT", "1,200", "OOS")) else font_data_regular
                    cell.alignment = align_left if c_idx in (1, 2) else align_center

        if consensus_rows:
            curr_r += 3
            ws3.cell(curr_r - 1, 1, "MULTI-MODEL CONSENSUS TIER SCORECARD (OPTION A / OPTION B / OPTION C — STRICT FLAT 1.0u, ZERO OVERLAP)").font = font_data_bold
            hdrs_con = ["Consensus Tier / Scope", "Bets", "Wins", "Strike Rate %", "Units Staked", "Net Profit (u)", "ROI %", "Max DD (u)"]
            for c_idx, h in enumerate(hdrs_con, 1):
                cell = ws3.cell(curr_r, c_idx, h)
                cell.fill = fill_hdr1
                cell.font = font_header1
                cell.alignment = align_center
            for row in consensus_rows:
                curr_r += 1
                for c_idx, val in enumerate(row, 1):
                    cell = ws3.cell(curr_r, c_idx, val)
                    cell.border = thin_border
                    cell.font = font_data_bold if ("OPT A" in str(row[0]).upper() or "SELECTED" in str(row[0]).upper()) else font_data_regular
                    cell.alignment = align_left if c_idx == 1 else align_center

        if calibration_rows:
            curr_r += 3
            ws3.cell(curr_r - 1, 1, "LAW 11 PROBABILITY CALIBRATION SKILL VS DEVIGGED CLOSING MARKET (PAIRED DIEBOLD-MARIANO TEST)").font = font_data_bold
            n_cal_cols = len(calibration_rows[0])
            base_c = ["Market (Unified Single-Brain)", "Valid N", "Model Brier", "Market Brier", "Brier Diff (bps)", "Model LogLoss", "Market LogLoss", "Verdict"]
            hdrs_c = (
                ["Market (Unified Single-Brain)", "Valid N", "Model Brier", "Market Brier", "Brier Diff (bps)", "DM t-stat", "DM p-value", "Model LogLoss", "Market LogLoss", "Law 11 Verdict"]
                if n_cal_cols == 10
                else base_c[:n_cal_cols]
            )
            for c_idx, h in enumerate(hdrs_c, 1):
                cell = ws3.cell(curr_r, c_idx, h)
                cell.fill = fill_hdr2
                cell.font = font_header1
                cell.alignment = align_center
            for row in calibration_rows:
                curr_r += 1
                for c_idx, val in enumerate(row, 1):
                    cell = ws3.cell(curr_r, c_idx, val)
                    cell.border = thin_border
                    cell.font = font_data_regular
                    cell.alignment = align_left if c_idx == 1 else align_center

        if eyeball_rows:
            curr_r += 3
            ws3.cell(curr_r - 1, 1, "4-POINT PRE-DELIVERY DIRECTOR EYEBALL AUDIT (SCORELINE DISTRIBUTION, TAILS & SHOCK BUCKETS)").font = font_data_bold
            hdrs_eb = ["Audit Dimension", "Model / Predicted", "Actual / Closing Market", "Diagnostic Check"]
            for c_idx, h in enumerate(hdrs_eb, 1):
                cell = ws3.cell(curr_r, c_idx, h)
                cell.fill = fill_hdr2
                cell.font = font_header1
                cell.alignment = align_center
            for row in eyeball_rows:
                curr_r += 1
                for c_idx, val in enumerate(row, 1):
                    cell = ws3.cell(curr_r, c_idx, val)
                    cell.border = thin_border
                    cell.font = font_data_regular
                    cell.alignment = align_left if c_idx in (1, 4) else align_center

        for col in ws3.columns:
            max_l = max(len(str(c.value or "")) for c in col)
            ws3.column_dimensions[get_column_letter(col[0].column)].width = min(max(max_l + 5, 14), 56)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(output_path))
    return round(running_cum_pnl, 2)
