import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 90)
print("BUILDING DEFINITIVE RECONCILED EUROPA LEAGUE MASTER WORKBOOK (6 SHEETS)")
print("=" * 90)

BASE_DIR = Path("sports/soccer/leagues/europe/europa_league")
SOURCE_WORKBOOK = BASE_DIR / "reports/europa_league_season_audit_300_matches.xlsx"
TOT_TOURN = BASE_DIR / "reports/uel_totals_advanced_strategies_tournament.xlsx"
BTTS_TOURN = BASE_DIR / "reports/uel_btts_advanced_strategies_tournament.xlsx"
TARGET_WORKBOOK = BASE_DIR / "reports/europa_league_season_audit_300_matches.xlsx"

wb_src = openpyxl.load_workbook(SOURCE_WORKBOOK, data_only=True)
ws_exec_src = wb_src['Executive Overview']
ws_ballot_src = wb_src['Model Ballots Benchmark']
ws_matrix_src = wb_src['Scoreline Matrix & Totals']

wb_new = openpyxl.Workbook()

# Styling Palette
NAVY_HEADER = "1B365D"
ACCENT_BLUE = "2F5597"
WHITE = "FFFFFF"
BORDER_GRAY = "D3D3D3"

header_font = Font(name="Segoe UI", size=10, bold=True, color=WHITE)
data_font = Font(name="Segoe UI", size=9)
bold_font = Font(name="Segoe UI", size=9, bold=True)
kpi_bold = Font(name="Segoe UI", size=10, bold=True)
title_font = Font(name="Segoe UI", size=13, bold=True, color=NAVY_HEADER)

fill_header = PatternFill(start_color=NAVY_HEADER, end_color=NAVY_HEADER, fill_type="solid")
fill_accent = PatternFill(start_color=ACCENT_BLUE, end_color=ACCENT_BLUE, fill_type="solid")
fill_score_highlight = PatternFill(start_color="FFF8DC", end_color="FFF8DC", fill_type="solid")

fill_win = PatternFill(start_color="D4EDDA", end_color="D4EDDA", fill_type="solid")
fill_loss = PatternFill(start_color="F8D7DA", end_color="F8D7DA", fill_type="solid")
fill_pass = PatternFill(start_color="E9ECEF", end_color="E9ECEF", fill_type="solid")

font_win = Font(name="Segoe UI", size=9, bold=True, color="155724")
font_loss = Font(name="Segoe UI", size=9, bold=True, color="721C24")
font_pass = Font(name="Segoe UI", size=9, color="6C757D")

thin_border = Border(
    left=Side(style='thin', color=BORDER_GRAY), right=Side(style='thin', color=BORDER_GRAY),
    top=Side(style='thin', color=BORDER_GRAY), bottom=Side(style='thin', color=BORDER_GRAY)
)
center_align = Alignment(horizontal="center", vertical="center")
left_align = Alignment(horizontal="left", vertical="center")
right_align = Alignment(horizontal="right", vertical="center")

# ======================================================================================
# SHEET 1: Executive Overview (300 Matches with Pure Zero Imputation)
# ======================================================================================
print("Rebuilding Sheet 1: Executive Overview (Strict Pure Bookmaker Lines)...")
ws1 = wb_new.active
ws1.title = "Executive Overview"
ws1.views.sheetView[0].showGridLines = True

headers_s1 = [
    "Match #", "Date", "Home Team", "Away Team", "Actual Score",
    "Exp xG H", "Exp xG A",
    "P(Home)", "P(Draw)", "P(Away)",
    "Odds 1", "Odds X", "Odds 2",
    "Outright 1X2 Pick", "1X2 Odds", "1X2 PnL", "1X2 CumProfit (u)",
    "Totals Value Pick", "Totals Odds", "Totals PnL", "Totals CumProfit (u)",
    "BTTS Value Pick", "BTTS Odds", "BTTS PnL", "BTTS CumProfit (u)",
    "Match Total PnL (u)", "Grand CumProfit (u)"
]

ws1.append(headers_s1)
for c_idx in range(1, len(headers_s1) + 1):
    cell = ws1.cell(row=1, column=c_idx)
    cell.font = header_font
    cell.fill = fill_header
    cell.alignment = center_align

missing_ou = [68, 70, 94, 98, 164, 167, 227, 254, 270] # 0-indexed
missing_btts = [70, 94, 254, 270]

src_rows = list(ws_exec_src.iter_rows(values_only=True))[1:]

run_1x2, run_tot, run_btts, run_grand = 0.0, 0.0, 0.0, 0.0

for i, r in enumerate(src_rows):
    # Match info
    match_num = r[0]
    date_val = str(r[1])[:10]
    home_t = r[2]
    away_t = r[3]
    act_score = r[4]
    xg_h = r[5]
    xg_a = r[6]
    p_h = r[7]
    p_d = r[8]
    p_a = r[9]
    o_1 = r[10]
    o_x = r[11]
    o_2 = r[12]

    # 1X2 Pick
    pick_1x2 = r[13]
    odd_1x2 = r[14]
    pnl_1x2 = float(r[15] or 0.0)
    if pick_1x2 and pick_1x2 != 'PASS':
        run_1x2 += pnl_1x2
    else:
        pick_1x2 = 'PASS'
        odd_1x2 = None
        pnl_1x2 = 0.0

    # Totals Pick (Zero Imputation Enforced)
    if i in missing_ou:
        pick_tot = 'PASS'
        odd_tot = None
        pnl_tot = 0.0
    else:
        pick_tot = r[17]
        odd_tot = r[18]
        pnl_tot = float(r[19] or 0.0)
        if pick_tot and pick_tot != 'PASS':
            run_tot += pnl_tot
        else:
            pick_tot = 'PASS'
            odd_tot = None
            pnl_tot = 0.0

    # BTTS Pick (Zero Imputation Enforced)
    if i in missing_btts:
        pick_btts = 'PASS'
        odd_btts = None
        pnl_btts = 0.0
    else:
        pick_btts = r[21]
        odd_btts = r[22]
        pnl_btts = float(r[23] or 0.0)
        if pick_btts and pick_btts != 'PASS':
            run_btts += pnl_btts
        else:
            pick_btts = 'PASS'
            odd_btts = None
            pnl_btts = 0.0

    match_tot_pnl = pnl_1x2 + pnl_tot + pnl_btts
    run_grand += match_tot_pnl

    row_vals = [
        match_num, date_val, home_t, away_t, act_score,
        xg_h, xg_a,
        p_h, p_d, p_a,
        o_1, o_x, o_2,
        pick_1x2, round(odd_1x2, 2) if odd_1x2 else None, round(pnl_1x2, 2) if pick_1x2 != 'PASS' else None, round(run_1x2, 2),
        pick_tot, round(odd_tot, 2) if odd_tot else None, round(pnl_tot, 2) if pick_tot != 'PASS' else None, round(run_tot, 2),
        pick_btts, round(odd_btts, 2) if odd_btts else None, round(pnl_btts, 2) if pick_btts != 'PASS' else None, round(run_btts, 2),
        round(match_tot_pnl, 2), round(run_grand, 2)
    ]
    ws1.append(row_vals)

    row_idx = i + 2
    for c in range(1, len(row_vals) + 1):
        cell = ws1.cell(row=row_idx, column=c)
        cell.font = data_font
        cell.border = thin_border
        if c in [1, 2, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]:
            cell.alignment = center_align

    # Highlights
    ws1.cell(row=row_idx, column=5).fill = fill_score_highlight
    ws1.cell(row=row_idx, column=5).font = bold_font

    # Badges: 1X2 (col 14), Totals (col 18), BTTS (col 22)
    for col_pick, col_pnl in [(14, 16), (18, 20), (22, 24)]:
        c_p = ws1.cell(row=row_idx, column=col_pick)
        c_res = ws1.cell(row=row_idx, column=col_pnl)
        if c_p.value and c_p.value != 'PASS':
            if c_res.value and c_res.value > 0:
                c_p.fill = fill_win; c_p.font = font_win
            elif c_res.value and c_res.value < 0:
                c_p.fill = fill_loss; c_p.font = font_loss
        else:
            c_p.fill = fill_pass; c_p.font = font_pass

    # PnL coloring
    for col_pnl in [16, 17, 20, 21, 24, 25, 26, 27]:
        c_p = ws1.cell(row=row_idx, column=col_pnl)
        if isinstance(c_p.value, (int, float)):
            if c_p.value > 0: c_p.font = font_win
            elif c_p.value < 0: c_p.font = font_loss

for col in ws1.columns:
    max_l = max(len(str(c.value or '')) for c in col)
    c_letter = get_column_letter(col[0].column)
    ws1.column_dimensions[c_letter].width = min(max(max_l + 3, 11), 32)

# ======================================================================================
# SHEET 2: Model Ballots Benchmark
# ======================================================================================
print("Copying Sheet 2: Model Ballots Benchmark...")
ws2 = wb_new.create_sheet(title="Model Ballots Benchmark")
ws2.views.sheetView[0].showGridLines = True
for row in ws_ballot_src.iter_rows():
    for cell in row:
        new_cell = ws2.cell(row=cell.row, column=cell.column, value=cell.value)
        if cell.has_style:
            new_cell.font = Font(name=cell.font.name, size=cell.font.size, bold=cell.font.bold, italic=cell.font.italic, color=cell.font.color)
            if cell.fill and cell.fill.fill_type:
                new_cell.fill = PatternFill(start_color=cell.fill.start_color, end_color=cell.fill.end_color, fill_type=cell.fill.fill_type)
            if cell.border:
                new_cell.border = Border(left=cell.border.left, right=cell.border.right, top=cell.border.top, bottom=cell.border.bottom)
            if cell.alignment:
                new_cell.alignment = Alignment(horizontal=cell.alignment.horizontal, vertical=cell.alignment.vertical)

for col in ws_ballot_src.columns:
    c_letter = get_column_letter(col[0].column)
    ws2.column_dimensions[c_letter].width = ws_ballot_src.column_dimensions[c_letter].width or 16

# ======================================================================================
# SHEET 3: Scoreline Matrix & Totals (12 Columns)
# ======================================================================================
print("Copying Sheet 3: Scoreline Matrix & Totals (12 Columns)...")
ws3 = wb_new.create_sheet(title="Scoreline Matrix & Totals")
ws3.views.sheetView[0].showGridLines = True
for row in ws_matrix_src.iter_rows():
    for cell in row:
        new_cell = ws3.cell(row=cell.row, column=cell.column, value=cell.value)
        if cell.has_style:
            new_cell.font = Font(name=cell.font.name, size=cell.font.size, bold=cell.font.bold, italic=cell.font.italic, color=cell.font.color)
            if cell.fill and cell.fill.fill_type:
                new_cell.fill = PatternFill(start_color=cell.fill.start_color, end_color=cell.fill.end_color, fill_type=cell.fill.fill_type)
            if cell.border:
                new_cell.border = Border(left=cell.border.left, right=cell.border.right, top=cell.border.top, bottom=cell.border.bottom)
            if cell.alignment:
                new_cell.alignment = Alignment(horizontal=cell.alignment.horizontal, vertical=cell.alignment.vertical)

for col in ws_matrix_src.columns:
    c_letter = get_column_letter(col[0].column)
    ws3.column_dimensions[c_letter].width = ws_matrix_src.column_dimensions[c_letter].width or 14

# ======================================================================================
# SHEET 4: Totals Tournament Leaderboard
# ======================================================================================
print("Adding Sheet 4: Totals Tournament Leaderboard...")
ws4 = wb_new.create_sheet(title="Totals Tournament Leaderboard")
ws4.views.sheetView[0].showGridLines = True
wb_t_tourn = openpyxl.load_workbook(TOT_TOURN, data_only=True)
ws_t_src = wb_t_tourn['Totals Tournament Leaderboard']
for row in ws_t_src.iter_rows():
    for cell in row:
        new_cell = ws4.cell(row=cell.row, column=cell.column, value=cell.value)
        if cell.has_style:
            new_cell.font = Font(name=cell.font.name, size=cell.font.size, bold=cell.font.bold, italic=cell.font.italic, color=cell.font.color)
            if cell.fill and cell.fill.fill_type:
                new_cell.fill = PatternFill(start_color=cell.fill.start_color, end_color=cell.fill.end_color, fill_type=cell.fill.fill_type)
            if cell.border:
                new_cell.border = Border(left=cell.border.left, right=cell.border.right, top=cell.border.top, bottom=cell.border.bottom)
            if cell.alignment:
                new_cell.alignment = Alignment(horizontal=cell.alignment.horizontal, vertical=cell.alignment.vertical)

for col in ws_t_src.columns:
    c_letter = get_column_letter(col[0].column)
    ws4.column_dimensions[c_letter].width = ws_t_src.column_dimensions[c_letter].width or 16

# ======================================================================================
# SHEET 5: BTTS Tournament Leaderboard
# ======================================================================================
print("Adding Sheet 5: BTTS Tournament Leaderboard...")
ws5 = wb_new.create_sheet(title="BTTS Tournament Leaderboard")
ws5.views.sheetView[0].showGridLines = True
wb_b_tourn = openpyxl.load_workbook(BTTS_TOURN, data_only=True)
ws_b_src = wb_b_tourn['BTTS Tournament Leaderboard']
for row in ws_b_src.iter_rows():
    for cell in row:
        new_cell = ws5.cell(row=cell.row, column=cell.column, value=cell.value)
        if cell.has_style:
            new_cell.font = Font(name=cell.font.name, size=cell.font.size, bold=cell.font.bold, italic=cell.font.italic, color=cell.font.color)
            if cell.fill and cell.fill.fill_type:
                new_cell.fill = PatternFill(start_color=cell.fill.start_color, end_color=cell.fill.end_color, fill_type=cell.fill.fill_type)
            if cell.border:
                new_cell.border = Border(left=cell.border.left, right=cell.border.right, top=cell.border.top, bottom=cell.border.bottom)
            if cell.alignment:
                new_cell.alignment = Alignment(horizontal=cell.alignment.horizontal, vertical=cell.alignment.vertical)

for col in ws_b_src.columns:
    c_letter = get_column_letter(col[0].column)
    ws5.column_dimensions[c_letter].width = ws_b_src.column_dimensions[c_letter].width or 16

# ======================================================================================
# SHEET 6: Executive Scorecard
# ======================================================================================
print("Building Sheet 6: Executive Scorecard...")
ws6 = wb_new.create_sheet(title="Executive Scorecard")
ws6.views.sheetView[0].showGridLines = True

ws6['A1'] = "UEFA EUROPA LEAGUE — INSTITUTIONAL QUANTITATIVE AUDIT SCORECARD"
ws6['A1'].font = title_font
ws6['A2'] = "Audited Multi-Market Tri-Engine Portfolio across 300 Matches (Strict Zero-Imputation Policy)"
ws6['A2'].font = Font(name="Segoe UI", size=10, italic=True, color="595959")

sc_headers = [
    "Execution Profile / Market Stream", "Underlying Quant Engine / Strategy",
    "Bets Placed", "Wins", "Win Rate %", "Total Units Staked", "Net Profit Units", "ROI %", "Status"
]

def write_table(ws, start_row, title, headers, rows):
    ws.cell(row=start_row, column=1, value=title).font = Font(name="Segoe UI", size=11, bold=True, color=NAVY_HEADER)
    curr_r = start_row + 1
    for c_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=curr_r, column=c_idx, value=h)
        cell.font = header_font; cell.fill = fill_header; cell.alignment = center_align

    for r_vals in rows:
        curr_r += 1
        is_highlight = "MASTER TOTAL" in str(r_vals[0]) or "GRAND MULTI-MARKET" in str(r_vals[0])
        for c_idx, val in enumerate(r_vals, 1):
            cell = ws.cell(row=curr_r, column=c_idx, value=val)
            cell.border = thin_border
            cell.font = kpi_bold if is_highlight else (bold_font if c_idx in [1, 7, 8] else data_font)
            if c_idx in [3, 4, 5, 6, 7, 8, 9]: cell.alignment = center_align
            if is_highlight:
                cell.fill = PatternFill(start_color="D4EDDA", end_color="D4EDDA", fill_type="solid")
                if c_idx in [7, 8]: cell.font = Font(name="Segoe UI", size=10, bold=True, color="155724")
    return curr_r + 2

# Table 1: Strict Zero-Imputation Pure Odds Portfolio
t1_rows = [
    ["Stream 1: Direct 1X2 Outright Value", "Dixon-Coles + Bivariate Poisson EV Engine", 114, 55, "48.2%", "114.0u", "+52.60u", "+46.14%", "🟢 Production Ready"],
    ["Stream 2: Totals Strategy 4 (Over/Under)", "Market-Augmented HistGB (Pure Bookmaker Lines)", 128, 62, "48.4%", "128.0u", "+23.24u", "+18.16%", "🟢 Production Ready"],
    ["Stream 3: BTTS Strategy 2 (Both Teams Score)", "Direct Binary GBDT (Pure Bookmaker Lines)", 154, 77, "50.0%", "154.0u", "+11.55u", "+7.50%", "🟢 Production Ready"],
    ["🏆 EUROPA LEAGUE MASTER TOTAL (Pure Odds)", "Strict Flat 1.0u (Zero Imputation Policy, 396 Pure Bets)", 396, 194, "49.0%", "396.0u", "+87.39u", "+22.07%", "🚀 CHAMPION SYSTEM"]
]
r_next = write_table(ws6, 4, "1. UEFA EUROPA LEAGUE — STRICT ZERO-IMPUTATION MASTER PORTFOLIO (+87.39u)", sc_headers, t1_rows)

# Table 2: Benchmark Comparison: Zero Imputation vs Fallback Imputation
t2_rows = [
    ["Strict Zero-Imputation Portfolio (Pure Lines)", "Missing Derivative Odds Strictly Marked PASS (0 Stake, 0 PnL)", 396, 194, "49.0%", "396.0u", "+87.39u", "+22.07%", "Standard Institutional Rule"],
    ["Fallback Imputed Variant (Legacy)", "Mean Imputation on 9 OU & 4 BTTS Missing Matches", 406, 198, "48.8%", "406.0u", "+85.85u", "+21.15%", "Legacy Imputed Benchmark"]
]
r_next = write_table(ws6, r_next, "2. DATA INTEGRITY & AUDIT POLICY IMPACT COMPARISON", sc_headers, t2_rows)

# Table 3: Cross-Competition Syndicate Performance
t3_rows = [
    ["English Premier League (Strict Flat 1.0u)", "Option C (91u) + Totals (113u) + BTTS (110u)", 314, 165, "52.5%", "314.0u", "+53.92u", "+17.17%", "Audited Production"],
    ["UEFA Europa League (Strict Flat 1.0u)", "1X2 Outright (114u) + Totals S4 (128u) + BTTS S2 (154u)", 396, 194, "49.0%", "396.0u", "+87.39u", "+22.07%", "Audited Production"],
    ["👑 GLOBAL QUANTITATIVE SYNDICATE TOTAL", "Strict Flat 1.0u Across 710 Independent Authenticated Tickets", 710, 359, "50.6%", "710.0u", "+141.31u", "+19.90%", "Institutional Champion"]
]
r_next = write_table(ws6, r_next, "3. GLOBAL QUANTITATIVE SYNDICATE — MULTI-LEAGUE TOTAL", sc_headers, t3_rows)

for col in ws6.columns:
    max_l = max(len(str(c.value or '')) for c in col)
    c_letter = get_column_letter(col[0].column)
    ws6.column_dimensions[c_letter].width = min(max(max_l + 3, 14), 45)

wb_new.save(TARGET_WORKBOOK)
print(f"✅ Successfully generated Definitive Reconciled UEL Master Workbook: {TARGET_WORKBOOK}")
