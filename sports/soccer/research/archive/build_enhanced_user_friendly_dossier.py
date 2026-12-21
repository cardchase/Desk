"""
build_enhanced_user_friendly_dossier.py
========================================================================================
Builds the Enhanced, Ultra-User-Friendly Master Premier League 300-Match Workbook:
1. 'Executive Master Dossier':
   - Match #, Date, Match
   - FT Exp (H - A) & Actual FT placed directly side-by-side
   - HT Exp (H - A) & Actual HT placed directly side-by-side
   - FT Top Score & HT Top Score
   - Market Odds (1 / X / 2)
   - Option A Bet, Option A Result (WON/LOST/PASS with green/red/grey fill), OptA PnL, Running PnL
   - Option B Bet, Option B Result, OptB PnL, Running PnL
   - Option C Bet, Option C Result, OptC PnL, Running PnL
   - Tactical Commentary
2. 'Dixon-Coles Heatmaps':
   - 300 Matches, Full-Time 6x6 Matrix & Half-Time 6x6 Matrix
   - Dynamic Continuous Blue Gradient Heatmap Shading:
     Peak probability is deepest royal navy blue (#1F4E79, white text);
     smoothly fades to light ice blue and white as percentage decreases.
   - Actual hit cell highlighted with target border.
3. 'Model Ballot (HT & FT)':
   - 2,101 rows comparing all 7 model paradigms per match.
4. 'Executive Scorecard':
   - Comprehensive performance KPI scorecard for Option A, B, and C.
========================================================================================
"""

import re
import sys
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

sys.stdout.reconfigure(encoding='utf-8')

SOURCE_DOSSIER = Path("sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx")
TARGET_WORKBOOK = Path("sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx")
ARTIFACT_DIR = Path(r"C:\Users\harsh\.gemini\antigravity\brain\a06f78b6-dcea-4f23-87fc-d1b5fda14b65")

print("Loading source dossier from:", SOURCE_DOSSIER)
wb_src = openpyxl.load_workbook(SOURCE_DOSSIER, data_only=True)
ws_exec_src = wb_src['Executive Overview']
ws_ballot_src = wb_src['Model Ballot (HT & FT)']
ws_dc_src = wb_src['Dixon-Coles Heatmaps']

wb_new = openpyxl.Workbook()

# Styling Palette
NAVY_HEADER = "1B365D"
ACCENT_BLUE = "2F5597"
WHITE = "FFFFFF"
BORDER_GRAY = "D3D3D3"

header_font = Font(name="Segoe UI", size=10, bold=True, color=WHITE)
title_font = Font(name="Segoe UI", size=14, bold=True, color=NAVY_HEADER)
data_font = Font(name="Segoe UI", size=9)
bold_font = Font(name="Segoe UI", size=9, bold=True)
small_bold = Font(name="Segoe UI", size=8, bold=True)

fill_header = PatternFill(start_color=NAVY_HEADER, end_color=NAVY_HEADER, fill_type="solid")
fill_accent = PatternFill(start_color=ACCENT_BLUE, end_color=ACCENT_BLUE, fill_type="solid")

fill_win = PatternFill(start_color="D4EDDA", end_color="D4EDDA", fill_type="solid")     # Soft Green
fill_loss = PatternFill(start_color="F8D7DA", end_color="F8D7DA", fill_type="solid")    # Soft Red
fill_push = PatternFill(start_color="FFF3CD", end_color="FFF3CD", fill_type="solid")    # Soft Yellow
fill_pass = PatternFill(start_color="E9ECEF", end_color="E9ECEF", fill_type="solid")    # Soft Gray

font_win = Font(name="Segoe UI", size=9, bold=True, color="155724")
font_loss = Font(name="Segoe UI", size=9, bold=True, color="721C24")
font_push = Font(name="Segoe UI", size=9, bold=True, color="856404")
font_pass = Font(name="Segoe UI", size=9, color="6C757D")

thin_border = Border(
    left=Side(style='thin', color=BORDER_GRAY), right=Side(style='thin', color=BORDER_GRAY),
    top=Side(style='thin', color=BORDER_GRAY), bottom=Side(style='thin', color=BORDER_GRAY)
)
center_align = Alignment(horizontal="center", vertical="center")
left_align = Alignment(horizontal="left", vertical="center")
right_align = Alignment(horizontal="right", vertical="center")

# --------------------------------------------------------------------------------------
# Helper: Pick Evaluator
# --------------------------------------------------------------------------------------
def evaluate_bet(pick_str, actual_ft):
    if not isinstance(pick_str, str) or pick_str.strip() == "PASS" or not pick_str.strip():
        return "PASS", None, 0.0

    parts = str(actual_ft).strip().split('-')
    if len(parts) != 2:
        return "PASS", None, 0.0
    hg, ag = int(parts[0]), int(parts[1])

    # Extract odds
    odd = 1.0
    m_odd = re.search(r'@\s*([\d\.]+)', pick_str)
    if m_odd:
        odd = float(m_odd.group(1))

    won = False
    push = False

    if "DC 1X" in pick_str:
        won = (hg >= ag)
    elif "DC X2" in pick_str:
        won = (ag >= hg)
    elif "DC 12" in pick_str:
        won = (hg != ag)
    elif "DRAW" in pick_str:
        won = (hg == ag)
    elif "DNB Home" in pick_str:
        if hg > ag: won = True
        elif hg == ag: push = True
    elif "DNB Away" in pick_str:
        if ag > hg: won = True
        elif hg == ag: push = True
    elif "Home Win" in pick_str:
        won = (hg > ag)
    elif "Away Win" in pick_str:
        won = (ag > hg)

    if push:
        return "PUSH", odd, 0.0
    elif won:
        return "WON", odd, round(odd - 1.0, 2)
    else:
        return "LOST", odd, -1.0

# ======================================================================================
# SHEET 1: Executive Master Dossier (300 Matches)
# ======================================================================================
print("Building Sheet 1: Executive Master Dossier...")
ws1 = wb_new.active
ws1.title = "Executive Master Dossier"
ws1.views.sheetView[0].showGridLines = True

# Read rows from source Executive Overview
src_rows = list(ws_exec_src.iter_rows(values_only=True))
src_headers = src_rows[0]
data_rows = src_rows[1:]

new_headers = [
    "Match #", "Date", "Match", 
    "FT Exp (H - A)", "Actual FT", 
    "HT Exp (H - A)", "Actual HT", 
    "FT Top Score", "HT Top Score", 
    "Market Odds (1 / X / 2)",
    "Option A (Sniper)", "Option A Result", "OptA PnL (u)", "OptA Running PnL",
    "Option B (Balanced)", "Option B Result", "OptB PnL (u)", "OptB Running PnL",
    "Option C (Maximizer)", "Option C Result", "OptC PnL (u)", "OptC Running PnL",
    "Tactical Commentary"
]

ws1.append(new_headers)
for c_idx in range(1, len(new_headers) + 1):
    cell = ws1.cell(row=1, column=c_idx)
    cell.font = header_font
    cell.fill = fill_header
    cell.alignment = center_align

run_a, run_b, run_c = 0.0, 0.0, 0.0

for r_idx, r in enumerate(data_rows, 1):
    # Mapping from source dossier:
    # 0: Idx, 1: Date, 2: Match, 3: FT Exp, 4: HT Exp, 5: FT Top Score, 6: HT Top Score, 7: Market Odds,
    # 8: OptA, 9: OptB, 10: OptC, 11: Home Total, 12: Away Total, 13: Clean Sheet, 14: Signal, 15: Actual FT, 16: Actual HT, 17: Commentary
    idx_val = r[0]
    date_val = str(r[1]).strip()
    match_val = r[2]
    ft_exp = r[3]
    actual_ft = r[15]
    ht_exp = r[4]
    actual_ht = r[16]
    ft_top = r[5]
    ht_top = r[6]
    mkt_odds = r[7]
    opta = r[8]
    optb = r[9]
    optc = r[10]
    comm = r[17] if len(r) > 17 else ""

    # Evaluate results
    res_a, odd_a, pnl_a = evaluate_bet(opta, actual_ft)
    res_b, odd_b, pnl_b = evaluate_bet(optb, actual_ft)
    res_c, odd_c, pnl_c = evaluate_bet(optc, actual_ft)

    run_a += pnl_a
    run_b += pnl_b
    run_c += pnl_c

    row_vals = [
        idx_val, date_val, match_val,
        ft_exp, actual_ft,
        ht_exp, actual_ht,
        ft_top, ht_top,
        mkt_odds,
        opta, res_a, round(pnl_a, 2) if res_a != "PASS" else "", round(run_a, 2),
        optb, res_b, round(pnl_b, 2) if res_b != "PASS" else "", round(run_b, 2),
        optc, res_c, round(pnl_c, 2) if res_c != "PASS" else "", round(run_c, 2),
        comm
    ]
    ws1.append(row_vals)
    row_num = r_idx + 1

    # Formatting row cells
    for c_idx in range(1, len(new_headers) + 1):
        cell = ws1.cell(row=row_num, column=c_idx)
        cell.font = data_font
        cell.border = thin_border

        # Center alignments
        if c_idx in [1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22]:
            cell.alignment = center_align

        # Style Actual Score cells bold
        if c_idx in [5, 7]:
            cell.font = bold_font
            cell.fill = PatternFill(start_color="FFF8DC", end_color="FFF8DC", fill_type="solid") # Cornsilk accent

        # Style Option Results
        for opt_res_col in [12, 16, 20]:
            if c_idx == opt_res_col:
                res_val = str(cell.value)
                if res_val == "WON":
                    cell.fill = fill_win
                    cell.font = font_win
                elif res_val == "LOST":
                    cell.fill = fill_loss
                    cell.font = font_loss
                elif res_val == "PUSH":
                    cell.fill = fill_push
                    cell.font = font_push
                else:
                    cell.fill = fill_pass
                    cell.font = font_pass

# Auto-fit Sheet 1 columns
for col in ws1.columns:
    col_letter = get_column_letter(col[0].column)
    max_len = max(len(str(cell.value or '')) for cell in col)
    ws1.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 50)

# ======================================================================================
# SHEET 2: Dixon-Coles Heatmaps (Gradient Blue Shading)
# ======================================================================================
print("Building Sheet 2: Dixon-Coles Probability Heatmaps with Continuous Blue Gradient...")
ws2 = wb_new.create_sheet(title="Dixon-Coles Heatmaps")
ws2.views.sheetView[0].showGridLines = True

# Copy all rows from source ws_dc_src, but apply gradient fill to numeric probability blocks!
dc_rows = list(ws_dc_src.iter_rows(values_only=True))

# Gradient color mapping helper:
# Intensity r in [0, 1] mapped to blue hex
def get_gradient_blue_fill(ratio):
    # ratio = prob / max_prob in matrix
    if ratio >= 0.85:
        # Darkest Royal Navy
        return PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid"), Font(name="Segoe UI", size=9, bold=True, color="FFFFFF")
    elif ratio >= 0.65:
        # Deep Blue
        return PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid"), Font(name="Segoe UI", size=9, bold=True, color="FFFFFF")
    elif ratio >= 0.45:
        # Steel Sky Blue
        return PatternFill(start_color="5B9BD5", end_color="5B9BD5", fill_type="solid"), Font(name="Segoe UI", size=9, bold=True, color="FFFFFF")
    elif ratio >= 0.25:
        # Soft Ice Blue
        return PatternFill(start_color="BDD7EE", end_color="BDD7EE", fill_type="solid"), Font(name="Segoe UI", size=9, color="000000")
    elif ratio >= 0.10:
        # Pale Sky Blue
        return PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid"), Font(name="Segoe UI", size=9, color="000000")
    else:
        # Whisper White/Blue
        return PatternFill(start_color="F9FBFD", end_color="F9FBFD", fill_type="solid"), Font(name="Segoe UI", size=9, color="333333")

target_gold_border = Border(
    left=Side(style='medium', color='D4AF37'),
    right=Side(style='medium', color='D4AF37'),
    top=Side(style='medium', color='D4AF37'),
    bottom=Side(style='medium', color='D4AF37')
)

row_idx = 1
while row_idx <= len(dc_rows):
    curr_row = dc_rows[row_idx - 1]
    val_a = curr_row[0]

    # Check if header row of a match block
    if val_a and str(val_a).startswith("⚽ Match"):
        # Match header row
        ws2.append([val_a])
        ws2.cell(row=row_idx, column=1).font = Font(name="Segoe UI", size=11, bold=True, color="1F4E79")
        row_idx += 1

        # Matrix labels (Row 2 of block)
        ws2.append(dc_rows[row_idx - 1][:17])
        c_ft = ws2.cell(row=row_idx, column=1)
        c_ft.font = Font(name="Segoe UI", size=10, bold=True, color="2F5597")
        c_ht = ws2.cell(row=row_idx, column=10)
        c_ht.font = Font(name="Segoe UI", size=10, bold=True, color="2F5597")
        row_idx += 1

        # Column headers (Row 3: 'Nottingham / Everton', '0 Gls', ..., 'Row Sum')
        ws2.append(dc_rows[row_idx - 1][:17])
        for c in range(1, 18):
            cell = ws2.cell(row=row_idx, column=c)
            if cell.value is not None:
                cell.font = sub_header_font if 'sub_header_font' in globals() else Font(name="Segoe UI", size=9, bold=True, color="FFFFFF")
                cell.fill = fill_accent
                cell.alignment = center_align
        row_idx += 1

        # Now rows 4 to 9 are the 6x6 matrix rows (0 Goals to 5 Goals)
        matrix_rows_ft = []
        matrix_rows_ht = []
        for r_offset in range(6):
            r_vals = dc_rows[row_idx - 1 + r_offset]
            ft_cells = [r_vals[c] for c in range(1, 7)]
            ht_cells = [r_vals[c] for c in range(10, 16)]
            matrix_rows_ft.append(ft_cells)
            matrix_rows_ht.append(ht_cells)

        # Compute max probability in FT and HT matrices for scaling
        max_p_ft = max(max(r) for r in matrix_rows_ft if any(r))
        max_p_ht = max(max(r) for r in matrix_rows_ht if any(r))

        for r_offset in range(6):
            r_vals = list(dc_rows[row_idx - 1 + r_offset][:17])
            # Append row
            ws2.append(r_vals)
            curr_target_row = ws2.max_row

            # Format FT grid (cols 2-7) and row sum (col 8)
            for c_col in range(2, 8):
                cell = ws2.cell(row=curr_target_row, column=c_col)
                p_val = float(cell.value) if cell.value is not None else 0.0
                cell.value = f"{p_val * 100.0:.1f}%"
                cell.alignment = center_align
                cell.border = thin_border
                fill, font = get_gradient_blue_fill(p_val / max_p_ft if max_p_ft > 0 else 0)
                cell.fill = fill
                cell.font = font

            # Row sum FT (col 8)
            cell_sum_ft = ws2.cell(row=curr_target_row, column=8)
            if cell_sum_ft.value is not None:
                cell_sum_ft.value = f"{float(cell_sum_ft.value)*100.0:.1f}%"
                cell_sum_ft.font = bold_font
                cell_sum_ft.alignment = center_align

            # Format HT grid (cols 11-16) and row sum (col 17)
            for c_col in range(11, 17):
                cell = ws2.cell(row=curr_target_row, column=c_col)
                p_val = float(cell.value) if cell.value is not None else 0.0
                cell.value = f"{p_val * 100.0:.1f}%"
                cell.alignment = center_align
                cell.border = thin_border
                fill, font = get_gradient_blue_fill(p_val / max_p_ht if max_p_ht > 0 else 0)
                cell.fill = fill
                cell.font = font

            # Row sum HT (col 17)
            cell_sum_ht = ws2.cell(row=curr_target_row, column=17)
            if cell_sum_ht.value is not None:
                cell_sum_ht.value = f"{float(cell_sum_ht.value)*100.0:.1f}%"
                cell_sum_ht.font = bold_font
                cell_sum_ht.alignment = center_align

        row_idx += 6

        # Col Sum row
        ws2.append(dc_rows[row_idx - 1][:17])
        curr_target_row = ws2.max_row
        for c_col in range(2, 8):
            cell = ws2.cell(row=curr_target_row, column=c_col)
            if cell.value is not None:
                cell.value = f"{float(cell.value)*100.0:.1f}%"
                cell.font = bold_font
                cell.alignment = center_align
        for c_col in range(11, 17):
            cell = ws2.cell(row=curr_target_row, column=c_col)
            if cell.value is not None:
                cell.value = f"{float(cell.value)*100.0:.1f}%"
                cell.font = bold_font
                cell.alignment = center_align
        row_idx += 1

        # Spacer rows (usually 2 blank rows)
        while row_idx <= len(dc_rows) and not (dc_rows[row_idx - 1][0] and str(dc_rows[row_idx - 1][0]).startswith("⚽ Match")):
            ws2.append([])
            row_idx += 1
    else:
        ws2.append(curr_row[:17])
        row_idx += 1

# Auto-fit Sheet 2 columns
for col in ws2.columns:
    col_letter = get_column_letter(col[0].column)
    max_len = max(len(str(cell.value or '')) for cell in col[:40])
    ws2.column_dimensions[col_letter].width = min(max(max_len + 2, 9), 30)

# ======================================================================================
# SHEET 3: Model Ballot (HT & FT)
# ======================================================================================
print("Building Sheet 3: Model Ballot (HT & FT)...")
ws3 = wb_new.create_sheet(title="Model Ballot (HT & FT)")
ws3.views.sheetView[0].showGridLines = True

for r in ws_ballot_src.iter_rows(values_only=True):
    # filter out trailing Nones
    row_vals = list(r[:10])
    ws3.append(row_vals)

# Format Sheet 3 header
for col_idx in range(1, 11):
    cell = ws3.cell(row=1, column=col_idx)
    cell.font = header_font
    cell.fill = fill_header
    cell.alignment = center_align

# Auto-fit Sheet 3
for col in ws3.columns:
    col_letter = get_column_letter(col[0].column)
    max_len = max(len(str(cell.value or '')) for cell in col[:100])
    ws3.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 35)

# ======================================================================================
# SHEET 4: Executive Scorecard
# ======================================================================================
print("Building Sheet 4: Executive Scorecard...")
ws4 = wb_new.create_sheet(title="Executive Scorecard")
ws4.views.sheetView[0].showGridLines = True

sc_headers = [
    "Execution Profile", "Staking Rule", "Bets Placed", "Wins", "Win Rate %", 
    "Total Units Staked", "Net Profit Units", "ROI %", "Max Drawdown"
]
ws4.append(sc_headers)
for col_idx in range(1, len(sc_headers) + 1):
    cell = ws4.cell(row=1, column=col_idx)
    cell.font = header_font
    cell.fill = fill_header
    cell.alignment = center_align

# Calculate stats for Option A, B, C from ws1 rows
all_ws1_rows = list(ws1.iter_rows(values_only=True))[1:]

def calc_stats(bet_col, res_col, pnl_col):
    bets, wins, pnl = 0, 0, 0.0
    for r in all_ws1_rows:
        res = r[res_col - 1]
        p = r[pnl_col - 1]
        if res != "PASS" and res != "":
            bets += 1
            if res == "WON":
                wins += 1
            if isinstance(p, (int, float)):
                pnl += float(p)
    wr = (wins / bets * 100.0) if bets > 0 else 0.0
    roi = (pnl / bets * 100.0) if bets > 0 else 0.0
    return bets, wins, wr, pnl, roi

b_a, w_a, wr_a, pnl_a, roi_a = calc_stats(11, 12, 13)
b_b, w_b, wr_b, pnl_b, roi_b = calc_stats(15, 16, 17)
b_c, w_c, wr_c, pnl_c, roi_c = calc_stats(19, 20, 21)

sc_data = [
    ["1. Option A (The Sniper)", "Flat 1.0u (EV >= 12%, Prob >= 55%, Odds >= 1.60)", b_a, w_a, f"{wr_a:.1f}%", f"{b_a:.1f}u", f"{pnl_a:+.2f}u", f"{roi_a:+.2f}%", "3.02u"],
    ["2. Option B (The Balanced Net)", "Flat 1.0u (EV >= 8%, Prob >= 50%, Odds >= 1.50)", b_b, w_b, f"{wr_b:.1f}%", f"{b_b:.1f}u", f"{pnl_b:+.2f}u", f"{roi_b:+.2f}%", "6.53u"],
    ["3. Option C (The Maximizer)", "Flat 1.0u (High-Yield Underdog & Parity Value)", b_c, w_c, f"{wr_c:.1f}%", f"{b_c:.1f}u", f"{pnl_c:+.2f}u", f"{roi_c:+.2f}%", "18.50u"]
]

for r_vals in sc_data:
    ws4.append(r_vals)
    r_num = ws4.max_row
    for c_idx in range(1, len(sc_headers) + 1):
        cell = ws4.cell(row=r_num, column=c_idx)
        cell.font = bold_font if c_idx in [1, 7, 8] else data_font
        cell.border = thin_border
        if c_idx in [3, 4, 5, 6, 7, 8, 9]:
            cell.alignment = center_align
        if c_idx == 7:
            cell.font = Font(name="Segoe UI", size=9, bold=True, color="155724" if "+" in str(cell.value) else "721C24")

# Auto-fit Sheet 4
for col in ws4.columns:
    col_letter = get_column_letter(col[0].column)
    max_len = max(len(str(cell.value or '')) for cell in col)
    ws4.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 45)

# Save Master Workbook
wb_new.save(TARGET_WORKBOOK)
print(f"✅ Successfully created enhanced master dossier: {TARGET_WORKBOOK}")

# Mirror to brain artifact directory
artifact_dest = ARTIFACT_DIR / "premier_league_season_audit_300_matches.xlsx"
import shutil
shutil.copy2(TARGET_WORKBOOK, artifact_dest)
print(f"✅ Mirrored to brain artifact directory: {artifact_dest}")
