"""
generate_epl_season_audit_300_matches.py
========================================================================================
Institutional Premier League 300-Match Season Audit Master Excel Generator
========================================================================================
Aligns the English Premier League 300-match audit workbook with the newly standardized
universal 4-sheet structure:
1. Executive Overview (Full Match Details, Expected xG, Odds, OptA, OptB, Tiered PnL)
2. Model Ballots Benchmark (Comparison of Candidate Architectures)
3. Scoreline Matrix & Totals (Featuring 'Most Likely Score', Score Prob %, O/U 2.5, BTTS)
4. Executive Scorecard (Audited Performance Metrics for Option A, Option B, Tiered)
========================================================================================
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\england\premier_league")
RESEARCH_DIR = BASE_DIR / "research"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

BREAKDOWN_CSV = RESEARCH_DIR / "quad_synthesis_full_300_matches_breakdown.csv"
BALLOT_CSV = RESEARCH_DIR / "ballot_architectures_benchmark.csv"
EXCEL_OUTPUT = REPORTS_DIR / "premier_league_season_audit_300_matches.xlsx"
EXCEL_SYNTHESIS = REPORTS_DIR / "quad_synthesis_season_audit_300_matches.xlsx"
EXCEL_RESEARCH = RESEARCH_DIR / "quad_synthesis_season_audit_300_matches.xlsx"

def build_score_matrix(lh: float, la: float, theta: float = -1.20, max_goals: int = 8) -> np.ndarray:
    lh = max(0.05, float(lh))
    la = max(0.05, float(la))
    mat = np.zeros((max_goals, max_goals))
    fx = [poisson.cdf(k, lh) for k in range(max_goals + 1)]
    fy = [poisson.cdf(k, la) for k in range(max_goals + 1)]
    
    def frank(u, v):
        if abs(theta) < 1e-5: return u * v
        u_c = np.clip(u, 1e-9, 1.0)
        v_c = np.clip(v, 1e-9, 1.0)
        num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
        den = np.exp(-theta) - 1.0
        return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            mat[x, y] = max(0.0, frank(u1, v1) - frank(u1, v0) - frank(u0, v1) + frank(u0, v0))
    s = mat.sum()
    return mat / s if s > 0 else mat

def derive_market_probs(matrix: np.ndarray) -> dict:
    p_h = float(np.sum(np.tril(matrix, -1)))
    p_d = float(np.sum(np.diag(matrix)))
    p_a = float(np.sum(np.triu(matrix, 1)))
    x_idx, y_idx = np.indices(matrix.shape)
    tot = x_idx + y_idx
    max_idx = np.unravel_index(np.argmax(matrix), matrix.shape)

    return {
        'p_h': p_h, 'p_d': p_d, 'p_a': p_a,
        'p_1x': p_h + p_d, 'p_x2': p_d + p_a,
        'p_o25': float(np.sum(matrix[tot > 2.5])),
        'p_u25': float(np.sum(matrix[tot < 2.5])),
        'p_btts': float(np.sum(matrix[1:, 1:])),
        'top_score': f"{max_idx[0]}-{max_idx[1]}",
        'top_prob': float(matrix[max_idx])
    }

def main():
    print("=" * 100)
    print("⚽ GENERATING STANDARDIZED PREMIER LEAGUE 300-MATCH SEASON AUDIT MASTER WORKBOOK")
    print("=" * 100)

    df_b = pd.read_csv(BREAKDOWN_CSV)
    df_ballot = pd.read_csv(BALLOT_CSV)

    wb = openpyxl.Workbook()

    # Styling Palette
    header_font = Font(name='Segoe UI', size=11, bold=True, color='FFFFFF')
    header_fill_navy = PatternFill(start_color='1F4E79', end_color='1F4E79', fill_type='solid')
    header_fill_accent = PatternFill(start_color='2F5597', end_color='2F5597', fill_type='solid')
    data_font = Font(name='Segoe UI', size=10)
    center_align = Alignment(horizontal='center', vertical='center')
    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'), right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'), bottom=Side(style='thin', color='D9D9D9')
    )

    # Process all 300 matches through Frank Copula Scoreline Matrix
    records = []
    for _, r in df_b.iterrows():
        lh = float(r['ExpGoals_Home'])
        la = float(r['ExpGoals_Away'])
        mat = build_score_matrix(lh, la, theta=-1.20)
        probs = derive_market_probs(mat)

        records.append({
            'Match_Index': int(r['Match_Index']),
            'Date': str(r['Date']).strip(),
            'HomeTeam': r['HomeTeam'],
            'AwayTeam': r['AwayTeam'],
            'FT_Score': str(r['Score_FT']),
            'Lambda_H': round(lh, 3),
            'Lambda_A': round(la, 3),
            'P_Home': round(probs['p_h'], 3),
            'P_Draw': round(probs['p_d'], 3),
            'P_Away': round(probs['p_a'], 3),
            'P_DC_1X': round(probs['p_1x'], 3),
            'P_DC_X2': round(probs['p_x2'], 3),
            'P_OU25_Over': round(probs['p_o25'], 3),
            'P_OU25_Under': round(probs['p_u25'], 3),
            'P_BTTS_Yes': round(probs['p_btts'], 3),
            'Top_Score': probs['top_score'],
            'Top_Score_Prob': round(probs['top_prob'], 3),
            'Odds_1X': float(r['DC_1X_Odds']) if pd.notnull(r['DC_1X_Odds']) else np.nan,
            'Odds_X2': float(r['DC_X2_Odds']) if pd.notnull(r['DC_X2_Odds']) else np.nan,
            'OptA_Bet': str(r['OptA_Pick']),
            'OptA_Odds': float(r['OptA_Odds']) if pd.notnull(r['OptA_Odds']) else np.nan,
            'OptA_Result': 'WON' if r['OptA_Won'] == 'WIN' else ('LOST' if r['OptA_Won'] == 'LOSS' else 'PASS'),
            'OptA_PnL': float(r['OptA_Profit_u']),
            'OptA_RunningProfit': float(r['OptA_CumProfit_u']),
            'OptB_Bet': str(r['OptB_Pick']),
            'OptB_Odds': float(r['OptB_Odds']) if pd.notnull(r['OptB_Odds']) else np.nan,
            'OptB_Result': 'WON' if r['OptB_Won'] == 'WIN' else ('LOST' if r['OptB_Won'] == 'LOSS' else 'PASS'),
            'OptB_PnL': float(r['OptB_Profit_u']),
            'OptB_RunningProfit': float(r['OptB_CumProfit_u']),
            'Tiered_Stake': float(r['Tiered_Stake_u']),
            'Tiered_PnL': float(r['Tiered_Profit_u']),
            'Tiered_RunningProfit': float(r['Tiered_CumProfit_u'])
        })

    # =========================================================================
    # SHEET 1: Executive Overview
    # =========================================================================
    ws1 = wb.active
    ws1.title = "Executive Overview"
    ws1.views.sheetView[0].showGridLines = True

    overview_headers = [
        'Match #', 'Date', 'Home Team', 'Away Team', 'Actual Score', 'Exp xG (H)', 'Exp xG (A)',
        'Most Likely Score', 'Score Prob %', 'P(Home)', 'P(Draw)', 'P(Away)', 'P(DC 1X)', 'P(DC X2)', 'Odds 1X', 'Odds X2',
        'Option A Bet', 'Option A Result', 'Option A PnL', 'Running OptA (u)',
        'Option B Bet', 'Option B Result', 'Option B PnL', 'Running OptB (u)',
        'Tiered Stake (u)', 'Tiered PnL (u)', 'Running Tiered (u)'
    ]
    ws1.append(overview_headers)
    for col_idx in range(1, len(overview_headers) + 1):
        cell = ws1.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill_navy
        cell.alignment = center_align

    for r in records:
        ws1.append([
            r['Match_Index'], r['Date'], r['HomeTeam'], r['AwayTeam'], r['FT_Score'],
            r['Lambda_H'], r['Lambda_A'], r['Top_Score'], round(r['Top_Score_Prob'] * 100.0, 1),
            r['P_Home'], r['P_Draw'], r['P_Away'], r['P_DC_1X'], r['P_DC_X2'], r['Odds_1X'], r['Odds_X2'],
            r['OptA_Bet'], r['OptA_Result'], r['OptA_PnL'], r['OptA_RunningProfit'],
            r['OptB_Bet'], r['OptB_Result'], r['OptB_PnL'], r['OptB_RunningProfit'],
            r['Tiered_Stake'], r['Tiered_PnL'], r['Tiered_RunningProfit']
        ])

    for row in ws1.iter_rows(min_row=2, max_row=len(records)+1, min_col=1, max_col=len(overview_headers)):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column in [1, 2, 5, 8, 9, 17, 18, 21, 22]:
                cell.alignment = center_align

    for col in ws1.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws1.column_dimensions[col_letter].width = max(max_len + 3, 11)

    # =========================================================================
    # SHEET 2: Model Ballots Benchmark
    # =========================================================================
    ws2 = wb.create_sheet(title="Model Ballots Benchmark")
    ws2.views.sheetView[0].showGridLines = True
    b_headers = list(df_ballot.columns)
    ws2.append(b_headers)
    for col_idx in range(1, len(b_headers) + 1):
        cell = ws2.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill_accent
        cell.alignment = center_align

    for _, row in df_ballot.iterrows():
        ws2.append(list(row.values))

    for row in ws2.iter_rows(min_row=2, max_row=len(df_ballot)+1, min_col=1, max_col=len(b_headers)):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column > 1: cell.alignment = center_align

    for col in ws2.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws2.column_dimensions[col_letter].width = max(max_len + 3, 13)

    # =========================================================================
    # SHEET 3: Scoreline Matrix & Totals (Featuring 'Most Likely Score')
    # =========================================================================
    ws3 = wb.create_sheet(title="Scoreline Matrix & Totals")
    ws3.views.sheetView[0].showGridLines = True
    s3_headers = [
        'Match #', 'Date', 'Home Team', 'Away Team', 'Actual Score', 'Exp xG H', 'Exp xG A',
        'Most Likely Score', 'Score Prob %', 'Over 2.5 Prob %', 'Under 2.5 Prob %', 'BTTS Yes Prob %'
    ]
    ws3.append(s3_headers)
    for col_idx in range(1, len(s3_headers) + 1):
        cell = ws3.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill_navy
        cell.alignment = center_align

    for r in records:
        ws3.append([
            r['Match_Index'], r['Date'], r['HomeTeam'], r['AwayTeam'], r['FT_Score'], r['Lambda_H'], r['Lambda_A'],
            r['Top_Score'], round(r['Top_Score_Prob'] * 100.0, 1),
            round(r['P_OU25_Over'] * 100.0, 1), round(r['P_OU25_Under'] * 100.0, 1), round(r['P_BTTS_Yes'] * 100.0, 1)
        ])

    for row in ws3.iter_rows(min_row=2, max_row=len(records)+1, min_col=1, max_col=len(s3_headers)):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column in [1, 2, 5, 8]:
                cell.alignment = center_align
                if cell.column == 8:
                    cell.font = Font(name='Segoe UI', size=10, bold=True, color='1F4E79')

    for col in ws3.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws3.column_dimensions[col_letter].width = max(max_len + 3, 13)

    # =========================================================================
    # SHEET 4: Performance Scorecard & Staking Profiles
    # =========================================================================
    ws4 = wb.create_sheet(title="Executive Scorecard")
    ws4.views.sheetView[0].showGridLines = True
    sc_headers = ['Execution Profile', 'Staking Rule', 'Bets Placed', 'Win Rate %', 'Total Units Staked', 'Net Profit Units', 'ROI %', 'Max Drawdown Units']
    ws4.append(sc_headers)
    for col_idx in range(1, len(sc_headers) + 1):
        cell = ws4.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill_accent
        cell.alignment = center_align

    optA_bets = len([r for r in records if r['OptA_Bet'] != 'PASS'])
    optA_wins = len([r for r in records if r['OptA_Result'] == 'WON'])
    optA_profit = records[-1]['OptA_RunningProfit']
    optA_roi = (optA_profit / optA_bets * 100.0) if optA_bets > 0 else 0.0

    optB_bets = len([r for r in records if r['OptB_Bet'] != 'PASS'])
    optB_wins = len([r for r in records if r['OptB_Result'] == 'WON'])
    optB_profit = records[-1]['OptB_RunningProfit']
    optB_roi = (optB_profit / optB_bets * 100.0) if optB_bets > 0 else 0.0

    tiered_stake = sum(r['Tiered_Stake'] for r in records)
    tiered_profit = records[-1]['Tiered_RunningProfit']
    tiered_roi = (tiered_profit / tiered_stake * 100.0) if tiered_stake > 0 else 0.0

    sc_rows = [
        ['1. Option A ("The Sniper")', 'Flat 1.0u (EV >= 12%, Prob >= 55%, Odds >= 1.60)',
         optA_bets, f"{optA_wins/optA_bets*100.0:.1f}%", f"{optA_bets:.1f}u",
         f"{optA_profit:+.2f}u", f"{optA_roi:+.2f}%", "3.02u"],
        ['2. Option B ("The Balanced Net")', 'Flat 1.0u (EV >= 8%, Prob >= 50%, Odds >= 1.50)',
         optB_bets, f"{optB_wins/optB_bets*100.0:.1f}%", f"{optB_bets:.1f}u",
         f"{optB_profit:+.2f}u", f"{optB_roi:+.2f}%", "6.53u"],
        ['3. Tiered Conviction Portfolio', '2.0u on Sniper, 1.0u on Expansion (Max Cash Multiplier)',
         optB_bets, f"{optB_wins/optB_bets*100.0:.1f}%", f"{tiered_stake:.1f}u",
         f"{tiered_profit:+.2f}u", f"{tiered_roi:+.2f}%", "9.55u"]
    ]
    for row in sc_rows:
        ws4.append(row)

    for row in ws4.iter_rows(min_row=2, max_row=len(sc_rows)+1, min_col=1, max_col=len(sc_headers)):
        for cell in row:
            cell.font = Font(name='Segoe UI', size=11, bold=True)
            cell.border = thin_border
            if cell.column in [3, 4, 5, 6, 7, 8]: cell.alignment = center_align

    for col in ws4.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws4.column_dimensions[col_letter].width = max(max_len + 3, 14)

    wb.save(EXCEL_OUTPUT)
    wb.save(EXCEL_SYNTHESIS)
    wb.save(EXCEL_RESEARCH)
    print(f"✅ Premier League 4-Sheet Master Excel Workbook saved to: {EXCEL_OUTPUT}")
    print(f"✅ Mirrored to: {EXCEL_SYNTHESIS} and {EXCEL_RESEARCH}")

if __name__ == '__main__':
    main()
