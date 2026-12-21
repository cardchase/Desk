"""
evaluate_totals_and_btts_strike_rate_optimization.py
Comprehensive multi-league quantitative study on:
1. Impact of Probability Hurdle Gates (P_min >= 0.45, 0.48, 0.50, 0.52, 0.55) on Over/Under 2.5 and BTTS strike rates.
2. Quantifying the trade-off between Strike Rate, Bet Volume, Net Profit, and ROI across EPL, UEL, UECL, and UCL.
"""

import openpyxl
import pandas as pd
import numpy as np

master_wbs = {
    'EPL': {
        'wb': 'sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx',
        'test': 'sports/soccer/leagues/england/premier_league/data/test_slate_300.csv'
    },
    'UEL': {
        'wb': 'sports/soccer/leagues/europe/europa_league/reports/europa_league_season_audit_300_matches.xlsx',
        'test': 'sports/soccer/leagues/europe/europa_league/data/test_slate_300.csv'
    },
    'UECL': {
        'wb': 'sports/soccer/leagues/europe/conference_league/reports/conference_league_season_audit_300_matches.xlsx',
        'test': 'sports/soccer/leagues/europe/conference_league/data/test_slate_300.csv'
    },
    'UCL': {
        'wb': 'sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx',
        'test': 'sports/soccer/leagues/europe/champions_league/data/test_slate_300.csv'
    }
}

print("=" * 105)
print("EXPERIMENT 1: OVER / UNDER 2.5 STRIKE RATE OPTIMIZATION VIA PROBABILITY HURDLES")
print("Standard: EV >= 5% combined with Probability Floor P_min")
print("=" * 105)

for lg, paths in master_wbs.items():
    df_test = pd.read_csv(paths['test'])
    hg = df_test['FT_HomeScore'].astype(int).values
    ag = df_test['FT_AwayScore'].astype(int).values
    act_over = (hg + ag > 2.5)
    
    wb = openpyxl.load_workbook(paths['wb'], data_only=True)
    ws = wb['Scoreline Matrix & Totals']
    p_over = [float(ws.cell(r, 10).value) / 100.0 for r in range(2, 302)]
    p_under = [float(ws.cell(r, 11).value) / 100.0 for r in range(2, 302)]
    wb.close()
    
    o_over = df_test['OU25_Over'].values
    o_under = df_test['OU25_Under'].values
    
    print(f"\n📊 --- {lg} OVER/UNDER 2.5 STRIKE RATE PROFILE (300 Fixtures) ---")
    print(f"{'Filter Gate':<14} | {'Total Bets':<10} | {'Wins':<6} | {'Strike Rate %':<14} | {'Net PnL (u)':<12} | {'ROI %':<10} | {'Over (Bets/SR%)':<18} | {'Under (Bets/SR%)':<18}")
    print("-" * 115)
    
    for p_min in [0.00, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55]:
        b, w, pnl = 0, 0, 0.0
        b_o, w_o, pnl_o = 0, 0, 0.0
        b_u, w_u, pnl_u = 0, 0, 0.0
        
        for i in range(300):
            if pd.isnull(o_over[i]) or pd.isnull(o_under[i]): continue
            po, pu = p_over[i], p_under[i]
            oo, ou = o_over[i], o_under[i]
            
            # Check Over
            if po >= p_min and (po * oo >= 1.05):
                b += 1; b_o += 1
                if act_over[i]:
                    w += 1; w_o += 1; pnl += (oo - 1.0); pnl_o += (oo - 1.0)
                else:
                    pnl -= 1.0; pnl_o -= 1.0
            # Check Under
            elif pu >= p_min and (pu * ou >= 1.05):
                b += 1; b_u += 1
                if not act_over[i]:
                    w += 1; w_u += 1; pnl += (ou - 1.0); pnl_u += (ou - 1.0)
                else:
                    pnl -= 1.0; pnl_u -= 1.0
                    
        sr = (w / b * 100.0) if b else 0.0
        roi = (pnl / b * 100.0) if b else 0.0
        sr_o = (w_o / b_o * 100.0) if b_o else 0.0
        sr_u = (w_u / b_u * 100.0) if b_u else 0.0
        label = f"P >= {p_min:.2f}" if p_min > 0 else "None (Raw EV)"
        print(f"{label:<14} | {b:10d} | {w:6d} | {sr:12.2f}% | {pnl:+10.2f}u | {roi:+8.2f}% | {b_o:3d} ({sr_o:5.1f}%)       | {b_u:3d} ({sr_u:5.1f}%)")

print("\n" + "=" * 105)
print("EXPERIMENT 2: BOTH TEAMS TO SCORE (BTTS) STRIKE RATE OPTIMIZATION")
print("Standard: EV >= 5% combined with Probability Floor P_min")
print("=" * 105)

for lg, paths in master_wbs.items():
    df_test = pd.read_csv(paths['test'])
    hg = df_test['FT_HomeScore'].astype(int).values
    ag = df_test['FT_AwayScore'].astype(int).values
    act_btts = (hg > 0) & (ag > 0)
    
    wb = openpyxl.load_workbook(paths['wb'], data_only=True)
    ws = wb['Scoreline Matrix & Totals']
    p_yes = [float(ws.cell(r, 12).value) / 100.0 for r in range(2, 302)]
    p_no = [1.0 - py for py in p_yes]
    wb.close()
    
    o_by = df_test['BTTS_Yes'].values
    o_bn = df_test['BTTS_No'].values
    
    print(f"\n📊 --- {lg} BTTS STRIKE RATE PROFILE (300 Fixtures) ---")
    print(f"{'Filter Gate':<14} | {'Total Bets':<10} | {'Wins':<6} | {'Strike Rate %':<14} | {'Net PnL (u)':<12} | {'ROI %':<10} | {'Yes (Bets/SR%)':<18} | {'No (Bets/SR%)':<18}")
    print("-" * 115)
    
    for p_min in [0.00, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55]:
        b, w, pnl = 0, 0, 0.0
        b_y, w_y = 0, 0
        b_n, w_n = 0, 0
        
        for i in range(300):
            if pd.isnull(o_by[i]) or pd.isnull(o_bn[i]): continue
            py, pn = p_yes[i], p_no[i]
            oy, on = o_by[i], o_bn[i]
            
            # Check BTTS Yes
            if py >= p_min and (py * oy >= 1.05):
                b += 1; b_y += 1
                if act_btts[i]:
                    w += 1; w_y += 1; pnl += (oy - 1.0)
                else:
                    pnl -= 1.0
            # Check BTTS No
            elif pn >= p_min and (pn * on >= 1.05):
                b += 1; b_n += 1
                if not act_btts[i]:
                    w += 1; w_n += 1; pnl += (on - 1.0)
                else:
                    pnl -= 1.0
                    
        sr = (w / b * 100.0) if b else 0.0
        roi = (pnl / b * 100.0) if b else 0.0
        sr_y = (w_y / b_y * 100.0) if b_y else 0.0
        sr_n = (w_n / b_n * 100.0) if b_n else 0.0
        label = f"P >= {p_min:.2f}" if p_min > 0 else "None (Raw EV)"
        print(f"{label:<14} | {b:10d} | {w:6d} | {sr:12.2f}% | {pnl:+10.2f}u | {roi:+8.2f}% | {b_y:3d} ({sr_y:5.1f}%)       | {b_n:3d} ({sr_n:5.1f}%)")
