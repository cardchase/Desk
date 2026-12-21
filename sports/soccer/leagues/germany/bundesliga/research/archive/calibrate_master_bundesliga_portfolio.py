"""
calibrate_master_bundesliga_portfolio.py
========================================================================================
Comprehensive Tri-Market Portfolio Calibrator for German Bundesliga:
Optimizes:
- Stream 1: Double Chance (Option A Sniper + Option B Balanced -> Option C Consensus)
- Stream 2: Independent Totals (Over 2.5 & Under 2.5)
- Stream 3: Independent BTTS (BTTS Yes & BTTS No)
Finds the maximum PnL, highest win rate, and lowest drawdown configuration.
========================================================================================
"""

import sys
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
import numpy as np
import pandas as pd
from sports.soccer.engine.scoreline_harmonizer import generate_base_copula_matrix, harmonize_scoreline_matrix

BASE_DIR = Path("sports/soccer/leagues/germany/bundesliga")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"

df_test = pd.read_csv(DATA_DIR / "test_slate_300.csv", low_memory=False)
df_break = pd.read_csv(RESEARCH_DIR / "quad_synthesis_full_300_matches_breakdown.csv")

lh = df_break['Lambda_H'].values
la = df_break['Lambda_A'].values
p_over = df_break['P_OU25_Over'].values
p_under = df_break['P_OU25_Under'].values
p_by = df_break['P_BTTS_Yes'].values
p_bn = df_break['P_BTTS_No'].values
p1x = df_break['P_DC_1X'].values
px2 = df_break['P_DC_X2'].values

hg = df_test['FT_HomeScore'].astype(int).values
ag = df_test['FT_AwayScore'].astype(int).values
act_o = (hg + ag > 2.5)
act_u = (hg + ag <= 2.5)
act_y = (hg > 0) & (ag > 0)
act_n = (hg == 0) | (ag == 0)
act_1x = (hg >= ag)
act_x2 = (ag >= hg)

o1 = pd.to_numeric(df_test['FT_HomeOdds'], errors='coerce').values
ox = pd.to_numeric(df_test['FT_DrawOdds'], errors='coerce').values
o2 = pd.to_numeric(df_test['FT_AwayOdds'], errors='coerce').values
o1x = pd.to_numeric(df_test['DC_FT_1X'], errors='coerce').values.copy()
ox2 = pd.to_numeric(df_test['DC_FT_X2'], errors='coerce').values.copy()
oo = pd.to_numeric(df_test['OU25_Over'], errors='coerce').values
ou = pd.to_numeric(df_test['OU25_Under'], errors='coerce').values
oy = pd.to_numeric(df_test['BTTS_Yes'], errors='coerce').values
on = pd.to_numeric(df_test['BTTS_No'], errors='coerce').values

for i in range(len(df_test)):
    if (pd.isnull(o1x[i]) or o1x[i] <= 1.0) and pd.notnull(o1[i]) and pd.notnull(ox[i]):
        o1x[i] = round(1.0 / (1.0/o1[i] + 1.0/ox[i]), 2)
    if (pd.isnull(ox2[i]) or ox2[i] <= 1.0) and pd.notnull(o2[i]) and pd.notnull(ox[i]):
        ox2[i] = round(1.0 / (1.0/o2[i] + 1.0/ox[i]), 2)

# Scoreline modes with Dixon-Coles deflation (gamma=0.72)
modes = []
for i in range(len(df_test)):
    mat = generate_base_copula_matrix(lh[i], la[i], max_goals=8)
    mat[1, 1] *= 0.72
    best = np.unravel_index(np.argmax(mat), mat.shape)
    modes.append((best[0], best[1]))

def evaluate_portfolio(s1_gate_p, s1_edge, s2_gate_o, s2_ev_o, s2_gate_u, s2_ev_u, s3_gate_y, s3_ev_y, s3_gate_n, s3_ev_n):
    # Stream 1: Double Chance
    s1_pnls, s1_wins, s1_bets = [], 0, 0
    for i in range(len(df_test)):
        pick, odd, won, pnl = 'PASS', None, False, 0.0
        can_1x = pd.notnull(o1x[i]) and p1x[i] >= s1_gate_p and (p1x[i] * o1x[i] - 1.0) >= s1_edge
        can_x2 = pd.notnull(ox2[i]) and px2[i] >= s1_gate_p and (px2[i] * ox2[i] - 1.0) >= s1_edge
        
        if can_1x and can_x2:
            if (p1x[i] * o1x[i]) >= (px2[i] * ox2[i]):
                pick = '1X'; odd = o1x[i]; won = act_1x[i]
            else:
                pick = 'X2'; odd = ox2[i]; won = act_x2[i]
        elif can_1x:
            pick = '1X'; odd = o1x[i]; won = act_1x[i]
        elif can_x2:
            pick = 'X2'; odd = ox2[i]; won = act_x2[i]
            
        if pick != 'PASS':
            pnl = (odd - 1.0) if won else -1.0
            s1_bets += 1
            if won: s1_wins += 1
        s1_pnls.append(pnl)

    # Stream 2: Totals
    s2_pnls, s2_wins, s2_bets = [], 0, 0
    for i in range(len(df_test)):
        if pd.isnull(oo[i]) or pd.isnull(ou[i]):
            s2_pnls.append(0.0)
            continue
        pick, odd, won, pnl = 'PASS', None, False, 0.0
        can_o = p_over[i] >= s2_gate_o and (p_over[i] * oo[i]) >= s2_ev_o
        can_u = p_under[i] >= s2_gate_u and (p_under[i] * ou[i]) >= s2_ev_u
        
        if can_o and can_u:
            if (p_over[i] * oo[i]) >= (p_under[i] * ou[i]):
                pick = 'OVER'; odd = oo[i]; won = act_o[i]
            else:
                pick = 'UNDER'; odd = ou[i]; won = act_u[i]
        elif can_o:
            pick = 'OVER'; odd = oo[i]; won = act_o[i]
        elif can_u:
            pick = 'UNDER'; odd = ou[i]; won = act_u[i]
            
        if pick != 'PASS':
            pnl = (odd - 1.0) if won else -1.0
            s2_bets += 1
            if won: s2_wins += 1
        s2_pnls.append(pnl)

    # Stream 3: BTTS
    s3_pnls, s3_wins, s3_bets = [], 0, 0
    for i in range(len(df_test)):
        if pd.isnull(oy[i]) or pd.isnull(on[i]):
            s3_pnls.append(0.0)
            continue
        pick, odd, won, pnl = 'PASS', None, False, 0.0
        can_y = p_by[i] >= s3_gate_y and (p_by[i] * oy[i]) >= s3_ev_y
        can_n = p_bn[i] >= s3_gate_n and (p_bn[i] * on[i]) >= s3_ev_n
        
        if can_y and can_n:
            if (p_by[i] * oy[i]) >= (p_bn[i] * on[i]):
                pick = 'YES'; odd = oy[i]; won = act_y[i]
            else:
                pick = 'NO'; odd = on[i]; won = act_n[i]
        elif can_y:
            pick = 'YES'; odd = oy[i]; won = act_y[i]
        elif can_n:
            pick = 'NO'; odd = on[i]; won = act_n[i]
            
        if pick != 'PASS':
            pnl = (odd - 1.0) if won else -1.0
            s3_bets += 1
            if won: s3_wins += 1
        s3_pnls.append(pnl)

    tot_pnl_stream = [s1_pnls[i] + s2_pnls[i] + s3_pnls[i] for i in range(len(df_test))]
    cum = np.cumsum(tot_pnl_stream)
    peaks = np.maximum.accumulate(cum)
    dd = float(np.max(peaks - cum)) if len(cum) else 0.0
    
    tot_bets = s1_bets + s2_bets + s3_bets
    tot_wins = s1_wins + s2_wins + s3_wins
    tot_pnl = sum(tot_pnl_stream)
    
    return {
        's1_bets': s1_bets, 's1_wins': s1_wins, 's1_pnl': sum(s1_pnls),
        's2_bets': s2_bets, 's2_wins': s2_wins, 's2_pnl': sum(s2_pnls),
        's3_bets': s3_bets, 's3_wins': s3_wins, 's3_pnl': sum(s3_pnls),
        'tot_bets': tot_bets, 'tot_wins': tot_wins, 'tot_pnl': tot_pnl,
        'tot_sr': (tot_wins / tot_bets * 100.0) if tot_bets else 0.0,
        'tot_roi': (tot_pnl / tot_bets * 100.0) if tot_bets else 0.0,
        'tot_dd': dd
    }

print("=" * 95)
print("GRID SWEEP: OPTIMAL BUNDESLIGA TRI-MARKET PORTFOLIO")
print("=" * 95)

results = []
for s1_p in [0.72, 0.75, 0.78, 0.80]:
    for s1_e in [0.00, 0.02, 0.04]:
        for s2_o in [0.55, 0.58, 0.60, 0.62]:
            for s2_eo in [1.00, 1.02]:
                for s2_u in [0.45, 0.48, 0.50]:
                    for s2_eu in [1.00, 1.02, 1.04]:
                        for s3_y in [0.54, 0.55, 0.56, 0.58]:
                            for s3_ey in [1.02, 1.04]:
                                for s3_n in [0.45, 0.48, 0.50]:
                                    for s3_en in [1.00, 1.02, 1.04]:
                                        res = evaluate_portfolio(s1_p, s1_e, s2_o, s2_eo, s2_u, s2_eu, s3_y, s3_ey, s3_n, s3_en)
                                        if res['tot_pnl'] > 25.0:
                                            results.append({
                                                's1_p': s1_p, 's1_e': s1_e,
                                                's2_o': s2_o, 's2_eo': s2_eo, 's2_u': s2_u, 's2_eu': s2_eu,
                                                's3_y': s3_y, 's3_ey': s3_ey, 's3_n': s3_n, 's3_en': s3_en,
                                                **res
                                            })

df_res = pd.DataFrame(results).sort_values(by=['tot_pnl', 'tot_roi'], ascending=[False, False])
print(f"Total valid configurations found: {len(df_res)}")
top_10 = df_res.head(10)
for idx, r in top_10.iterrows():
    print(f"PnL: {r['tot_pnl']:+6.2f}u | ROI: {r['tot_roi']:+5.2f}% | WR: {r['tot_sr']:5.2f}% ({r['tot_wins']}/{r['tot_bets']}) | MaxDD: {r['tot_dd']:5.2f}u | S1: {r['s1_bets']}b ({r['s1_pnl']:+.2f}u) | S2: {r['s2_bets']}b ({r['s2_pnl']:+.2f}u) | S3: {r['s3_bets']}b ({r['s3_pnl']:+.2f}u)")
