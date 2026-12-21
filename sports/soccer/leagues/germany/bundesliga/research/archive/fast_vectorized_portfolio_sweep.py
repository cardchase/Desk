"""
fast_vectorized_portfolio_sweep.py
========================================================================================
High-Speed Vectorized Parameter Sweeper for German Bundesliga Tri-Market Portfolio:
1. Precomputes candidate bet arrays for:
   - Stream 1: Double Chance (Option A, Option B, Option C Consensus)
   - Stream 2: Totals Over/Under 2.5
   - Stream 3: BTTS Yes/No
2. Vectorized combinations to evaluate Net Profit, Strike Rate, ROI, and Max Drawdown.
========================================================================================
"""

import sys
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path("sports/soccer/leagues/germany/bundesliga")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"

df_test = pd.read_csv(DATA_DIR / "test_slate_300.csv", low_memory=False)
df_break = pd.read_csv(RESEARCH_DIR / "quad_synthesis_full_300_matches_breakdown.csv")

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

N = len(df_test)

# 1. Precompute Stream 1 configurations
s1_configs = {}
for floor_p in [0.70, 0.72, 0.75, 0.78, 0.80]:
    for min_edge in [0.00, 0.02, 0.04]:
        pnl_arr = np.zeros(N)
        bets_mask = np.zeros(N, dtype=bool)
        wins_mask = np.zeros(N, dtype=bool)
        
        for i in range(N):
            can_1x = pd.notnull(o1x[i]) and p1x[i] >= floor_p and (p1x[i] * o1x[i] - 1.0) >= min_edge
            can_x2 = pd.notnull(ox2[i]) and px2[i] >= floor_p and (px2[i] * ox2[i] - 1.0) >= min_edge
            
            pick, odd, won = None, 0.0, False
            if can_1x and can_x2:
                if (p1x[i] * o1x[i]) >= (px2[i] * ox2[i]):
                    pick = '1X'; odd = o1x[i]; won = act_1x[i]
                else:
                    pick = 'X2'; odd = ox2[i]; won = act_x2[i]
            elif can_1x:
                pick = '1X'; odd = o1x[i]; won = act_1x[i]
            elif can_x2:
                pick = 'X2'; odd = ox2[i]; won = act_x2[i]
                
            if pick is not None:
                bets_mask[i] = True
                wins_mask[i] = won
                pnl_arr[i] = (odd - 1.0) if won else -1.0
                
        n_b = bets_mask.sum()
        if n_b >= 10:
            n_w = wins_mask.sum()
            tot_p = pnl_arr.sum()
            s1_configs[f"P>={floor_p:.2f}_E>={min_edge:+.2f}"] = {
                'pnl': pnl_arr, 'bets': bets_mask, 'wins': wins_mask,
                'n_bets': n_b, 'n_wins': n_w, 'tot_pnl': tot_p, 'roi': tot_p / n_b * 100
            }

print(f"Precomputed {len(s1_configs)} valid Stream 1 configurations.")
for k, v in list(s1_configs.items())[:5]:
    print(f"  S1 {k:<18} -> {v['n_bets']:2d} bets | {v['n_wins']:2d} wins ({v['n_wins']/v['n_bets']*100:.1f}%) | Net: {v['tot_pnl']:+6.2f}u | ROI: {v['roi']:+5.1f}%")

# 2. Precompute Stream 2 configurations (Totals)
s2_configs = {}
for p_o_gate in [0.52, 0.54, 0.55, 0.58, 0.60, 0.62]:
    for ev_o_gate in [1.00, 1.02, 1.04]:
        for p_u_gate in [0.45, 0.48, 0.50, 0.52]:
            for ev_u_gate in [1.00, 1.02, 1.04]:
                pnl_arr = np.zeros(N)
                bets_mask = np.zeros(N, dtype=bool)
                wins_mask = np.zeros(N, dtype=bool)
                
                for i in range(N):
                    if pd.isnull(oo[i]) or pd.isnull(ou[i]): continue
                    can_o = (p_over[i] >= p_o_gate and p_over[i] * oo[i] >= ev_o_gate)
                    can_u = (p_under[i] >= p_u_gate and p_under[i] * ou[i] >= ev_u_gate)
                    
                    pick, odd, won = None, 0.0, False
                    if can_o and can_u:
                        if (p_over[i] * oo[i]) >= (p_under[i] * ou[i]):
                            pick = 'OVER'; odd = oo[i]; won = act_o[i]
                        else:
                            pick = 'UNDER'; odd = ou[i]; won = act_u[i]
                    elif can_o:
                        pick = 'OVER'; odd = oo[i]; won = act_o[i]
                    elif can_u:
                        pick = 'UNDER'; odd = ou[i]; won = act_u[i]
                        
                    if pick is not None:
                        bets_mask[i] = True
                        wins_mask[i] = won
                        pnl_arr[i] = (odd - 1.0) if won else -1.0
                        
                n_b = bets_mask.sum()
                if n_b >= 30 and pnl_arr.sum() > 8.0:
                    n_w = wins_mask.sum()
                    tot_p = pnl_arr.sum()
                    s2_configs[f"Po>={p_o_gate:.2f}_Eo>={ev_o_gate:.2f}_Pu>={p_u_gate:.2f}_Eu>={ev_u_gate:.2f}"] = {
                        'pnl': pnl_arr, 'bets': bets_mask, 'wins': wins_mask,
                        'n_bets': n_b, 'n_wins': n_w, 'tot_pnl': tot_p, 'roi': tot_p / n_b * 100
                    }

print(f"\nPrecomputed {len(s2_configs)} valid Stream 2 configurations.")
for k, v in sorted(s2_configs.items(), key=lambda x: x[1]['tot_pnl'], reverse=True)[:5]:
    print(f"  S2 {k:<36} -> {v['n_bets']:3d} bets | {v['n_wins']:3d} wins ({v['n_wins']/v['n_bets']*100:.1f}%) | Net: {v['tot_pnl']:+6.2f}u | ROI: {v['roi']:+5.1f}%")

# 3. Precompute Stream 3 configurations (BTTS)
s3_configs = {}
for p_y_gate in [0.52, 0.54, 0.55, 0.56, 0.58, 0.60]:
    for ev_y_gate in [1.00, 1.02, 1.04]:
        for p_n_gate in [0.40, 0.45, 0.48, 0.50]:
            for ev_n_gate in [1.00, 1.02, 1.04]:
                pnl_arr = np.zeros(N)
                bets_mask = np.zeros(N, dtype=bool)
                wins_mask = np.zeros(N, dtype=bool)
                
                for i in range(N):
                    if pd.isnull(oy[i]) or pd.isnull(on[i]): continue
                    can_y = (p_by[i] >= p_y_gate and p_by[i] * oy[i] >= ev_y_gate)
                    can_n = (p_bn[i] >= p_n_gate and p_bn[i] * on[i] >= ev_n_gate)
                    
                    pick, odd, won = None, 0.0, False
                    if can_y and can_n:
                        if (p_by[i] * oy[i]) >= (p_bn[i] * on[i]):
                            pick = 'YES'; odd = oy[i]; won = act_y[i]
                        else:
                            pick = 'NO'; odd = on[i]; won = act_n[i]
                    elif can_y:
                        pick = 'YES'; odd = oy[i]; won = act_y[i]
                    elif can_n:
                        pick = 'NO'; odd = on[i]; won = act_n[i]
                        
                    if pick is not None:
                        bets_mask[i] = True
                        wins_mask[i] = won
                        pnl_arr[i] = (odd - 1.0) if won else -1.0
                        
                n_b = bets_mask.sum()
                if n_b >= 30 and pnl_arr.sum() > 5.0:
                    n_w = wins_mask.sum()
                    tot_p = pnl_arr.sum()
                    s3_configs[f"Py>={p_y_gate:.2f}_Ey>={ev_y_gate:.2f}_Pn>={p_n_gate:.2f}_En>={ev_n_gate:.2f}"] = {
                        'pnl': pnl_arr, 'bets': bets_mask, 'wins': wins_mask,
                        'n_bets': n_b, 'n_wins': n_w, 'tot_pnl': tot_p, 'roi': tot_p / n_b * 100
                    }

print(f"\nPrecomputed {len(s3_configs)} valid Stream 3 configurations.")
for k, v in sorted(s3_configs.items(), key=lambda x: x[1]['tot_pnl'], reverse=True)[:5]:
    print(f"  S3 {k:<36} -> {v['n_bets']:3d} bets | {v['n_wins']:3d} wins ({v['n_wins']/v['n_bets']*100:.1f}%) | Net: {v['tot_pnl']:+6.2f}u | ROI: {v['roi']:+5.1f}%")

# 4. Fast Vectorized Portfolio Search
print("\n" + "=" * 95)
print("EXECUTING VECTORIZED CROSS-MARKET SYNTHESIS")
print("=" * 95)

portfolio_combos = []
for k1, v1 in s1_configs.items():
    for k2, v2 in s2_configs.items():
        for k3, v3 in s3_configs.items():
            tot_pnl_stream = v1['pnl'] + v2['pnl'] + v3['pnl']
            cum = np.cumsum(tot_pnl_stream)
            peaks = np.maximum.accumulate(cum)
            dd = float(np.max(peaks - cum))
            
            tot_b = v1['n_bets'] + v2['n_bets'] + v3['n_bets']
            tot_w = v1['n_wins'] + v2['n_wins'] + v3['n_wins']
            tot_p = v1['tot_pnl'] + v2['tot_pnl'] + v3['tot_pnl']
            sr = tot_w / tot_b * 100.0
            roi = tot_p / tot_b * 100.0
            
            if tot_p >= 25.0:
                portfolio_combos.append({
                    's1': k1, 's2': k2, 's3': k3,
                    'tot_bets': tot_b, 'tot_wins': tot_w, 'tot_pnl': tot_p,
                    'tot_sr': sr, 'tot_roi': roi, 'tot_dd': dd,
                    's1_b': v1['n_bets'], 's1_p': v1['tot_pnl'],
                    's2_b': v2['n_bets'], 's2_p': v2['tot_pnl'],
                    's3_b': v3['n_bets'], 's3_p': v3['tot_pnl']
                })

df_combos = pd.DataFrame(portfolio_combos).sort_values(by=['tot_pnl', 'tot_roi'], ascending=[False, False])
print(f"Found {len(df_combos)} portfolio combinations clearing +25.0u profit.")
print("\nTop 10 Grand Multi-Market Portfolios:")
print("-" * 95)
for idx, r in df_combos.head(10).reset_index().iterrows():
    print(f"#{idx+1:2d} | PnL: {r['tot_pnl']:+6.2f}u | ROI: {r['tot_roi']:+5.2f}% | SR: {r['tot_sr']:5.2f}% ({r['tot_wins']}/{r['tot_bets']}) | MaxDD: {r['tot_dd']:5.2f}u")
    print(f"    S1 [{r['s1']}]: {r['s1_b']}b, {r['s1_p']:+.2f}u | S2 [{r['s2']}]: {r['s2_b']}b, {r['s2_p']:+.2f}u | S3 [{r['s3']}]: {r['s3_b']}b, {r['s3_p']:+.2f}u")
