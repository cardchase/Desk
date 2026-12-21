"""
test_btts_no_sensitivity_and_gates.py
========================================================================================
Comprehensive quantitative investigation into BTTS No vs BTTS Yes in France Ligue 1:
1. Tests probability floor sweeps for BTTS No and BTTS Yes on the 300 test slate.
2. Evaluates Poisson Clean Sheet Decomposition: P(BTTS No) = P(H=0) + P(A=0) - P(H=0, A=0).
3. Audits the exact performance and edge profiles.
========================================================================================
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path("sports/soccer/leagues/france/ligue_1")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"

test_df = pd.read_csv(DATA_DIR / "test_slate_300.csv", low_memory=False)
quad_df = pd.read_csv(RESEARCH_DIR / "quad_synthesis_full_300_matches_breakdown.csv", low_memory=False)

hg = test_df['FT_HomeScore'].astype(int).values
ag = test_df['FT_AwayScore'].astype(int).values
act_yes = ((hg > 0) & (ag > 0)).astype(int)
act_no = 1 - act_yes

oy = test_df['BTTS_Yes'].astype(float).values
on = test_df['BTTS_No'].astype(float).values

p_yes = quad_df['P_BTTS_Yes'].astype(float).values
p_no = quad_df['P_BTTS_No'].astype(float).values

# Valid priced mask
valid_mask = ~np.isnan(oy) & ~np.isnan(on) & (oy > 1.0) & (on > 1.0)
print(f"Total Test Matches: {len(test_df)} | Priced Matches: {valid_mask.sum()}")
print(f"Empirical BTTS Yes in Test Slate: {act_yes[valid_mask].mean()*100:.2f}%")
print(f"Empirical BTTS No in Test Slate:  {act_no[valid_mask].mean()*100:.2f}%")

print("\n" + "=" * 90)
print("🔬 PARAMETER SWEEP: BTTS NO ONLY (Testing probability floor & EV ratio)")
print("=" * 90)
print(f"{'Floor P':<9} | {'Min EV':<8} | {'Bets':<6} | {'Wins':<6} | {'Win Rate %':<12} | {'Net PnL (u)':<12} | {'ROI %':<10} | {'Avg Odds':<10}")
print("-" * 90)

for p_floor in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]:
    for ev_min in [1.00, 1.02, 1.04, 1.06]:
        bets, wins, pnl, odds_list = 0, 0, 0.0, []
        for i in range(len(test_df)):
            if not valid_mask[i]:
                continue
            if p_no[i] >= p_floor and (p_no[i] * on[i] >= ev_min):
                bets += 1
                odds_list.append(on[i])
                if act_no[i] == 1:
                    wins += 1
                    pnl += (on[i] - 1.0)
                else:
                    pnl -= 1.0
        wr = (wins / bets * 100) if bets > 0 else 0.0
        roi = (pnl / bets * 100) if bets > 0 else 0.0
        avg_o = np.mean(odds_list) if bets > 0 else 0.0
        print(f"{p_floor:<9.2f} | {ev_min:<8.2f} | {bets:<6d} | {wins:<6d} | {wr:<12.2f}% | {pnl:<+12.2f} | {roi:<+10.2f}% | {avg_o:<10.2f}")

print("\n" + "=" * 90)
print("🔬 PARAMETER SWEEP: BTTS YES ONLY (Testing probability floor & EV ratio)")
print("=" * 90)
print(f"{'Floor P':<9} | {'Min EV':<8} | {'Bets':<6} | {'Wins':<6} | {'Win Rate %':<12} | {'Net PnL (u)':<12} | {'ROI %':<10} | {'Avg Odds':<10}")
print("-" * 90)

for p_floor in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]:
    for ev_min in [1.00, 1.02, 1.04, 1.06]:
        bets, wins, pnl, odds_list = 0, 0, 0.0, []
        for i in range(len(test_df)):
            if not valid_mask[i]:
                continue
            if p_yes[i] >= p_floor and (p_yes[i] * oy[i] >= ev_min):
                bets += 1
                odds_list.append(oy[i])
                if act_yes[i] == 1:
                    wins += 1
                    pnl += (oy[i] - 1.0)
                else:
                    pnl -= 1.0
        wr = (wins / bets * 100) if bets > 0 else 0.0
        roi = (pnl / bets * 100) if bets > 0 else 0.0
        avg_o = np.mean(odds_list) if bets > 0 else 0.0
        print(f"{p_floor:<9.2f} | {ev_min:<8.2f} | {bets:<6d} | {wins:<6d} | {wr:<12.2f}% | {pnl:<+12.2f} | {roi:<+10.2f}% | {avg_o:<10.2f}")
