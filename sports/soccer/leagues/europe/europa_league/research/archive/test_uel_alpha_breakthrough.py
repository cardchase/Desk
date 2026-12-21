import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path("sports/soccer/leagues/europe/europa_league")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"

def main():
    print("=" * 95)
    print("🔬 UEFA EUROPA LEAGUE: ALPHA BREAKTHROUGH & MARKET ALIGNMENT STUDY")
    print("=" * 95)

    df_test = pd.read_csv(DATA_DIR / "test_slate_300.csv", low_memory=False)
    df_break = pd.read_csv(RESEARCH_DIR / "uel_quad_synthesis_breakdown.csv", low_memory=False)

    hg = df_test['HG'].values
    ag = df_test['AG'].values

    p_1x = df_break['Prob_1X'].values
    p_x2 = df_break['Prob_X2'].values
    o_1x = df_break['Odds_1X'].values
    o_x2 = df_break['Odds_X2'].values

    # Implied/fair 1X2 odds
    o_1 = df_test['FT_HomeOdds'].astype(float).values
    o_x = df_test['FT_DrawOdds'].astype(float).values
    o_2 = df_test['FT_AwayOdds'].astype(float).values

    # In Europa League, draws are only 17.7% (53/300). Decisive matches are 82.3%!
    # Let's test:
    # 1. Asymmetric DC 1X vs DC X2
    # 2. Draw No Bet (DNB: 1 or 2, Draw = Push/Refund)
    # 3. Direct 1X2 Outright Value

    # Reconstruct p_h, p_d, p_a from synthesis
    from stage3_tournament_and_quad_synthesis import frank_copula
    lh_arr = df_break['ExpGoals_Home'].values
    la_arr = df_break['ExpGoals_Away'].values

    p_h_arr = []
    p_d_arr = []
    p_a_arr = []

    for i in range(300):
        lh, la = lh_arr[i], la_arr[i]
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
        mat /= mat.sum()
        p_h_arr.append(float(np.sum(np.tril(mat, -1))))
        p_d_arr.append(float(np.sum(np.diag(mat))))
        p_a_arr.append(float(np.sum(np.triu(mat, 1))))

    p_h_arr = np.array(p_h_arr)
    p_d_arr = np.array(p_d_arr)
    p_a_arr = np.array(p_a_arr)

    # TEST 1: Asymmetric Double Chance (DC 1X ONLY vs DC X2 ONLY)
    print("\n--- TEST 1: ASYMMETRIC DOUBLE CHANCE BY SIDE ---")
    b_1x, w_1x, pnl_1x = 0, 0, 0.0
    b_x2, w_x2, pnl_x2 = 0, 0, 0.0

    for i in range(300):
        # 1X
        if pd.notnull(o_1x[i]) and o_1x[i] >= 1.45 and p_1x[i] >= 0.52 and (p_1x[i] * o_1x[i] - 1.0) >= 0.08:
            b_1x += 1
            if hg[i] >= ag[i]: w_1x += 1; pnl_1x += (o_1x[i] - 1.0)
            else: pnl_1x -= 1.0

        # X2
        if pd.notnull(o_x2[i]) and o_x2[i] >= 1.45 and p_x2[i] >= 0.52 and (p_x2[i] * o_x2[i] - 1.0) >= 0.08:
            b_x2 += 1
            if ag[i] >= hg[i]: w_x2 += 1; pnl_x2 += (o_x2[i] - 1.0)
            else: pnl_x2 -= 1.0

    print(f"DC 1X (Home Side): Bets={b_1x} | Wins={w_1x} ({w_1x/b_1x*100:.1f}%) | PnL={pnl_1x:+.2f}u | ROI={pnl_1x/b_1x*100:+.2f}%")
    print(f"DC X2 (Away Side): Bets={b_x2} | Wins={w_x2} ({w_x2/b_x2*100:.1f}%) | PnL={pnl_x2:+.2f}u | ROI={pnl_x2/b_x2*100:+.2f}%")

    # TEST 2: DRAW NO BET (DNB / Asian Handicap 0.0)
    # DNB Odds: Home DNB = (o_1 * (o_x - 1)) / o_x = o_1 * (1 - 1/o_x)
    print("\n--- TEST 2: DRAW NO BET (DNB / PUSH ON DRAW) ---")
    b_dnb_h, w_dnb_h, p_dnb_h, pnl_dnb_h = 0, 0, 0, 0.0
    b_dnb_a, w_dnb_a, p_dnb_a, pnl_dnb_a = 0, 0, 0, 0.0

    # Probability of winning given not a draw: p_h / (p_h + p_a)
    for i in range(300):
        p_dnb_home = p_h_arr[i] / (p_h_arr[i] + p_a_arr[i])
        p_dnb_away = p_a_arr[i] / (p_h_arr[i] + p_a_arr[i])

        # Standard synthetic DNB market price
        odd_dnb_h = round(o_1[i] * (1.0 - 1.0 / o_x[i]), 2)
        odd_dnb_a = round(o_2[i] * (1.0 - 1.0 / o_x[i]), 2)

        # Home DNB bet (EV >= 8%, Prob >= 50%)
        if odd_dnb_h >= 1.50 and p_dnb_home >= 0.52 and (p_dnb_home * odd_dnb_h - 1.0) >= 0.08:
            b_dnb_h += 1
            if hg[i] > ag[i]:
                w_dnb_h += 1; pnl_dnb_h += (odd_dnb_h - 1.0)
            elif hg[i] == ag[i]:
                p_dnb_h += 1 # Push / Refund 0.0
            else:
                pnl_dnb_h -= 1.0

        # Away DNB bet
        if odd_dnb_a >= 1.50 and p_dnb_away >= 0.52 and (p_dnb_away * odd_dnb_a - 1.0) >= 0.08:
            b_dnb_a += 1
            if ag[i] > hg[i]:
                w_dnb_a += 1; pnl_dnb_a += (odd_dnb_a - 1.0)
            elif hg[i] == ag[i]:
                p_dnb_a += 1
            else:
                pnl_dnb_a -= 1.0

    print(f"Home DNB: Bets={b_dnb_h} | Wins={w_dnb_h} | Pushes={p_dnb_h} | WinRate(ex-push)={w_dnb_h/(b_dnb_h-p_dnb_h)*100:.1f}% | PnL={pnl_dnb_h:+.2f}u | ROI={pnl_dnb_h/b_dnb_h*100:+.2f}%")
    print(f"Away DNB: Bets={b_dnb_a} | Wins={w_dnb_a} | Pushes={p_dnb_a} | WinRate(ex-push)={w_dnb_a/(b_dnb_a-p_dnb_a)*100:.1f}% | PnL={pnl_dnb_a:+.2f}u | ROI={pnl_dnb_a/b_dnb_a*100:+.2f}%")

    # TEST 3: DIRECT 1X2 OUTRIGHT VALUE (Decisive Outcome Focus)
    print("\n--- TEST 3: DIRECT 1X2 OUTRIGHT VALUE ---")
    b_1x2_h, w_1x2_h, pnl_1x2_h = 0, 0, 0.0
    b_1x2_a, w_1x2_a, pnl_1x2_a = 0, 0, 0.0

    for i in range(300):
        # Home Win Outright (EV >= 10%, Prob >= 45%, Odds >= 1.60)
        if o_1[i] >= 1.60 and p_h_arr[i] >= 0.45 and (p_h_arr[i] * o_1[i] - 1.0) >= 0.10:
            b_1x2_h += 1
            if hg[i] > ag[i]:
                w_1x2_h += 1; pnl_1x2_h += (o_1[i] - 1.0)
            else:
                pnl_1x2_h -= 1.0

        # Away Win Outright (EV >= 10%, Prob >= 40%, Odds >= 1.80)
        if o_2[i] >= 1.80 and p_a_arr[i] >= 0.40 and (p_a_arr[i] * o_2[i] - 1.0) >= 0.10:
            b_1x2_a += 1
            if ag[i] > hg[i]:
                w_1x2_a += 1; pnl_1x2_a += (o_2[i] - 1.0)
            else:
                pnl_1x2_a -= 1.0

    print(f"Direct Home Win (1): Bets={b_1x2_h} | Wins={w_1x2_h} ({w_1x2_h/b_1x2_h*100:.1f}%) | PnL={pnl_1x2_h:+.2f}u | ROI={pnl_1x2_h/b_1x2_h*100:+.2f}%")
    print(f"Direct Away Win (2): Bets={b_1x2_a} | Wins={w_1x2_a} ({w_1x2_a/b_1x2_a*100:.1f}%) | PnL={pnl_1x2_a:+.2f}u | ROI={pnl_1x2_a/b_1x2_a*100:+.2f}%")

if __name__ == '__main__':
    main()
