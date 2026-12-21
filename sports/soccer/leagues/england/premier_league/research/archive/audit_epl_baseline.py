import pandas as pd
import numpy as np
from scipy.stats import poisson
from sklearn.metrics import brier_score_loss

df_test = pd.read_csv('sports/soccer/leagues/england/premier_league/data/test_slate_300.csv')
df_break = pd.read_csv('sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv')

df_test['HG'] = df_test['FT_HomeScore'].astype(int)
df_test['AG'] = df_test['FT_AwayScore'].astype(int)
df_test['TotalGoals'] = df_test['HG'] + df_test['AG']
df_test['Actual_Over'] = (df_test['TotalGoals'] > 2.5).astype(int)
df_test['Actual_Under'] = (df_test['TotalGoals'] < 2.5).astype(int)
df_test['Actual_BTTS_Yes'] = ((df_test['HG'] > 0) & (df_test['AG'] > 0)).astype(int)
df_test['Actual_BTTS_No'] = 1 - df_test['Actual_BTTS_Yes']
df_test['Actual_Draw'] = (df_test['HG'] == df_test['AG']).astype(int)

print('=== EPL 300 TEST MATCHES EMPIRICAL REALITY ===')
print(f"Average Goals / Game: {df_test['TotalGoals'].mean():.3f}")
print(f"Draw Rate: {df_test['Actual_Draw'].mean()*100:.2f}% ({df_test['Actual_Draw'].sum()}/300)")
print(f"Over 2.5 Rate: {df_test['Actual_Over'].mean()*100:.2f}% ({df_test['Actual_Over'].sum()}/300)")
print(f"Under 2.5 Rate: {df_test['Actual_Under'].mean()*100:.2f}% ({df_test['Actual_Under'].sum()}/300)")
print(f"BTTS Yes Rate: {df_test['Actual_BTTS_Yes'].mean()*100:.2f}% ({df_test['Actual_BTTS_Yes'].sum()}/300)")
print(f"BTTS No Rate:  {df_test['Actual_BTTS_No'].mean()*100:.2f}% ({df_test['Actual_BTTS_No'].sum()}/300)")

# Double Chance Baseline Performance from breakdown
optA_bets = df_break[df_break['OptA_Pick'] != 'Pass']
optA_wins = (optA_bets['OptA_Won'] == True).sum()
optA_pnl = optA_bets['OptA_Profit_u'].sum()

optB_bets = df_break[df_break['OptB_Pick'] != 'Pass']
optB_wins = (optB_bets['OptB_Won'] == True).sum()
optB_pnl = optB_bets['OptB_Profit_u'].sum()

tiered_stake = df_break['Tiered_Stake_u'].sum()
tiered_pnl = df_break['Tiered_Profit_u'].sum()

dedup_bets = df_break[df_break['DeDup_Pick'] != 'Pass']
dedup_pnl = df_break['DeDup_Profit_u'].sum()

print('\n=== EPL DOUBLE CHANCE BASELINE PERFORMANCE ===')
print(f"Option A Sniper: Bets={len(optA_bets)}, Wins={optA_wins}, WR={optA_wins/len(optA_bets)*100:.2f}%, Profit={optA_pnl:+.2f}u, ROI={optA_pnl/len(optA_bets)*100:+.2f}%")
print(f"Option B Balanced: Bets={len(optB_bets)}, Wins={optB_wins}, WR={optB_wins/len(optB_bets)*100:.2f}%, Profit={optB_pnl:+.2f}u, ROI={optB_pnl/len(optB_bets)*100:+.2f}%")
print(f"De-duplicated Flat: Bets={len(dedup_bets)}, Profit={dedup_pnl:+.2f}u, ROI={dedup_pnl/len(dedup_bets)*100:+.2f}%")
print(f"Tiered Conviction: Stake={tiered_stake:.1f}u, Profit={tiered_pnl:+.2f}u, ROI={tiered_pnl/tiered_stake*100:+.2f}%")

# Copula helper to get baseline derivatives
def frank_copula(u, v, theta=-0.80):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

# Build baseline copula matrices from ExpGoals_Home and ExpGoals_Away
lh_arr = df_break['ExpGoals_Home'].values
la_arr = df_break['ExpGoals_Away'].values

base_p_over = []
base_p_btts = []
base_top_score = []
base_top_prob = []

x_idx, y_idx = np.indices((8, 8))
over_mask = (x_idx + y_idx) > 2.5
interior_mask = (x_idx >= 1) & (y_idx >= 1)

for i in range(len(df_test)):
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
    base_p_over.append(float(mat[over_mask].sum()))
    base_p_btts.append(float(mat[interior_mask].sum()))
    max_idx = np.unravel_index(np.argmax(mat), mat.shape)
    base_top_score.append(f"{max_idx[0]}-{max_idx[1]}")
    base_top_prob.append(float(mat[max_idx]))

base_p_over = np.array(base_p_over)
base_p_btts = np.array(base_p_btts)

# Baseline Totals Performance
over_calls = base_p_over > 0.50
under_calls = base_p_over <= 0.50
ou_hits = df_test.loc[over_calls, 'Actual_Over'].sum() + df_test.loc[under_calls, 'Actual_Under'].sum()
brier_ou = brier_score_loss(df_test['Actual_Over'], base_p_over)

print('\n=== EPL BASELINE TOTALS (OVER/UNDER 2.5) PERFORMANCE ===')
print(f"Mean Pred P(Over 2.5): {base_p_over.mean()*100:.2f}% (Actual: {df_test['Actual_Over'].mean()*100:.2f}%)")
print(f"Overall Decision Accuracy: {ou_hits}/300 ({ou_hits/300*100:.2f}%)")
print(f"Over Win Rate (>50% Calls):  {df_test.loc[over_calls, 'Actual_Over'].mean()*100:.2f}% ({df_test.loc[over_calls, 'Actual_Over'].sum()}/{over_calls.sum()})")
print(f"Under Win Rate (<=50% Calls):{df_test.loc[under_calls, 'Actual_Under'].mean()*100:.2f}% ({df_test.loc[under_calls, 'Actual_Under'].sum()}/{under_calls.sum()})")
print(f"Brier Score: {brier_ou:.4f}")

# Baseline BTTS Performance
btts_yes_calls = base_p_btts > 0.50
btts_no_calls = base_p_btts <= 0.50
btts_hits = df_test.loc[btts_yes_calls, 'Actual_BTTS_Yes'].sum() + df_test.loc[btts_no_calls, 'Actual_BTTS_No'].sum()
brier_btts = brier_score_loss(df_test['Actual_BTTS_Yes'], base_p_btts)

print('\n=== EPL BASELINE BOTH TEAMS TO SCORE (BTTS) PERFORMANCE ===')
print(f"Mean Pred P(BTTS Yes): {base_p_btts.mean()*100:.2f}% (Actual: {df_test['Actual_BTTS_Yes'].mean()*100:.2f}%)")
print(f"Overall Decision Accuracy: {btts_hits}/300 ({btts_hits/300*100:.2f}%)")
print(f"BTTS Yes Win Rate (>50% Calls):  {df_test.loc[btts_yes_calls, 'Actual_BTTS_Yes'].mean()*100:.2f}% ({df_test.loc[btts_yes_calls, 'Actual_BTTS_Yes'].sum()}/{btts_yes_calls.sum()})")
print(f"BTTS No Win Rate (<=50% Calls):  {df_test.loc[btts_no_calls, 'Actual_BTTS_No'].mean()*100:.2f}% ({df_test.loc[btts_no_calls, 'Actual_BTTS_No'].sum()}/{btts_no_calls.sum()})")
print(f"Brier Score: {brier_btts:.4f}")

# Value Betting on BTTS in EPL
o_yes = df_test['BTTS_Yes'].values
o_no = df_test['BTTS_No'].values

v_bets, v_pnl = 0, 0.0
v_yes_bets, v_yes_pnl = 0, 0.0
v_no_bets, v_no_pnl = 0, 0.0

for i in range(len(df_test)):
    if pd.notnull(o_yes[i]) and o_yes[i] > 1.0 and (base_p_btts[i] * o_yes[i] >= 1.05):
        v_bets += 1
        v_yes_bets += 1
        if df_test.loc[i, 'Actual_BTTS_Yes'] == 1:
            v_pnl += (o_yes[i] - 1.0)
            v_yes_pnl += (o_yes[i] - 1.0)
        else:
            v_pnl -= 1.0
            v_yes_pnl -= 1.0
    if pd.notnull(o_no[i]) and o_no[i] > 1.0 and ((1.0 - base_p_btts[i]) * o_no[i] >= 1.05):
        v_bets += 1
        v_no_bets += 1
        if df_test.loc[i, 'Actual_BTTS_No'] == 1:
            v_pnl += (o_no[i] - 1.0)
            v_no_pnl += (o_no[i] - 1.0)
        else:
            v_pnl -= 1.0
            v_no_pnl -= 1.0

print(f"\nBaseline BTTS Value Betting: Bets={v_bets}, PnL={v_pnl:+.2f}u, ROI={(v_pnl/v_bets*100):+.2f}%")
print(f"  --> BTTS Yes: Bets={v_yes_bets}, PnL={v_yes_pnl:+.2f}u, ROI={(v_yes_pnl/v_yes_bets*100 if v_yes_bets>0 else 0):+.2f}%")
print(f"  --> BTTS No:  Bets={v_no_bets}, PnL={v_no_pnl:+.2f}u, ROI={(v_no_pnl/v_no_bets*100 if v_no_bets>0 else 0):+.2f}%")

# Value Betting on Totals in EPL
o_over = df_test['OU25_Over'].values
o_under = df_test['OU25_Under'].values

tot_bets, tot_pnl = 0, 0.0
for i in range(len(df_test)):
    if pd.notnull(o_over[i]) and o_over[i] > 1.0 and (base_p_over[i] * o_over[i] >= 1.05):
        tot_bets += 1
        if df_test.loc[i, 'Actual_Over'] == 1:
            tot_pnl += (o_over[i] - 1.0)
        else:
            tot_pnl -= 1.0
    if pd.notnull(o_under[i]) and o_under[i] > 1.0 and ((1.0 - base_p_over[i]) * o_under[i] >= 1.05):
        tot_bets += 1
        if df_test.loc[i, 'Actual_Under'] == 1:
            tot_pnl += (o_under[i] - 1.0)
        else:
            tot_pnl -= 1.0

print(f"\nBaseline Totals Value Betting: Bets={tot_bets}, PnL={tot_pnl:+.2f}u, ROI={(tot_pnl/tot_bets*100 if tot_bets>0 else 0):+.2f}%")

# Scoreline Mode Accuracy
correct_score_hits = 0
for i in range(len(df_test)):
    act = f"{df_test.loc[i, 'HG']}-{df_test.loc[i, 'AG']}"
    if base_top_score[i] == act:
        correct_score_hits += 1
print(f"\nExact Scoreline Hits: {correct_score_hits}/300 ({correct_score_hits/300*100:.2f}%)")
