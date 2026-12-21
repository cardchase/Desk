"""
check_quad_breakdown.py
"""
import pandas as pd

break_csv = "sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv"
df_b = pd.read_csv(break_csv)
print("Columns in breakdown:", list(df_b.columns))
print(df_b[['Match_Index', 'Date', 'HomeTeam', 'AwayTeam', 'Score_FT', 'OptA_Pick', 'OptA_Odds', 'OptA_Won', 'OptA_Profit_u', 'OptB_Pick', 'OptB_Odds', 'OptB_Won', 'OptB_Profit_u', 'Tiered_Stake_u', 'Tiered_Profit_u']].head(10).to_string())

# Summaries
print("\n--- OptA Summary ---")
a_bets = df_b[df_b['OptA_Pick'] != 'PASS']
print(f"Bets: {len(a_bets)} | Wins: {(a_bets['OptA_Won'] == 'WIN').sum()} | PnL: {a_bets['OptA_Profit_u'].sum():.2f}u | ROI: {a_bets['OptA_Profit_u'].sum()/len(a_bets)*100:.2f}%")

print("\n--- OptB Summary ---")
b_bets = df_b[df_b['OptB_Pick'] != 'PASS']
print(f"Bets: {len(b_bets)} | Wins: {(b_bets['OptB_Won'] == 'WIN').sum()} | PnL: {b_bets['OptB_Profit_u'].sum():.2f}u | ROI: {b_bets['OptB_Profit_u'].sum()/len(b_bets)*100:.2f}%")

print("\n--- Tiered Summary ---")
t_bets = df_b[df_b['Tiered_Stake_u'] > 0]
print(f"Bets: {len(t_bets)} | Total Stake: {t_bets['Tiered_Stake_u'].sum():.1f}u | PnL: {t_bets['Tiered_Profit_u'].sum():.2f}u | ROI: {t_bets['Tiered_Profit_u'].sum()/t_bets['Tiered_Stake_u'].sum()*100:.2f}%")
