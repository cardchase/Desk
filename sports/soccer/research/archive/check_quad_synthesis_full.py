"""
check_quad_synthesis_full.py
"""
import pandas as pd

break_csv = "sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv"
df = pd.read_csv(break_csv)

print("Breakdown columns:", list(df.columns))
print(f"Total rows: {len(df)}")

optA = df[df['OptA_Pick'] != 'PASS']
optB = df[df['OptB_Pick'] != 'PASS']
tiered = df[df['Tiered_Stake_u'] > 0]

print("\n--- Opt A ---")
print(f"Bets: {len(optA)} | Wins: {(optA['OptA_Won'] == 'WIN').sum()} | Profit: {optA['OptA_Profit_u'].sum():.2f}u | ROI: {optA['OptA_Profit_u'].sum()/len(optA)*100:.2f}%")

print("\n--- Opt B ---")
print(f"Bets: {len(optB)} | Wins: {(optB['OptB_Won'] == 'WIN').sum()} | Profit: {optB['OptB_Profit_u'].sum():.2f}u | ROI: {optB['OptB_Profit_u'].sum()/len(optB)*100:.2f}%")

print("\n--- Tiered Conviction Portfolio ---")
print(f"Bets: {len(tiered)} | Stake: {tiered['Tiered_Stake_u'].sum():.1f}u | Profit: {tiered['Tiered_Profit_u'].sum():.2f}u | ROI: {tiered['Tiered_Profit_u'].sum()/tiered['Tiered_Stake_u'].sum()*100:.2f}%")

# Now check the Tri-Market Master Portfolio:
# Totals Strategy 3: +13.35u
# BTTS Strategy 1: +8.67u
# Tiered: +60.15u
tot_profit = tiered['Tiered_Profit_u'].sum() + 13.35 + 8.67
print(f"\nTotal Tri-Market Master Portfolio: {tot_profit:.2f}u")
