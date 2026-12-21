"""
verify_impact_of_unpriced_filter.py
"""
import pandas as pd
import numpy as np

# Load the saved quad synthesis and tournament results
breakdown_path = "sports/soccer/leagues/europe/europa_league/research/uel_quad_synthesis_breakdown.csv"
test_slate_path = "sports/soccer/leagues/europe/europa_league/data/test_slate_300.csv"

df_break = pd.read_csv(breakdown_path)
df_test = pd.read_csv(test_slate_path)

print("=" * 80)
print("AUDITING DOWNSTREAM IMPACT OF EXCLUDING 9 UNPRICED OU & 4 UNPRICED BTTS MATCHES")
print("=" * 80)

# Check which matches had missing odds
missing_ou_indices = df_test[df_test['OU25_Over'].isnull()].index.tolist()
missing_btts_indices = df_test[df_test['BTTS_Yes'].isnull()].index.tolist()

print(f"Missing OU25 Indices in Test Slate: {missing_ou_indices}")
print(f"Missing BTTS Indices in Test Slate: {missing_btts_indices}")

# In Strategy 4 Totals (Market-Augmented HistGB), were any bets placed on those 9 missing matches?
# Let's inspect the bets in uel_totals_advanced_strategies_tournament.xlsx
totals_xl = "sports/soccer/leagues/europe/europa_league/reports/uel_totals_advanced_strategies_tournament.xlsx"
df_s4 = pd.read_excel(totals_xl, sheet_name="Strat4_MarketAugmented")

print(f"\nTotal rows in Strat4 Totals: {len(df_s4)}")
bets_placed = df_s4[df_s4['Bet_Placed'].notnull() & (df_s4['Bet_Placed'] != "No Bet")].copy()
print(f"Bets placed by Strat4: {len(bets_placed)}")

# Check if any bet was placed on the 9 missing indices
unpriced_bets_ou = bets_placed[bets_placed['Match_Index'].isin(missing_ou_indices)]
print(f"Strat4 Totals bets on unpriced matches: {len(unpriced_bets_ou)}")
if len(unpriced_bets_ou) > 0:
    print(unpriced_bets_ou[['Match_Index', 'Date', 'HomeTeam', 'AwayTeam', 'Bet_Placed', 'Market_Odds', 'Profit']].to_string())

# In Strategy 2 BTTS (Direct Binary GBDT), were any bets placed on the 4 missing matches?
btts_xl = "sports/soccer/leagues/europe/europa_league/reports/uel_btts_advanced_strategies_tournament.xlsx"
df_b2 = pd.read_excel(btts_xl, sheet_name="Strat2_DirectGBDT")

bets_btts = df_b2[df_b2['Bet_Placed'].notnull() & (df_b2['Bet_Placed'] != "No Bet")].copy()
print(f"\nBets placed by Strat2 BTTS: {len(bets_btts)}")
unpriced_bets_btts = bets_btts[bets_btts['Match_Index'].isin(missing_btts_indices)]
print(f"Strat2 BTTS bets on unpriced matches: {len(unpriced_bets_btts)}")
if len(unpriced_bets_btts) > 0:
    print(unpriced_bets_btts[['Match_Index', 'Date', 'HomeTeam', 'AwayTeam', 'Bet_Placed', 'Market_Odds', 'Profit']].to_string())

# Recompute PnL strictly excluding any unpriced bets:
pure_bets_ou = bets_placed[~bets_placed['Match_Index'].isin(missing_ou_indices)]
print(f"\n--- STRICT PURE BOOKMAKER ODDS TOTALS (STRATEGY 4) ---")
print(f"Total Bets: {len(pure_bets_ou)} (was {len(bets_placed)})")
print(f"Wins: {pure_bets_ou['Won'].sum()} ({pure_bets_ou['Won'].mean()*100:.2f}%)")
print(f"Net Profit: {pure_bets_ou['Profit'].sum():.2f}u")
print(f"ROI: {(pure_bets_ou['Profit'].sum() / len(pure_bets_ou)) * 100:.2f}%")

pure_bets_btts = bets_btts[~bets_btts['Match_Index'].isin(missing_btts_indices)]
print(f"\n--- STRICT PURE BOOKMAKER ODDS BTTS (STRATEGY 2) ---")
print(f"Total Bets: {len(pure_bets_btts)} (was {len(bets_btts)})")
print(f"Wins: {pure_bets_btts['Won'].sum()} ({pure_bets_btts['Won'].mean()*100:.2f}%)")
print(f"Net Profit: {pure_bets_btts['Profit'].sum():.2f}u")
print(f"ROI: {(pure_bets_btts['Profit'].sum() / len(pure_bets_btts)) * 100:.2f}%")
