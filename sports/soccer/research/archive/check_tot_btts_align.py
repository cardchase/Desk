import pandas as pd

tot_xl = "sports/soccer/leagues/england/premier_league/reports/epl_strategy3_dual_engine_direct_classifier.xlsx"
df_tot = pd.read_excel(tot_xl)
print("Totals shape:", df_tot.shape)
print("Totals columns:", list(df_tot.columns)[:12])

btts_xl = "sports/soccer/leagues/england/premier_league/reports/epl_btts_strategy1_clean_sheet_decay.xlsx"
df_btts = pd.read_excel(btts_xl)
print("\nBTTS shape:", df_btts.shape)
print("BTTS columns:", list(df_btts.columns)[:12])

# Check rows count and alignment
df_q = pd.read_csv("sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv")
print("\nQuad shape:", df_q.shape)

# Let's inspect first 3 rows of each
print("\nTotals sample:")
print(df_tot[['Date', 'HomeTeam', 'AwayTeam', 'Bet_Placed', 'Won', 'Profit']].head(3))

print("\nBTTS sample:")
print(df_btts[['Date', 'HomeTeam', 'AwayTeam', 'Bet_Placed', 'Won', 'Profit']].head(3))
