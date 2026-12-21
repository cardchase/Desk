"""
check_all_streams_epl.py
"""
import pandas as pd

break_csv = "sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv"
df_b = pd.read_csv(break_csv)

tot_xl = "sports/soccer/leagues/england/premier_league/reports/epl_strategy3_dual_engine_direct_classifier.xlsx"
df_tot = pd.read_excel(tot_xl)
print("Totals shape:", df_tot.shape)
print("Totals columns:", list(df_tot.columns))
tot_bets = df_tot[df_tot['Bet_Placed'].notnull() & (df_tot['Bet_Placed'] != 'No Bet') & (df_tot['Bet_Placed'] != 'PASS')]
print(f"Totals bets: {len(tot_bets)} | Profit: {tot_bets['Profit'].sum():.2f}u")

btts_xl = "sports/soccer/leagues/england/premier_league/reports/epl_btts_strategy1_clean_sheet_decay.xlsx"
df_btts = pd.read_excel(btts_xl)
print("\nBTTS shape:", df_btts.shape)
print("BTTS columns:", list(df_btts.columns))
btts_bets = df_btts[df_btts['Bet_Placed'].notnull() & (df_btts['Bet_Placed'] != 'No Bet') & (df_btts['Bet_Placed'] != 'PASS')]
print(f"BTTS bets: {len(btts_bets)} | Profit: {btts_bets['Profit'].sum():.2f}u")
