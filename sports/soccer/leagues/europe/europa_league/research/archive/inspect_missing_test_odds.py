"""
inspect_missing_test_odds.py
"""
import pandas as pd

test_csv = "sports/soccer/leagues/europe/europa_league/data/test_slate_300.csv"
df_test = pd.read_csv(test_csv)

print("--- 9 MATCHES WITH MISSING OU25 ODDS IN TEST SLATE ---")
missing_ou = df_test[df_test['OU25_Over'].isnull()][['Date', 'Time', 'HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore', 'FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds', 'URL']]
print(missing_ou.to_string())

print("\n--- 4 MATCHES WITH MISSING BTTS ODDS IN TEST SLATE ---")
missing_btts = df_test[df_test['BTTS_Yes'].isnull()][['Date', 'Time', 'HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore', 'FT_HomeOdds', 'FT_DrawOdds', 'FT_AwayOdds', 'URL']]
print(missing_btts.to_string())
