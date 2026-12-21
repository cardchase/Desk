"""
inspect_missing_1x2.py
"""
import pandas as pd

clean_csv = "sports/soccer/leagues/europe/europa_league/data/europa_league_clean.csv"
df = pd.read_csv(clean_csv, low_memory=False)

missing_1x2 = df[df['FT_HomeOdds'].isnull()][['Date', 'Time', 'HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore', 'FT_HomeOdds', 'URL']]
print(f"Total rows with null FT_HomeOdds: {len(missing_1x2)}")
print(missing_1x2.to_string())
