"""
check_soccer_historical_for_matches.py
"""
import pandas as pd

hist_path = "sports/soccer/data/soccer_historical.csv"
urls_to_check = [
    "https://www.oddsportal.com/football/h2h/aston-villa-W00wmLO0/salzburg-Olvehxrl/#dtgagL7e",
    "https://www.oddsportal.com/football/h2h/basel-S8MBgwuo/plzen-2LA0e86b/#67A6TD6M",
    "https://www.oddsportal.com/football/h2h/crvena-zvezda-ncRzHK14/lille-pfDZL71o/#rqaBOCNH"
]

# Read only matching URLs from soccer_historical.csv
df = pd.read_csv(hist_path, usecols=['Date', 'HomeTeam', 'AwayTeam', 'URL', 'FT_HomeOdds', 'OU25_Over', 'BTTS_Yes'], low_memory=False)
matches = df[df['URL'].isin(urls_to_check)]
print("Found in soccer_historical.csv:")
print(matches.to_string())
