"""
check_stage4_bets.py
"""
import numpy as np
import pandas as pd

# Load cache and breakdown
cache = np.load("sports/soccer/leagues/europe/europa_league/data/domain_features_cache.npz")
df_break = pd.read_csv("sports/soccer/leagues/europe/europa_league/research/uel_quad_synthesis_breakdown.csv")
df_test = pd.read_csv("sports/soccer/leagues/europe/europa_league/data/test_slate_300.csv")

missing_ou = df_test['OU25_Over'].isnull().values
missing_btts = df_test['BTTS_Yes'].isnull().values

print(f"Total test rows: {len(df_test)}")
print(f"Missing OU count: {missing_ou.sum()}")
print(f"Missing BTTS count: {missing_btts.sum()}")

# Check odds
o_over_raw = df_test['OU25_Over'].values
o_under_raw = df_test['OU25_Under'].values
o_btts_y_raw = df_test['BTTS_Yes'].values
o_btts_n_raw = df_test['BTTS_No'].values

# Check what the tournament script did:
# For Totals Strategy 4: Market-Augmented HistGB
# Let's inspect stage4_derivatives_and_staking_innovation.py lines 200-260
