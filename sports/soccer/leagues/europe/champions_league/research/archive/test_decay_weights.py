import pandas as pd
import numpy as np

# Load train slate
df_tr = pd.read_csv('d:/Project/Desk/sports/soccer/leagues/europe/champions_league/data/train_slate.csv', low_memory=False)
df_tr['Date_Parsed'] = pd.to_datetime(df_tr['Date_Parsed'])
df_tr['TotalGoals'] = df_tr['FT_HomeScore'] + df_tr['FT_AwayScore']

print("Historical training matches:", len(df_tr))
print("Unweighted average goals:", round(df_tr['TotalGoals'].mean(), 3))

# Test half-lives for decay before 2021
cutoff = pd.to_datetime('2021-01-01')
max_dt = df_tr['Date_Parsed'].max()

for half_life_years in [2, 3, 4, 5, 7, 10]:
    decay_rate = np.log(2) / (half_life_years * 365.25)
    
    # Calculate days before 2021-01-01
    days_before = (cutoff - df_tr['Date_Parsed']).dt.days.clip(lower=0)
    weights = np.exp(-decay_rate * days_before)
    
    # Effective sample size
    eff_n = (weights.sum())**2 / (weights**2).sum()
    w_mean_goals = np.average(df_tr['TotalGoals'], weights=weights)
    w_over25 = np.average((df_tr['TotalGoals'] > 2.5).astype(float), weights=weights)
    
    print(f"Half-life {half_life_years:2d}y | Eff N: {eff_n:6.1f} | Weighted Avg Goals: {w_mean_goals:.3f} | Weighted Over 2.5: {w_over25*100:.1f}% | Min weight: {weights.min():.4f}")

# Also test continuous decay from max training date
print("\nContinuous exponential decay from max train date (2026-01-21):")
for half_life_years in [3, 5, 7, 10]:
    decay_rate = np.log(2) / (half_life_years * 365.25)
    days_ago = (max_dt - df_tr['Date_Parsed']).dt.days.clip(lower=0)
    weights = np.exp(-decay_rate * days_ago)
    eff_n = (weights.sum())**2 / (weights**2).sum()
    w_mean_goals = np.average(df_tr['TotalGoals'], weights=weights)
    w_over25 = np.average((df_tr['TotalGoals'] > 2.5).astype(float), weights=weights)
    print(f"Half-life {half_life_years:2d}y | Eff N: {eff_n:6.1f} | Weighted Avg Goals: {w_mean_goals:.3f} | Weighted Over 2.5: {w_over25*100:.1f}% | Min weight: {weights.min():.4f}")
