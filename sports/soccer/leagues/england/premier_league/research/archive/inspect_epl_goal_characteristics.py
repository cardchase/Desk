import pandas as pd
import numpy as np

# Load EPL train and test
df_train = pd.read_csv('d:/Project/Desk/sports/soccer/leagues/england/premier_league/data/train_slate.csv', low_memory=False)
df_test = pd.read_csv('d:/Project/Desk/sports/soccer/leagues/england/premier_league/data/test_slate_300.csv', low_memory=False)

df_train['Date_dt'] = pd.to_datetime(df_train['Date'])
df_test['Date_dt'] = pd.to_datetime(df_test['Date'])

df_train['TotalGoals'] = df_train['FT_HomeScore'] + df_train['FT_AwayScore']
df_test['TotalGoals'] = df_test['FT_HomeScore'] + df_test['FT_AwayScore']

df_train['Over25'] = (df_train['TotalGoals'] > 2.5).astype(int)
df_train['Under25'] = (df_train['TotalGoals'] < 2.5).astype(int)
df_test['Over25'] = (df_test['TotalGoals'] > 2.5).astype(int)
df_test['Under25'] = (df_test['TotalGoals'] < 2.5).astype(int)

print("=" * 80)
print("ENGLISH PREMIER LEAGUE: HISTORICAL & RECENT TEST SET GOAL CHARACTERISTICS")
print("=" * 80)
print(f"Total Train Matches: {len(df_train)} (from {df_train['Date_dt'].min().date()} to {df_train['Date_dt'].max().date()})")
print(f"Total Test Matches:  {len(df_test)} (from {df_test['Date_dt'].min().date()} to {df_test['Date_dt'].max().date()})")

print("\n--- Training Set Breakdown ---")
m_pre21 = df_train[df_train['Date_dt'] < '2021-01-01']
m_post21 = df_train[df_train['Date_dt'] >= '2021-01-01']

print(f"Pre-2021  (N={len(m_pre21)}):  Avg Goals = {m_pre21['TotalGoals'].mean():.3f} | Over 2.5 = {m_pre21['Over25'].mean()*100:.2f}% | Under 2.5 = {m_pre21['Under25'].mean()*100:.2f}%")
print(f"Post-2021 (N={len(m_post21)}):  Avg Goals = {m_post21['TotalGoals'].mean():.3f} | Over 2.5 = {m_post21['Over25'].mean()*100:.2f}% | Under 2.5 = {m_post21['Under25'].mean()*100:.2f}%")
print(f"All Train (N={len(df_train)}):  Avg Goals = {df_train['TotalGoals'].mean():.3f} | Over 2.5 = {df_train['Over25'].mean()*100:.2f}% | Under 2.5 = {df_train['Under25'].mean()*100:.2f}%")

print("\n--- Test Set Breakdown (The 300 Matches) ---")
print(f"Test Set  (N={len(df_test)}):   Avg Goals = {df_test['TotalGoals'].mean():.3f} | Over 2.5 = {df_test['Over25'].mean()*100:.2f}% | Under 2.5 = {df_test['Under25'].mean()*100:.2f}%")
print(f"Total Over 2.5 count in Test:  {df_test['Over25'].sum()} / {len(df_test)}")
print(f"Total Under 2.5 count in Test: {df_test['Under25'].sum()} / {len(df_test)}")
print(f"Goal variance: {df_test['TotalGoals'].var():.3f} | Dispersion ratio: {df_test['TotalGoals'].var()/df_test['TotalGoals'].mean():.3f}")
