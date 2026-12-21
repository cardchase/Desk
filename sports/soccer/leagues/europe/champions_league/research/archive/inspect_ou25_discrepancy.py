import pandas as pd
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss

# Load UCL 300 test breakdown
df = pd.read_csv('d:/Project/Desk/sports/soccer/leagues/europe/champions_league/research/quad_synthesis_full_300_matches_breakdown.csv')

df['HG'] = df['FT_Score'].apply(lambda s: int(s.split('-')[0]))
df['AG'] = df['FT_Score'].apply(lambda s: int(s.split('-')[1]))
df['TotalGoals'] = df['HG'] + df['AG']
df['Actual_Over25'] = (df['TotalGoals'] > 2.5).astype(int)
df['Actual_Under25'] = (df['TotalGoals'] < 2.5).astype(int)

actual_over = df['Actual_Over25'].sum()
actual_under = df['Actual_Under25'].sum()
total = len(df)

print("=" * 80)
print("UEFA CHAMPIONS LEAGUE 300 TEST MATCHES: OVER / UNDER 2.5 DEEP AUDIT")
print("=" * 80)
print(f"Total Matches: {total}")
print(f"Actual Over 2.5:  {actual_over} ({actual_over/total*100:.2f}%)")
print(f"Actual Under 2.5: {actual_under} ({actual_under/total*100:.2f}%)")
print(f"Empirical Average Goals/Match: {df['TotalGoals'].mean():.3f}")
print(f"Median Goals/Match: {df['TotalGoals'].median():.1f}")
print(f"Goal Distribution:\n{df['TotalGoals'].value_counts().sort_index()}")

print("-" * 80)
print("MODEL PROBABILITIES SUMMARY")
print("-" * 80)
print(f"Mean Predicted P(Over 2.5):  {df['P_OU25_Over'].mean()*100:.2f}%")
print(f"Mean Predicted P(Under 2.5): {df['P_OU25_Under'].mean()*100:.2f}%")
print(f"Sum of Mean Probabilities:   {(df['P_OU25_Over'].mean() + df['P_OU25_Under'].mean())*100:.2f}%")

print("-" * 80)
print("ACCURACY WHEN MODEL PREDICTS OUTCOME (> 50% threshold)")
print("-" * 80)
over_fav = df[df['P_OU25_Over'] > 0.50]
under_fav = df[df['P_OU25_Under'] > 0.50]
even = df[df['P_OU25_Over'] == 0.50]

print(f"Model Predicted Over 2.5 (>50%):  {len(over_fav)} matches ({len(over_fav)/total*100:.1f}%)")
if len(over_fav) > 0:
    hit_over = over_fav['Actual_Over25'].sum()
    print(f"  --> Actual Over 2.5 Hits:       {hit_over} / {len(over_fav)} ({hit_over/len(over_fav)*100:.2f}%)")

print(f"\nModel Predicted Under 2.5 (>50%): {len(under_fav)} matches ({len(under_fav)/total*100:.1f}%)")
if len(under_fav) > 0:
    hit_under = under_fav['Actual_Under25'].sum()
    print(f"  --> Actual Under 2.5 Hits:      {hit_under} / {len(under_fav)} ({hit_under/len(under_fav)*100:.2f}%)")

print("-" * 80)
print("PROBABILITY CALIBRATION BUCKETS (RELIABILITY DIAGRAM)")
print("-" * 80)
print(f"{'Bin':<15} | {'Count':<6} | {'Avg Pred P(Under)':<18} | {'Actual Under %':<16} | {'Discrepancy (Bias)':<20}")
print("-" * 80)

bins = [0.0, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 1.0]
df['Under_Bin'] = pd.cut(df['P_OU25_Under'], bins=bins)
for b, grp in df.groupby('Under_Bin', observed=True):
    cnt = len(grp)
    if cnt > 0:
        pred_p = grp['P_OU25_Under'].mean() * 100.0
        act_p = grp['Actual_Under25'].mean() * 100.0
        diff = act_p - pred_p
        print(f"{str(b):<15} | {cnt:<6} | {pred_p:>16.1f}% | {act_p:>14.1f}% | {diff:>+18.1f}%")

print("-" * 80)
print("CALIBRATION FOR OVER 2.5 BUCKETS")
print("-" * 80)
print(f"{'Bin':<15} | {'Count':<6} | {'Avg Pred P(Over)':<18} | {'Actual Over %':<16} | {'Discrepancy (Bias)':<20}")
print("-" * 80)
df['Over_Bin'] = pd.cut(df['P_OU25_Over'], bins=bins)
for b, grp in df.groupby('Over_Bin', observed=True):
    cnt = len(grp)
    if cnt > 0:
        pred_p = grp['P_OU25_Over'].mean() * 100.0
        act_p = grp['Actual_Over25'].mean() * 100.0
        diff = act_p - pred_p
        print(f"{str(b):<15} | {cnt:<6} | {pred_p:>16.1f}% | {act_p:>14.1f}% | {diff:>+18.1f}%")

# Brier Scores
brier_over = brier_score_loss(df['Actual_Over25'], df['P_OU25_Over'])
brier_under = brier_score_loss(df['Actual_Under25'], df['P_OU25_Under'])
print("-" * 80)
print(f"Brier Score (Over 2.5):  {brier_over:.4f}")
print(f"Brier Score (Under 2.5): {brier_under:.4f}")
print("Note: In binary events where P(Under) = 1 - P(Over) and Actual_Under = 1 - Actual_Over,")
print("Brier Score is mathematically IDENTICAL: (y - p)^2 == ((1-y) - (1-p))^2 == (-y + p)^2 == (y - p)^2.")
print("-" * 80)
