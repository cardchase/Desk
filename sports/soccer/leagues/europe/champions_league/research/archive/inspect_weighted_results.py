import pandas as pd
import shutil
from sklearn.metrics import brier_score_loss

# Copy updated reports to artifacts
shutil.copy2('d:/Project/Desk/sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx', 'C:/Users/harsh/.gemini/antigravity/brain/a06f78b6-dcea-4f23-87fc-d1b5fda14b65/ucl_season_audit_300_matches.xlsx')
shutil.copy2('d:/Project/Desk/sports/soccer/leagues/europe/champions_league/reports/champions_league_interactive_equity_visualizer.html', 'C:/Users/harsh/.gemini/antigravity/brain/a06f78b6-dcea-4f23-87fc-d1b5fda14b65/champions_league_interactive_equity_visualizer.html')
print("Successfully copied updated Excel workbook and HTML dashboard to Artifacts directory!")

df = pd.read_csv('d:/Project/Desk/sports/soccer/leagues/europe/champions_league/research/quad_synthesis_full_300_matches_breakdown.csv')
df['HG'] = df['FT_Score'].apply(lambda s: int(s.split('-')[0]))
df['AG'] = df['FT_Score'].apply(lambda s: int(s.split('-')[1]))
df['TotalGoals'] = df['HG'] + df['AG']
df['Actual_Over'] = (df['TotalGoals'] > 2.5).astype(int)
df['Actual_Under'] = (df['TotalGoals'] < 2.5).astype(int)

over_fav = df[df['P_OU25_Over'] > 0.50]
under_fav = df[df['P_OU25_Under'] > 0.50]

mean_pred_goals = df['Lambda_H'].mean() + df['Lambda_A'].mean()
act_mean_goals = df['TotalGoals'].mean()
hit_over_pct = over_fav['Actual_Over'].mean() * 100.0
hit_under_pct = under_fav['Actual_Under'].mean() * 100.0
brier = brier_score_loss(df['Actual_Over'], df['P_OU25_Over'])

print("=" * 80)
print("CHAMPIONS LEAGUE 300 MATCH AUDIT: POST-RECENCY WEIGHTING RESULTS")
print("=" * 80)
print(f"Mean Pred Goals:       {mean_pred_goals:.3f} (Actual: {act_mean_goals:.3f})")
print(f"Mean Pred P(Over 2.5): {df['P_OU25_Over'].mean()*100:.2f}% (Actual: {df['Actual_Over'].mean()*100:.2f}%)")
print(f"Mean Pred P(Under 2.5):{df['P_OU25_Under'].mean()*100:.2f}% (Actual: {df['Actual_Under'].mean()*100:.2f}%)")
print("-" * 80)
print(f"Over 2.5 Predicted (>50%):  {len(over_fav)} matches | Hits: {over_fav['Actual_Over'].sum()} ({hit_over_pct:.2f}%)")
print(f"Under 2.5 Predicted (>50%): {len(under_fav)} matches | Hits: {under_fav['Actual_Under'].sum()} ({hit_under_pct:.2f}%)")
print(f"Brier Score OU:        {brier:.4f}")
print("=" * 80)

bench = pd.read_csv('d:/Project/Desk/sports/soccer/leagues/europe/champions_league/research/ballot_architectures_benchmark.csv')
print("\n=== BALLOT ARCHITECTURES BENCHMARK ===")
print(bench[['Architecture', 'OptA_Bets', 'OptA_WinRate_%', 'OptA_Profit_u', 'OptA_ROI_%', 'Tiered_Profit_u', 'Tiered_ROI_%']].to_string())
