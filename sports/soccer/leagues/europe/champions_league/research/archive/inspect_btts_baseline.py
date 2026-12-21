import pandas as pd
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss

df_test = pd.read_csv('d:/Project/Desk/sports/soccer/leagues/europe/champions_league/data/test_slate_300.csv')
df_bk = pd.read_csv('d:/Project/Desk/sports/soccer/leagues/europe/champions_league/research/quad_synthesis_full_300_matches_breakdown.csv')

df = pd.concat([df_bk, df_test[['BTTS_Yes', 'BTTS_No']]], axis=1)

df['HG'] = df['FT_Score'].apply(lambda s: int(s.split('-')[0]))
df['AG'] = df['FT_Score'].apply(lambda s: int(s.split('-')[1]))
df['Actual_BTTS_Yes'] = ((df['HG'] > 0) & (df['AG'] > 0)).astype(int)
df['Actual_BTTS_No'] = 1 - df['Actual_BTTS_Yes']

print("=" * 80)
print("CHAMPIONS LEAGUE 300 TEST MATCHES: BTTS EMPIRICAL AUDIT")
print("=" * 80)
total = len(df)
act_yes = df['Actual_BTTS_Yes'].sum()
act_no = df['Actual_BTTS_No'].sum()
print(f"Actual BTTS Yes: {act_yes} ({act_yes/total*100:.2f}%)")
print(f"Actual BTTS No:  {act_no} ({act_no/total*100:.2f}%)")

p_btts = df['P_BTTS_Yes'].values
mean_p = p_btts.mean()
print(f"Model Mean Predicted P(BTTS Yes): {mean_p*100:.2f}% (Actual: {act_yes/total*100:.2f}%)")
print(f"Model Mean Predicted P(BTTS No):  {(1-mean_p)*100:.2f}% (Actual: {act_no/total*100:.2f}%)")

yes_fav = df[df['P_BTTS_Yes'] > 0.50]
no_fav = df[df['P_BTTS_Yes'] <= 0.50]

hit_yes = yes_fav['Actual_BTTS_Yes'].sum()
hit_no = no_fav['Actual_BTTS_No'].sum()

print(f"\nModel Predicted BTTS Yes (>50%): {len(yes_fav)} matches")
print(f"  --> Hits: {hit_yes} / {len(yes_fav)} ({hit_yes/len(yes_fav)*100:.2f}%)")

print(f"\nModel Predicted BTTS No (<=50%): {len(no_fav)} matches")
print(f"  --> Hits: {hit_no} / {len(no_fav)} ({hit_no/len(no_fav)*100:.2f}%)")

overall_acc = (hit_yes + hit_no) / total * 100.0
print(f"\nOverall BTTS Decision Accuracy: {overall_acc:.2f}%")
print(f"Brier Score BTTS: {brier_score_loss(df['Actual_BTTS_Yes'], p_btts):.4f}")

# Check odds
valid_odds = df.dropna(subset=['BTTS_Yes', 'BTTS_No'])
print(f"\nMatches with valid bookmaker BTTS odds: {len(valid_odds)} / {total}")
if len(valid_odds) > 0:
    print(f"Mean Odds BTTS Yes: {valid_odds['BTTS_Yes'].mean():.2f}")
    print(f"Mean Odds BTTS No:  {valid_odds['BTTS_No'].mean():.2f}")
    
    yes_bets = valid_odds[valid_odds['P_BTTS_Yes'] > 0.50]
    yes_wins = yes_bets[yes_bets['Actual_BTTS_Yes'] == 1]
    yes_pnl = (yes_wins['BTTS_Yes'] - 1.0).sum() - (len(yes_bets) - len(yes_wins))
    yes_roi = (yes_pnl / len(yes_bets) * 100.0) if len(yes_bets) > 0 else 0.0
    
    no_bets = valid_odds[valid_odds['P_BTTS_Yes'] <= 0.50]
    no_wins = no_bets[no_bets['Actual_BTTS_No'] == 1]
    no_pnl = (no_wins['BTTS_No'] - 1.0).sum() - (len(no_bets) - len(no_wins))
    no_roi = (no_pnl / len(no_bets) * 100.0) if len(no_bets) > 0 else 0.0
    
    print(f"Betting BTTS Yes (>50%): Bets={len(yes_bets)}, WinRate={len(yes_wins)/len(yes_bets)*100:.1f}%, PnL={yes_pnl:+.2f}u, ROI={yes_roi:+.2f}%")
    print(f"Betting BTTS No (<=50%): Bets={len(no_bets)}, WinRate={len(no_wins)/len(no_bets)*100:.1f}%, PnL={no_pnl:+.2f}u, ROI={no_roi:+.2f}%")

    # Value betting with EV >= 5%
    val_yes = valid_odds[valid_odds['P_BTTS_Yes'] * valid_odds['BTTS_Yes'] >= 1.05]
    val_yes_wins = val_yes[val_yes['Actual_BTTS_Yes'] == 1]
    val_yes_pnl = (val_yes_wins['BTTS_Yes'] - 1.0).sum() - (len(val_yes) - len(val_yes_wins))
    val_yes_roi = (val_yes_pnl / len(val_yes) * 100.0) if len(val_yes) > 0 else 0.0
    
    val_no = valid_odds[(1.0 - valid_odds['P_BTTS_Yes']) * valid_odds['BTTS_No'] >= 1.05]
    val_no_wins = val_no[val_no['Actual_BTTS_No'] == 1]
    val_no_pnl = (val_no_wins['BTTS_No'] - 1.0).sum() - (len(val_no) - len(val_no_wins))
    val_no_roi = (val_no_pnl / len(val_no) * 100.0) if len(val_no) > 0 else 0.0
    
    print(f"Value Betting BTTS Yes (EV>=5%): Bets={len(val_yes)}, WinRate={len(val_yes_wins)/len(val_yes)*100:.1f}%, PnL={val_yes_pnl:+.2f}u, ROI={val_yes_roi:+.2f}%")
    print(f"Value Betting BTTS No  (EV>=5%): Bets={len(val_no)}, WinRate={len(val_no_wins)/len(val_no)*100:.1f}%, PnL={val_no_pnl:+.2f}u, ROI={val_no_roi:+.2f}%")
