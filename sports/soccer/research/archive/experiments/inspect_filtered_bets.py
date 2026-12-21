import openpyxl
import pandas as pd

def inspect_filtered(league_name, path, is_ucl=True):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws1 = wb['Executive Overview']
    ws3 = wb['Scoreline Matrix & Totals']
    
    rows1 = [[ws1.cell(r, c).value for c in range(1, ws1.max_column + 1)] for r in range(2, ws1.max_row + 1) if ws1.cell(r, 1).value is not None]
    headers1 = [ws1.cell(1, c).value for c in range(1, ws1.max_column + 1)]
    df1 = pd.DataFrame(rows1, columns=headers1)
    
    rows3 = [[ws3.cell(r, c).value for c in range(1, 13)] for r in range(2, ws3.max_row + 1) if ws3.cell(r, 1).value is not None]
    headers3 = [ws3.cell(1, c).value for c in range(1, 13)]
    df3 = pd.DataFrame(rows3, columns=headers3)
    
    col_p1x = 'P(DC 1X)' if is_ucl else 'Prob 1X'
    col_px2 = 'P(DC X2)' if is_ucl else 'Prob X2'
    col_o1x = 'Odds 1X'
    col_ox2 = 'Odds X2'
    col_res_a = 'Option A Result' if is_ucl else 'OptA PnL'
    
    top_scores = df3['Most Likely Score'].tolist()
    
    print(f"\n==========================================================================================")
    print(f"🔍 {league_name.upper()}: CONFLICTED BETS (Where Scoreline Mode Disagreed with Double Chance)")
    print(f"==========================================================================================")
    
    for i in range(len(df1)):
        p1x = float(df1.loc[i, col_p1x])
        px2 = float(df1.loc[i, col_px2])
        o1x = float(df1.loc[i, col_o1x]) if df1.loc[i, col_o1x] is not None else 0.0
        ox2 = float(df1.loc[i, col_ox2]) if df1.loc[i, col_ox2] is not None else 0.0
        
        top_s = top_scores[i]
        th, ta = int(top_s.split('-')[0]), int(top_s.split('-')[1])
        act = df1.loc[i, 'Actual Score']
        
        # Check Option A
        if ox2 >= 1.60 and px2 >= 0.55 and (px2 * ox2 - 1.0) >= 0.12:
            if th > ta: # Scoreline says Home Win, but Option A picked DC X2!
                res = "LOST (-1.0u)" if int(act.split('-')[0]) > int(act.split('-')[1]) else "WON"
                print(f"  [OptA Conflict] Match #{df1.loc[i, 'Match #']} ({df1.loc[i, 'Home Team']} vs {df1.loc[i, 'Away Team']}): Picked DC X2 @ {ox2:.2f}, but Scoreline was {top_s} | Actual: {act} -> Baseline Bet: {res}")
        elif o1x >= 1.60 and p1x >= 0.55 and (p1x * o1x - 1.0) >= 0.12:
            if ta > th: # Scoreline says Away Win, but Option A picked DC 1X!
                res = "LOST (-1.0u)" if int(act.split('-')[1]) > int(act.split('-')[0]) else "WON"
                print(f"  [OptA Conflict] Match #{df1.loc[i, 'Match #']} ({df1.loc[i, 'Home Team']} vs {df1.loc[i, 'Away Team']}): Picked DC 1X @ {o1x:.2f}, but Scoreline was {top_s} | Actual: {act} -> Baseline Bet: {res}")

inspect_filtered("UEFA Champions League", "sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx", is_ucl=True)
inspect_filtered("English Premier League", "sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx", is_ucl=False)
