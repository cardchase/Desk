"""
check_option_eval.py
"""
import pandas as pd
import numpy as np

dossier_xl = "sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx"
df = pd.read_excel(dossier_xl, sheet_name="Executive Overview")

def eval_pick(pick_str, actual_ft):
    if not isinstance(pick_str, str) or pick_str.strip() == "PASS":
        return "PASS", 0.0, 0.0
    
    parts = str(actual_ft).split('-')
    hg, ag = int(parts[0]), int(parts[1])
    
    # Extract odds from string e.g. "DC X2 @ 1.91 (Prob 59.8%)"
    odd = 0.0
    if "@" in pick_str:
        odd_str = pick_str.split("@")[1].split()[0]
        try:
            odd = float(odd_str)
        except:
            odd = 1.0
            
    won = False
    push = False
    
    if "DC 1X" in pick_str:
        won = (hg >= ag)
    elif "DC X2" in pick_str:
        won = (ag >= hg)
    elif "DC 12" in pick_str:
        won = (hg != ag)
    elif "DRAW" in pick_str:
        won = (hg == ag)
    elif "DNB Home" in pick_str:
        if hg > ag: won = True
        elif hg == ag: push = True
    elif "DNB Away" in pick_str:
        if ag > hg: won = True
        elif hg == ag: push = True
    elif "Home Win" in pick_str:
        won = (hg > ag)
    elif "Away Win" in pick_str:
        won = (ag > hg)
        
    if push:
        return "PUSH", odd, 0.0
    elif won:
        return "WON", odd, round(odd - 1.0, 2)
    else:
        return "LOST", odd, -1.0

# Test evaluation across Option A, B, C
for opt_col in ['Option A (Sniper)', 'Option B (Balanced)', 'Option C (Maximizer)']:
    res_list, pnl_list = [], []
    for idx, r in df.iterrows():
        status, odd, pnl = eval_pick(r[opt_col], r['Actual FT'])
        res_list.append(status)
        pnl_list.append(pnl)
    s = pd.Series(res_list)
    bets = (s != "PASS").sum()
    wins = (s == "WON").sum()
    tot_pnl = sum(pnl_list)
    print(f"\n--- {opt_col} ---")
    print(f"Bets: {bets} | Wins: {wins} | PnL: {tot_pnl:+.2f}u | ROI: {(tot_pnl/bets*100):+.2f}%")
    print("Outcome counts:\n", s.value_counts().to_string())
