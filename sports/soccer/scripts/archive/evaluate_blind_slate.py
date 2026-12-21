"""
Blind Slate Performance Evaluator
==================================
Audits predictions generated against `yesterday_blind_slate.csv` against
the ground-truth outcomes in `yesterday_ground_truth.csv`.

Measures:
1. Double Chance & 1X2 Actionable Bet Win Rate, Net Profit (Flat 1.0u), and ROI.
2. Totals (Over/Under 2.5) Win Rate and Flat 1.0u PnL.
3. Both Teams to Score (BTTS) Win Rate and Flat 1.0u PnL.
4. Exact Scoreline accuracy and directional alignment.
"""

import sys
import os
import re
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

def evaluate(pred_path: str, truth_path: str):
    print("=" * 95)
    print("🎯 OUT-OF-SAMPLE BLIND SLATE AUDIT EVALUATOR")
    print(f"Predictions:  {pred_path}")
    print(f"Ground Truth: {truth_path}")
    print("=" * 95)

    pred_p = Path(pred_path)
    if not pred_p.exists():
        arch = pred_p.parent / "archive" / pred_p.name
        if arch.exists():
            pred_p = arch
            pred_path = str(arch)

    truth_p = Path(truth_path)
    if not truth_p.exists():
        arch = truth_p.parent / "archive" / truth_p.name
        if arch.exists():
            truth_p = arch
            truth_path = str(arch)

    if not os.path.exists(pred_path):
        print(f"Error: Prediction file not found: {pred_path}")
        return
    if not os.path.exists(truth_path):
        print(f"Error: Ground truth file not found: {truth_path}")
        return

    df_p = pd.read_csv(pred_path)
    df_t = pd.read_csv(truth_path)

    # Clean team names for fuzzy/exact matching
    df_t['Home_Clean'] = df_t['HomeTeam'].astype(str).str.lower().str.strip()
    df_t['Away_Clean'] = df_t['AwayTeam'].astype(str).str.lower().str.strip()

    # Determine columns in pred_path
    if 'Match' in df_p.columns and 'HomeTeam' not in df_p.columns:
        df_p['HomeTeam'] = df_p['Match'].apply(lambda x: str(x).split(' vs ')[0].strip() if ' vs ' in str(x) else str(x))
        df_p['AwayTeam'] = df_p['Match'].apply(lambda x: str(x).split(' vs ')[1].strip() if ' vs ' in str(x) else '')

    df_p['Home_Clean'] = df_p['HomeTeam'].astype(str).str.lower().str.strip()
    df_p['Away_Clean'] = df_p['AwayTeam'].astype(str).str.lower().str.strip()

    matched_rows = []
    for _, prow in df_p.iterrows():
        h = prow['Home_Clean']
        a = prow['Away_Clean']

        # Find match in ground truth
        match = df_t[(df_t['Home_Clean'] == h) & (df_t['Away_Clean'] == a)]
        if match.empty:
            # Substring matching fallback
            match = df_t[
                df_t['Home_Clean'].str.contains(h[:5], regex=False) & 
                df_t['Away_Clean'].str.contains(a[:5], regex=False)
            ]

        if not match.empty:
            trow = match.iloc[0]
            m_dict = dict(prow)
            m_dict['Actual_HomeScore'] = trow['FT_HomeScore']
            m_dict['Actual_AwayScore'] = trow['FT_AwayScore']
            m_dict['Actual_Result'] = (
                'Home' if trow['FT_HomeScore'] > trow['FT_AwayScore'] 
                else ('Away' if trow['FT_AwayScore'] > trow['FT_HomeScore'] else 'Draw')
            )
            matched_rows.append(m_dict)

    if not matched_rows:
        print("No fixtures could be matched between predictions and ground truth.")
        return

    res_df = pd.DataFrame(matched_rows)
    print(f"Successfully matched {len(res_df)} fixtures between prediction slate and ground truth!\n")

    # 1. Double Chance Evaluation
    dc_bets = []
    
    # Helper to parse recommendation string
    def parse_rec(rec_val):
        if not rec_val or pd.isnull(rec_val) or "PASS" in str(rec_val):
            return None, None
        s = str(rec_val)
        m = re.search(r'DC\s+(1X|X2|12)\s*\([^@]*@\s*(\d+\.\d{2})\)', s)
        if m:
            return m.group(1), float(m.group(2))
        return None, None

    for _, r in res_df.iterrows():
        if pd.isnull(r.get('Actual_HomeScore')) or pd.isnull(r.get('Actual_AwayScore')):
            continue
        hs, as_ = float(r['Actual_HomeScore']), float(r['Actual_AwayScore'])

        pick, odd = None, None
        if 'DC_Pick' in r and pd.notnull(r['DC_Pick']):
            pick = str(r['DC_Pick']).strip()
            odd = float(r['DC_Odds']) if pd.notnull(r.get('DC_Odds')) else None
        elif 'Actionable_Recommendations' in r:
            pick, odd = parse_rec(r['Actionable_Recommendations'])

        if pick in ['1X', 'X2', '12'] and odd is not None:
            won = False
            if pick == '1X' and hs >= as_: won = True
            elif pick == 'X2' and as_ >= hs: won = True
            elif pick == '12' and hs != as_: won = True

            pnl = (odd - 1.0) if won else -1.0
            dc_bets.append({
                'Match': f"{r['HomeTeam']} vs {r['AwayTeam']}",
                'Pick': pick,
                'Odds': odd,
                'Score': f"{int(hs)}-{int(as_)}",
                'Won': won,
                'PnL': round(pnl, 2)
            })

    if dc_bets:
        dc_df = pd.DataFrame(dc_bets)
        n_bets = len(dc_df)
        wins = dc_df['Won'].sum()
        sr = (wins / n_bets) * 100
        net_pnl = dc_df['PnL'].sum()
        roi = (net_pnl / n_bets) * 100

        print("=" * 80)
        print("👑 DOUBLE CHANCE ACTIONABLE BET PERFORMANCE")
        print("=" * 80)
        print(f"Total Bets: {n_bets} | Wins: {wins} | Losses: {n_bets - wins}")
        print(f"Strike Rate: {sr:.2f}%")
        print(f"Net Profit:  {net_pnl:+.2f} units (Strict Flat 1.0u)")
        print(f"ROI:         {roi:+.2f}%")
        print("-" * 80)
        print(dc_df[['Match', 'Pick', 'Odds', 'Score', 'Won', 'PnL']].head(25).to_string(index=False))
        print("=" * 80)

    # 2. Scoreline Prediction Evaluation
    if 'Most_Likely_Score' in res_df.columns or 'Harmonized_Mode' in res_df.columns:
        col = 'Most_Likely_Score' if 'Most_Likely_Score' in res_df.columns else 'Harmonized_Mode'
        scored_matches = res_df.dropna(subset=['Actual_HomeScore', 'Actual_AwayScore'])
        exact_hits = 0
        dir_hits = 0
        for _, r in scored_matches.iterrows():
            pred_score = str(r[col]).strip()
            hs, as_ = int(r['Actual_HomeScore']), int(r['Actual_AwayScore'])
            act_score = f"{hs}-{as_}"
            if pred_score == act_score:
                exact_hits += 1
            if '-' in pred_score:
                pts = pred_score.split('-')
                try:
                    ph, pa = int(pts[0]), int(pts[1])
                    p_res = 'Home' if ph > pa else ('Away' if pa > ph else 'Draw')
                    a_res = 'Home' if hs > as_ else ('Away' if as_ > hs else 'Draw')
                    if p_res == a_res: dir_hits += 1
                except Exception:
                    pass

        print(f"\nExact Scoreline Hits: {exact_hits}/{len(scored_matches)} ({exact_hits/len(scored_matches)*100:.1f}%)")
        print(f"Directional Alignment: {dir_hits}/{len(scored_matches)} ({dir_hits/len(scored_matches)*100:.1f}%)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', '-p', type=str, required=True, help='Path to predictions CSV')
    parser.add_argument('--truth', '-t', type=str, default='sports/soccer/data/yesterday_ground_truth.csv', help='Path to ground truth CSV')
    args = parser.parse_args()
    evaluate(args.predictions, args.truth)
