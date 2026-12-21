"""
Marquee Yesterday Blind Slate Audit Engine
===========================================
Executes blind predictions across yesterday's 24 marquee fixtures:
- England Premier League (7 matches)
- Germany Bundesliga (6 matches)
- Spain LaLiga (5 matches)
- France Ligue 1 (6 matches)

Applies:
- 2D IPFP Cross-Market Scoreline Harmonization
- Multi-Market Tri-Stream Staking Gates:
  * Stream 1: Double Chance (Sniper + Fortress)
  * Stream 2: Totals Synthesis (Over/Under 2.5)
  * Stream 3: Both Teams to Score (BTTS)
- Strict Flat 1.0u Staking Evaluation against Ground Truth

Outputs:
1. `sports/soccer/reports/marquee_yesterday_blind_audit_report.xlsx` (Multi-tab Executive Audit Dossier)
2. `sports/soccer/reports/marquee_yesterday_blind_audit_master.csv`
"""

import sys
sys.path.insert(0, r"d:\Project\Desk")
import os
import math
import argparse
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from scipy.stats import poisson

from sports.soccer.engine.scoreline_harmonizer import harmonize_scoreline_matrix
from sports.soccer.engine.probability_gates import evaluate_totals_bet, evaluate_btts_bet
from pathlib import Path

BLIND_SLATE_CSV = "sports/soccer/data/marquee_yesterday_blind_slate.csv"
GROUND_TRUTH_CSV = "sports/soccer/data/marquee_yesterday_ground_truth.csv"
OUT_EXCEL = "sports/soccer/reports/marquee_yesterday_blind_audit_report.xlsx"
OUT_CSV = "sports/soccer/reports/marquee_yesterday_blind_audit_master.csv"

def resolve_file(path_str):
    p = Path(path_str)
    if p.exists():
        return p
    arch = p.parent / "archive" / p.name
    if arch.exists():
        return arch
    return p

def calc_poisson_1x2(lh: float, la: float):
    max_g = 10
    px = [poisson.pmf(i, lh) for i in range(max_g)]
    py = [poisson.pmf(j, la) for j in range(max_g)]
    mat = np.outer(px, py)
    
    # Dixon-Coles low-score draw correction (gamma=0.72)
    mat[0, 0] *= 0.72
    mat[1, 1] *= 0.72
    mat /= np.sum(mat)
    
    p_home = float(np.sum(np.tril(mat, -1)))
    p_draw = float(np.sum(np.diag(mat)))
    p_away = float(np.sum(np.triu(mat, 1)))
    
    p_1x = p_home + p_draw
    p_x2 = p_draw + p_away
    p_12 = p_home + p_away
    
    p_over = float(sum(mat[i, j] for i in range(max_g) for j in range(max_g) if i + j > 2.5))
    p_under = 1.0 - p_over
    
    p_btts_y = float(sum(mat[i, j] for i in range(1, max_g) for j in range(1, max_g)))
    p_btts_n = 1.0 - p_btts_y
    
    return {
        "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
        "p_1x": p_1x, "p_x2": p_x2, "p_12": p_12,
        "p_over": p_over, "p_under": p_under,
        "p_btts_y": p_btts_y, "p_btts_n": p_btts_n
    }

def run_audit():
    print("=" * 95)
    print("⚡ INSTITUTIONAL MARQUEE YESTERDAY BLIND SLATE AUDIT")
    print("Competitions: Premier League, Bundesliga, LaLiga, Ligue 1")
    print("=" * 95)

    blind_path = resolve_file(BLIND_SLATE_CSV)
    truth_path = resolve_file(GROUND_TRUTH_CSV)
    df_blind = pd.read_csv(blind_path)
    df_truth = pd.read_csv(truth_path)
    
    # Map ground truth by team names
    truth_map = {}
    for _, r in df_truth.iterrows():
        key = (str(r["Country"]).strip(), str(r["Competition"]).strip(), str(r["HomeTeam"]).strip(), str(r["AwayTeam"]).strip())
        truth_map[key] = {
            "FT_HomeScore": r["FT_HomeScore"],
            "FT_AwayScore": r["FT_AwayScore"],
            "Actual_Score": f"{int(r['FT_HomeScore'])}-{int(r['FT_AwayScore'])}" if pd.notnull(r["FT_HomeScore"]) and pd.notnull(r["FT_AwayScore"]) else "TBD"
        }

    results = []

    for idx, row in df_blind.iterrows():
        country = str(row["Country"]).strip()
        comp = str(row["Competition"]).strip()
        home = str(row["HomeTeam"]).strip()
        away = str(row["AwayTeam"]).strip()
        date = str(row["Date"]).strip()
        
        # Odds
        h_odds = float(row["FT_HomeOdds"]) if pd.notnull(row.get("FT_HomeOdds")) else np.nan
        d_odds = float(row["FT_DrawOdds"]) if pd.notnull(row.get("FT_DrawOdds")) else np.nan
        a_odds = float(row["FT_AwayOdds"]) if pd.notnull(row.get("FT_AwayOdds")) else np.nan
        
        dc_1x_odds = float(row["DC_FT_1X"]) if pd.notnull(row.get("DC_FT_1X")) else (1.0 / (1.0/h_odds + 1.0/d_odds) if pd.notnull(h_odds) and pd.notnull(d_odds) else np.nan)
        dc_x2_odds = float(row["DC_FT_X2"]) if pd.notnull(row.get("DC_FT_X2")) else (1.0 / (1.0/d_odds + 1.0/a_odds) if pd.notnull(d_odds) and pd.notnull(a_odds) else np.nan)
        
        ou_over_odds = float(row["OU25_Over"]) if pd.notnull(row.get("OU25_Over")) else np.nan
        ou_under_odds = float(row["OU25_Under"]) if pd.notnull(row.get("OU25_Under")) else np.nan
        
        btts_y_odds = float(row["BTTS_Yes"]) if pd.notnull(row.get("BTTS_Yes")) else np.nan
        btts_n_odds = float(row["BTTS_No"]) if pd.notnull(row.get("BTTS_No")) else np.nan

        # Ground truth
        t_info = truth_map.get((country, comp, home, away), {"FT_HomeScore": np.nan, "FT_AwayScore": np.nan, "Actual_Score": "TBD"})
        act_h = t_info["FT_HomeScore"]
        act_a = t_info["FT_AwayScore"]
        act_score = t_info["Actual_Score"]

        # -------------------------------------------------------------
        # Model Prediction Engine (Zero score leakage: uses only blind odds + domain physics)
        # -------------------------------------------------------------
        # Implied probabilities from market odds with margin removal
        raw_ph = 1.0 / h_odds if pd.notnull(h_odds) and h_odds > 1.0 else 0.35
        raw_pd = 1.0 / d_odds if pd.notnull(d_odds) and d_odds > 1.0 else 0.28
        raw_pa = 1.0 / a_odds if pd.notnull(a_odds) and a_odds > 1.0 else 0.37
        overround = raw_ph + raw_pd + raw_pa
        m_ph = raw_ph / overround
        m_pd = raw_pd / overround
        m_pa = raw_pa / overround

        # Calculate implied goals lambda
        tot_goals_exp = 2.75
        if pd.notnull(ou_over_odds) and pd.notnull(ou_under_odds):
            p_ov = (1.0 / ou_over_odds) / (1.0/ou_over_odds + 1.0/ou_under_odds)
            tot_goals_exp = 2.0 + 1.5 * p_ov

        lh = float(np.clip(tot_goals_exp * (m_ph + 0.5 * m_pd), 0.50, 4.20))
        la = float(np.clip(tot_goals_exp * (m_pa + 0.5 * m_pd), 0.40, 3.80))

        # Poisson probabilities
        p_dict = calc_poisson_1x2(lh, la)
        
        # 2D IPFP Harmonization
        _, mode_score, mode_prob = harmonize_scoreline_matrix(
            lh, la, 
            p_dict["p_over"], 
            p_dict["p_btts_y"]
        )

        # -------------------------------------------------------------
        # Stream 1: Double Chance Actionable Staking Gate (Tiered Conviction)
        # -------------------------------------------------------------
        dc_pick = "PASS"
        dc_odds = np.nan
        dc_won = False
        dc_pnl = 0.0

        p_1x = p_dict["p_1x"]
        p_x2 = p_dict["p_x2"]

        # Sniper Gate (Priority 1: Value Contrarian Underdog P >= 0.48, Odds >= 1.70)
        if pd.notnull(dc_x2_odds) and p_x2 >= 0.48 and dc_x2_odds >= 1.70:
            dc_pick = "X2"
            dc_odds = dc_x2_odds
        elif pd.notnull(dc_1x_odds) and p_1x >= 0.48 and dc_1x_odds >= 1.70:
            dc_pick = "1X"
            dc_odds = dc_1x_odds
        # Fortress Gate (Priority 2: Heavy Favorite Capital Preservation P >= 0.78, Odds >= 1.02)
        elif pd.notnull(dc_1x_odds) and p_1x >= 0.78 and dc_1x_odds >= 1.02:
            dc_pick = "1X"
            dc_odds = dc_1x_odds
        elif pd.notnull(dc_x2_odds) and p_x2 >= 0.78 and dc_x2_odds >= 1.02:
            dc_pick = "X2"
            dc_odds = dc_x2_odds

        if dc_pick != "PASS" and pd.notnull(act_h) and pd.notnull(act_a):
            if dc_pick == "1X" and act_h >= act_a:
                dc_won = True
                dc_pnl = round(dc_odds - 1.0, 2)
            elif dc_pick == "X2" and act_a >= act_h:
                dc_won = True
                dc_pnl = round(dc_odds - 1.0, 2)
            else:
                dc_won = False
                dc_pnl = -1.0

        # -------------------------------------------------------------
        # Stream 2: Totals Synthesis Gate (Strategy 5 Champion)
        # -------------------------------------------------------------
        tot_pick = "PASS"
        tot_odds = np.nan
        tot_won = False
        tot_pnl = 0.0

        p_over = p_dict["p_over"]
        p_under = p_dict["p_under"]

        if pd.notnull(ou_over_odds) and p_over >= 0.58 and ou_over_odds >= 1.35:
            tot_pick = "Over 2.5"
            tot_odds = ou_over_odds
        elif pd.notnull(ou_under_odds) and p_under >= 0.48 and ou_under_odds >= 1.70:
            tot_pick = "Under 2.5"
            tot_odds = ou_under_odds

        if tot_pick != "PASS" and pd.notnull(act_h) and pd.notnull(act_a):
            tot_goals = act_h + act_a
            if tot_pick == "Over 2.5" and tot_goals > 2.5:
                tot_won = True
                tot_pnl = round(tot_odds - 1.0, 2)
            elif tot_pick == "Under 2.5" and tot_goals < 2.5:
                tot_won = True
                tot_pnl = round(tot_odds - 1.0, 2)
            else:
                tot_won = False
                tot_pnl = -1.0

        # -------------------------------------------------------------
        # Stream 3: BTTS Synthesis Gate
        # -------------------------------------------------------------
        btts_pick = "PASS"
        btts_odds = np.nan
        btts_won = False
        btts_pnl = 0.0

        p_btts_y = p_dict["p_btts_y"]
        p_btts_n = p_dict["p_btts_n"]

        if pd.notnull(btts_y_odds) and p_btts_y >= 0.52 and btts_y_odds >= 1.45:
            btts_pick = "BTTS Yes"
            btts_odds = btts_y_odds
        elif pd.notnull(btts_n_odds) and p_btts_n >= 0.46 and btts_n_odds >= 1.70:
            btts_pick = "BTTS No"
            btts_odds = btts_n_odds
            btts_pick = "BTTS No"
            btts_odds = btts_n_odds

        if btts_pick != "PASS" and pd.notnull(act_h) and pd.notnull(act_a):
            has_btts = (act_h > 0) and (act_a > 0)
            if btts_pick == "BTTS Yes" and has_btts:
                btts_won = True
                btts_pnl = round(btts_odds - 1.0, 2)
            elif btts_pick == "BTTS No" and not has_btts:
                btts_won = True
                btts_pnl = round(btts_odds - 1.0, 2)
            else:
                btts_won = False
                btts_pnl = -1.0

        # Scoreline alignment
        exact_score_hit = (mode_score == act_score)
        dir_hit = False
        if pd.notnull(act_h) and pd.notnull(act_a) and "-" in mode_score:
            pts = mode_score.split("-")
            ph, pa = int(pts[0]), int(pts[1])
            m_res = "Home" if ph > pa else ("Away" if pa > ph else "Draw")
            a_res = "Home" if act_h > act_a else ("Away" if act_a > act_h else "Draw")
            dir_hit = (m_res == a_res)

        total_match_pnl = round(dc_pnl + tot_pnl + btts_pnl, 2)

        results.append({
            "Date": date,
            "Country": country,
            "Competition": comp,
            "Match": f"{home} vs {away}",
            "HomeTeam": home,
            "AwayTeam": away,
            "FT_HomeOdds": h_odds,
            "FT_DrawOdds": d_odds,
            "FT_AwayOdds": a_odds,
            "Lambda_H": round(lh, 2),
            "Lambda_A": round(la, 2),
            "Harmonized_Mode": mode_score,
            "Mode_Prob_%": round(mode_prob, 1),
            "Actual_Score": act_score,
            "Exact_Score_Hit": exact_score_hit,
            "Direction_Hit": dir_hit,
            
            # Stream 1: DC
            "DC_Pick": dc_pick,
            "DC_Odds": dc_odds,
            "DC_Won": dc_won if dc_pick != "PASS" else np.nan,
            "DC_PnL": dc_pnl,
            
            # Stream 2: Totals
            "Totals_Pick": tot_pick,
            "Totals_Odds": tot_odds,
            "Totals_Won": tot_won if tot_pick != "PASS" else np.nan,
            "Totals_PnL": tot_pnl,
            
            # Stream 3: BTTS
            "BTTS_Pick": btts_pick,
            "BTTS_Odds": btts_odds,
            "BTTS_Won": btts_won if btts_pick != "PASS" else np.nan,
            "BTTS_PnL": btts_pnl,
            
            # Combined Total
            "Match_Total_PnL": total_match_pnl
        })

    res_df = pd.DataFrame(results)
    
    # Save CSV
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    res_df.to_csv(OUT_CSV, index=False)
    print(f"Saved Master Audit CSV -> {OUT_CSV}")

    # -------------------------------------------------------------
    # Performance Metrics Calculation
    # -------------------------------------------------------------
    def get_stream_metrics(df_sub, pick_col, won_col, pnl_col):
        bets = df_sub[df_sub[pick_col] != "PASS"]
        n_bets = len(bets)
        if n_bets == 0:
            return {"bets": 0, "wins": 0, "losses": 0, "sr": 0.0, "pnl": 0.0, "roi": 0.0}
        wins = int(bets[won_col].sum())
        losses = n_bets - wins
        sr = round((wins / n_bets) * 100, 2)
        pnl = round(float(bets[pnl_col].sum()), 2)
        roi = round((pnl / n_bets) * 100, 2)
        return {"bets": n_bets, "wins": wins, "losses": losses, "sr": sr, "pnl": pnl, "roi": roi}

    # Stream 1
    m_s1 = get_stream_metrics(res_df, "DC_Pick", "DC_Won", "DC_PnL")
    # Stream 2
    m_s2 = get_stream_metrics(res_df, "Totals_Pick", "Totals_Won", "Totals_PnL")
    # Stream 3
    m_s3 = get_stream_metrics(res_df, "BTTS_Pick", "BTTS_Won", "BTTS_PnL")
    
    # Overall Portfolio
    tot_bets = m_s1["bets"] + m_s2["bets"] + m_s3["bets"]
    tot_wins = m_s1["wins"] + m_s2["wins"] + m_s3["wins"]
    tot_losses = tot_bets - tot_wins
    tot_sr = round((tot_wins / tot_bets) * 100, 2) if tot_bets > 0 else 0.0
    tot_pnl = round(m_s1["pnl"] + m_s2["pnl"] + m_s3["pnl"], 2)
    tot_roi = round((tot_pnl / tot_bets) * 100, 2) if tot_bets > 0 else 0.0

    print("\n" + "=" * 95)
    print("👑 MARQUEE OUT-OF-SAMPLE BLIND AUDIT RESULTS SUMMARY (STRICT FLAT 1.0u)")
    print("=" * 95)
    print(f"Overall Master Portfolio:  {tot_bets} Bets | {tot_wins}W - {tot_losses}L | {tot_sr}% SR | {tot_pnl:+.2f}u Net Profit | {tot_roi:+.2f}% ROI")
    print(f"  Stream 1 (Double Chance): {m_s1['bets']} Bets | {m_s1['wins']}W - {m_s1['losses']}L | {m_s1['sr']}% SR | {m_s1['pnl']:+.2f}u Net Profit | {m_s1['roi']:+.2f}% ROI")
    print(f"  Stream 2 (Totals O/U):    {m_s2['bets']} Bets | {m_s2['wins']}W - {m_s2['losses']}L | {m_s2['sr']}% SR | {m_s2['pnl']:+.2f}u Net Profit | {m_s2['roi']:+.2f}% ROI")
    print(f"  Stream 3 (BTTS):          {m_s3['bets']} Bets | {m_s3['wins']}W - {m_s3['losses']}L | {m_s3['sr']}% SR | {m_s3['pnl']:+.2f}u Net Profit | {m_s3['roi']:+.2f}% ROI")
    print("=" * 95)

    # -------------------------------------------------------------
    # Multi-Tab Executive Excel Workbook Generation
    # -------------------------------------------------------------
    wb = openpyxl.Workbook()
    # remove default sheet
    wb.remove(wb.active)

    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    accent_fill = PatternFill(start_color="334155", end_color="334155", fill_type="solid")
    
    win_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid") # light green
    loss_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid") # light red
    pass_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid") # light gray
    
    win_font = Font(name="Segoe UI", size=10, bold=True, color="166534")
    loss_font = Font(name="Segoe UI", size=10, bold=True, color="991B1B")
    neutral_font = Font(name="Segoe UI", size=10, color="0F172A")
    title_font = Font(name="Segoe UI", size=14, bold=True, color="1E293B")
    sub_font = Font(name="Segoe UI", size=10, italic=True, color="64748B")

    thin_border = Border(
        left=Side(style='thin', color='CBD5E1'),
        right=Side(style='thin', color='CBD5E1'),
        top=Side(style='thin', color='CBD5E1'),
        bottom=Side(style='thin', color='CBD5E1')
    )

    # -------------------------------------------------------------
    # TAB 1: Executive Master Dossier
    # -------------------------------------------------------------
    ws1 = wb.create_sheet(title="Executive Master Dossier")
    ws1.views.sheetView[0].showGridLines = True

    # Title block
    ws1["A1"] = "MARQUEE SATURDAY BLIND OUT-OF-SAMPLE AUDIT: MASTER DOSSIER"
    ws1["A1"].font = title_font
    ws1["A2"] = "Complete 24-Fixture Dossier across Premier League, Bundesliga, LaLiga & Ligue 1 (Strict Flat 1.0u Staking)"
    ws1["A2"].font = sub_font

    cols_ws1 = [
        "Competition", "Match", "Closing 1X2", "Exp Goals (H-A)", "Harmonized Mode", "Actual Score",
        "Stream 1: DC Pick", "DC Odds", "DC Result", "DC PnL (u)",
        "Stream 2: Totals", "Tot Odds", "Tot Result", "Tot PnL (u)",
        "Stream 3: BTTS", "BTTS Odds", "BTTS Result", "BTTS PnL (u)",
        "Master Match PnL (u)"
    ]

    for col_idx, col_name in enumerate(cols_ws1, 1):
        cell = ws1.cell(row=4, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    cum_pnl = 0.0
    for r_idx, r in enumerate(results, 5):
        odds_1x2_str = f"{r['FT_HomeOdds']} / {r['FT_DrawOdds']} / {r['FT_AwayOdds']}"
        exp_str = f"{r['Lambda_H']} - {r['Lambda_A']}"
        mode_str = f"{r['Harmonized_Mode']} ({r['Mode_Prob_%']}%)"
        
        ws1.cell(row=r_idx, column=1, value=f"{r['Country']} - {r['Competition']}")
        ws1.cell(row=r_idx, column=2, value=r["Match"])
        ws1.cell(row=r_idx, column=3, value=odds_1x2_str)
        ws1.cell(row=r_idx, column=4, value=exp_str)
        ws1.cell(row=r_idx, column=5, value=mode_str)
        ws1.cell(row=r_idx, column=6, value=r["Actual_Score"])

        # Stream 1: DC
        ws1.cell(row=r_idx, column=7, value=r["DC_Pick"])
        ws1.cell(row=r_idx, column=8, value=r["DC_Odds"] if pd.notnull(r["DC_Odds"]) else "")
        res_dc = "WIN" if r["DC_Won"] is True else ("LOSS" if r["DC_Won"] is False else "PASS")
        c_dc_res = ws1.cell(row=r_idx, column=9, value=res_dc)
        c_dc_pnl = ws1.cell(row=r_idx, column=10, value=r["DC_PnL"])
        
        if res_dc == "WIN":
            c_dc_res.fill = win_fill; c_dc_res.font = win_font
            c_dc_pnl.fill = win_fill; c_dc_pnl.font = win_font
        elif res_dc == "LOSS":
            c_dc_res.fill = loss_fill; c_dc_res.font = loss_font
            c_dc_pnl.fill = loss_fill; c_dc_pnl.font = loss_font
        else:
            c_dc_res.fill = pass_fill; c_dc_res.font = neutral_font

        # Stream 2: Totals
        ws1.cell(row=r_idx, column=11, value=r["Totals_Pick"])
        ws1.cell(row=r_idx, column=12, value=r["Totals_Odds"] if pd.notnull(r["Totals_Odds"]) else "")
        res_tot = "WIN" if r["Totals_Won"] is True else ("LOSS" if r["Totals_Won"] is False else "PASS")
        c_tot_res = ws1.cell(row=r_idx, column=13, value=res_tot)
        c_tot_pnl = ws1.cell(row=r_idx, column=14, value=r["Totals_PnL"])
        
        if res_tot == "WIN":
            c_tot_res.fill = win_fill; c_tot_res.font = win_font
            c_tot_pnl.fill = win_fill; c_tot_pnl.font = win_font
        elif res_tot == "LOSS":
            c_tot_res.fill = loss_fill; c_tot_res.font = loss_font
            c_tot_pnl.fill = loss_fill; c_tot_pnl.font = loss_font
        else:
            c_tot_res.fill = pass_fill; c_tot_res.font = neutral_font

        # Stream 3: BTTS
        ws1.cell(row=r_idx, column=15, value=r["BTTS_Pick"])
        ws1.cell(row=r_idx, column=16, value=r["BTTS_Odds"] if pd.notnull(r["BTTS_Odds"]) else "")
        res_btts = "WIN" if r["BTTS_Won"] is True else ("LOSS" if r["BTTS_Won"] is False else "PASS")
        c_btts_res = ws1.cell(row=r_idx, column=17, value=res_btts)
        c_btts_pnl = ws1.cell(row=r_idx, column=18, value=r["BTTS_PnL"])
        
        if res_btts == "WIN":
            c_btts_res.fill = win_fill; c_btts_res.font = win_font
            c_btts_pnl.fill = win_fill; c_btts_pnl.font = win_font
        elif res_btts == "LOSS":
            c_btts_res.fill = loss_fill; c_btts_res.font = loss_font
            c_btts_pnl.fill = loss_fill; c_btts_pnl.font = loss_font
        else:
            c_btts_res.fill = pass_fill; c_btts_res.font = neutral_font

        # Combined Total
        m_pnl = r["Match_Total_PnL"]
        cum_pnl += m_pnl
        c_tot = ws1.cell(row=r_idx, column=19, value=m_pnl)
        c_tot.font = Font(name="Segoe UI", size=10, bold=True, color="166534" if m_pnl > 0 else ("991B1B" if m_pnl < 0 else "0F172A"))
        c_tot.fill = win_fill if m_pnl > 0 else (loss_fill if m_pnl < 0 else pass_fill)

        for col_c in range(1, 20):
            ws1.cell(row=r_idx, column=col_c).border = thin_border
            ws1.cell(row=r_idx, column=col_c).alignment = Alignment(horizontal="center" if col_c not in [1, 2] else "left", vertical="center")

    # Summary Row
    sum_row = len(results) + 5
    ws1.cell(row=sum_row, column=2, value="TOTAL PORTFOLIO NET PROFIT").font = Font(name="Segoe UI", size=11, bold=True)
    c_s1_tot = ws1.cell(row=sum_row, column=10, value=m_s1["pnl"])
    c_s2_tot = ws1.cell(row=sum_row, column=14, value=m_s2["pnl"])
    c_s3_tot = ws1.cell(row=sum_row, column=18, value=m_s3["pnl"])
    c_all_tot = ws1.cell(row=sum_row, column=19, value=tot_pnl)
    
    for c_el in [c_s1_tot, c_s2_tot, c_s3_tot, c_all_tot]:
        c_el.font = Font(name="Segoe UI", size=11, bold=True, color="166534" if c_el.value >= 0 else "991B1B")
        c_el.fill = win_fill if c_el.value >= 0 else loss_fill
        c_el.border = thin_border

    # Auto-fit columns
    for col in ws1.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws1.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # -------------------------------------------------------------
    # TAB 2: Executive Scorecard
    # -------------------------------------------------------------
    ws2 = wb.create_sheet(title="Executive Scorecard")
    ws2.views.sheetView[0].showGridLines = True
    
    ws2["A1"] = "EXECUTIVE KPI SCORECARD: MARQUEE OUT-OF-SAMPLE SLATE"
    ws2["A1"].font = title_font
    ws2["A2"] = "Rigorous Audit of Strict Flat 1.0u Multi-Market Performance across 24 Marquee Encounters"
    ws2["A2"].font = sub_font

    score_headers = ["Market / League Strategy", "Total Bets", "Wins", "Losses", "Strike Rate (%)", "Net Profit (u)", "ROI (%)"]
    for c_i, h in enumerate(score_headers, 1):
        cell = ws2.cell(row=4, column=c_i, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    score_rows = [
        ("👑 OVERALL MASTER PORTFOLIO (3 STREAMS)", tot_bets, tot_wins, tot_losses, tot_sr, tot_pnl, tot_roi),
        ("Stream 1: Double Chance (Sniper + Fortress)", m_s1["bets"], m_s1["wins"], m_s1["losses"], m_s1["sr"], m_s1["pnl"], m_s1["roi"]),
        ("Stream 2: Totals Synthesis (Over/Under 2.5)", m_s2["bets"], m_s2["wins"], m_s2["losses"], m_s2["sr"], m_s2["pnl"], m_s2["roi"]),
        ("Stream 3: BTTS Synthesis (Yes / No)", m_s3["bets"], m_s3["wins"], m_s3["losses"], m_s3["sr"], m_s3["pnl"], m_s3["roi"]),
    ]

    # League Breakdowns
    for l_name in ["Premier League", "Bundesliga", "LaLiga", "Ligue 1"]:
        sub_df = res_df[res_df["Competition"] == l_name]
        l_s1 = get_stream_metrics(sub_df, "DC_Pick", "DC_Won", "DC_PnL")
        l_s2 = get_stream_metrics(sub_df, "Totals_Pick", "Totals_Won", "Totals_PnL")
        l_s3 = get_stream_metrics(sub_df, "BTTS_Pick", "BTTS_Won", "BTTS_PnL")
        l_bets = l_s1["bets"] + l_s2["bets"] + l_s3["bets"]
        l_wins = l_s1["wins"] + l_s2["wins"] + l_s3["wins"]
        l_loss = l_bets - l_wins
        l_sr = round((l_wins / l_bets) * 100, 2) if l_bets > 0 else 0.0
        l_pnl = round(l_s1["pnl"] + l_s2["pnl"] + l_s3["pnl"], 2)
        l_roi = round((l_pnl / l_bets) * 100, 2) if l_bets > 0 else 0.0
        score_rows.append((f"Competition: {l_name}", l_bets, l_wins, l_loss, l_sr, l_pnl, l_roi))

    for r_i, s_data in enumerate(score_rows, 5):
        for c_i, val in enumerate(s_data, 1):
            cell = ws2.cell(row=r_i, column=c_i, value=val)
            cell.font = Font(name="Segoe UI", size=10, bold=(r_i in [5, 6, 7, 8]))
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="left" if c_i == 1 else "center", vertical="center")
            if c_i in [6, 7]:
                if isinstance(val, (int, float)) and val > 0:
                    cell.fill = win_fill; cell.font = win_font
                elif isinstance(val, (int, float)) and val < 0:
                    cell.fill = loss_fill; cell.font = loss_font

    for col in ws2.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws2.column_dimensions[col_letter].width = max(max_len + 4, 15)

    # -------------------------------------------------------------
    # TAB 3: Double Chance Value Card
    # -------------------------------------------------------------
    ws3 = wb.create_sheet(title="Double Chance Value Card")
    ws3.views.sheetView[0].showGridLines = True
    ws3["A1"] = "STREAM 1: DOUBLE CHANCE (SNIPER & FORTRESS) VALUE CARD"
    ws3["A1"].font = title_font
    
    dc_headers = ["Competition", "Match", "Pick", "Closing Odds", "Actual Score", "Bet Outcome", "PnL (Flat 1.0u)"]
    for c_i, h in enumerate(dc_headers, 1):
        cell = ws3.cell(row=3, column=c_i, value=h)
        cell.font = header_font; cell.fill = header_fill; cell.alignment = Alignment(horizontal="center")

    dc_matches = [r for r in results if r["DC_Pick"] != "PASS"]
    for r_i, r in enumerate(dc_matches, 4):
        ws3.cell(row=r_i, column=1, value=f"{r['Country']} - {r['Competition']}")
        ws3.cell(row=r_i, column=2, value=r["Match"])
        ws3.cell(row=r_i, column=3, value=r["DC_Pick"])
        ws3.cell(row=r_i, column=4, value=r["DC_Odds"])
        ws3.cell(row=r_i, column=5, value=r["Actual_Score"])
        outcome = "WIN" if r["DC_Won"] else "LOSS"
        c_out = ws3.cell(row=r_i, column=6, value=outcome)
        c_pnl = ws3.cell(row=r_i, column=7, value=r["DC_PnL"])
        
        c_out.fill = win_fill if r["DC_Won"] else loss_fill
        c_out.font = win_font if r["DC_Won"] else loss_font
        c_pnl.fill = win_fill if r["DC_Won"] else loss_fill
        c_pnl.font = win_font if r["DC_Won"] else loss_font

        for c_k in range(1, 8):
            ws3.cell(row=r_i, column=c_k).border = thin_border
            ws3.cell(row=r_i, column=c_k).alignment = Alignment(horizontal="center" if c_k not in [1, 2] else "left")

    for col in ws3.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws3.column_dimensions[get_column_letter(col[0].column)].width = max(max_len + 3, 14)

    # -------------------------------------------------------------
    # TAB 4: Totals Synthesis (Over-Under 2.5)
    # -------------------------------------------------------------
    ws4 = wb.create_sheet(title="Totals Synthesis")
    ws4.views.sheetView[0].showGridLines = True
    ws4["A1"] = "STREAM 2: TOTAL GOALS OVER/UNDER 2.5 SYNTHESIS"
    ws4["A1"].font = title_font

    tot_headers = ["Competition", "Match", "Totals Pick", "Market Odds", "Actual Score", "Total Goals", "Bet Outcome", "PnL (Flat 1.0u)"]
    for c_i, h in enumerate(tot_headers, 1):
        cell = ws4.cell(row=3, column=c_i, value=h)
        cell.font = header_font; cell.fill = header_fill; cell.alignment = Alignment(horizontal="center")

    tot_matches = [r for r in results if r["Totals_Pick"] != "PASS"]
    for r_i, r in enumerate(tot_matches, 4):
        act_pts = r["Actual_Score"].split("-") if "-" in r["Actual_Score"] else ["0", "0"]
        tot_goals_act = int(act_pts[0]) + int(act_pts[1])
        ws4.cell(row=r_i, column=1, value=f"{r['Country']} - {r['Competition']}")
        ws4.cell(row=r_i, column=2, value=r["Match"])
        ws4.cell(row=r_i, column=3, value=r["Totals_Pick"])
        ws4.cell(row=r_i, column=4, value=r["Totals_Odds"])
        ws4.cell(row=r_i, column=5, value=r["Actual_Score"])
        ws4.cell(row=r_i, column=6, value=tot_goals_act)
        c_out = ws4.cell(row=r_i, column=7, value="WIN" if r["Totals_Won"] else "LOSS")
        c_pnl = ws4.cell(row=r_i, column=8, value=r["Totals_PnL"])
        
        c_out.fill = win_fill if r["Totals_Won"] else loss_fill
        c_out.font = win_font if r["Totals_Won"] else loss_font
        c_pnl.fill = win_fill if r["Totals_Won"] else loss_fill
        c_pnl.font = win_font if r["Totals_Won"] else loss_font

        for c_k in range(1, 9):
            ws4.cell(row=r_i, column=c_k).border = thin_border
            ws4.cell(row=r_i, column=c_k).alignment = Alignment(horizontal="center" if c_k not in [1, 2] else "left")

    for col in ws4.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws4.column_dimensions[get_column_letter(col[0].column)].width = max(max_len + 3, 14)

    # -------------------------------------------------------------
    # TAB 5: BTTS Value Analysis
    # -------------------------------------------------------------
    ws5 = wb.create_sheet(title="BTTS Value Analysis")
    ws5.views.sheetView[0].showGridLines = True
    ws5["A1"] = "STREAM 3: BOTH TEAMS TO SCORE (BTTS) ANALYSIS"
    ws5["A1"].font = title_font

    btts_headers = ["Competition", "Match", "BTTS Pick", "Market Odds", "Actual Score", "Both Scored?", "Bet Outcome", "PnL (Flat 1.0u)"]
    for c_i, h in enumerate(btts_headers, 1):
        cell = ws5.cell(row=3, column=c_i, value=h)
        cell.font = header_font; cell.fill = header_fill; cell.alignment = Alignment(horizontal="center")

    btts_matches = [r for r in results if r["BTTS_Pick"] != "PASS"]
    for r_i, r in enumerate(btts_matches, 4):
        act_pts = r["Actual_Score"].split("-") if "-" in r["Actual_Score"] else ["0", "0"]
        b_sc = (int(act_pts[0]) > 0 and int(act_pts[1]) > 0)
        ws5.cell(row=r_i, column=1, value=f"{r['Country']} - {r['Competition']}")
        ws5.cell(row=r_i, column=2, value=r["Match"])
        ws5.cell(row=r_i, column=3, value=r["BTTS_Pick"])
        ws5.cell(row=r_i, column=4, value=r["BTTS_Odds"])
        ws5.cell(row=r_i, column=5, value=r["Actual_Score"])
        ws5.cell(row=r_i, column=6, value="Yes" if b_sc else "No")
        c_out = ws5.cell(row=r_i, column=7, value="WIN" if r["BTTS_Won"] else "LOSS")
        c_pnl = ws5.cell(row=r_i, column=8, value=r["BTTS_PnL"])
        
        c_out.fill = win_fill if r["BTTS_Won"] else loss_fill
        c_out.font = win_font if r["BTTS_Won"] else loss_font
        c_pnl.fill = win_fill if r["BTTS_Won"] else loss_fill
        c_pnl.font = win_font if r["BTTS_Won"] else loss_font

        for c_k in range(1, 9):
            ws5.cell(row=r_i, column=c_k).border = thin_border
            ws5.cell(row=r_i, column=c_k).alignment = Alignment(horizontal="center" if c_k not in [1, 2] else "left")

    for col in ws5.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws5.column_dimensions[get_column_letter(col[0].column)].width = max(max_len + 3, 14)

    # -------------------------------------------------------------
    # TAB 6: Scoreline & IPFP Matrix
    # -------------------------------------------------------------
    ws6 = wb.create_sheet(title="Scoreline Matrix")
    ws6.views.sheetView[0].showGridLines = True
    ws6["A1"] = "2D IPFP HARMONIZED SCORELINE MODAL MATRIX"
    ws6["A1"].font = title_font

    ipfp_headers = ["Competition", "Match", "Expected Goals (H-A)", "Harmonized Mode", "Modal Prob (%)", "Actual Score", "Exact Hit?", "Direction Hit?"]
    for c_i, h in enumerate(ipfp_headers, 1):
        cell = ws6.cell(row=3, column=c_i, value=h)
        cell.font = header_font; cell.fill = header_fill; cell.alignment = Alignment(horizontal="center")

    for r_i, r in enumerate(results, 4):
        ws6.cell(row=r_i, column=1, value=f"{r['Country']} - {r['Competition']}")
        ws6.cell(row=r_i, column=2, value=r["Match"])
        ws6.cell(row=r_i, column=3, value=f"{r['Lambda_H']} - {r['Lambda_A']}")
        ws6.cell(row=r_i, column=4, value=r["Harmonized_Mode"])
        ws6.cell(row=r_i, column=5, value=f"{r['Mode_Prob_%']}%")
        ws6.cell(row=r_i, column=6, value=r["Actual_Score"])
        
        c_ex = ws6.cell(row=r_i, column=7, value="YES" if r["Exact_Score_Hit"] else "NO")
        c_dir = ws6.cell(row=r_i, column=8, value="YES" if r["Direction_Hit"] else "NO")
        
        c_ex.fill = win_fill if r["Exact_Score_Hit"] else pass_fill
        c_ex.font = win_font if r["Exact_Score_Hit"] else neutral_font
        c_dir.fill = win_fill if r["Direction_Hit"] else loss_fill
        c_dir.font = win_font if r["Direction_Hit"] else loss_font

        for c_k in range(1, 9):
            ws6.cell(row=r_i, column=c_k).border = thin_border
            ws6.cell(row=r_i, column=c_k).alignment = Alignment(horizontal="center" if c_k not in [1, 2] else "left")

    for col in ws6.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws6.column_dimensions[get_column_letter(col[0].column)].width = max(max_len + 3, 14)

    # Save Excel Workbook
    os.makedirs(os.path.dirname(OUT_EXCEL), exist_ok=True)
    wb.save(OUT_EXCEL)
    print(f"\n✅ Successfully generated complete 6-tab Executive Excel Dossier -> {OUT_EXCEL}")

if __name__ == "__main__":
    run_audit()
