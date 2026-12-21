"""
generate_full_300_matches_dossier.py
------------------------------------
Generates the Complete Master 300-Match Out-of-Sample Visual Dossier (.xlsx)
for the English Premier League Quantitative Modeling Suite.

Contains 4 fully formatted sheets across all 300 test matches:
1. Executive Overview (300 matches: xG, FT/HT scores, Options A/B/C, Totals, Actuals)
2. Model Ballot (HT & FT) (2,100 rows: All 7 mathematical paradigms per match)
3. Dixon-Coles Heatmaps (300 matches: Full 6x6 FT & HT grids with ColorScaleRule)
4. Standalone Team Totals (300 matches: Single-team expectations, O/U 1.5, Clean Sheets)

All percentages formatted strictly to 1 decimal place (0.0%).
Generates both timestamped and canonical Excel workbooks.
"""

import sys
from pathlib import Path
from datetime import datetime
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import poisson, norm

import openpyxl
from openpyxl.formatting.rule import ColorScaleRule, Rule
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.styles.differential import DifferentialStyle
from openpyxl.utils import get_column_letter

# Set paths
BASE_DIR = Path("sports/soccer/leagues/england/premier_league")
SCRIPTS_DIR = BASE_DIR / "scripts"
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.append(str(SCRIPTS_DIR))
from predict_upcoming_slate import (
    PremierLeagueDomainTracker,
    load_safeguarded_cup_calendar,
    compute_single_feature_vector,
    build_dc_matrix,
    derive_market_probs,
    train_production_engines,
    FEATURE_COLS
)

def run():
    print("=" * 80)
    print("🚀 GENERATING PREMIER LEAGUE FULL 300-MATCH OUT-OF-SAMPLE DOSSIER")
    print("=" * 80)

    train_csv = DATA_DIR / "train_slate.csv"
    test_csv = DATA_DIR / "test_slate_300.csv"

    if not train_csv.exists() or not test_csv.exists():
        print(f"Error: Datasets not found in {DATA_DIR}")
        return

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    train_df['Date_Clean'] = pd.to_datetime(train_df['Date_Clean'])
    test_df['Date_Clean'] = pd.to_datetime(test_df['Date_Clean'])

    pl_teams = set(train_df['HomeTeam']).union(set(train_df['AwayTeam'])).union(
        set(test_df['HomeTeam'])).union(set(test_df['AwayTeam']))
    cup_calendar = load_safeguarded_cup_calendar(pl_teams)
    tracker = PremierLeagueDomainTracker(pl_teams, cup_calendar)

    print(f"Extracting features across {len(train_df)} training matches...")
    engines = train_production_engines(train_df, tracker)
    print("Fitting the 6-Model Tournament Ballot...")

    print(f"Advancing domain tracker and generating dossier across all {len(test_df)} test matches...")

    matches_dossier = []

    for idx, row in test_df.iterrows():
        home = str(row['HomeTeam']).strip()
        away = str(row['AwayTeam']).strip()
        match_date = pd.to_datetime(row['Date_Clean'])
        odds = row.to_dict()

        f_vec = compute_single_feature_vector(tracker, home, away, match_date)
        f_df = pd.DataFrame([f_vec])[FEATURE_COLS]
        f_scaled = engines['scaler'].transform(f_df)

        # Predict full-time goals across paradigms
        p1_h = max(0.2, float(engines['m1_h'].predict(f_df)[0]))
        p1_a = max(0.2, float(engines['m1_a'].predict(f_df)[0]))
        p2_h = max(0.2, float(engines['m2_h'].predict(f_df)[0]))
        p2_a = max(0.2, float(engines['m2_a'].predict(f_df)[0]))
        p3_h = max(0.2, float(engines['m3_h'].predict(f_df)[0]))
        p3_a = max(0.2, float(engines['m3_a'].predict(f_df)[0]))
        p4_h = max(0.2, float(engines['m4_h'].predict(f_scaled)[0]))
        p4_a = max(0.2, float(engines['m4_a'].predict(f_scaled)[0]))
        p5_h = max(0.2, float(engines['m5_h'].predict(f_scaled)[0]))
        p5_a = max(0.2, float(engines['m5_a'].predict(f_scaled)[0]))

        # Half-Time goals (calibrated ratio)
        ht_ratio = 0.45
        p1_h_ht, p1_a_ht = p1_h * ht_ratio, p1_a * ht_ratio
        p2_h_ht, p2_a_ht = p2_h * ht_ratio, p2_a * ht_ratio
        p3_h_ht, p3_a_ht = p3_h * ht_ratio, p3_a * ht_ratio
        p4_h_ht, p4_a_ht = p4_h * ht_ratio, p4_a * ht_ratio
        p5_h_ht, p5_a_ht = p5_h * ht_ratio, p5_a * ht_ratio

        # Mean continuous expectations
        mean_h = float(np.mean([p1_h, p2_h, p3_h, p4_h, p5_h]))
        mean_a = float(np.mean([p1_a, p2_a, p3_a, p4_a, p5_a]))
        mean_h_ht = mean_h * ht_ratio
        mean_a_ht = mean_a * ht_ratio

        # Paradigm 6: Continuous Goal Margin MOV
        mov_ft = max(-4.0, min(4.0, float(engines['m6_mov'].predict(f_df)[0])))
        mov_ht = mov_ft * ht_ratio
        sigma_ft = 1.35
        p_home_mov = float(1.0 - norm.cdf(0.5, loc=mov_ft, scale=sigma_ft))
        p_away_mov = float(norm.cdf(-0.5, loc=mov_ft, scale=sigma_ft))
        p_draw_mov = float(max(0.05, 1.0 - (p_home_mov + p_away_mov)))

        # Paradigm 7: Draw Hunter
        p_draw_dh = float(engines['m7_draw'].predict_proba(f_df)[0, 1])
        rem_dh = max(0.01, 1.0 - p_draw_dh)
        ratio_h = mean_h / max(0.01, mean_h + mean_a)
        p_home_dh = rem_dh * ratio_h
        p_away_dh = rem_dh * (1.0 - ratio_h)

        # Full-Time and Half-Time Dixon-Coles Bivariate Coupling Matrices
        dc_matrix_ft = build_dc_matrix(mean_h, mean_a, rho=-0.075, max_goals=5)
        dc_matrix_ht = build_dc_matrix(mean_h_ht, mean_a_ht, rho=-0.050, max_goals=5)

        probs_ft = derive_market_probs(dc_matrix_ft)
        probs_ht = derive_market_probs(dc_matrix_ht)

        all_models = [
            derive_market_probs(build_dc_matrix(p1_h, p1_a, -0.075, 5)),
            derive_market_probs(build_dc_matrix(p2_h, p2_a, -0.075, 5)),
            derive_market_probs(build_dc_matrix(p3_h, p3_a, -0.075, 5)),
            derive_market_probs(build_dc_matrix(p4_h, p4_a, -0.075, 5)),
            derive_market_probs(build_dc_matrix(p5_h, p5_a, -0.075, 5)),
            {'1X2_Home': p_home_mov, '1X2_Draw': p_draw_mov, '1X2_Away': p_away_mov,
             'DC_1X': p_home_mov + p_draw_mov, 'DC_X2': p_away_mov + p_draw_mov,
             'DNB_Home': p_home_mov / max(0.01, p_home_mov + p_away_mov),
             'DNB_Away': p_away_mov / max(0.01, p_home_mov + p_away_mov),
             'OU25_Under': probs_ft['OU25_Under'], 'OU25_Over': probs_ft['OU25_Over']}
        ]

        # Market Odds
        odd_1 = odds.get('FT_HomeOdds', np.nan)
        odd_x = odds.get('FT_DrawOdds', np.nan)
        odd_2 = odds.get('FT_AwayOdds', np.nan)
        odd_1x = odds.get('DC_FT_1X', np.nan)
        odd_x2 = odds.get('DC_FT_X2', np.nan)
        if pd.isnull(odd_1x) and pd.notnull(odd_1) and pd.notnull(odd_x):
            odd_1x = round(1.0 / (1.0/odd_1 + 1.0/odd_x), 2)
        if pd.isnull(odd_x2) and pd.notnull(odd_2) and pd.notnull(odd_x):
            odd_x2 = round(1.0 / (1.0/odd_2 + 1.0/odd_x), 2)
        odd_u25 = odds.get('OU25_Under', np.nan)
        odd_dnb_a = odds.get('DNB_Away', np.nan)

        mean_p_1x = float(np.mean([m['DC_1X'] for m in all_models]))
        mean_p_x2 = float(np.mean([m['DC_X2'] for m in all_models]))

        v_1x = sum(1 for m in all_models if (m['DC_1X'] * odd_1x - 1.0) >= 0.12) if pd.notnull(odd_1x) else 0
        v_x2 = sum(1 for m in all_models if (m['DC_X2'] * odd_x2 - 1.0) >= 0.12) if pd.notnull(odd_x2) else 0
        v_draw = sum(1 for m in all_models if (m['1X2_Draw'] * odd_x - 1.0) >= 0.10) if pd.notnull(odd_x) and odd_x >= 3.20 else 0
        v_u25 = sum(1 for m in all_models if (m['OU25_Under'] * odd_u25 - 1.0) >= 0.10) if pd.notnull(odd_u25) else 0
        v_dnb_a = sum(1 for m in all_models if (m['DNB_Away'] * odd_dnb_a - 1.0) >= 0.10) if pd.notnull(odd_dnb_a) and odd_dnb_a >= 2.00 else 0

        # Guardrails
        is_strong_home_fav = pd.notnull(odd_1) and odd_1 <= 1.75
        is_away_fatigued = f_vec['is_fatigued_away'] == 1.0 or f_vec['rest_diff'] >= 3.0

        # Option A: The Ultra-Sniper Fortress
        opt_a_picks = []
        if v_1x >= 4 and mean_p_1x >= 0.55 and pd.notnull(odd_1x) and odd_1x >= 1.60:
            opt_a_picks.append(f"DC 1X @ {odd_1x:.2f} (Prob {mean_p_1x*100:.1f}%)")
        elif v_x2 >= 4 and mean_p_x2 >= 0.58 and pd.notnull(odd_x2) and odd_x2 >= 1.60:
            if not is_strong_home_fav and not is_away_fatigued:
                opt_a_picks.append(f"DC X2 @ {odd_x2:.2f} (Prob {mean_p_x2*100:.1f}%)")
        opt_a_str = " | ".join(opt_a_picks) if opt_a_picks else "PASS"

        # Option B: Balanced Alpha Engine
        opt_b_picks = list(opt_a_picks)
        if not opt_b_picks:
            if v_1x >= 4 and mean_p_1x >= 0.50 and pd.notnull(odd_1x) and odd_1x >= 1.60:
                opt_b_picks.append(f"DC 1X @ {odd_1x:.2f} (Prob {mean_p_1x*100:.1f}%)")
            elif v_x2 >= 4 and mean_p_x2 >= 0.50 and pd.notnull(odd_x2) and odd_x2 >= 1.60:
                if not (is_strong_home_fav and is_away_fatigued):
                    opt_b_picks.append(f"DC X2 @ {odd_x2:.2f} (Prob {mean_p_x2*100:.1f}%)")
            elif v_draw >= 4 and abs(f_vec['elo_diff']) <= 120.0 and odd_x >= 3.20:
                opt_b_picks.append(f"DRAW @ {odd_x:.2f} (Parity Draw)")
            elif v_u25 >= 4 and pd.notnull(odd_u25) and 1.65 <= odd_u25 <= 2.50 and f_vec['high_tempo_match'] == 0.0:
                opt_b_picks.append(f"Under 2.5 @ {odd_u25:.2f} (MOV Defense)")
        opt_b_str = " | ".join(opt_b_picks) if opt_b_picks else "PASS"

        # Option C: Active Capital Maximizer
        opt_c_picks = list(opt_b_picks)
        if not opt_c_picks:
            is_heavy_mismatch = (pd.notnull(odd_1) and odd_1 <= 1.40) or (pd.notnull(odd_2) and odd_2 <= 1.40) or abs(f_vec['elo_diff']) > 150.0
            if v_draw >= 3 and pd.notnull(odd_x) and 3.20 <= odd_x <= 4.50 and not is_heavy_mismatch:
                opt_c_picks.append(f"DRAW @ {odd_x:.2f} (Parity Value)")
            elif v_dnb_a >= 3 and pd.notnull(odd_dnb_a) and odd_dnb_a >= 2.00:
                opt_c_picks.append(f"DNB Away @ {odd_dnb_a:.2f} (Dog DNB)")
            elif v_u25 >= 3 and pd.notnull(odd_u25) and 1.65 <= odd_u25 <= 2.50 and f_vec['high_tempo_match'] == 0.0:
                opt_c_picks.append(f"Under 2.5 @ {odd_u25:.2f} (Defensive Value)")
        opt_c_str = " | ".join(opt_c_picks) if opt_c_picks else "PASS"

        # Single Team Totals
        p_h_u15 = float(poisson.cdf(1, mean_h))
        p_h_o15 = 1.0 - p_h_u15
        p_a_u15 = float(poisson.cdf(1, mean_a))
        p_a_o15 = 1.0 - p_a_u15
        p_h_cs = float(poisson.pmf(0, mean_a))
        p_a_cs = float(poisson.pmf(0, mean_h))

        tt_signals = []
        if p_a_u15 >= 0.70 and mean_a <= 1.05:
            tt_signals.append(f"{away} Under 1.5 (Prob {p_a_u15*100:.1f}%)")
        elif p_h_u15 >= 0.70 and mean_h <= 1.05:
            tt_signals.append(f"{home} Under 1.5 (Prob {p_h_u15*100:.1f}%)")
        elif p_h_o15 >= 0.65 and mean_h >= 2.10:
            tt_signals.append(f"{home} Over 1.5 (Prob {p_h_o15*100:.1f}%)")
        elif p_h_cs >= 0.45:
            tt_signals.append(f"{home} Clean Sheet (Prob {p_h_cs*100:.1f}%)")
        tt_sig_str = " | ".join(tt_signals) if tt_signals else "PASS"

        # Tactical Notes
        tactical_notes = []
        if f_vec['is_derby'] == 1.0:
            tactical_notes.append("Local Derby (Elo compressed 30%)")
        if f_vec['is_fatigued_away'] == 1.0:
            tactical_notes.append(f"Away Rest Deficit ({f_vec['rest_a']:.0f}d vs {f_vec['rest_h']:.0f}d)")
        if f_vec['h2h_count'] >= 3:
            tactical_notes.append(f"H2H Friction ({f_vec['h2h_count']} past meetings, draw prob {f_vec['h2h_draw_smoothed']*100:.1f}%)")
        if abs(f_vec['mom_diff']) >= 0.75:
            lead = home if f_vec['mom_diff'] > 0 else away
            tactical_notes.append(f"{lead} in Purple Patch (Mom Vel {abs(f_vec['mom_diff']):.2f})")
        notes_str = "; ".join(tactical_notes) if tactical_notes else "Standard league conditions"

        # Model ballot list
        models_breakdown = [
            {'name': '1. XGBoost Regressor', 'ft_h': f"{p1_h:.2f}", 'ft_a': f"{p1_a:.2f}",
             'ht_h': f"{p1_h_ht:.2f}", 'ht_a': f"{p1_a_ht:.2f}",
             'probs_ft': derive_market_probs(build_dc_matrix(p1_h, p1_a, -0.075, 5)),
             'probs_ht': derive_market_probs(build_dc_matrix(p1_h_ht, p1_a_ht, -0.050, 5))},
            {'name': '2. HistGB (LightGBM)', 'ft_h': f"{p2_h:.2f}", 'ft_a': f"{p2_a:.2f}",
             'ht_h': f"{p2_h_ht:.2f}", 'ht_a': f"{p2_a_ht:.2f}",
             'probs_ft': derive_market_probs(build_dc_matrix(p2_h, p2_a, -0.075, 5)),
             'probs_ht': derive_market_probs(build_dc_matrix(p2_h_ht, p2_a_ht, -0.050, 5))},
            {'name': '3. ExtraTrees Forest', 'ft_h': f"{p3_h:.2f}", 'ft_a': f"{p3_a:.2f}",
             'ht_h': f"{p3_h_ht:.2f}", 'ht_a': f"{p3_a_ht:.2f}",
             'probs_ft': derive_market_probs(build_dc_matrix(p3_h, p3_a, -0.075, 5)),
             'probs_ht': derive_market_probs(build_dc_matrix(p3_h_ht, p3_a_ht, -0.050, 5))},
            {'name': '4. ElasticNet (Linear)', 'ft_h': f"{p4_h:.2f}", 'ft_a': f"{p4_a:.2f}",
             'ht_h': f"{p4_h_ht:.2f}", 'ht_a': f"{p4_a_ht:.2f}",
             'probs_ft': derive_market_probs(build_dc_matrix(p4_h, p4_a, -0.075, 5)),
             'probs_ht': derive_market_probs(build_dc_matrix(p4_h_ht, p4_a_ht, -0.050, 5))},
            {'name': '5. Stylistic KNN (k=15)', 'ft_h': f"{p5_h:.2f}", 'ft_a': f"{p5_a:.2f}",
             'ht_h': f"{p5_h_ht:.2f}", 'ht_a': f"{p5_a_ht:.2f}",
             'probs_ft': derive_market_probs(build_dc_matrix(p5_h, p5_a, -0.075, 5)),
             'probs_ht': derive_market_probs(build_dc_matrix(p5_h_ht, p5_a_ht, -0.050, 5))},
            {'name': '6. Goal Margin (MOV)', 'ft_h': f"{mov_ft:+.2f} - Margin", 'ft_a': '',
             'ht_h': f"{mov_ht:+.2f} - Margin", 'ht_a': '',
             'probs_ft': {'1X2_Home': p_home_mov, '1X2_Draw': p_draw_mov, '1X2_Away': p_away_mov,
                          'Top_Score': probs_ft['Top_Score'], 'Top_Score_Prob': probs_ft['Top_Score_Prob']},
             'probs_ht': {'1X2_Home': float(1.0 - norm.cdf(0.25, loc=mov_ht, scale=0.95)),
                          '1X2_Draw': float(max(0.1, 1.0 - (float(1.0 - norm.cdf(0.25, loc=mov_ht, scale=0.95)) + float(norm.cdf(-0.25, loc=mov_ht, scale=0.95))))),
                          '1X2_Away': float(norm.cdf(-0.25, loc=mov_ht, scale=0.95)),
                          'Top_Score': probs_ht['Top_Score'], 'Top_Score_Prob': probs_ht['Top_Score_Prob']}},
            {'name': '7. Draw Hunter (ML)', 'ft_h': 'Parity - Lock' if p_draw_dh >= 0.40 else 'Parity - Open', 'ft_a': '',
             'ht_h': 'Parity - Lock' if p_draw_dh >= 0.40 else 'Parity - Open', 'ht_a': '',
             'probs_ft': {'1X2_Home': p_home_dh, '1X2_Draw': p_draw_dh, '1X2_Away': p_away_dh,
                          'Top_Score': '1-1', 'Top_Score_Prob': round(p_draw_dh * 0.45, 3)},
             'probs_ht': {'1X2_Home': p_home_dh * 0.7, '1X2_Draw': 0.55 if p_draw_dh >= 0.40 else 0.42, '1X2_Away': p_away_dh * 0.7,
                          'Top_Score': '0-0', 'Top_Score_Prob': 0.38}}
        ]

        # Actual scores
        act_ft = f"{int(row['FT_HomeScore'])}-{int(row['FT_AwayScore'])}" if pd.notnull(row.get('FT_HomeScore')) else "Pending"
        act_ht = f"{int(row['HT_HomeScore'])}-{int(row['HT_AwayScore'])}" if pd.notnull(row.get('HT_HomeScore')) else "Pending"

        matches_dossier.append({
            'idx': idx,
            'date': match_date.strftime('%Y-%m-%d'),
            'match': f"{home} vs {away}",
            'home': home, 'away': away,
            'exp_h_ft': mean_h, 'exp_a_ft': mean_a,
            'exp_h_ht': mean_h_ht, 'exp_a_ht': mean_a_ht,
            'top_score_ft': probs_ft['Top_Score'], 'top_prob_ft': probs_ft['Top_Score_Prob'] * 100,
            'top_score_ht': probs_ht['Top_Score'], 'top_prob_ht': probs_ht['Top_Score_Prob'] * 100,
            'odds_1x2': f"{odd_1:.2f} / {odd_x:.2f} / {odd_2:.2f}" if pd.notnull(odd_1) else "N/A",
            'odd_1': odd_1, 'odd_x': odd_x, 'odd_2': odd_2,
            'odd_1x': odd_1x, 'odd_x2': odd_x2, 'odd_u25': odd_u25,
            'opt_a': opt_a_str, 'opt_b': opt_b_str, 'opt_c': opt_c_str,
            'h_u15': p_h_u15, 'h_o15': p_h_o15,
            'a_u15': p_a_u15, 'a_o15': p_a_o15,
            'h_cs': p_h_cs, 'a_cs': p_a_cs,
            'tt_signal': tt_sig_str,
            'actual_ft': act_ft, 'actual_ht': act_ht,
            'notes': notes_str,
            'matrix_ft': dc_matrix_ft,
            'matrix_ht': dc_matrix_ht,
            'models': models_breakdown
        })

        # Advance tracker with actual scores
        h_g = int(row['FT_HomeScore']) if pd.notnull(row.get('FT_HomeScore')) else 0
        a_g = int(row['FT_AwayScore']) if pd.notnull(row.get('FT_AwayScore')) else 0
        sh_h = int(row['SH_HomeScore']) if pd.notnull(row.get('SH_HomeScore')) else None
        sh_a = int(row['SH_AwayScore']) if pd.notnull(row.get('SH_AwayScore')) else None
        tracker.update(home, away, match_date, h_g, a_g, sh_h=sh_h, sh_a=sh_a)

    print(f"✅ Generated predictions for all {len(matches_dossier)} matches!")

    # =========================================================================
    # BUILD MULTI-TAB FORMATTED EXCEL WORKBOOK (.xlsx)
    # =========================================================================
    print("Writing formatted Excel workbook with native ColorScaleRule heatmaps...")
    wb = openpyxl.Workbook()

    # Sheet 1: Executive Overview
    ws_exec = wb.active
    ws_exec.title = "Executive Overview"
    ws_exec.views.sheetView[0].showGridLines = True

    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    bold_font = Font(name="Segoe UI", size=10, bold=True)
    regular_font = Font(name="Segoe UI", size=10)
    center_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")
    thin_border = Border(
        left=Side(style='thin', color='E2E8F0'),
        right=Side(style='thin', color='E2E8F0'),
        top=Side(style='thin', color='E2E8F0'),
        bottom=Side(style='thin', color='E2E8F0')
    )

    exec_cols = [
        "Idx", "Date", "Match", "FT Exp (H - A)", "HT Exp (H - A)",
        "FT Top Score", "HT Top Score", "Market Odds (1 / X / 2)",
        "Option A (Sniper)", "Option B (Balanced)", "Option C (Maximizer)",
        "Home Total (O/U 1.5)", "Away Total (O/U 1.5)", "Clean Sheet (H / A)",
        "Team Total Signal", "Actual FT", "Actual HT", "Tactical Commentary"
    ]
    ws_exec.append(exec_cols)
    for col_idx in range(1, len(exec_cols) + 1):
        cell = ws_exec.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align

    for r_idx, m in enumerate(matches_dossier, start=2):
        h_tot_str = f"Over 1.5 ({m['h_o15']*100:.1f}%)" if m['h_o15'] >= 0.50 else f"Under 1.5 ({m['h_u15']*100:.1f}%)"
        a_tot_str = f"Over 1.5 ({m['a_o15']*100:.1f}%)" if m['a_o15'] >= 0.50 else f"Under 1.5 ({m['a_u15']*100:.1f}%)"
        cs_str = f"{m['h_cs']*100:.1f}% / {m['a_cs']*100:.1f}%"

        row_data = [
            m['idx'], m['date'], m['match'],
            f"{m['exp_h_ft']:.2f} - {m['exp_a_ft']:.2f}",
            f"{m['exp_h_ht']:.2f} - {m['exp_a_ht']:.2f}",
            f"{m['top_score_ft']} ({m['top_prob_ft']:.1f}%)",
            f"{m['top_score_ht']} ({m['top_prob_ht']:.1f}%)",
            m['odds_1x2'],
            m['opt_a'], m['opt_b'], m['opt_c'],
            h_tot_str, a_tot_str, cs_str,
            m['tt_signal'],
            m['actual_ft'], m['actual_ht'], m['notes']
        ]
        ws_exec.append(row_data)
        for col_idx in range(1, len(row_data) + 1):
            c = ws_exec.cell(row=r_idx, column=col_idx)
            c.font = regular_font
            c.border = thin_border
            c.alignment = center_align if col_idx not in [3, 18] else left_align

            # Color highlight for Option columns & Signal
            if col_idx in [9, 10, 11, 15]:
                val = str(c.value)
                if val != "PASS":
                    c.fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
                    c.font = Font(name="Segoe UI", size=10, bold=True, color="166534")
                else:
                    c.font = Font(name="Segoe UI", size=10, color="94A3B8")

    # Column dimensions
    for col in ws_exec.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_exec.column_dimensions[col_letter].width = max(max_len + 3, 11)

    # Sheet 2: Model Ballot (HT & FT)
    print("Writing Sheet 2: Model Ballot across all 7 mathematical paradigms...")
    ws_ballot = wb.create_sheet(title="Model Ballot (HT & FT)")
    ws_ballot.views.sheetView[0].showGridLines = True

    ballot_headers = [
        "Idx", "Match", "Model Paradigm", "FT Exp Goals", "HT Exp Goals",
        "FT Top Score", "HT Top Score", "FT 1X2 Probabilities",
        "HT 1X2 Probabilities", "Parity Draw Prob (FT / HT)"
    ]
    ws_ballot.append(ballot_headers)
    for col_idx in range(1, len(ballot_headers) + 1):
        cell = ws_ballot.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align

    curr_row = 2
    for m in matches_dossier:
        for mod in m['models']:
            p_ft = mod['probs_ft']
            p_ht = mod['probs_ht']
            ws_ballot.append([
                m['idx'],
                m['match'],
                mod['name'],
                f"{mod['ft_h']} - {mod['ft_a']}",
                f"{mod['ht_h']} - {mod['ht_a']}",
                f"{p_ft.get('Top_Score', 'N/A')} ({p_ft.get('Top_Score_Prob', 0)*100:.1f}%)" if 'Top_Score_Prob' in p_ft else p_ft.get('Top_Score', 'N/A'),
                f"{p_ht.get('Top_Score', 'N/A')} ({p_ht.get('Top_Score_Prob', 0)*100:.1f}%)" if 'Top_Score_Prob' in p_ht else p_ht.get('Top_Score', 'N/A'),
                f"{p_ft.get('1X2_Home', 0)*100:.1f}% / {p_ft.get('1X2_Draw', 0)*100:.1f}% / {p_ft.get('1X2_Away', 0)*100:.1f}%",
                f"{p_ht.get('1X2_Home', 0)*100:.1f}% / {p_ht.get('1X2_Draw', 0)*100:.1f}% / {p_ht.get('1X2_Away', 0)*100:.1f}%",
                f"{p_ft.get('1X2_Draw', 0)*100:.1f}% / {p_ht.get('1X2_Draw', 0)*100:.1f}%"
            ])
            for col_idx in range(1, len(ballot_headers) + 1):
                c = ws_ballot.cell(row=curr_row, column=col_idx)
                c.font = regular_font
                c.border = thin_border
                c.alignment = center_align if col_idx not in [2, 3] else left_align
            curr_row += 1

    for col in ws_ballot.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_ballot.column_dimensions[col_letter].width = max(max_len + 3, 13)

    # Sheet 3: Dixon-Coles Heatmaps (Full 6x6 grids for FT and HT)
    print("Writing Sheet 3: Dixon-Coles Probability Matrices with native ColorScaleRule...")
    ws_heat = wb.create_sheet(title="Dixon-Coles Heatmaps")
    ws_heat.views.sheetView[0].showGridLines = True

    color_scale_rule = ColorScaleRule(
        start_type='min', start_color='F8FAFC',
        mid_type='percentile', mid_value=50, mid_color='93C5FD',
        end_type='max', end_color='1E3A8A'
    )

    green_actual_fill = PatternFill(start_color="4ADE80", end_color="4ADE80", fill_type="solid") # vivid emerald green (#4ADE80)
    green_actual_font = Font(name="Segoe UI", size=10, bold=True, color="052E16") # deep dark forest green bold
    thick_green_side = Side(style='medium', color='15803D') # crisp dark emerald border
    actual_green_border = Border(left=thick_green_side, right=thick_green_side, top=thick_green_side, bottom=thick_green_side)
    dxf_actual = DifferentialStyle(fill=green_actual_fill, font=green_actual_font, border=actual_green_border)

    def get_excluded_ranges(start_col, start_row, n_cols, n_rows, act_col, act_row):
        ranges = []
        # Rows above act_row
        if act_row > start_row:
            c1 = get_column_letter(start_col)
            c2 = get_column_letter(start_col + n_cols - 1)
            ranges.append(f"{c1}{start_row}:{c2}{act_row - 1}")
        # Rows below act_row
        if act_row < start_row + n_rows - 1:
            c1 = get_column_letter(start_col)
            c2 = get_column_letter(start_col + n_cols - 1)
            ranges.append(f"{c1}{act_row + 1}:{c2}{start_row + n_rows - 1}")
        # Left of act_col in act_row
        if act_col > start_col:
            c1 = get_column_letter(start_col)
            c2 = get_column_letter(act_col - 1)
            ranges.append(f"{c1}{act_row}:{c2}{act_row}")
        # Right of act_col in act_row
        if act_col < start_col + n_cols - 1:
            c1 = get_column_letter(act_col + 1)
            c2 = get_column_letter(start_col + n_cols - 1)
            ranges.append(f"{c1}{act_row}:{c2}{act_row}")
        return ' '.join(ranges)

    h_row = 1
    for m in matches_dossier:
        # Parse actual scores
        h_act_ft, a_act_ft = None, None
        if m['actual_ft'] != 'Pending' and '-' in str(m['actual_ft']):
            try:
                parts = str(m['actual_ft']).split('-')
                h_act_ft, a_act_ft = int(float(parts[0])), int(float(parts[1]))
            except Exception:
                pass

        h_act_ht, a_act_ht = None, None
        if m['actual_ht'] != 'Pending' and '-' in str(m['actual_ht']):
            try:
                parts = str(m['actual_ht']).split('-')
                h_act_ht, a_act_ht = int(float(parts[0])), int(float(parts[1]))
            except Exception:
                pass

        # Title banner for match with Actual Scores
        score_info = f" — Actual FT: {m['actual_ft']} 🎯 | Actual HT: {m['actual_ht']} 🎯" if m['actual_ft'] != 'Pending' else ""
        ws_heat.merge_cells(start_row=h_row, start_column=1, end_row=h_row, end_column=17)
        banner_cell = ws_heat.cell(row=h_row, column=1, value=f"⚽ Match #{m['idx']} | {m['match']} ({m['date']}){score_info}")
        banner_cell.fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
        banner_cell.font = Font(name="Segoe UI", size=11, bold=True, color="38BDF8")
        banner_cell.alignment = left_align

        h_row += 1
        # Subheaders with score and probability
        ft_sub = f"FULL-TIME MATRIX (Exp: {m['exp_h_ft']:.2f} - {m['exp_a_ft']:.2f})"
        if h_act_ft is not None and a_act_ft is not None:
            if 0 <= h_act_ft <= 5 and 0 <= a_act_ft <= 5:
                p_act = m['matrix_ft'][h_act_ft, a_act_ft] * 100
                ft_sub += f"  |  🎯 ACTUAL FT SCORE: {h_act_ft}-{a_act_ft} ({p_act:.1f}%)"
            else:
                ft_sub += f"  |  🎯 ACTUAL FT SCORE: {h_act_ft}-{a_act_ft} (Outside 6x6 Grid)"

        ht_sub = f"HALF-TIME MATRIX (Exp: {m['exp_h_ht']:.2f} - {m['exp_a_ht']:.2f})"
        if h_act_ht is not None and a_act_ht is not None:
            if 0 <= h_act_ht <= 5 and 0 <= a_act_ht <= 5:
                p_act_ht = m['matrix_ht'][h_act_ht, a_act_ht] * 100
                ht_sub += f"  |  🎯 ACTUAL HT SCORE: {h_act_ht}-{a_act_ht} ({p_act_ht:.1f}%)"
            else:
                ht_sub += f"  |  🎯 ACTUAL HT SCORE: {h_act_ht}-{a_act_ht} (Outside 6x6 Grid)"

        ws_heat.cell(row=h_row, column=1, value=ft_sub).font = bold_font
        ws_heat.cell(row=h_row, column=10, value=ht_sub).font = bold_font

        h_row += 1
        # FT Headers (Cols 1-8)
        ws_heat.cell(row=h_row, column=1, value=f"{m['home']} / {m['away']}").font = bold_font
        for g in range(6):
            c = ws_heat.cell(row=h_row, column=g + 2, value=f"{g} Gls")
            c.font = bold_font
            c.alignment = center_align
        ws_heat.cell(row=h_row, column=8, value="Row Sum").font = bold_font

        # HT Headers (Cols 10-17)
        ws_heat.cell(row=h_row, column=10, value=f"{m['home']} / {m['away']}").font = bold_font
        for g in range(6):
            c = ws_heat.cell(row=h_row, column=g + 11, value=f"{g} Gls")
            c.font = bold_font
            c.alignment = center_align
        ws_heat.cell(row=h_row, column=17, value="Row Sum").font = bold_font

        start_ft_row = h_row + 1

        # Populate 6x6 grids
        for x in range(6):
            curr_r = h_row + 1 + x
            # FT
            ws_heat.cell(row=curr_r, column=1, value=f"{x} Goals").font = bold_font
            for y in range(6):
                val = float(m['matrix_ft'][x, y])
                cell = ws_heat.cell(row=curr_r, column=y + 2, value=val)
                cell.number_format = '0.0%'
                cell.font = regular_font
                cell.alignment = center_align
                cell.border = thin_border
            r_sum = float(m['matrix_ft'][x, :].sum())
            c_sum = ws_heat.cell(row=curr_r, column=8, value=r_sum)
            c_sum.number_format = '0.0%'
            c_sum.font = bold_font
            c_sum.alignment = center_align

            # HT
            ws_heat.cell(row=curr_r, column=10, value=f"{x} Goals").font = bold_font
            for y in range(6):
                val_ht = float(m['matrix_ht'][x, y])
                cell_ht = ws_heat.cell(row=curr_r, column=y + 11, value=val_ht)
                cell_ht.number_format = '0.0%'
                cell_ht.font = regular_font
                cell_ht.alignment = center_align
                cell_ht.border = thin_border
            r_sum_ht = float(m['matrix_ht'][x, :].sum())
            c_sum_ht = ws_heat.cell(row=curr_r, column=17, value=r_sum_ht)
            c_sum_ht.number_format = '0.0%'
            c_sum_ht.font = bold_font
            c_sum_ht.alignment = center_align

        # Bottom Column Sums
        tot_row = h_row + 7
        ws_heat.cell(row=tot_row, column=1, value="Col Sum").font = bold_font
        for y in range(6):
            c_s = float(m['matrix_ft'][:, y].sum())
            cell_c = ws_heat.cell(row=tot_row, column=y + 2, value=c_s)
            cell_c.number_format = '0.0%'
            cell_c.font = bold_font
            cell_c.alignment = center_align

        ws_heat.cell(row=tot_row, column=10, value="Col Sum").font = bold_font
        for y in range(6):
            c_s_ht = float(m['matrix_ht'][:, y].sum())
            cell_c_ht = ws_heat.cell(row=tot_row, column=y + 11, value=c_s_ht)
            cell_c_ht.number_format = '0.0%'
            cell_c_ht.font = bold_font
            cell_c_ht.alignment = center_align

        # 1. Full-Time Grid: Apply emerald green highlight to the actual score cell
        if h_act_ft is not None and a_act_ft is not None and 0 <= h_act_ft <= 5 and 0 <= a_act_ft <= 5:
            c_act_col = 2 + a_act_ft
            c_act_row = start_ft_row + h_act_ft
            c_act = ws_heat.cell(row=c_act_row, column=c_act_col)
            c_act.fill = green_actual_fill
            c_act.font = green_actual_font
            c_act.border = actual_green_border
            # Apply ColorScale to all cells EXCLUDING the actual score cell so green is never overwritten!
            ft_excluded = get_excluded_ranges(start_col=2, start_row=start_ft_row, n_cols=6, n_rows=6, act_col=c_act_col, act_row=c_act_row)
            if ft_excluded:
                for sub_r in ft_excluded.split():
                    ws_heat.conditional_formatting.add(sub_r, color_scale_rule)
        else:
            range_ft = f"B{start_ft_row}:G{start_ft_row + 5}"
            ws_heat.conditional_formatting.add(range_ft, color_scale_rule)

        # 2. Half-Time Grid: Apply emerald green highlight to the actual score cell
        if h_act_ht is not None and a_act_ht is not None and 0 <= h_act_ht <= 5 and 0 <= a_act_ht <= 5:
            c_act_ht_col = 11 + a_act_ht
            c_act_ht_row = start_ft_row + h_act_ht
            c_act_ht = ws_heat.cell(row=c_act_ht_row, column=c_act_ht_col)
            c_act_ht.fill = green_actual_fill
            c_act_ht.font = green_actual_font
            c_act_ht.border = actual_green_border
            # Apply ColorScale to all cells EXCLUDING the actual score cell
            ht_excluded = get_excluded_ranges(start_col=11, start_row=start_ft_row, n_cols=6, n_rows=6, act_col=c_act_ht_col, act_row=c_act_ht_row)
            if ht_excluded:
                for sub_r in ht_excluded.split():
                    ws_heat.conditional_formatting.add(sub_r, color_scale_rule)
        else:
            range_ht = f"K{start_ft_row}:P{start_ft_row + 5}"
            ws_heat.conditional_formatting.add(range_ht, color_scale_rule)

        h_row = tot_row + 3  # Gap between matches

    for col_idx in range(1, 18):
        col_letter = get_column_letter(col_idx)
        ws_heat.column_dimensions[col_letter].width = 11

    # Sheet 4: Standalone Team Totals
    print("Writing Sheet 4: Standalone Team Totals across all 300 matches...")
    ws_tt = wb.create_sheet(title="Standalone Team Totals")
    ws_tt.views.sheetView[0].showGridLines = True

    tt_headers = [
        "Idx", "Date", "Match", "Home Team", "Away Team",
        "Home Exp Goals", "Away Exp Goals",
        "Home Over 1.5 %", "Home Under 1.5 %",
        "Away Over 1.5 %", "Away Under 1.5 %",
        "Home Clean Sheet %", "Away Clean Sheet %",
        "Team Total Signal", "Actual FT Score", "Signal Outcome"
    ]
    ws_tt.append(tt_headers)
    for col_idx in range(1, len(tt_headers) + 1):
        cell = ws_tt.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align

    for r_idx, m in enumerate(matches_dossier, start=2):
        sig_res = "N/A"
        if m['tt_signal'] != "PASS" and m['actual_ft'] != "Pending":
            h_act, a_act = map(int, m['actual_ft'].split('-'))
            if "Under 1.5" in m['tt_signal']:
                if m['away'] in m['tt_signal']:
                    sig_res = "WON (+)" if a_act < 1.5 else "LOST (-)"
                else:
                    sig_res = "WON (+)" if h_act < 1.5 else "LOST (-)"
            elif "Over 1.5" in m['tt_signal']:
                if m['home'] in m['tt_signal']:
                    sig_res = "WON (+)" if h_act > 1.5 else "LOST (-)"
                else:
                    sig_res = "WON (+)" if a_act > 1.5 else "LOST (-)"
            elif "Clean Sheet" in m['tt_signal']:
                sig_res = "WON (+)" if a_act == 0 else "LOST (-)"

        row_vals = [
            m['idx'], m['date'], m['match'], m['home'], m['away'],
            m['exp_h_ft'], m['exp_a_ft'],
            m['h_o15'], m['h_u15'],
            m['a_o15'], m['a_u15'],
            m['h_cs'], m['a_cs'],
            m['tt_signal'], m['actual_ft'], sig_res
        ]
        ws_tt.append(row_vals)

        for col_idx in range(1, len(row_vals) + 1):
            c = ws_tt.cell(row=r_idx, column=col_idx)
            c.font = regular_font
            c.border = thin_border
            c.alignment = center_align if col_idx not in [3, 4, 5, 14] else left_align

            # Format percentages
            if col_idx in [8, 9, 10, 11, 12, 13]:
                c.number_format = '0.0%'
            elif col_idx in [6, 7]:
                c.number_format = '0.00'

            # Highlight signals and wins
            if col_idx == 14 and c.value != "PASS":
                c.fill = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
                c.font = Font(name="Segoe UI", size=10, bold=True, color="92400E")
            elif col_idx == 16:
                if c.value == "WON (+)":
                    c.fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
                    c.font = Font(name="Segoe UI", size=10, bold=True, color="166534")
                elif c.value == "LOST (-)":
                    c.fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
                    c.font = Font(name="Segoe UI", size=10, bold=True, color="991B1B")

    # Add ColorScale for probabilities in sheet 4
    prob_scale = ColorScaleRule(
        start_type='num', start_value=0.1, start_color='F8FAFC',
        mid_type='num', mid_value=0.5, mid_color='BAE6FD',
        end_type='num', end_value=0.9, end_color='0284C7'
    )
    ws_tt.conditional_formatting.add(f"H2:M{len(matches_dossier)+1}", prob_scale)

    for col in ws_tt.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_tt.column_dimensions[col_letter].width = max(max_len + 3, 13)

    # Save timestamped and canonical files
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamped_xlsx = REPORTS_DIR / f"premier_league_full_300_matches_dossier_{timestamp_str}.xlsx"
    canonical_xlsx = REPORTS_DIR / "premier_league_full_300_matches_dossier.xlsx"

    wb.save(timestamped_xlsx)
    print(f"✅ Timestamped 300-Match Excel workbook saved: {timestamped_xlsx}")
    try:
        wb.save(canonical_xlsx)
        print(f"✅ Canonical 300-Match Excel workbook updated: {canonical_xlsx}")
    except PermissionError:
        print(f"⚠️ Notice: {canonical_xlsx} is locked in Excel. Timestamped version preserved at: {timestamped_xlsx}")

    print("=" * 80)
    print("🎉 FULL 300-MATCH DOSSIER GENERATION COMPLETE!")
    print(f"1. Timestamped Workbook : {timestamped_xlsx.resolve()}")
    print(f"2. Canonical Workbook   : {canonical_xlsx.resolve()}")
    print("=" * 80)

if __name__ == "__main__":
    run()

