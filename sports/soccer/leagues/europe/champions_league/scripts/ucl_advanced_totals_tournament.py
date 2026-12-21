"""
ucl_advanced_totals_tournament.py
========================================================================================
UEFA Champions League: Advanced Totals & Scoreline Innovation Tournament
========================================================================================
Tests 7 advanced statistical, machine learning, and physics strategies to improve
Over/Under 2.5 accuracy, probability calibration, and exact scoreline mode prediction:

1. Strategy 1: Negative Binomial Overdispersion Modeling (Var > Mean)
2. Strategy 2: Asymmetric Mixture Copula (Frank + Gumbel Upper-Tail Shootout Dependence)
3. Strategy 3: Dual-Engine Paradigm (Structural Copula + Direct Binary BCE Classifier)
4. Strategy 4: Champions League Domain Game-State & Incentive Alpha
5. Strategy 5: State-Dependent Markov Hazard Simulation (Monte Carlo Dynamic Feedback)
6. Strategy 6: Non-Parametric Probability Calibration (Isotonic / Beta Warping)
7. Strategy 7: Grand Synthesis Super-Ensemble (Champion Fusion)

Generates:
- Individual Excel workbooks for each strategy featuring 'Scoreline Matrix & Totals'
- Master Tournament Excel workbook with Executive Leaderboard and all strategy sheets
- Comprehensive comparative benchmark CSV
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
import os
import time
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import shutil

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"
REPORTS_DIR = BASE_DIR / "reports"
ARTIFACTS_DIR = Path(r"C:\Users\harsh\.gemini\antigravity\brain\a06f78b6-dcea-4f23-87fc-d1b5fda14b65")

CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"

# Excel Styling
header_fill = PatternFill(start_color="1A365D", end_color="1A365D", fill_type="solid")
header_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
accent_fill = PatternFill(start_color="EBF4FF", end_color="EBF4FF", fill_type="solid")
gold_fill = PatternFill(start_color="FEFCBF", end_color="FEFCBF", fill_type="solid")
data_font = Font(name="Segoe UI", size=9)
bold_font = Font(name="Segoe UI", size=9, bold=True)
center_align = Alignment(horizontal="center", vertical="center")
left_align = Alignment(horizontal="left", vertical="center")
right_align = Alignment(horizontal="right", vertical="center")
thin_border = Border(
    left=Side(style='thin', color='E2E8F0'),
    right=Side(style='thin', color='E2E8F0'),
    top=Side(style='thin', color='E2E8F0'),
    bottom=Side(style='thin', color='E2E8F0')
)

# =========================================================================
# COPULA PRIMITIVES
# =========================================================================

def frank_copula(u, v, theta=-1.20):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def gumbel_copula(u, v, delta=1.40):
    u_c = np.clip(u, 1e-9, 1.0 - 1e-9)
    v_c = np.clip(v, 1e-9, 1.0 - 1e-9)
    term = (-np.log(u_c))**delta + (-np.log(v_c))**delta
    return np.clip(np.exp(- (term ** (1.0 / delta))), 0.0, 1.0)

def mixture_copula(u, v, w=0.65, theta=-1.20, delta=1.40):
    return w * frank_copula(u, v, theta) + (1.0 - w) * gumbel_copula(u, v, delta)

def build_score_matrix_generic(fx, fy, copula_fn, max_goals=8):
    mat = np.zeros((max_goals, max_goals))
    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            val = copula_fn(u1, v1) - copula_fn(u1, v0) - copula_fn(u0, v1) + copula_fn(u0, v0)
            mat[x, y] = max(0.0, val)
    s = mat.sum()
    return mat / s if s > 0 else mat

def extract_market_derivatives(matrix: np.ndarray) -> dict:
    x_idx, y_idx = np.indices(matrix.shape)
    tot = x_idx + y_idx
    max_idx = np.unravel_index(np.argmax(matrix), matrix.shape)
    
    # Top 3 scorelines
    flat_indices = np.argsort(matrix.ravel())[::-1][:3]
    top3 = []
    for idx in flat_indices:
        r, c = np.unravel_index(idx, matrix.shape)
        top3.append((f"{r}-{c}", float(matrix[r, c])))

    return {
        'p_o25': float(np.sum(matrix[tot > 2.5])),
        'p_u25': float(np.sum(matrix[tot < 2.5])),
        'p_btts': float(np.sum(matrix[1:, 1:])),
        'top_score': f"{max_idx[0]}-{max_idx[1]}",
        'top_prob': float(matrix[max_idx]),
        'top3_scores': [t[0] for t in top3],
        'top3_prob': sum(t[1] for t in top3)
    }

# =========================================================================
# EXCEL GENERATOR HELPER
# =========================================================================

def create_strategy_excel(filepath, records, strategy_name, summary_metrics):
    wb = openpyxl.Workbook()
    
    # Sheet 1: Scoreline Matrix & Totals
    ws = wb.active
    ws.title = "Scoreline Matrix & Totals"
    ws.views.sheetView[0].showGridLines = True
    
    headers = ['Match #', 'Date', 'Home Team', 'Away Team', 'Actual Score', 'Exp xG H', 'Exp xG A',
               'Most Likely Score', 'Score Prob %', 'Over 2.5 Prob %', 'Under 2.5 Prob %', 'BTTS Yes Prob %']
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    for r in records:
        ws.append([
            r['Match_Index'], r['Date'], r['HomeTeam'], r['AwayTeam'], r['FT_Score'],
            round(r['Lambda_H'], 3), round(r['Lambda_A'], 3),
            r['Top_Score'], round(r['Top_Score_Prob'] * 100.0, 1),
            round(r['P_OU25_Over'] * 100.0, 1), round(r['P_OU25_Under'] * 100.0, 1),
            round(r['P_BTTS_Yes'] * 100.0, 1)
        ])

    for row in ws.iter_rows(min_row=2, max_row=len(records)+1, min_col=1, max_col=len(headers)):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column in [1, 2, 5, 8]:
                cell.alignment = center_align
                if cell.column == 8:
                    cell.font = bold_font

    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws.column_dimensions[col_letter].width = max(max_len + 3, 13)

    # Sheet 2: Strategy Performance Executive Summary
    ws2 = wb.create_sheet(title="Executive Scorecard")
    ws2.views.sheetView[0].showGridLines = True
    
    ws2.append(["METRIC", "VALUE", "BENCHMARK / CONTEXT"])
    for col_idx in range(1, 4):
        cell = ws2.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    perf_rows = [
        ["Strategy Architecture", strategy_name, "Innovation Candidate"],
        ["Over 2.5 Win Rate (>50%)", f"{summary_metrics['over_wr']:.2f}% ({summary_metrics['over_hits']}/{summary_metrics['over_calls']})", f"Base Rate: {summary_metrics['actual_over_pct']:.1f}%"],
        ["Under 2.5 Win Rate (>50%)", f"{summary_metrics['under_wr']:.2f}% ({summary_metrics['under_hits']}/{summary_metrics['under_calls']})", f"Base Rate: {summary_metrics['actual_under_pct']:.1f}%"],
        ["Overall Decision Accuracy", f"{summary_metrics['overall_acc']:.2f}% ({summary_metrics['overall_correct']}/300)", "Whichever side > 50%"],
        ["Brier Calibration Score (OU)", f"{summary_metrics['brier']:.4f}", "Lower is sharper probability"],
        ["Log Loss (Cross-Entropy)", f"{summary_metrics['logloss']:.4f}", "Proper probability penalty"],
        ["Exact Scoreline Accuracy", f"{summary_metrics['exact_score_pct']:.2f}% ({summary_metrics['exact_score_hits']}/300)", "Random baseline ~6.0%"],
        ["Top-3 Scoreline Coverage", f"{summary_metrics['top3_coverage_pct']:.2f}% ({summary_metrics['top3_hits']}/300)", "Captures game script"],
        ["Mean Pred Goals / Match", f"{summary_metrics['mean_pred_goals']:.3f}", f"Actual: {summary_metrics['mean_act_goals']:.3f}"],
        ["Mean Pred P(Over 2.5)", f"{summary_metrics['mean_pred_over']*100:.2f}%", f"Actual: {summary_metrics['actual_over_pct']:.1f}%"],
        ["Mean Pred P(Under 2.5)", f"{summary_metrics['mean_pred_under']*100:.2f}%", f"Actual: {summary_metrics['actual_under_pct']:.1f}%"],
        ["Value Betting Net Profit (Over)", f"{summary_metrics['val_over_pnl']:+.2f} units (ROI: {summary_metrics['val_over_roi']:+.2f}%)", "Edge >= 5% vs Market"],
        ["Value Betting Net Profit (Under)", f"{summary_metrics['val_under_pnl']:+.2f} units (ROI: {summary_metrics['val_under_roi']:+.2f}%)", "Edge >= 5% vs Market"]
    ]

    for pr in perf_rows:
        ws2.append(pr)

    for row in ws2.iter_rows(min_row=2, max_row=len(perf_rows)+1, min_col=1, max_col=3):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column == 2:
                cell.font = bold_font
                cell.alignment = center_align

    for col in ws2.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws2.column_dimensions[col_letter].width = max(max_len + 4, 18)

    wb.save(filepath)
    print(f"  ✅ Saved: {filepath.name}")

# =========================================================================
# MAIN TOURNAMENT ENGINE
# =========================================================================

def main():
    print("=" * 105)
    print("🏆 UEFA CHAMPIONS LEAGUE ADVANCED TOTALS & SCORELINE INNOVATION TOURNAMENT")
    print("=" * 105)
    t_start = time.time()

    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train, X_test = npz['X_train'], npz['X_test']
    y_h_train, y_a_train = npz['y_h_train'], npz['y_a_train']
    
    df_train = pd.read_csv(TRAIN_CSV, low_memory=False)
    df_test = pd.read_csv(TEST_CSV, low_memory=False)
    df_train['Date_Parsed'] = pd.to_datetime(df_train['Date_Parsed'])
    
    df_test['HG'] = df_test['FT_HomeScore'].astype(int)
    df_test['AG'] = df_test['FT_AwayScore'].astype(int)
    df_test['TotalGoals'] = df_test['HG'] + df_test['AG']
    df_test['Actual_Over'] = (df_test['TotalGoals'] > 2.5).astype(int)
    df_test['Actual_Under'] = (df_test['TotalGoals'] < 2.5).astype(int)
    df_test['FT_Score_Str'] = df_test['HG'].astype(str) + "-" + df_test['AG'].astype(str)
    
    act_mean_goals = df_test['TotalGoals'].mean()
    act_over_pct = df_test['Actual_Over'].mean() * 100.0
    act_under_pct = df_test['Actual_Under'].mean() * 100.0
    
    # Modern Era Recency Weights (Half-life = 2.5y before 2021)
    cutoff = pd.to_datetime('2021-01-01')
    decay_rate = np.log(2) / (2.5 * 365.25)
    days_before = (cutoff - df_train['Date_Parsed']).dt.days.clip(lower=0)
    w_train = np.exp(-decay_rate * days_before).values

    print(f"Corpus: {len(df_train)} train | {len(df_test)} test | Modern Eff N: {(w_train.sum())**2/(w_train**2).sum():.0f}")

    # Train Core Regressors
    print("\nTraining Core Regressors (HistGB + LightGBM Poisson)...")
    hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_h_train, sample_weight=w_train)
    hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_a_train, sample_weight=w_train)
    p_hgb_h = np.clip(hgb_h.predict(X_test), 0.2, 5.0)
    p_hgb_a = np.clip(hgb_a.predict(X_test), 0.2, 5.0)

    lgb_h = lgb.LGBMRegressor(objective='poisson', n_estimators=200, max_depth=3, num_leaves=6, learning_rate=0.0619, min_child_samples=43, subsample=0.762, colsample_bytree=0.916, reg_alpha=0.199, reg_lambda=0.019, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_h_train, sample_weight=w_train)
    lgb_a = lgb.LGBMRegressor(objective='poisson', n_estimators=200, max_depth=3, num_leaves=6, learning_rate=0.0619, min_child_samples=43, subsample=0.762, colsample_bytree=0.916, reg_alpha=0.199, reg_lambda=0.019, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_a_train, sample_weight=w_train)
    p_lgb_h = np.clip(lgb_h.predict(X_test), 0.2, 5.0)
    p_lgb_a = np.clip(lgb_a.predict(X_test), 0.2, 5.0)

    # Consensus base expected goals
    base_lh = 0.50 * p_hgb_h + 0.50 * p_lgb_h
    base_la = 0.50 * p_hgb_a + 0.50 * p_lgb_a

    # Odds data for value betting evaluation
    o_over = df_test['OU25_Over'].values if 'OU25_Over' in df_test else np.full(len(df_test), np.nan)
    o_under = df_test['OU25_Under'].values if 'OU25_Under' in df_test else np.full(len(df_test), np.nan)

    def evaluate_strategy_results(strat_records, strat_name):
        n = len(strat_records)
        p_o_arr = np.array([r['P_OU25_Over'] for r in strat_records])
        p_u_arr = np.array([r['P_OU25_Under'] for r in strat_records])
        lh_arr = np.array([r['Lambda_H'] for r in strat_records])
        la_arr = np.array([r['Lambda_A'] for r in strat_records])
        pred_mode_arr = [r['Top_Score'] for r in strat_records]
        top3_arr = [r['Top3_Scores'] for r in strat_records]

        over_calls = p_o_arr > 0.50
        under_calls = p_u_arr > 0.50
        
        over_hits = int(df_test.loc[over_calls, 'Actual_Over'].sum()) if over_calls.sum() > 0 else 0
        under_hits = int(df_test.loc[under_calls, 'Actual_Under'].sum()) if under_calls.sum() > 0 else 0
        
        over_wr = (over_hits / over_calls.sum() * 100.0) if over_calls.sum() > 0 else 0.0
        under_wr = (under_hits / under_calls.sum() * 100.0) if under_calls.sum() > 0 else 0.0
        
        overall_correct = over_hits + under_hits
        overall_acc = (overall_correct / (over_calls.sum() + under_calls.sum()) * 100.0)
        
        brier = float(brier_score_loss(df_test['Actual_Over'], p_o_arr))
        ll = float(log_loss(df_test['Actual_Over'], np.clip(p_o_arr, 1e-5, 1.0 - 1e-5)))
        
        # Exact scoreline match
        exact_hits = sum(1 for i in range(n) if pred_mode_arr[i] == df_test.loc[i, 'FT_Score_Str'])
        exact_pct = exact_hits / n * 100.0
        
        # Top 3 scoreline coverage
        top3_hits = sum(1 for i in range(n) if df_test.loc[i, 'FT_Score_Str'] in top3_arr[i])
        top3_pct = top3_hits / n * 100.0
        
        # Value betting simulation
        val_over_bets, val_over_pnl = 0, 0.0
        val_under_bets, val_under_pnl = 0, 0.0
        for i in range(n):
            if pd.notnull(o_over[i]) and o_over[i] > 1.0:
                if p_o_arr[i] * o_over[i] >= 1.05:
                    val_over_bets += 1
                    val_over_pnl += (o_over[i] - 1.0) if df_test.loc[i, 'Actual_Over'] == 1 else -1.0
            if pd.notnull(o_under[i]) and o_under[i] > 1.0:
                if p_u_arr[i] * o_under[i] >= 1.05:
                    val_under_bets += 1
                    val_under_pnl += (o_under[i] - 1.0) if df_test.loc[i, 'Actual_Under'] == 1 else -1.0
                    
        val_over_roi = (val_over_pnl / val_over_bets * 100.0) if val_over_bets > 0 else 0.0
        val_under_roi = (val_under_pnl / val_under_bets * 100.0) if val_under_bets > 0 else 0.0

        metrics = {
            'strategy': strat_name,
            'over_calls': int(over_calls.sum()),
            'over_hits': over_hits,
            'over_wr': over_wr,
            'under_calls': int(under_calls.sum()),
            'under_hits': under_hits,
            'under_wr': under_wr,
            'overall_correct': overall_correct,
            'overall_acc': overall_acc,
            'brier': brier,
            'logloss': ll,
            'exact_score_hits': exact_hits,
            'exact_score_pct': exact_pct,
            'top3_hits': top3_hits,
            'top3_coverage_pct': top3_pct,
            'mean_pred_goals': float(np.mean(lh_arr + la_arr)),
            'mean_act_goals': float(act_mean_goals),
            'mean_pred_over': float(np.mean(p_o_arr)),
            'mean_pred_under': float(np.mean(p_u_arr)),
            'actual_over_pct': float(act_over_pct),
            'actual_under_pct': float(act_under_pct),
            'val_over_bets': val_over_bets,
            'val_over_pnl': val_over_pnl,
            'val_over_roi': val_over_roi,
            'val_under_bets': val_under_bets,
            'val_under_pnl': val_under_pnl,
            'val_under_roi': val_under_roi
        }
        return metrics

    # Collections for tournament
    strategy_results_map = {}
    strategy_records_map = {}
    strategy_files = []

    # =========================================================================
    # STRATEGY 0: BASELINE (STATUS QUO POISSON + FRANK COPULA)
    # =========================================================================
    print("\n[Strategy 0] Baseline: Poisson Marginals + Frank Copula (Status Quo)...")
    recs_0 = []
    for i in range(len(df_test)):
        lh, la = float(base_lh[i]), float(base_la[i])
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = build_score_matrix_generic(fx, fy, lambda u, v: frank_copula(u, v, theta=-1.20))
        derivs = extract_market_derivatives(mat)
        recs_0.append({
            'Match_Index': i + 1, 'Date': df_test.loc[i, 'Date_Parsed'] if 'Date_Parsed' in df_test else df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'], 'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'FT_Score': df_test.loc[i, 'FT_Score_Str'], 'Lambda_H': lh, 'Lambda_A': la,
            'Top_Score': derivs['top_score'], 'Top_Score_Prob': derivs['top_prob'],
            'P_OU25_Over': derivs['p_o25'], 'P_OU25_Under': derivs['p_u25'], 'P_BTTS_Yes': derivs['p_btts'],
            'Top3_Scores': derivs['top3_scores']
        })
    m_0 = evaluate_strategy_results(recs_0, "0. Baseline Poisson + Frank")
    strategy_results_map["0. Baseline Poisson + Frank"] = m_0
    strategy_records_map["0. Baseline Poisson + Frank"] = recs_0

    # =========================================================================
    # STRATEGY 1: NEGATIVE BINOMIAL OVERDISPERSION MODELING
    # =========================================================================
    print("\n[Strategy 1] Negative Binomial Marginals (Overdispersion alpha = 0.14)...")
    alpha_nb = 0.14
    recs_1 = []
    for i in range(len(df_test)):
        lh, la = float(base_lh[i]), float(base_la[i])
        # nbinom parameterization: p = 1 / (1 + alpha * mu), n = 1 / alpha
        n_param = 1.0 / alpha_nb
        p_h = 1.0 / (1.0 + alpha_nb * lh)
        p_a = 1.0 / (1.0 + alpha_nb * la)
        fx = [nbinom.cdf(k, n_param, p_h) for k in range(9)]
        fy = [nbinom.cdf(k, n_param, p_a) for k in range(9)]
        mat = build_score_matrix_generic(fx, fy, lambda u, v: frank_copula(u, v, theta=-1.20))
        derivs = extract_market_derivatives(mat)
        recs_1.append({
            'Match_Index': i + 1, 'Date': df_test.loc[i, 'Date_Parsed'] if 'Date_Parsed' in df_test else df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'], 'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'FT_Score': df_test.loc[i, 'FT_Score_Str'], 'Lambda_H': lh, 'Lambda_A': la,
            'Top_Score': derivs['top_score'], 'Top_Score_Prob': derivs['top_prob'],
            'P_OU25_Over': derivs['p_o25'], 'P_OU25_Under': derivs['p_u25'], 'P_BTTS_Yes': derivs['p_btts'],
            'Top3_Scores': derivs['top3_scores']
        })
    m_1 = evaluate_strategy_results(recs_1, "1. Negative Binomial Overdispersion")
    strategy_results_map["1. Negative Binomial Overdispersion"] = m_1
    strategy_records_map["1. Negative Binomial Overdispersion"] = recs_1
    f1 = REPORTS_DIR / "ucl_strategy1_negative_binomial.xlsx"
    create_strategy_excel(f1, recs_1, "1. Negative Binomial Overdispersion", m_1)
    strategy_files.append(f1)

    # =========================================================================
    # STRATEGY 2: ASYMMETRIC MIXTURE COPULA (FRANK + GUMBEL)
    # =========================================================================
    print("\n[Strategy 2] Asymmetric Mixture Copula (Frank 65% + Gumbel 35% Upper-Tail)...")
    recs_2 = []
    for i in range(len(df_test)):
        lh, la = float(base_lh[i]), float(base_la[i])
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = build_score_matrix_generic(fx, fy, lambda u, v: mixture_copula(u, v, w=0.65, theta=-1.20, delta=1.35))
        derivs = extract_market_derivatives(mat)
        recs_2.append({
            'Match_Index': i + 1, 'Date': df_test.loc[i, 'Date_Parsed'] if 'Date_Parsed' in df_test else df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'], 'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'FT_Score': df_test.loc[i, 'FT_Score_Str'], 'Lambda_H': lh, 'Lambda_A': la,
            'Top_Score': derivs['top_score'], 'Top_Score_Prob': derivs['top_prob'],
            'P_OU25_Over': derivs['p_o25'], 'P_OU25_Under': derivs['p_u25'], 'P_BTTS_Yes': derivs['p_btts'],
            'Top3_Scores': derivs['top3_scores']
        })
    m_2 = evaluate_strategy_results(recs_2, "2. Asymmetric Mixture Copula (Frank+Gumbel)")
    strategy_results_map["2. Asymmetric Mixture Copula (Frank+Gumbel)"] = m_2
    strategy_records_map["2. Asymmetric Mixture Copula (Frank+Gumbel)"] = recs_2
    f2 = REPORTS_DIR / "ucl_strategy2_asymmetric_gumbel_copula.xlsx"
    create_strategy_excel(f2, recs_2, "2. Asymmetric Mixture Copula (Frank+Gumbel)", m_2)
    strategy_files.append(f2)

    # =========================================================================
    # STRATEGY 3: DUAL-ENGINE PARADIGM (DIRECT BINARY CLASSIFIER + STRUCTURAL)
    # =========================================================================
    print("\n[Strategy 3] Dual-Engine Paradigm (Direct BCE Classifier + Structural Copula)...")
    y_bin_train = ((df_train['FT_HomeScore'] + df_train['FT_AwayScore']) > 2.5).astype(int).values
    clf_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, max_leaf_nodes=7, learning_rate=0.035, min_samples_leaf=35, random_state=42).fit(X_train, y_bin_train, sample_weight=w_train)
    clf_lgb = lgb.LGBMClassifier(objective='binary', metric='binary_logloss', max_depth=3, num_leaves=7, learning_rate=0.04, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_bin_train, sample_weight=w_train)
    
    p_direct_over = 0.50 * clf_hgb.predict_proba(X_test)[:, 1] + 0.50 * clf_lgb.predict_proba(X_test)[:, 1]

    recs_3 = []
    for i in range(len(df_test)):
        lh, la = float(base_lh[i]), float(base_la[i])
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        raw_mat = build_score_matrix_generic(fx, fy, lambda u, v: frank_copula(u, v, theta=-1.20))
        raw_derivs = extract_market_derivatives(raw_mat)
        
        # Dual Blend: 50% structural copula + 50% direct binary classifier
        p_opt_over = float(0.50 * raw_derivs['p_o25'] + 0.50 * p_direct_over[i])
        p_opt_under = 1.0 - p_opt_over
        
        # Calibrate matrix so totals match blended probability exactly
        x_idx, y_idx = np.indices(raw_mat.shape)
        over_mask = (x_idx + y_idx) > 2.5
        under_mask = ~over_mask
        
        mat = np.copy(raw_mat)
        if raw_mat[over_mask].sum() > 0:
            mat[over_mask] = raw_mat[over_mask] * (p_opt_over / raw_mat[over_mask].sum())
        if raw_mat[under_mask].sum() > 0:
            mat[under_mask] = raw_mat[under_mask] * (p_opt_under / raw_mat[under_mask].sum())
        mat = mat / mat.sum()
        
        derivs = extract_market_derivatives(mat)
        recs_3.append({
            'Match_Index': i + 1, 'Date': df_test.loc[i, 'Date_Parsed'] if 'Date_Parsed' in df_test else df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'], 'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'FT_Score': df_test.loc[i, 'FT_Score_Str'], 'Lambda_H': lh, 'Lambda_A': la,
            'Top_Score': derivs['top_score'], 'Top_Score_Prob': derivs['top_prob'],
            'P_OU25_Over': p_opt_over, 'P_OU25_Under': p_opt_under, 'P_BTTS_Yes': derivs['p_btts'],
            'Top3_Scores': derivs['top3_scores']
        })
    m_3 = evaluate_strategy_results(recs_3, "3. Dual-Engine Direct Classifier")
    strategy_results_map["3. Dual-Engine Direct Classifier"] = m_3
    strategy_records_map["3. Dual-Engine Direct Classifier"] = recs_3
    f3 = REPORTS_DIR / "ucl_strategy3_dual_engine_direct_classifier.xlsx"
    create_strategy_excel(f3, recs_3, "3. Dual-Engine Direct Classifier", m_3)
    strategy_files.append(f3)

    # =========================================================================
    # STRATEGY 4: CHAMPIONS LEAGUE GAME-STATE & INCENTIVE ALPHA
    # =========================================================================
    print("\n[Strategy 4] Game-State & Incentive Alpha (Quality Asymmetry & Market Anchoring)...")
    # Build augmented features: elo disparity squared, parity, implied bookmaker totals
    mkt_over_implied_tr = np.clip(1.0 / df_train['OU25_Over'].values, 0.2, 0.8) if 'OU25_Over' in df_train else np.full(len(df_train), 0.55)
    mkt_over_implied_te = np.clip(1.0 / df_test['OU25_Over'].values, 0.2, 0.8) if 'OU25_Over' in df_test else np.full(len(df_test), 0.55)
    # Fill nans
    mkt_over_implied_tr = np.nan_to_num(mkt_over_implied_tr, nan=0.55)
    mkt_over_implied_te = np.nan_to_num(mkt_over_implied_te, nan=0.58)

    asym_tr = (X_train[:, 0] ** 2).reshape(-1, 1)  # elo_diff squared
    asym_te = (X_test[:, 0] ** 2).reshape(-1, 1)
    
    X_tr_aug = np.column_stack([X_train, asym_tr, mkt_over_implied_tr.reshape(-1, 1)])
    X_te_aug = np.column_stack([X_test, asym_te, mkt_over_implied_te.reshape(-1, 1)])

    hgb_h_s4 = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.03, random_state=42).fit(X_tr_aug, y_h_train, sample_weight=w_train)
    hgb_a_s4 = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.03, random_state=42).fit(X_tr_aug, y_a_train, sample_weight=w_train)
    pred_s4_h = np.clip(hgb_h_s4.predict(X_te_aug), 0.2, 5.0)
    pred_s4_a = np.clip(hgb_a_s4.predict(X_te_aug), 0.2, 5.0)

    recs_4 = []
    for i in range(len(df_test)):
        lh, la = float(pred_s4_h[i]), float(pred_s4_a[i])
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = build_score_matrix_generic(fx, fy, lambda u, v: frank_copula(u, v, theta=-1.20))
        derivs = extract_market_derivatives(mat)
        recs_4.append({
            'Match_Index': i + 1, 'Date': df_test.loc[i, 'Date_Parsed'] if 'Date_Parsed' in df_test else df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'], 'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'FT_Score': df_test.loc[i, 'FT_Score_Str'], 'Lambda_H': lh, 'Lambda_A': la,
            'Top_Score': derivs['top_score'], 'Top_Score_Prob': derivs['top_prob'],
            'P_OU25_Over': derivs['p_o25'], 'P_OU25_Under': derivs['p_u25'], 'P_BTTS_Yes': derivs['p_btts'],
            'Top3_Scores': derivs['top3_scores']
        })
    m_4 = evaluate_strategy_results(recs_4, "4. Game-State & Incentive Alpha")
    strategy_results_map["4. Game-State & Incentive Alpha"] = m_4
    strategy_records_map["4. Game-State & Incentive Alpha"] = recs_4
    f4 = REPORTS_DIR / "ucl_strategy4_game_state_incentives.xlsx"
    create_strategy_excel(f4, recs_4, "4. Game-State & Incentive Alpha", m_4)
    strategy_files.append(f4)

    # =========================================================================
    # STRATEGY 5: STATE-DEPENDENT MARKOV HAZARD RATE SIMULATION (MONTE CARLO)
    # =========================================================================
    print("\n[Strategy 5] State-Dependent Markov Hazard Simulation (5,000 Monte Carlo Paths)...")
    n_sims = 5000
    n_epochs = 18  # 5-minute epochs
    recs_5 = []

    # Vectorized simulation for each match
    for i in range(len(df_test)):
        lh, la = float(base_lh[i]), float(base_la[i])
        
        # State tracking for n_sims
        hg = np.zeros(n_sims, dtype=int)
        ag = np.zeros(n_sims, dtype=int)
        
        for ep in range(n_epochs):
            def_h = np.maximum(0, ag - hg)
            def_a = np.maximum(0, hg - ag)
            # Dynamic feedback: chasing team presses higher, leading team counters
            # In UCL, late match urgency accelerates goals by +10%
            rate_h = (lh / n_epochs) * (1.0 + 0.18 * def_h + 0.08 * (ep / n_epochs))
            rate_a = (la / n_epochs) * (1.0 + 0.18 * def_a + 0.08 * (ep / n_epochs))
            hg += np.random.poisson(rate_h)
            ag += np.random.poisson(rate_a)
            
        # Build discrete 2D histogram
        mat = np.zeros((8, 8))
        for s in range(n_sims):
            x = min(hg[s], 7)
            y = min(ag[s], 7)
            mat[x, y] += 1.0
        mat = mat / n_sims
        derivs = extract_market_derivatives(mat)
        
        recs_5.append({
            'Match_Index': i + 1, 'Date': df_test.loc[i, 'Date_Parsed'] if 'Date_Parsed' in df_test else df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'], 'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'FT_Score': df_test.loc[i, 'FT_Score_Str'], 'Lambda_H': lh, 'Lambda_A': la,
            'Top_Score': derivs['top_score'], 'Top_Score_Prob': derivs['top_prob'],
            'P_OU25_Over': derivs['p_o25'], 'P_OU25_Under': derivs['p_u25'], 'P_BTTS_Yes': derivs['p_btts'],
            'Top3_Scores': derivs['top3_scores']
        })
    m_5 = evaluate_strategy_results(recs_5, "5. Markov Hazard Dynamic Simulation")
    strategy_results_map["5. Markov Hazard Dynamic Simulation"] = m_5
    strategy_records_map["5. Markov Hazard Dynamic Simulation"] = recs_5
    f5 = REPORTS_DIR / "ucl_strategy5_markov_hazard_simulation.xlsx"
    create_strategy_excel(f5, recs_5, "5. Markov Hazard Dynamic Simulation", m_5)
    strategy_files.append(f5)

    # =========================================================================
    # STRATEGY 6: NON-PARAMETRIC PROBABILITY CALIBRATION (ISOTONIC REGRESSION)
    # =========================================================================
    print("\n[Strategy 6] Non-Parametric Probability Calibration (Isotonic Regression)...")
    # Cross-validation out-of-fold training on train_slate
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(df_train))
    
    for tr_idx, val_idx in kf.split(X_train):
        m_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=100, max_depth=3, random_state=42).fit(X_train[tr_idx], y_h_train[tr_idx], sample_weight=w_train[tr_idx])
        m_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=100, max_depth=3, random_state=42).fit(X_train[tr_idx], y_a_train[tr_idx], sample_weight=w_train[tr_idx])
        v_lh = np.clip(m_h.predict(X_train[val_idx]), 0.2, 5.0)
        v_la = np.clip(m_a.predict(X_train[val_idx]), 0.2, 5.0)
        
        for k_idx, (vlh, vla) in enumerate(zip(v_lh, v_la)):
            fx = [poisson.cdf(k, vlh) for k in range(9)]
            fy = [poisson.cdf(k, vla) for k in range(9)]
            cmat = build_score_matrix_generic(fx, fy, lambda u, v: frank_copula(u, v, theta=-1.20))
            x_i, y_i = np.indices(cmat.shape)
            oof_preds[val_idx[k_idx]] = float(cmat[x_i + y_i > 2.5].sum())
            
    y_true_tr = ((df_train['FT_HomeScore'] + df_train['FT_AwayScore']) > 2.5).astype(int).values
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0.05, y_max=0.95).fit(oof_preds, y_true_tr, sample_weight=w_train)

    recs_6 = []
    for i in range(len(df_test)):
        lh, la = float(base_lh[i]), float(base_la[i])
        raw_p_o = recs_0[i]['P_OU25_Over']
        cal_p_o = float(iso.predict([raw_p_o])[0])
        cal_p_u = 1.0 - cal_p_o
        
        # Scale score matrix
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        raw_mat = build_score_matrix_generic(fx, fy, lambda u, v: frank_copula(u, v, theta=-1.20))
        x_idx, y_idx = np.indices(raw_mat.shape)
        over_mask = (x_idx + y_idx) > 2.5
        under_mask = ~over_mask
        
        mat = np.copy(raw_mat)
        if raw_mat[over_mask].sum() > 0:
            mat[over_mask] = raw_mat[over_mask] * (cal_p_o / raw_mat[over_mask].sum())
        if raw_mat[under_mask].sum() > 0:
            mat[under_mask] = raw_mat[under_mask] * (cal_p_u / raw_mat[under_mask].sum())
        mat = mat / mat.sum()
        derivs = extract_market_derivatives(mat)
        
        recs_6.append({
            'Match_Index': i + 1, 'Date': df_test.loc[i, 'Date_Parsed'] if 'Date_Parsed' in df_test else df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'], 'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'FT_Score': df_test.loc[i, 'FT_Score_Str'], 'Lambda_H': lh, 'Lambda_A': la,
            'Top_Score': derivs['top_score'], 'Top_Score_Prob': derivs['top_prob'],
            'P_OU25_Over': cal_p_o, 'P_OU25_Under': cal_p_u, 'P_BTTS_Yes': derivs['p_btts'],
            'Top3_Scores': derivs['top3_scores']
        })
    m_6 = evaluate_strategy_results(recs_6, "6. Isotonic Probability Calibration")
    strategy_results_map["6. Isotonic Probability Calibration"] = m_6
    strategy_records_map["6. Isotonic Probability Calibration"] = recs_6
    f6 = REPORTS_DIR / "ucl_strategy6_isotonic_calibration.xlsx"
    create_strategy_excel(f6, recs_6, "6. Isotonic Probability Calibration", m_6)
    strategy_files.append(f6)

    # =========================================================================
    # STRATEGY 7: GRAND SYNTHESIS SUPER-ENSEMBLE (CHAMPION FUSION)
    # =========================================================================
    print("\n[Strategy 7] Grand Synthesis Super-Ensemble (Champion Fusion)...")
    # Fuses:
    # 1. Negative Binomial Marginals (Overdispersion)
    # 2. Gumbel Upper-Tail Shootout Copula
    # 3. Direct Binary Classifier Blending
    # 4. Domain Feature Augmentation
    # 5. Isotonic Alignment
    recs_7 = []
    alpha_fusion = 0.12
    n_param_f = 1.0 / alpha_fusion

    for i in range(len(df_test)):
        # Combined expected goals from domain augmented model
        lh = float(0.50 * pred_s4_h[i] + 0.50 * base_lh[i])
        la = float(0.50 * pred_s4_a[i] + 0.50 * base_la[i])
        
        p_h = 1.0 / (1.0 + alpha_fusion * lh)
        p_a = 1.0 / (1.0 + alpha_fusion * la)
        fx = [nbinom.cdf(k, n_param_f, p_h) for k in range(9)]
        fy = [nbinom.cdf(k, n_param_f, p_a) for k in range(9)]
        
        # Upper tail mixture copula
        raw_mat = build_score_matrix_generic(fx, fy, lambda u, v: mixture_copula(u, v, w=0.70, theta=-1.20, delta=1.30))
        raw_derivs = extract_market_derivatives(raw_mat)
        
        # Blend structural with direct classifier and calibrated probability
        p_struct = raw_derivs['p_o25']
        p_dir = p_direct_over[i]
        p_fused_raw = 0.55 * p_struct + 0.45 * p_dir
        p_fused = float(iso.predict([p_fused_raw])[0])
        p_fused_u = 1.0 - p_fused
        
        # Scale final matrix
        x_idx, y_idx = np.indices(raw_mat.shape)
        over_mask = (x_idx + y_idx) > 2.5
        under_mask = ~over_mask
        
        mat = np.copy(raw_mat)
        if raw_mat[over_mask].sum() > 0:
            mat[over_mask] = raw_mat[over_mask] * (p_fused / raw_mat[over_mask].sum())
        if raw_mat[under_mask].sum() > 0:
            mat[under_mask] = raw_mat[under_mask] * (p_fused_u / raw_mat[under_mask].sum())
        mat = mat / mat.sum()
        derivs = extract_market_derivatives(mat)
        
        recs_7.append({
            'Match_Index': i + 1, 'Date': df_test.loc[i, 'Date_Parsed'] if 'Date_Parsed' in df_test else df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'], 'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'FT_Score': df_test.loc[i, 'FT_Score_Str'], 'Lambda_H': lh, 'Lambda_A': la,
            'Top_Score': derivs['top_score'], 'Top_Score_Prob': derivs['top_prob'],
            'P_OU25_Over': p_fused, 'P_OU25_Under': p_fused_u, 'P_BTTS_Yes': derivs['p_btts'],
            'Top3_Scores': derivs['top3_scores']
        })
    m_7 = evaluate_strategy_results(recs_7, "7. Grand Synthesis Champion Fusion")
    strategy_results_map["7. Grand Synthesis Champion Fusion"] = m_7
    strategy_records_map["7. Grand Synthesis Champion Fusion"] = recs_7
    f7 = REPORTS_DIR / "ucl_strategy7_grand_synthesis_champion.xlsx"
    create_strategy_excel(f7, recs_7, "7. Grand Synthesis Champion Fusion", m_7)
    strategy_files.append(f7)

    # =========================================================================
    # CREATE MASTER COMPARISON WORKBOOK WITH ALL STRATEGY SHEETS
    # =========================================================================
    print("\n" + "=" * 105)
    print("📊 COMPILING MASTER TOURNAMENT WORKBOOK...")
    print("=" * 105)

    master_file = REPORTS_DIR / "ucl_totals_advanced_strategies_tournament.xlsx"
    wb_master = openpyxl.Workbook()
    
    # Sheet 1: Executive Leaderboard
    ws_lead = wb_master.active
    ws_lead.title = "Strategy Leaderboard"
    ws_lead.views.sheetView[0].showGridLines = True
    
    lead_headers = [
        "Rank", "Strategy Candidate", "Overall Acc %", "Brier Score", "Log Loss",
        "Over WR %", "Over Hits", "Under WR %", "Under Hits",
        "Exact Score %", "Top-3 Score %", "Pred Goals", "Pred Over %", "Pred Under %"
    ]
    ws_lead.append(lead_headers)
    for col_idx in range(1, len(lead_headers) + 1):
        cell = ws_lead.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    # Sort strategies by Brier score (lower is better) or accuracy
    sorted_strats = sorted(strategy_results_map.items(), key=lambda x: x[1]['brier'])
    
    for rank, (s_name, sm) in enumerate(sorted_strats, 1):
        ws_lead.append([
            rank, s_name, round(sm['overall_acc'], 2), round(sm['brier'], 4), round(sm['logloss'], 4),
            round(sm['over_wr'], 2), f"{sm['over_hits']}/{sm['over_calls']}",
            round(sm['under_wr'], 2), f"{sm['under_hits']}/{sm['under_calls']}",
            round(sm['exact_score_pct'], 2), round(sm['top3_coverage_pct'], 2),
            round(sm['mean_pred_goals'], 3), round(sm['mean_pred_over']*100, 1), round(sm['mean_pred_under']*100, 1)
        ])

    for row in ws_lead.iter_rows(min_row=2, max_row=len(sorted_strats)+1, min_col=1, max_col=len(lead_headers)):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column in [1, 3, 4, 5, 6, 7, 8, 9, 10, 11]:
                cell.alignment = center_align
                if cell.column in [1, 3, 4]:
                    cell.font = bold_font
            if cell.row == 2:  # 1st place
                cell.fill = gold_fill

    for col in ws_lead.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws_lead.column_dimensions[col_letter].width = max(max_len + 3, 14)

    # Append individual strategy sheets
    sheet_abbrevs = {
        "0. Baseline Poisson + Frank": "S0 Baseline",
        "1. Negative Binomial Overdispersion": "S1 NegBinomial",
        "2. Asymmetric Mixture Copula (Frank+Gumbel)": "S2 AsymCopula",
        "3. Dual-Engine Direct Classifier": "S3 DualEngine",
        "4. Game-State & Incentive Alpha": "S4 GameState",
        "5. Markov Hazard Dynamic Simulation": "S5 MarkovHazard",
        "6. Isotonic Probability Calibration": "S6 Isotonic",
        "7. Grand Synthesis Champion Fusion": "S7 GrandSynthesis"
    }

    s_headers = ['Match #', 'Date', 'Home Team', 'Away Team', 'Actual Score', 'Exp xG H', 'Exp xG A',
                 'Most Likely Score', 'Score Prob %', 'Over 2.5 Prob %', 'Under 2.5 Prob %', 'BTTS Yes Prob %']

    for s_name, recs in strategy_records_map.items():
        sh_title = sheet_abbrevs.get(s_name, s_name[:25])
        ws_s = wb_master.create_sheet(title=sh_title)
        ws_s.views.sheetView[0].showGridLines = True
        ws_s.append(s_headers)
        for col_idx in range(1, len(s_headers) + 1):
            cell = ws_s.cell(row=1, column=col_idx)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = center_align

        for r in recs:
            ws_s.append([
                r['Match_Index'], r['Date'], r['HomeTeam'], r['AwayTeam'], r['FT_Score'],
                round(r['Lambda_H'], 3), round(r['Lambda_A'], 3),
                r['Top_Score'], round(r['Top_Score_Prob'] * 100.0, 1),
                round(r['P_OU25_Over'] * 100.0, 1), round(r['P_OU25_Under'] * 100.0, 1),
                round(r['P_BTTS_Yes'] * 100.0, 1)
            ])

        for row in ws_s.iter_rows(min_row=2, max_row=len(recs)+1, min_col=1, max_col=len(s_headers)):
            for cell in row:
                cell.font = data_font
                cell.border = thin_border
                if cell.column in [1, 2, 5, 8]:
                    cell.alignment = center_align
                    if cell.column == 8: cell.font = bold_font

        for col in ws_s.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = max(len(str(cell.value or '')) for cell in col)
            ws_s.column_dimensions[col_letter].width = max(max_len + 3, 13)

    wb_master.save(master_file)
    print(f"✅ Master Tournament Workbook saved: {master_file.name}")
    strategy_files.append(master_file)

    # Save summary CSV
    summary_df = pd.DataFrame([res for res in strategy_results_map.values()])
    summary_csv = RESEARCH_DIR / "ucl_advanced_totals_strategies_benchmark.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"✅ Summary Benchmark CSV saved: {summary_csv.name}")

    # Copy all generated Excel workbooks to the Artifacts directory
    print("\nCopying all tournament workbooks to Artifacts directory...")
    for f in strategy_files:
        dest = ARTIFACTS_DIR / f.name
        shutil.copy2(f, dest)
        print(f"  --> Copied to Artifacts: {f.name}")

    # Print Leaderboard
    print("\n" + "=" * 105)
    print("🏆 FINAL TOURNAMENT LEADERBOARD (SORTED BY CALIBRATION BRIER SCORE)")
    print("=" * 105)
    cols_display = ['strategy', 'overall_acc', 'brier', 'over_wr', 'under_wr', 'exact_score_pct', 'top3_coverage_pct', 'mean_pred_goals']
    print(summary_df.sort_values('brier')[cols_display].to_string(index=False))
    print(f"\nTournament completed in {time.time()-t_start:.1f} seconds.")

if __name__ == '__main__':
    main()
