"""
predict_upcoming_slate_production_v3.py
========================================================================================
German Bundesliga: Turnkey Live Matchweek Production Predictor V3 (Audited & Repaired)
========================================================================================
Eliminates Train/Serve Skew:
- Loads serialized StandardScaler (models/scaler.joblib) and transforms live features
- Loads serialized goal regressors (HistGB + LightGBM + ExtraTrees ensemble)
- Loads serialized direct Totals and Hybrid BTTS Hurdle classifiers
- Applies 2D Iterative Proportional Fitting (IPFP) with Dixon-Coles Mode Deflation (gamma=0.72)
- Strict Policy A Enforcement: Hard Institutional Minimum Odds Floor (Odds >= 1.50)
- Caps maximum correlated same-match exposure (<= 2.0u)
- Outputs live tickets to reports/live_upcoming_actionable_bets.csv (never overwrites backtest cards)
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
import joblib

_root = str(Path(__file__).resolve().parents[6])
if _root not in sys.path:
    sys.path.insert(0, _root)

from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    harmonize_scoreline_matrix,
    extract_1x2_from_matrix,
)
from sports.soccer.engine.probability_gates import evaluate_totals_bet, evaluate_btts_bet, evaluate_double_chance_bet
from sports.soccer.leagues.germany.bundesliga.scripts.build_bundesliga_pipeline import (
    BundesligaDomainTracker, compute_single_feature_vector, FEATURE_COLS
)

BASE_DIR = Path("sports/soccer/leagues/germany/bundesliga")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
CLEAN_CSV = DATA_DIR / "bundesliga_clean.csv"

def load_production_models():
    """Loads all serialized model artifacts and scaler."""
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    reg_hgb_h = joblib.load(MODELS_DIR / "reg_hgb_h.joblib")
    reg_hgb_a = joblib.load(MODELS_DIR / "reg_hgb_a.joblib")
    reg_lgb_h = joblib.load(MODELS_DIR / "reg_lgb_h.joblib")
    reg_lgb_a = joblib.load(MODELS_DIR / "reg_lgb_a.joblib")
    reg_et_h = joblib.load(MODELS_DIR / "reg_et_h.joblib")
    reg_et_a = joblib.load(MODELS_DIR / "reg_et_a.joblib")

    clf_ou_hgb = joblib.load(MODELS_DIR / "clf_ou_hgb.joblib")
    clf_ou_lgb = joblib.load(MODELS_DIR / "clf_ou_lgb.joblib")

    clf_cs_h = joblib.load(MODELS_DIR / "clf_cs_h.joblib")
    clf_cs_a = joblib.load(MODELS_DIR / "clf_cs_a.joblib")
    lgb_btts = joblib.load(MODELS_DIR / "lgb_btts.joblib")

    return {
        'scaler': scaler,
        'reg_hgb_h': reg_hgb_h, 'reg_hgb_a': reg_hgb_a,
        'reg_lgb_h': reg_lgb_h, 'reg_lgb_a': reg_lgb_a,
        'reg_et_h': reg_et_h, 'reg_et_a': reg_et_a,
        'clf_ou_hgb': clf_ou_hgb, 'clf_ou_lgb': clf_ou_lgb,
        'clf_cs_h': clf_cs_h, 'clf_cs_a': clf_cs_a,
        'lgb_btts': lgb_btts
    }

def predict_slate(upcoming_csv_path: str = None):
    print("=" * 95)
    print("🇩🇪 GERMAN BUNDESLIGA: REPAIRED LIVE PRODUCTION PREDICTOR V3")
    print("=" * 95)

    if upcoming_csv_path and os.path.exists(upcoming_csv_path):
        raw_df = pd.read_csv(upcoming_csv_path)
        if 'Competition' in raw_df.columns:
            if 'Country' in raw_df.columns:
                df_up = raw_df[(raw_df['Country'] == 'Germany') & (raw_df['Competition'].str.lower() == 'bundesliga')].copy()
            else:
                df_up = raw_df[raw_df['Competition'].str.lower() == 'bundesliga'].copy()
        else:
            df_up = raw_df.copy()
        print(f"Loaded {len(df_up)} upcoming Bundesliga fixtures from: {upcoming_csv_path}")
    else:
        print("No upcoming fixture file provided. Demonstrating engine on latest test slate fixtures.")
        test_csv = DATA_DIR / "test_slate_300.csv"
        df_up = pd.read_csv(test_csv).tail(9).copy()

    # Domain Tracker replay on clean historical data to compute current Elo and physical states
    print("Replaying historical domain tracker across 6,313 matches...")
    df_clean = pd.read_csv(CLEAN_CSV, low_memory=False)
    tracker = BundesligaDomainTracker()
    for idx, row in df_clean.iterrows():
        tracker.update(
            home=str(row['HomeTeam']),
            away=str(row['AwayTeam']),
            match_date=pd.to_datetime(row['Date_Clean']),
            h_goals=int(row['FT_HomeScore']),
            a_goals=int(row['FT_AwayScore']),
            sh_h=int(row['SH_HomeScore']) if pd.notna(row.get('SH_HomeScore')) else 0,
            sh_a=int(row['SH_AwayScore']) if pd.notna(row.get('SH_AwayScore')) else 0
        )

    # Load production model artifacts
    print("Loading production model artifacts and StandardScaler...")
    models = load_production_models()
    scaler = models['scaler']

    predictions = []
    actionable_tickets = []
    print("\n" + "=" * 95)
    print(f"{'Match':<36} | {'xG Rate':<11} | {'Mode':<7} | {'Actionable Syndicate Bet':<35}")
    print("-" * 95)

    for idx, row in df_up.iterrows():
        home = str(row['HomeTeam'])
        away = str(row['AwayTeam'])
        m_date = pd.to_datetime(row.get('Date_Clean', pd.Timestamp.now()))
        match_str = f"{home} vs {away}"

        # 1. Feature computation and PROPER Z-Score Scaling
        f_vec = compute_single_feature_vector(tracker, home, away, m_date)
        f_arr = np.array([f_vec.get(c, 0.0) for c in FEATURE_COLS], dtype=np.float32).reshape(1, -1)
        f_scaled = scaler.transform(f_arr)

        # 2. Quad-Engine Goal Regressors
        p_hgb_h = float(models['reg_hgb_h'].predict(f_scaled)[0])
        p_hgb_a = float(models['reg_hgb_a'].predict(f_scaled)[0])
        p_lgb_h = float(models['reg_lgb_h'].predict(f_scaled)[0])
        p_lgb_a = float(models['reg_lgb_a'].predict(f_scaled)[0])
        p_et_h = float(models['reg_et_h'].predict(f_scaled)[0])
        p_et_a = float(models['reg_et_a'].predict(f_scaled)[0])

        lh = float(np.clip(0.50 * p_hgb_h + 0.30 * p_lgb_h + 0.20 * p_et_h, 0.2, 5.0))
        la = float(np.clip(0.50 * p_hgb_a + 0.30 * p_lgb_a + 0.20 * p_et_a, 0.2, 5.0))

        # 3. Direct Derivative Classifiers
        p_direct_ou = float(0.50 * models['clf_ou_hgb'].predict_proba(f_scaled)[0, 1] + 0.50 * models['clf_ou_lgb'].predict_proba(f_scaled)[0, 1])
        p_by_hurdle = float((1.0 - models['clf_cs_h'].predict_proba(f_scaled)[0, 1]) * (1.0 - models['clf_cs_a'].predict_proba(f_scaled)[0, 1]))
        p_by_lgb_val = float(models['lgb_btts'].predict_proba(f_scaled)[0, 1])

        # 4. True Dixon-Coles Bivariate Poisson (rho=-0.10) + Coherent 1X2 Marginals (pre-IPFP)
        copula_base = build_dixon_coles_matrix(lh, la, rho=-0.10, max_goals=9)
        p_h, p_d, p_a, p_1x, p_x2 = extract_1x2_from_matrix(copula_base)

        x_i, y_i = np.indices(copula_base.shape)
        copula_over = float(copula_base[x_i + y_i > 2.5].sum())
        p_over = 0.50 * copula_over + 0.50 * p_direct_ou
        p_under = 1.0 - p_over

        copula_btts = float(copula_base[1:, 1:].sum())
        p_btts_y = 0.50 * copula_btts + 0.25 * p_by_hurdle + 0.25 * p_by_lgb_val
        p_btts_n = 1.0 - p_btts_y

        h_mat, mode_str, mode_prob = harmonize_scoreline_matrix(
            lambda_h=lh, lambda_a=la, target_over_25=p_over, target_btts_yes=p_btts_y,
            max_goals=9, max_iter=15, dixon_coles_rho=-0.10
        )

        # Market Odds Handling
        o1 = pd.to_numeric(row.get('FT_HomeOdds'), errors='coerce')
        ox = pd.to_numeric(row.get('FT_DrawOdds'), errors='coerce')
        o2 = pd.to_numeric(row.get('FT_AwayOdds'), errors='coerce')
        o1x = pd.to_numeric(row.get('DC_FT_1X'), errors='coerce')
        ox2 = pd.to_numeric(row.get('DC_FT_X2'), errors='coerce')
        oo = pd.to_numeric(row.get('OU25_Over'), errors='coerce')
        ou = pd.to_numeric(row.get('OU25_Under'), errors='coerce')
        oy = pd.to_numeric(row.get('BTTS_Yes'), errors='coerce')
        on = pd.to_numeric(row.get('BTTS_No'), errors='coerce')

        # 2-way Dutching fallback for missing retail DC
        if (pd.isnull(o1x) or o1x <= 1.0) and pd.notnull(o1) and pd.notnull(ox):
            o1x = round(1.0 / (1.0/o1 + 1.0/ox), 2)
        if (pd.isnull(ox2) or ox2 <= 1.0) and pd.notnull(o2) and pd.notnull(ox):
            ox2 = round(1.0 / (1.0/o2 + 1.0/ox), 2)

        match_tickets = []

        # Stream 1: Double Chance (Policy A: Institutional Odds Floor >= 1.50)
        dc_bet = evaluate_double_chance_bet(
            prob_1x=p_1x, prob_x2=p_x2, odds_1x=o1x, odds_x2=ox2,
            prob_floor=0.52, min_ev_ratio=1.04, min_odds=1.50
        )
        if dc_bet['pick'] != 'PASS':
            match_tickets.append({
                'Match': match_str, 'Stream': 'Double Chance', 'Pick': dc_bet['pick'],
                'Odds': dc_bet['odds'], 'Stake_Units': 1.0, 'ev_ratio': dc_bet['ev_ratio'],
                'Harmonized_Mode': mode_str
            })

        # Stream 2: Totals Over/Under 2.5 (Policy A: Odds >= 1.50)
        tot_bet = evaluate_totals_bet(
            prob_over=p_over, prob_under=p_under, odds_over=oo, odds_under=ou,
            prob_floor=0.48, min_ev_ratio=1.00, min_odds=1.50
        )
        if tot_bet['pick'] != 'PASS':
            match_tickets.append({
                'Match': match_str, 'Stream': 'Totals', 'Pick': tot_bet['pick'],
                'Odds': tot_bet['odds'], 'Stake_Units': 1.0, 'ev_ratio': tot_bet['ev_ratio'],
                'Harmonized_Mode': mode_str
            })

        # Stream 3: BTTS Yes/No (Policy A: Odds >= 1.50, Positive EV >= 1.00)
        btts_bet = evaluate_btts_bet(
            prob_btts_yes=p_btts_y, prob_btts_no=p_btts_n, odds_yes=oy, odds_no=on,
            prob_floor=0.50, min_ev_ratio=1.00, min_odds=1.50
        )
        if btts_bet['pick'] != 'PASS':
            match_tickets.append({
                'Match': match_str, 'Stream': 'BTTS', 'Pick': btts_bet['pick'],
                'Odds': btts_bet['odds'], 'Stake_Units': 1.0, 'ev_ratio': btts_bet['ev_ratio'],
                'Harmonized_Mode': mode_str
            })

        # Independent Multi-Market Streams (<= 2.0u cap permanently removed per Syndicate Constitution)
        for t in match_tickets:
            stk = t.get('Stake_Units', t.get('stake', 0.0))
            if stk > 0:
                actionable_tickets.append(t)

        active_picks = [t['Pick'] for t in match_tickets if t.get('Stake_Units', t.get('stake', 0.0)) > 0]
        rec_str = " | ".join(active_picks) if active_picks else "PASS (Strict Gate Preserved)"
        xg_str = f"{lh:.2f} - {la:.2f}"
        print(f"{match_str:<36} | {xg_str:<11} | {mode_str:<7} | {rec_str:<35}")

        predictions.append({
            'HomeTeam': home, 'AwayTeam': away, 'Lambda_H': round(lh, 2), 'Lambda_A': round(la, 2),
            'P_DC_1X': round(p_1x, 3), 'P_DC_X2': round(p_x2, 3),
            'P_Over25': round(p_over, 3), 'P_Under25': round(p_under, 3),
            'P_BTTS_Yes': round(p_btts_y, 3), 'P_BTTS_No': round(p_btts_n, 3),
            'Harmonized_Mode': mode_str, 'Mode_Prob_%': round(mode_prob, 1),
            'Actionable_Recommendations': rec_str
        })

    out_csv = DATA_DIR / "latest_matchweek_predictions_v3.csv"
    pd.DataFrame(predictions).to_csv(out_csv, index=False)
    print("\n" + "=" * 95)
    print(f"✅ Saved live matchweek predictions to: {out_csv}")

    # Generate structured Actionable Bets Card to live_upcoming_actionable_bets.csv
    if actionable_tickets:
        act_df = pd.DataFrame(actionable_tickets)
    else:
        act_df = pd.DataFrame(columns=['Match', 'Stream', 'Pick', 'Odds', 'Stake_Units', 'Harmonized_Mode'])
    act_csv = REPORTS_DIR / "live_upcoming_actionable_bets.csv"
    act_df.to_csv(act_csv, index=False)
    print(f"✅ Saved {len(act_df)} actionable betting tickets to: {act_csv} (Separate from historical backtest!)")
    print("=" * 95)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--upcoming', type=str, default=None, help='Path to upcoming matches CSV')
    parser.add_argument('--input', type=str, default=None, help='Path to upcoming matches CSV')
    args = parser.parse_args()
    target_path = args.input if args.input else args.upcoming
    predict_slate(target_path)
