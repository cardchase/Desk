"""
STAGE 1: GENERATIVE PHYSICS & XGBOOST GOAL EXPECTANCY ENGINE
=============================================================
Implements dynamic recency-decay ratings (lambda=0.0035), Dixon-Coles bivariate Poisson,
residual XGBoost boosters, and sequential walk-forward simulation across 300 out-of-sample matches.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import math
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import poisson
from typing import Dict, Any, Tuple, List
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
DETAILED_PREDS_CSV = DATA_DIR / "walkforward_predictions_detailed.csv"


class ChampionshipTeamTracker:
    """Maintains dynamic Elo ratings, recency-decayed attack/defense, and rest state."""
    def __init__(self, k_base: float = 24.0, decay_lambda: float = 0.0035):
        self.k_base = k_base
        self.decay_lambda = decay_lambda
        self.elo: Dict[str, float] = {}
        self.last_match_date: Dict[str, pd.Timestamp] = {}
        self.match_history: Dict[str, List[dict]] = {}

    def get_elo(self, team: str) -> float:
        return self.elo.get(team, 1500.0)

    def get_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        last = self.last_match_date.get(team)
        if last is None:
            return 7.0
        days = (current_date - last).total_seconds() / 86400.0
        return max(1.0, min(21.0, days))

    def get_ratings(self, team: str, current_date: pd.Timestamp) -> Tuple[float, float, float]:
        """Returns (Attack_Rating, Defense_Rating, Rolling_L5_GoalDiff)."""
        history = self.match_history.get(team, [])
        if not history:
            return 1.0, 1.0, 0.0

        weights, scored, conceded, diffs = [], [], [], []
        for m in history:
            days_ago = max(0.0, (current_date - m['date']).total_seconds() / 86400.0)
            w = math.exp(-self.decay_lambda * days_ago)
            weights.append(w)
            scored.append(m['scored'] * w)
            conceded.append(m['conceded'] * w)
            diffs.append(m['scored'] - m['conceded'])

        sum_w = sum(weights)
        if sum_w <= 0:
            return 1.0, 1.0, 0.0

        # Base Championship expectation ~ 1.25 goals per game
        att = max(0.4, min(2.5, (sum(scored) / sum_w) / 1.25))
        defn = max(0.4, min(2.5, (sum(conceded) / sum_w) / 1.25))
        l5_diff = float(np.mean(diffs[-5:])) if len(diffs) >= 1 else 0.0
        return att, defn, l5_diff

    def update(self, home: str, away: str, date: pd.Timestamp, h_goals: int, a_goals: int, home_adv: float = 60.0):
        # 1. Update Elo
        r_h = self.get_elo(home)
        r_a = self.get_elo(away)
        exp_h = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + home_adv)) / 400.0))
        exp_a = 1.0 - exp_h

        if h_goals > a_goals:
            s_h, s_a = 1.0, 0.0
        elif h_goals == a_goals:
            s_h, s_a = 0.5, 0.5
        else:
            s_h, s_a = 0.0, 1.0

        goal_diff = abs(h_goals - a_goals)
        k_mult = 1.0 + (math.log(goal_diff + 1.0) / 2.0)
        k_eff = self.k_base * k_mult

        self.elo[home] = r_h + k_eff * (s_h - exp_h)
        self.elo[away] = r_a + k_eff * (s_a - exp_a)

        # 2. Update match dates
        self.last_match_date[home] = date
        self.last_match_date[away] = date

        # 3. Append history
        if home not in self.match_history:
            self.match_history[home] = []
        if away not in self.match_history:
            self.match_history[away] = []

        self.match_history[home].append({'date': date, 'scored': h_goals, 'conceded': a_goals})
        self.match_history[away].append({'date': date, 'scored': a_goals, 'conceded': h_goals})


def build_dixon_coles_matrix(lambda_h: float, lambda_a: float, rho: float = -0.075, max_goals: int = 10) -> np.ndarray:
    """Builds a Dixon-Coles adjusted bivariate Poisson score probability matrix."""
    matrix = np.zeros((max_goals + 1, max_goals + 1))
    
    for x in range(max_goals + 1):
        for y in range(max_goals + 1):
            p_x = poisson.pmf(x, lambda_h)
            p_y = poisson.pmf(y, lambda_a)
            matrix[x, y] = p_x * p_y

    # Dixon-Coles low-score dependency adjustment
    tau_00 = 1.0 - lambda_h * lambda_a * rho
    tau_10 = 1.0 + lambda_a * rho
    tau_01 = 1.0 + lambda_h * rho
    tau_11 = 1.0 - rho

    matrix[0, 0] = max(0.0, matrix[0, 0] * tau_00)
    matrix[1, 0] = max(0.0, matrix[1, 0] * tau_10)
    matrix[0, 1] = max(0.0, matrix[0, 1] * tau_01)
    matrix[1, 1] = max(0.0, matrix[1, 1] * tau_11)

    total_p = matrix.sum()
    if total_p > 0:
        matrix /= total_p

    return matrix


def derive_market_probabilities(matrix: np.ndarray) -> dict:
    """Derives analytical probabilities for all major markets from the score probability matrix."""
    p_home = float(np.sum(np.tril(matrix, -1)))
    p_draw = float(np.sum(np.diag(matrix)))
    p_away = float(np.sum(np.triu(matrix, 1)))

    x_idx, y_idx = np.indices(matrix.shape)
    tot_goals = x_idx + y_idx

    p_ou = {}
    for t in [0.5, 1.5, 2.5, 3.5, 4.5]:
        p_over = float(np.sum(matrix[tot_goals > t]))
        p_under = float(np.sum(matrix[tot_goals < t]))
        k = str(t).replace('.', '')
        p_ou[f'P_OU{k}_Over'] = p_over
        p_ou[f'P_OU{k}_Under'] = p_under

    p_btts_yes = float(np.sum(matrix[1:, 1:]))
    p_btts_no = float(1.0 - p_btts_yes)

    p_dc_1x = float(p_home + p_draw)
    p_dc_12 = float(p_home + p_away)
    p_dc_x2 = float(p_draw + p_away)

    dnb_tot = p_home + p_away
    p_dnb_1 = float(p_home / dnb_tot) if dnb_tot > 0 else 0.5
    p_dnb_2 = float(p_away / dnb_tot) if dnb_tot > 0 else 0.5

    unravel_idx = np.unravel_index(np.argmax(matrix), matrix.shape)
    most_likely_score = f"{unravel_idx[0]}-{unravel_idx[1]}"
    p_most_likely = float(matrix[unravel_idx])

    exp_h = float(np.sum(matrix * x_idx))
    exp_a = float(np.sum(matrix * y_idx))

    return {
        'Exp_HomeGoals': exp_h,
        'Exp_AwayGoals': exp_a,
        'Exp_TotalGoals': exp_h + exp_a,
        'Most_Likely_Score': most_likely_score,
        'P_Most_Likely': p_most_likely,
        'P_Home': p_home,
        'P_Draw': p_draw,
        'P_Away': p_away,
        'P_DC_1X': p_dc_1x,
        'P_DC_12': p_dc_12,
        'P_DC_X2': p_dc_x2,
        'P_DNB_Home': p_dnb_1,
        'P_DNB_Away': p_dnb_2,
        'P_BTTS_Yes': p_btts_yes,
        'P_BTTS_No': p_btts_no,
        **p_ou
    }


def train_and_simulate():
    print("=" * 85)
    print("🧠 ENGLAND CHAMPIONSHIP QUANT ENGINE: STAGE 1 TRAINING & SIMULATION")
    print("=" * 85)

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    train_df['Date_Clean'] = pd.to_datetime(train_df['Date_Clean'])
    test_df['Date_Clean'] = pd.to_datetime(test_df['Date_Clean'])

    train_df = train_df.sort_values(by=['Date_Clean', 'Time']).reset_index(drop=True)
    test_df = test_df.sort_values(by=['Date_Clean', 'Time']).reset_index(drop=True)

    print(f"Loaded Training Slate : {len(train_df):,} matches ({train_df['Date_Clean'].min().strftime('%Y-%m-%d')} to {train_df['Date_Clean'].max().strftime('%Y-%m-%d')})")
    print(f"Loaded Out-of-Sample  : {len(test_df):,} matches ({test_df['Date_Clean'].min().strftime('%Y-%m-%d')} to {test_df['Date_Clean'].max().strftime('%Y-%m-%d')})")

    # 1. Warm-up TeamTracker across training history
    tracker = ChampionshipTeamTracker()
    print(f"\nWarm-up: Replaying {len(train_df):,} historical matches through dynamic rating tracker...")

    feat_rows = []
    for idx, row in train_df.iterrows():
        h = str(row['HomeTeam']).strip()
        a = str(row['AwayTeam']).strip()
        dt = row['Date_Clean']
        h_g = int(row['FT_HomeScore'])
        a_g = int(row['FT_AwayScore'])

        # Pre-match features
        elo_h = tracker.get_elo(h)
        elo_a = tracker.get_elo(a)
        att_h, def_h, l5_h = tracker.get_ratings(h, dt)
        att_a, def_a, l5_a = tracker.get_ratings(a, dt)
        rest_h = tracker.get_rest_days(h, dt)
        rest_a = tracker.get_rest_days(a, dt)

        # Physics base goals (Championship baselines: 1.44 home, 1.14 away)
        base_h = max(0.4, 1.44 * att_h * def_a * (1.0 + (elo_h - elo_a) / 1000.0))
        base_a = max(0.4, 1.14 * att_a * def_h * (1.0 - (elo_h - elo_a) / 1000.0))

        feat_rows.append({
            'elo_diff': elo_h - elo_a,
            'att_diff': att_h - att_a,
            'def_diff': def_h - def_a,
            'l5_diff': l5_h - l5_a,
            'rest_diff': rest_h - rest_a,
            'base_h': base_h,
            'base_a': base_a,
            'actual_h_goals': h_g,
            'actual_a_goals': a_g
        })

        # Update tracker with actual result
        tracker.update(h, a, dt, h_g, a_g)

    df_feats = pd.DataFrame(feat_rows)
    print(f"Collected {len(df_feats):,} training feature snapshots.")

    # 2. Train XGBoost Residual Adjusters
    X_cols = ['elo_diff', 'att_diff', 'def_diff', 'l5_diff', 'rest_diff', 'base_h', 'base_a']
    X_train = df_feats[X_cols]
    y_h = df_feats['actual_h_goals']
    y_a = df_feats['actual_a_goals']

    print("Fitting XGBoost Non-Linear Goal Expectancy Boosters...")
    xgb_h = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, objective='reg:squarederror')
    xgb_a = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, objective='reg:squarederror')
    xgb_h.fit(X_train, y_h)
    xgb_a.fit(X_train, y_a)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    xgb_h.save_model(str(MODELS_DIR / "xgb_home_goals.json"))
    xgb_a.save_model(str(MODELS_DIR / "xgb_away_goals.json"))
    joblib.dump(tracker, MODELS_DIR / "historical_tracker_state.joblib")
    print("Saved models and tracker state to:", MODELS_DIR)

    # 3. Sequential Walk-Forward Out-of-Sample Simulation
    print("\n" + "=" * 85)
    print(f"🚀 EXECUTING SEQUENTIAL WALK-FORWARD BACKTEST ON {len(test_df)} OUT-OF-SAMPLE MATCHES")
    print("=" * 85)

    sim_results = []

    for k, row in test_df.iterrows():
        h = str(row['HomeTeam']).strip()
        a = str(row['AwayTeam']).strip()
        dt = row['Date_Clean']

        true_h_goals = int(row['FT_HomeScore'])
        true_a_goals = int(row['FT_AwayScore'])
        true_total_goals = true_h_goals + true_a_goals
        true_1x2 = '1' if true_h_goals > true_a_goals else ('X' if true_h_goals == true_a_goals else '2')
        true_ou25 = 'Over' if true_total_goals > 2.5 else 'Under'
        true_btts = 'Yes' if (true_h_goals > 0 and true_a_goals > 0) else 'No'

        # --- STEP A: BLIND PRE-MATCH PREDICTION ---
        elo_h = tracker.get_elo(h)
        elo_a = tracker.get_elo(a)
        att_h, def_h, l5_h = tracker.get_ratings(h, dt)
        att_a, def_a, l5_a = tracker.get_ratings(a, dt)
        rest_h = tracker.get_rest_days(h, dt)
        rest_a = tracker.get_rest_days(a, dt)

        base_h = max(0.4, 1.44 * att_h * def_a * (1.0 + (elo_h - elo_a) / 1000.0))
        base_a = max(0.4, 1.14 * att_a * def_h * (1.0 - (elo_h - elo_a) / 1000.0))

        feat_vector = pd.DataFrame([{
            'elo_diff': elo_h - elo_a,
            'att_diff': att_h - att_a,
            'def_diff': def_h - def_a,
            'l5_diff': l5_h - l5_a,
            'rest_diff': rest_h - rest_a,
            'base_h': base_h,
            'base_a': base_a
        }])

        xgb_pred_h = float(xgb_h.predict(feat_vector)[0])
        xgb_pred_a = float(xgb_a.predict(feat_vector)[0])

        lambda_final = max(0.35, min(4.5, 0.5 * base_h + 0.5 * xgb_pred_h))
        mu_final = max(0.35, min(4.5, 0.5 * base_a + 0.5 * xgb_pred_a))

        score_mat = build_dixon_coles_matrix(lambda_final, mu_final)
        market_probs = derive_market_probabilities(score_mat)

        pred_1x2 = '1' if market_probs['P_Home'] > max(market_probs['P_Draw'], market_probs['P_Away']) else (
            'X' if market_probs['P_Draw'] > market_probs['P_Away'] else '2'
        )
        pred_ou25 = 'Over' if market_probs['P_OU25_Over'] > 0.5 else 'Under'
        pred_btts = 'Yes' if market_probs['P_BTTS_Yes'] > 0.5 else 'No'

        # Record simulation log
        sim_results.append({
            'Date': row['Date'],
            'Time': row['Time'],
            'HomeTeam': h,
            'AwayTeam': a,
            'Elo_Home': round(elo_h, 1),
            'Elo_Away': round(elo_a, 1),
            'Lambda_Home': round(lambda_final, 3),
            'Mu_Away': round(mu_final, 3),
            'Exp_TotalGoals': round(market_probs['Exp_TotalGoals'], 3),
            'Predicted_1X2': pred_1x2,
            'Predicted_OU25': pred_ou25,
            'Predicted_BTTS': pred_btts,
            'P_Home': round(market_probs['P_Home'], 4),
            'P_Draw': round(market_probs['P_Draw'], 4),
            'P_Away': round(market_probs['P_Away'], 4),
            'P_OU25_Over': round(market_probs['P_OU25_Over'], 4),
            'P_OU25_Under': round(market_probs['P_OU25_Under'], 4),
            'P_BTTS_Yes': round(market_probs['P_BTTS_Yes'], 4),
            'P_BTTS_No': round(market_probs['P_BTTS_No'], 4),
            'Odds_Home': row.get('FT_HomeOdds'),
            'Odds_Draw': row.get('FT_DrawOdds'),
            'Odds_Away': row.get('FT_AwayOdds'),
            'Odds_OU25_Over': row.get('OU25_Over'),
            'Odds_OU25_Under': row.get('OU25_Under'),
            'Odds_BTTS_Yes': row.get('BTTS_Yes'),
            'Odds_BTTS_No': row.get('BTTS_No'),
            'True_FT_HomeScore': true_h_goals,
            'True_FT_AwayScore': true_a_goals,
            'True_1X2': true_1x2,
            'True_OU25': true_ou25,
            'True_BTTS': true_btts,
            'Hit_1X2': int(pred_1x2 == true_1x2),
            'Hit_OU25': int(pred_ou25 == true_ou25),
            'Hit_BTTS': int(pred_btts == true_btts)
        })

        # --- STEP B: SEQUENTIAL UPDATE (Simulation matches historical settlement) ---
        tracker.update(h, a, dt, true_h_goals, true_a_goals)

    df_sim = pd.DataFrame(sim_results)
    df_sim.to_csv(DETAILED_PREDS_CSV, index=False)
    print(f"\n✅ Successfully generated {len(df_sim)} predictions into: {DETAILED_PREDS_CSV.name}")

    # Baseline Performance Summary
    print("\n" + "=" * 85)
    print("📊 BASELINE PHYSICS ENGINE WALK-FORWARD HIT RATES (ALL 300 MATCHES UNFILTERED)")
    print("=" * 85)
    print(f"1X2 Accuracy       : {df_sim['Hit_1X2'].mean()*100:.2f}% (Naive Home Bias: 43.8%)")
    print(f"OU25 Accuracy      : {df_sim['Hit_OU25'].mean()*100:.2f}% (Championship Under: 51.5%)")
    print(f"BTTS Accuracy      : {df_sim['Hit_BTTS'].mean()*100:.2f}%")
    print("=" * 85 + "\n")

if __name__ == "__main__":
    train_and_simulate()

