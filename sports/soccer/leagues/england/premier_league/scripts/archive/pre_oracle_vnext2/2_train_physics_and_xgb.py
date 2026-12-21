"""
STAGE 1 & 2: QUANTITATIVE GENERATIVE PHYSICS & XGBOOST GOAL EXPECTANCY ENGINE
=============================================================================
Combines:
1. Dynamic Recency-Decayed Elo Ratings & Attack/Defense Parameters
2. Safeguarded Rest Days (English Senior Domestic Cups Calendar from soccer_historical.csv)
3. Momentum Velocity & Purple Patch Accelerators (PPG_L3 - PPG_L8)
4. Premier League Local Derby Matrix & Volatility Compression
5. Rolling H2H Pairwise Tactical Friction
6. XGBoost Non-Linear Goal Expectancy Adjusters (lambda_home, lambda_away)
7. Dixon-Coles Bivariate Poisson Score Matrix
8. Sequential Walk-Forward Out-of-Sample Simulation across the 300 latest matches
   (31 Dec 2025 to 09 Nov 2026) evaluating StarLizard / Tony Bloom ROI metrics.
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
from typing import Dict, List, Tuple, Any
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
HIST_CSV = Path(r"d:\Project\Desk\sports\soccer\data\soccer_historical.csv")

TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
DETAILED_PREDS_CSV = DATA_DIR / "walkforward_predictions_detailed.csv"

# Premier League Local Derby Matrix
DERBY_PAIRS = {
    frozenset(['Arsenal', 'Tottenham']): 'North London Derby',
    frozenset(['Liverpool', 'Everton']): 'Merseyside Derby',
    frozenset(['Manchester City', 'Manchester Utd']): 'Manchester Derby',
    frozenset(['Chelsea', 'Fulham']): 'West London Derby',
    frozenset(['Chelsea', 'Brentford']): 'West London Derby',
    frozenset(['Fulham', 'Brentford']): 'West London Derby',
    frozenset(['Newcastle', 'Sunderland']): 'Tyne-Wear Derby',
    frozenset(['Leeds', 'Manchester Utd']): 'Roses Rivalry',
    frozenset(['Crystal Palace', 'Brighton']): 'M23 Derby',
    frozenset(['Aston Villa', 'Wolves']): 'Midlands Derby',
}


def load_safeguarded_cup_calendar(pl_teams: set) -> Dict[str, List[pd.Timestamp]]:
    """Loads English FA Cup and EFL Cup match dates for verified PL clubs with 5 safeguards."""
    print("Loading safeguarded domestic cup calendar from soccer_historical.csv...")
    if not HIST_CSV.exists():
        print("Warning: soccer_historical.csv not found, proceeding with PL-only rest.")
        return {t: [] for t in pl_teams}

    df_hist = pd.read_csv(HIST_CSV, low_memory=False)
    cups = df_hist[
        (df_hist['Country'] == 'England') &
        (df_hist['Competition'].isin(['FA Cup', 'EFL Cup'])) &
        (df_hist['HomeTeam'].isin(pl_teams) | df_hist['AwayTeam'].isin(pl_teams))
    ].copy()

    cups['Date_parsed'] = pd.to_datetime(cups['Date'], format='%d %b %Y', errors='coerce')
    cups = cups.dropna(subset=['Date_parsed']).sort_values('Date_parsed')

    calendar: Dict[str, List[pd.Timestamp]] = {t: [] for t in pl_teams}
    for _, row in cups.iterrows():
        dt = row['Date_parsed']
        h, a = row['HomeTeam'], row['AwayTeam']
        if h in pl_teams:
            calendar[h].append(dt)
        if a in pl_teams:
            calendar[a].append(dt)

    total_entries = sum(len(v) for v in calendar.values())
    print(f"Loaded {len(cups):,} cup fixtures ({total_entries:,} club-event timestamps) for {len(pl_teams)} PL clubs.")
    return calendar


class PremierLeagueDomainTracker:
    """Maintains dynamic ratings, momentum velocity, rest calendar, and pairwise H2H."""
    def __init__(self, pl_teams: set, cup_calendar: Dict[str, List[pd.Timestamp]], k_base: float = 24.0, decay_lambda: float = 0.0035):
        self.k_base = k_base
        self.decay_lambda = decay_lambda
        self.cup_calendar = cup_calendar
        self.elo: Dict[str, float] = {t: 1500.0 for t in pl_teams}
        self.last_pl_date: Dict[str, pd.Timestamp] = {}
        self.match_history: Dict[str, List[dict]] = {t: [] for t in pl_teams}
        self.h2h_history: Dict[frozenset, List[dict]] = {}

    def get_elo(self, team: str) -> float:
        return self.elo.get(team, 1500.0)

    def get_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        """Calculates bounded rest days factoring in previous PL match AND intervening domestic cups."""
        last_pl = self.last_pl_date.get(team)
        cup_dates = [
            d for d in self.cup_calendar.get(team, [])
            if d < current_date and (last_pl is None or d > last_pl)
        ]
        candidates = [d for d in [last_pl] + cup_dates if d is not None]
        if not candidates:
            return 7.0
        most_recent = max(candidates)
        diff_days = (current_date - most_recent).total_seconds() / 86400.0
        return max(2.0, min(21.0, diff_days))

    def get_team_stats(self, team: str, current_date: pd.Timestamp):
        """Computes exponential attack/def ratings, momentum velocity, streaks, and tempo ratios."""
        hist = self.match_history.get(team, [])
        if not hist:
            return {
                'att': 1.0, 'def': 1.0, 'l5_diff': 0.0,
                'ppg_l3': 1.35, 'ppg_l8': 1.35, 'mom_vel': 0.0,
                'streak_unbeaten': 0, 'btts_rate': 0.50, 'sh_ratio': 0.55
            }

        w_sum, sc_w, con_w, diffs, points = 0.0, 0.0, 0.0, [], []
        sh_sc_w, btts_cnt, n_recent = 0.0, 0, 0
        streak_unbeaten = 0
        streak_active = True

        for m in reversed(hist):
            days_ago = max(0.0, (current_date - m['date']).total_seconds() / 86400.0)
            w = math.exp(-self.decay_lambda * days_ago)
            w_sum += w
            sc_w += m['scored'] * w
            con_w += m['conceded'] * w
            diffs.append(m['scored'] - m['conceded'])
            points.append(m['points'])

            if m['sh_scored'] is not None:
                sh_sc_w += m['sh_scored'] * w

            if n_recent < 10:
                if m['scored'] > 0 and m['conceded'] > 0:
                    btts_cnt += 1
                n_recent += 1

            if streak_active:
                if m['points'] >= 1:
                    streak_unbeaten += 1
                else:
                    streak_active = False

        if w_sum <= 0:
            att, defn = 1.0, 1.0
        else:
            att = max(0.4, min(2.5, (sc_w / w_sum) / 1.37))
            defn = max(0.4, min(2.5, (con_w / w_sum) / 1.37))

        l5_diff = float(np.mean(diffs[-5:])) if len(diffs) >= 1 else 0.0
        ppg_l3 = float(np.mean(points[-3:])) if len(points) >= 1 else 1.35
        ppg_l8 = float(np.mean(points[-8:])) if len(points) >= 1 else 1.35
        mom_vel = ppg_l3 - ppg_l8

        tot_sc = max(0.1, sc_w)
        sh_ratio = min(1.0, max(0.0, sh_sc_w / tot_sc))
        btts_rate = btts_cnt / max(1, n_recent)

        return {
            'att': att, 'def': defn, 'l5_diff': l5_diff,
            'ppg_l3': ppg_l3, 'ppg_l8': ppg_l8, 'mom_vel': mom_vel,
            'streak_unbeaten': streak_unbeaten, 'btts_rate': btts_rate, 'sh_ratio': sh_ratio
        }

    def get_h2h_stats(self, home: str, away: str):
        """Retrieves head-to-head tactical friction over previous meetings."""
        key = frozenset([home, away])
        h2h_list = self.h2h_history.get(key, [])
        if not h2h_list:
            return {'h2h_count': 0, 'h2h_goal_diff': 0.0, 'h2h_ou25_rate': 0.50, 'h2h_btts_rate': 0.50}

        recent = h2h_list[-5:]
        count = len(recent)
        diffs = []
        ou25_cnt = 0
        btts_cnt = 0

        for m in recent:
            if m['home'] == home:
                diff = m['h_goals'] - m['a_goals']
            else:
                diff = m['a_goals'] - m['h_goals']
            diffs.append(diff)
            if (m['h_goals'] + m['a_goals']) > 2.5:
                ou25_cnt += 1
            if m['h_goals'] > 0 and m['a_goals'] > 0:
                btts_cnt += 1

        return {
            'h2h_count': count,
            'h2h_goal_diff': float(np.mean(diffs)),
            'h2h_ou25_rate': ou25_cnt / count,
            'h2h_btts_rate': btts_cnt / count
        }

    def update(self, home: str, away: str, date: pd.Timestamp, h_goals: int, a_goals: int, sh_h: int = None, sh_a: int = None, home_adv: float = 60.0):
        # 1. Update Elo
        r_h = self.get_elo(home)
        r_a = self.get_elo(away)
        exp_h = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + home_adv)) / 400.0))
        exp_a = 1.0 - exp_h

        if h_goals > a_goals:
            s_h, s_a = 1.0, 0.0
            pts_h, pts_a = 3, 0
        elif h_goals == a_goals:
            s_h, s_a = 0.5, 0.5
            pts_h, pts_a = 1, 1
        else:
            s_h, s_a = 0.0, 1.0
            pts_h, pts_a = 0, 3

        goal_diff = abs(h_goals - a_goals)
        k_mult = 1.0 + (math.log(goal_diff + 1.0) / 2.0)
        k_eff = self.k_base * k_mult

        self.elo[home] = r_h + k_eff * (s_h - exp_h)
        self.elo[away] = r_a + k_eff * (s_a - exp_a)

        # 2. Update PL date
        self.last_pl_date[home] = date
        self.last_pl_date[away] = date

        # 3. Append team match history
        if home not in self.match_history:
            self.match_history[home] = []
        if away not in self.match_history:
            self.match_history[away] = []

        self.match_history[home].append({'date': date, 'scored': h_goals, 'conceded': a_goals, 'points': pts_h, 'sh_scored': sh_h})
        self.match_history[away].append({'date': date, 'scored': a_goals, 'conceded': h_goals, 'points': pts_a, 'sh_scored': sh_a})

        # 4. Append H2H history
        key = frozenset([home, away])
        if key not in self.h2h_history:
            self.h2h_history[key] = []
        self.h2h_history[key].append({'home': home, 'away': away, 'h_goals': h_goals, 'a_goals': a_goals, 'date': date})


def build_dixon_coles_matrix(lambda_h: float, lambda_a: float, rho: float = -0.075, max_goals: int = 10) -> np.ndarray:
    """Builds a Dixon-Coles adjusted bivariate Poisson score probability matrix."""
    matrix = np.zeros((max_goals + 1, max_goals + 1))
    for x in range(max_goals + 1):
        for y in range(max_goals + 1):
            matrix[x, y] = poisson.pmf(x, lambda_h) * poisson.pmf(y, lambda_a)

    # Low-score correlation adjustment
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

    p_ou25_over = float(np.sum(matrix[tot_goals > 2.5]))
    p_ou25_under = float(np.sum(matrix[tot_goals < 2.5]))
    p_ou15_over = float(np.sum(matrix[tot_goals > 1.5]))
    p_ou15_under = float(np.sum(matrix[tot_goals < 1.5]))
    p_ou35_over = float(np.sum(matrix[tot_goals > 3.5]))
    p_ou35_under = float(np.sum(matrix[tot_goals < 3.5]))

    p_btts_yes = float(np.sum(matrix[1:, 1:]))
    p_btts_no = float(1.0 - p_btts_yes)

    p_dc_1x = float(p_home + p_draw)
    p_dc_12 = float(p_home + p_away)
    p_dc_x2 = float(p_draw + p_away)

    dnb_tot = p_home + p_away
    p_dnb_1 = float(p_home / dnb_tot) if dnb_tot > 0 else 0.5
    p_dnb_2 = float(p_away / dnb_tot) if dnb_tot > 0 else 0.5

    exp_h = float(np.sum(matrix * x_idx))
    exp_a = float(np.sum(matrix * y_idx))

    return {
        'Exp_HomeGoals': exp_h,
        'Exp_AwayGoals': exp_a,
        'Exp_TotalGoals': exp_h + exp_a,
        'P_Home': p_home,
        'P_Draw': p_draw,
        'P_Away': p_away,
        'P_OU25_Over': p_ou25_over,
        'P_OU25_Under': p_ou25_under,
        'P_OU15_Over': p_ou15_over,
        'P_OU15_Under': p_ou15_under,
        'P_OU35_Over': p_ou35_over,
        'P_OU35_Under': p_ou35_under,
        'P_BTTS_Yes': p_btts_yes,
        'P_BTTS_No': p_btts_no,
        'P_DC_1X': p_dc_1x,
        'P_DC_12': p_dc_12,
        'P_DC_X2': p_dc_x2,
        'P_DNB_Home': p_dnb_1,
        'P_DNB_Away': p_dnb_2,
    }


def compute_feature_vector(tracker: PremierLeagueDomainTracker, h: str, a: str, dt: pd.Timestamp) -> dict:
    """Extracts pre-match feature vector for a single fixture."""
    elo_h = tracker.get_elo(h)
    elo_a = tracker.get_elo(a)
    elo_diff = elo_h - elo_a

    st_h = tracker.get_team_stats(h, dt)
    st_a = tracker.get_team_stats(a, dt)

    mom_vel_h = st_h['mom_vel']
    mom_vel_a = st_a['mom_vel']
    mom_diff = mom_vel_h - mom_vel_a
    l5_diff = st_h['l5_diff'] - st_a['l5_diff']
    streak_unbeaten_diff = st_h['streak_unbeaten'] - st_a['streak_unbeaten']

    rest_h = tracker.get_rest_days(h, dt)
    rest_a = tracker.get_rest_days(a, dt)
    rest_diff = rest_h - rest_a
    is_fatigued_away = 1.0 if (rest_a <= 3.5 and rest_h >= 5.5) else 0.0
    both_congested = 1.0 if (rest_h <= 3.5 and rest_a <= 3.5) else 0.0

    pair_key = frozenset([h, a])
    is_derby = 1.0 if pair_key in DERBY_PAIRS else 0.0
    derby_elo_diff = (0.70 * elo_diff) if is_derby == 1.0 else elo_diff

    h2h = tracker.get_h2h_stats(h, a)
    combined_sh_ratio = (st_h['sh_ratio'] + st_a['sh_ratio']) / 2.0
    high_tempo_match = 1.0 if (st_h['btts_rate'] >= 0.55 and st_a['btts_rate'] >= 0.55) else 0.0

    base_h = max(0.4, 1.54 * st_h['att'] * st_a['def'] * (1.0 + derby_elo_diff / 1000.0))
    base_a = max(0.4, 1.20 * st_a['att'] * st_h['def'] * (1.0 - derby_elo_diff / 1000.0))

    return {
        'elo_diff': elo_diff,
        'att_diff': st_h['att'] - st_a['att'],
        'def_diff': st_h['def'] - st_a['def'],
        'base_h': base_h,
        'base_a': base_a,
        'mom_vel_h': mom_vel_h,
        'mom_vel_a': mom_vel_a,
        'mom_diff': mom_diff,
        'l5_diff': l5_diff,
        'streak_unbeaten_diff': streak_unbeaten_diff,
        'rest_h': rest_h,
        'rest_a': rest_a,
        'rest_diff': rest_diff,
        'is_fatigued_away': is_fatigued_away,
        'both_congested': both_congested,
        'is_derby': is_derby,
        'derby_elo_diff': derby_elo_diff,
        'parity_score': 1.0 / (abs(elo_diff) + 10.0),
        'h2h_count': h2h['h2h_count'],
        'h2h_goal_diff': h2h['h2h_goal_diff'],
        'combined_sh_ratio': combined_sh_ratio,
        'high_tempo_match': high_tempo_match
    }


def train_and_simulate():
    print("=" * 85)
    print("QUANTITATIVE PREMIER LEAGUE PIPELINE: TRAINING & WALK-FORWARD BACKTEST")
    print("=" * 85)

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    train_df['Date_Clean'] = pd.to_datetime(train_df['Date_Clean'])
    test_df['Date_Clean'] = pd.to_datetime(test_df['Date_Clean'])

    train_df = train_df.sort_values(by=['Date_Clean', 'Time_Str']).reset_index(drop=True)
    test_df = test_df.sort_values(by=['Date_Clean', 'Time_Str']).reset_index(drop=True)

    print(f"Train Slate : {len(train_df):,} matches ({train_df['Date_Clean'].min().strftime('%Y-%m-%d')} to {train_df['Date_Clean'].max().strftime('%Y-%m-%d')})")
    print(f"Test Slate  : {len(test_df):,} matches ({test_df['Date_Clean'].min().strftime('%Y-%m-%d')} to {test_df['Date_Clean'].max().strftime('%Y-%m-%d')})")

    # 1. Initialize Tracker & Cup Calendar
    pl_teams = set(train_df['HomeTeam'].unique()) | set(test_df['HomeTeam'].unique())
    cup_cal = load_safeguarded_cup_calendar(pl_teams)
    tracker = PremierLeagueDomainTracker(pl_teams=pl_teams, cup_calendar=cup_cal)

    # 2. Sequential Feature Extraction across Training Slate
    print(f"\nWarming up tracker and extracting features across {len(train_df):,} training matches...")
    feat_rows = []
    for idx, row in train_df.iterrows():
        h = str(row['HomeTeam']).strip()
        a = str(row['AwayTeam']).strip()
        dt = row['Date_Clean']
        h_g = int(row['FT_HomeScore'])
        a_g = int(row['FT_AwayScore'])
        sh_h = int(row['SH_HomeScore']) if pd.notnull(row.get('SH_HomeScore')) else None
        sh_a = int(row['SH_AwayScore']) if pd.notnull(row.get('SH_AwayScore')) else None

        f_vec = compute_feature_vector(tracker, h, a, dt)
        f_vec['actual_h_goals'] = h_g
        f_vec['actual_a_goals'] = a_g
        feat_rows.append(f_vec)

        # Update tracker post-match
        tracker.update(h, a, dt, h_g, a_g, sh_h=sh_h, sh_a=sh_a)

    df_train_feats = pd.DataFrame(feat_rows)
    print(f"Extracted {len(df_train_feats):,} training feature snapshots.")

    # 3. Fit XGBoost Goal Expectancy Boosters
    feature_cols = [
        'elo_diff', 'att_diff', 'def_diff', 'base_h', 'base_a',
        'mom_vel_h', 'mom_vel_a', 'mom_diff', 'l5_diff', 'streak_unbeaten_diff',
        'rest_h', 'rest_a', 'rest_diff', 'is_fatigued_away', 'both_congested',
        'is_derby', 'derby_elo_diff', 'parity_score', 'h2h_count', 'h2h_goal_diff',
        'combined_sh_ratio', 'high_tempo_match'
    ]

    X_train = df_train_feats[feature_cols]
    y_h = df_train_feats['actual_h_goals']
    y_a = df_train_feats['actual_a_goals']

    print(f"\nTraining XGBoost non-linear goal expectancy boosters on {len(feature_cols)} domain features...")
    xgb_params = {
        'n_estimators': 100,
        'max_depth': 3,
        'learning_rate': 0.04,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'objective': 'reg:squarederror'
    }
    xgb_h = xgb.XGBRegressor(**xgb_params)
    xgb_a = xgb.XGBRegressor(**xgb_params)
    xgb_h.fit(X_train, y_h)
    xgb_a.fit(X_train, y_a)

    train_h_preds = xgb_h.predict(X_train)
    train_a_preds = xgb_a.predict(X_train)
    print(f"Training Home Goals MAE: {np.mean(np.abs(y_h - train_h_preds)):.3f}")
    print(f"Training Away Goals MAE: {np.mean(np.abs(y_a - train_a_preds)):.3f}")

    # Top Feature Importances
    fi_h = pd.Series(xgb_h.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop 5 XGBoost Features (Home Goals):")
    for f, v in fi_h.head(5).items():
        print(f"  {f:<22} : {v:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    xgb_h.save_model(str(MODELS_DIR / "xgb_home_goals.json"))
    xgb_a.save_model(str(MODELS_DIR / "xgb_away_goals.json"))
    joblib.dump(tracker, MODELS_DIR / "historical_tracker_state.joblib")
    print(f"Saved models and tracker state to {MODELS_DIR}")

    # 4. Sequential Out-of-Sample Walk-Forward Simulation across 300 matches
    print("\n" + "=" * 85)
    print(f"EXECUTING WALK-FORWARD OUT-OF-SAMPLE SIMULATION ({len(test_df)} MATCHES)")
    print("=" * 85)

    sim_records = []

    for k, row in test_df.iterrows():
        h = str(row['HomeTeam']).strip()
        a = str(row['AwayTeam']).strip()
        dt = row['Date_Clean']
        h_g = int(row['FT_HomeScore'])
        a_g = int(row['FT_AwayScore'])
        sh_h = int(row['SH_HomeScore']) if pd.notnull(row.get('SH_HomeScore')) else None
        sh_a = int(row['SH_AwayScore']) if pd.notnull(row.get('SH_AwayScore')) else None

        # Pre-match prediction (BLIND)
        f_vec = compute_feature_vector(tracker, h, a, dt)
        f_df = pd.DataFrame([f_vec])[feature_cols]

        pred_h = max(0.2, float(xgb_h.predict(f_df)[0]))
        pred_a = max(0.2, float(xgb_a.predict(f_df)[0]))

        # Dixon-Coles Bivariate Poisson
        matrix = build_dixon_coles_matrix(pred_h, pred_a, rho=-0.075)
        probs = derive_market_probabilities(matrix)

        # Ground truth
        tot_g = h_g + a_g
        act_1x2 = '1' if h_g > a_g else ('X' if h_g == a_g else '2')
        act_ou25 = 'Over' if tot_g > 2.5 else 'Under'
        act_btts = 'Yes' if (h_g > 0 and a_g > 0) else 'No'

        # Closing Odds
        odd_1 = float(row['FT_HomeOdds']) if pd.notnull(row['FT_HomeOdds']) else np.nan
        odd_x = float(row['FT_DrawOdds']) if pd.notnull(row['FT_DrawOdds']) else np.nan
        odd_2 = float(row['FT_AwayOdds']) if pd.notnull(row['FT_AwayOdds']) else np.nan
        odd_over = float(row['OU25_Over']) if pd.notnull(row.get('OU25_Over')) else np.nan
        odd_under = float(row['OU25_Under']) if pd.notnull(row.get('OU25_Under')) else np.nan
        odd_btts_y = float(row['BTTS_Yes']) if pd.notnull(row.get('BTTS_Yes')) else np.nan
        odd_btts_n = float(row['BTTS_No']) if pd.notnull(row.get('BTTS_No')) else np.nan
        odd_dc_1x = float(row['DC_FT_1X']) if pd.notnull(row.get('DC_FT_1X')) else np.nan
        odd_dc_x2 = float(row['DC_FT_X2']) if pd.notnull(row.get('DC_FT_X2')) else np.nan
        odd_dnb_1 = float(row['DNB_Home']) if pd.notnull(row.get('DNB_Home')) else np.nan
        odd_dnb_2 = float(row['DNB_Away']) if pd.notnull(row.get('DNB_Away')) else np.nan

        # Expected Value calculations
        ev_1 = (probs['P_Home'] * odd_1 - 1.0) if pd.notnull(odd_1) else -1.0
        ev_x = (probs['P_Draw'] * odd_x - 1.0) if pd.notnull(odd_x) else -1.0
        ev_2 = (probs['P_Away'] * odd_2 - 1.0) if pd.notnull(odd_2) else -1.0
        ev_over = (probs['P_OU25_Over'] * odd_over - 1.0) if pd.notnull(odd_over) else -1.0
        ev_under = (probs['P_OU25_Under'] * odd_under - 1.0) if pd.notnull(odd_under) else -1.0
        ev_btts_y = (probs['P_BTTS_Yes'] * odd_btts_y - 1.0) if pd.notnull(odd_btts_y) else -1.0
        ev_btts_n = (probs['P_BTTS_No'] * odd_btts_n - 1.0) if pd.notnull(odd_btts_n) else -1.0
        ev_dc_1x = (probs['P_DC_1X'] * odd_dc_1x - 1.0) if pd.notnull(odd_dc_1x) else -1.0
        ev_dc_x2 = (probs['P_DC_X2'] * odd_dc_x2 - 1.0) if pd.notnull(odd_dc_x2) else -1.0
        ev_dnb_1 = (probs['P_DNB_Home'] * odd_dnb_1 - 1.0) if pd.notnull(odd_dnb_1) else -1.0
        ev_dnb_2 = (probs['P_DNB_Away'] * odd_dnb_2 - 1.0) if pd.notnull(odd_dnb_2) else -1.0

        sim_records.append({
            'Match_Index': k,
            'Date': row['Date'],
            'HomeTeam': h,
            'AwayTeam': a,
            'Season': row['Season'],
            'Actual_HomeScore': h_g,
            'Actual_AwayScore': a_g,
            'Actual_1X2': act_1x2,
            'Actual_OU25': act_ou25,
            'Actual_BTTS': act_btts,
            'Pred_HomeGoals': pred_h,
            'Pred_AwayGoals': pred_a,
            'P_Home': probs['P_Home'],
            'P_Draw': probs['P_Draw'],
            'P_Away': probs['P_Away'],
            'P_OU25_Over': probs['P_OU25_Over'],
            'P_OU25_Under': probs['P_OU25_Under'],
            'P_BTTS_Yes': probs['P_BTTS_Yes'],
            'P_BTTS_No': probs['P_BTTS_No'],
            'P_DC_1X': probs['P_DC_1X'],
            'P_DC_X2': probs['P_DC_X2'],
            'P_DNB_Home': probs['P_DNB_Home'],
            'P_DNB_Away': probs['P_DNB_Away'],
            'Odd_1': odd_1, 'Odd_X': odd_x, 'Odd_2': odd_2,
            'Odd_Over': odd_over, 'Odd_Under': odd_under,
            'Odd_BTTS_Yes': odd_btts_y, 'Odd_BTTS_No': odd_btts_n,
            'Odd_DC_1X': odd_dc_1x, 'Odd_DC_X2': odd_dc_x2,
            'Odd_DNB_1': odd_dnb_1, 'Odd_DNB_2': odd_dnb_2,
            'EV_1': ev_1, 'EV_X': ev_x, 'EV_2': ev_2,
            'EV_Over': ev_over, 'EV_Under': ev_under,
            'EV_BTTS_Yes': ev_btts_y, 'EV_BTTS_No': ev_btts_n,
            'EV_DC_1X': ev_dc_1x, 'EV_DC_X2': ev_dc_x2,
            'EV_DNB_1': ev_dnb_1, 'EV_DNB_2': ev_dnb_2,
            # Context features
            'mom_diff': f_vec['mom_diff'],
            'is_derby': f_vec['is_derby'],
            'is_fatigued_away': f_vec['is_fatigued_away'],
            'both_congested': f_vec['both_congested'],
            'h2h_goal_diff': f_vec['h2h_goal_diff'],
        })

        # Post-match tracker update (strictly after prediction)
        tracker.update(h, a, dt, h_g, a_g, sh_h=sh_h, sh_a=sh_a)

    sim_df = pd.DataFrame(sim_records)
    sim_df.to_csv(DETAILED_PREDS_CSV, index=False)
    print(f"Saved detailed walk-forward logs to: {DETAILED_PREDS_CSV}")

    # 5. Tony Bloom / StarLizard ROI Multi-Threshold Analysis
    print("\n" + "=" * 85)
    print("TONY BLOOM / STARLIZARD ROI EVALUATION ON 300 OUT-OF-SAMPLE MATCHES")
    print("=" * 85)

    def evaluate_strategy(ev_threshold: float, markets: List[str] = None):
        if markets is None:
            markets = ['1X2', 'OU25', 'BTTS', 'DC', 'DNB']

        bets = []
        for _, r in sim_df.iterrows():
            # 1X2
            if '1X2' in markets:
                if r['EV_1'] >= ev_threshold:
                    pnl = (r['Odd_1'] - 1.0) if r['Actual_1X2'] == '1' else -1.0
                    bets.append({'Market': '1X2', 'Selection': 'Home', 'Odd': r['Odd_1'], 'EV': r['EV_1'], 'PnL': pnl})
                if r['EV_X'] >= ev_threshold:
                    pnl = (r['Odd_X'] - 1.0) if r['Actual_1X2'] == 'X' else -1.0
                    bets.append({'Market': '1X2', 'Selection': 'Draw', 'Odd': r['Odd_X'], 'EV': r['EV_X'], 'PnL': pnl})
                if r['EV_2'] >= ev_threshold:
                    pnl = (r['Odd_2'] - 1.0) if r['Actual_1X2'] == '2' else -1.0
                    bets.append({'Market': '1X2', 'Selection': 'Away', 'Odd': r['Odd_2'], 'EV': r['EV_2'], 'PnL': pnl})

            # Over / Under 2.5
            if 'OU25' in markets:
                if r['EV_Over'] >= ev_threshold:
                    pnl = (r['Odd_Over'] - 1.0) if r['Actual_OU25'] == 'Over' else -1.0
                    bets.append({'Market': 'OU25', 'Selection': 'Over', 'Odd': r['Odd_Over'], 'EV': r['EV_Over'], 'PnL': pnl})
                if r['EV_Under'] >= ev_threshold:
                    pnl = (r['Odd_Under'] - 1.0) if r['Actual_OU25'] == 'Under' else -1.0
                    bets.append({'Market': 'OU25', 'Selection': 'Under', 'Odd': r['Odd_Under'], 'EV': r['EV_Under'], 'PnL': pnl})

            # BTTS
            if 'BTTS' in markets:
                if r['EV_BTTS_Yes'] >= ev_threshold:
                    pnl = (r['Odd_BTTS_Yes'] - 1.0) if r['Actual_BTTS'] == 'Yes' else -1.0
                    bets.append({'Market': 'BTTS', 'Selection': 'Yes', 'Odd': r['Odd_BTTS_Yes'], 'EV': r['EV_BTTS_Yes'], 'PnL': pnl})
                if r['EV_BTTS_No'] >= ev_threshold:
                    pnl = (r['Odd_BTTS_No'] - 1.0) if r['Actual_BTTS'] == 'No' else -1.0
                    bets.append({'Market': 'BTTS', 'Selection': 'No', 'Odd': r['Odd_BTTS_No'], 'EV': r['EV_BTTS_No'], 'PnL': pnl})

            # Double Chance
            if 'DC' in markets:
                if r['EV_DC_1X'] >= ev_threshold:
                    pnl = (r['Odd_DC_1X'] - 1.0) if r['Actual_1X2'] in ['1', 'X'] else -1.0
                    bets.append({'Market': 'DC', 'Selection': '1X', 'Odd': r['Odd_DC_1X'], 'EV': r['EV_DC_1X'], 'PnL': pnl})
                if r['EV_DC_X2'] >= ev_threshold:
                    pnl = (r['Odd_DC_X2'] - 1.0) if r['Actual_1X2'] in ['X', '2'] else -1.0
                    bets.append({'Market': 'DC', 'Selection': 'X2', 'Odd': r['Odd_DC_X2'], 'EV': r['EV_DC_X2'], 'PnL': pnl})

            # DNB
            if 'DNB' in markets:
                if r['EV_DNB_1'] >= ev_threshold:
                    pnl = (r['Odd_DNB_1'] - 1.0) if r['Actual_1X2'] == '1' else (0.0 if r['Actual_1X2'] == 'X' else -1.0)
                    bets.append({'Market': 'DNB', 'Selection': 'Home', 'Odd': r['Odd_DNB_1'], 'EV': r['EV_DNB_1'], 'PnL': pnl})
                if r['EV_DNB_2'] >= ev_threshold:
                    pnl = (r['Odd_DNB_2'] - 1.0) if r['Actual_1X2'] == '2' else (0.0 if r['Actual_1X2'] == 'X' else -1.0)
                    bets.append({'Market': 'DNB', 'Selection': 'Away', 'Odd': r['Odd_DNB_2'], 'EV': r['EV_DNB_2'], 'PnL': pnl})

        if not bets:
            return {'Threshold': f"{ev_threshold*100:.1f}%", 'Bets': 0, 'WinRate': 0.0, 'Staked': 0.0, 'PnL': 0.0, 'ROI': 0.0, 'MaxDD': 0.0}

        b_df = pd.DataFrame(bets)
        staked = float(len(b_df))
        pnl_tot = float(b_df['PnL'].sum())
        win_rate = float((b_df['PnL'] > 0).mean() * 100)
        roi = float((pnl_tot / staked) * 100)

        # Max Drawdown
        cum_pnl = b_df['PnL'].cumsum()
        peak = cum_pnl.cummax()
        drawdown = peak - cum_pnl
        max_dd = float(drawdown.max())

        return {
            'Threshold': f"{ev_threshold*100:.1f}%",
            'Bets': int(staked),
            'WinRate': round(win_rate, 1),
            'Staked': round(staked, 1),
            'PnL': round(pnl_tot, 2),
            'ROI': round(roi, 2),
            'MaxDD': round(max_dd, 2)
        }

    # Evaluate across thresholds
    print("1. OVERALL PORTFOLIO PERFORMANCE BY MINIMUM EDGE THRESHOLD:")
    thresholds = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15]
    summary_rows = [evaluate_strategy(t) for t in thresholds]
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    # Evaluate by Market at optimal threshold (e.g., EV >= 8% or 10%)
    print("\n2. PERFORMANCE BREAKDOWN BY MARKET (AT EV >= 8.0%):")
    market_rows = []
    for m in ['1X2', 'OU25', 'BTTS', 'DC', 'DNB']:
        res = evaluate_strategy(0.08, markets=[m])
        res['Market'] = m
        market_rows.append(res)
    m_df = pd.DataFrame(market_rows)[['Market', 'Bets', 'WinRate', 'PnL', 'ROI', 'MaxDD']]
    print(m_df.to_string(index=False))


if __name__ == '__main__':
    train_and_simulate()
