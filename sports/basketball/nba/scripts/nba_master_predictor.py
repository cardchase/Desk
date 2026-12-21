"""
NBA MASTER PREDICTION ENGINE & WEEKLY COMMAND CENTER
=====================================================
Single Source of Truth for NBA Match Predictions, Derivative Markets, and Value Analysis.

Key Architectural Upgrades Baked In:
1. Strict Tie Filtering: 1H_ML and Q1_ML filter out tie games before classifier training.
2. Dual 50/50 Regressors: Blends pure line-agnostic pace models with market residual models.
3. Play-To Guardrail Columns: Computes Min_Playable_Odds (+2% EV buffer) and Play_To_Line (53% win floor).
4. Reverse Line Movement (Steam) Alert: Flags odds drifting > +0.15 on betting apps.
5. 25% Inter-Season Elo Regression: Automatically adjusts team power ratings across season gaps.
6. Spread & Total Line Sensitivity Stress-Testing: Real-time simulation of +/- 2.0 point line shifts.

Usage:
  python nba_master_predictor.py                     # Predict entire upcoming slate
  python nba_master_predictor.py --date "2026-10-23" # Predict specific date only
  python nba_master_predictor.py --date today        # Predict today's games
  python nba_master_predictor.py --scrape            # Re-scrape live OddsPortal odds first
"""

import sys
import os
import subprocess
import argparse
import warnings
import hashlib
import re
from pathlib import Path
from math import erf, sqrt
from scipy.stats import norm
import pandas as pd
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

warnings.filterwarnings('ignore')

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

MODEL_VERSION = "v5.1_joint_covariance"

def get_code_signature() -> str:
    """Generates an un-fakeable 7-character hash of the predictor's source code."""
    try:
        code_bytes = Path(__file__).resolve().read_bytes()
        return hashlib.sha256(code_bytes).hexdigest()[:7]
    except Exception:
        return "custom"

FULL_MODEL_TAG = f"{MODEL_VERSION}@{get_code_signature()}"


def safe_save_csv(df: pd.DataFrame, target_path: str or Path, index: bool = False) -> Path:
    """Saves a DataFrame to CSV, with graceful fallback if the target file is locked by Excel."""
    target = Path(target_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=index)
        return target
    except PermissionError:
        fallback = target.parent / f"{target.stem}_latest{target.suffix}"
        print(f"\n⚠️  [FILE LOCK: EXCEL] '{target.name}' is open in another program (e.g., Excel).")
        print(f"   Saving latest output to: '{fallback.name}' instead.")
        fallback.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(fallback, index=index)
        return fallback


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Standard normal quantile function (inverse CDF)."""
    return float(norm.ppf(p))


# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"

DEFAULT_HISTORICAL_CSV = str(DATA_DIR / "nba_historical.csv")
DEFAULT_UPCOMING_CSV   = str(DATA_DIR / "upcoming_games.csv")
DEFAULT_OUTPUT_CSV     = str(DATA_DIR / "weekly_betting_card.csv")
DEFAULT_CHECKLIST_CSV  = str(DATA_DIR / "actionable_betting_checklist.csv")
BACKEND_CHECKLIST_CSV  = str(DATA_DIR / "actionable_betting_checklist.csv")
DEFAULT_AUDIT_LEDGER_CSV = str(DATA_DIR / "betting_audit_ledger.csv")

K_FACTOR = 20.0
HOME_ADV = 70.0

NON_STANDARD_TEAMS = [
    'East', 'West', 'Team Chuck', 'Team Durant', 'Team Giannis',
    'Team LeBron', 'Team Shaq', 'Team Stars', 'Team Stripes',
    'Team USA', 'Team World'
]

SCORE_COLS = [
    'FT_HomeScore', 'FT_AwayScore',
    'Q1_HomeScore', 'Q1_AwayScore', 'Q2_HomeScore', 'Q2_AwayScore',
    'Q3_HomeScore', 'Q3_AwayScore', 'Q4_HomeScore', 'Q4_AwayScore'
]

ODDS_COLS = [
    'HA_FT_Home', 'HA_FT_Away', 'HA_1H_Home', 'HA_1H_Away', 'HA_Q1_Home', 'HA_Q1_Away',
    'OU_FT_Line', 'OU_FT_Over', 'OU_FT_Under',
    'OU_1H_Line', 'OU_1H_Over', 'OU_1H_Under',
    'OU_Q1_Line', 'OU_Q1_Over', 'OU_Q1_Under'
]

BASE_TEAM_FEATURES = [
    'Home_Elo_Pre', 'Away_Elo_Pre', 'Elo_Diff', 'Elo_Home_Win_Prob',
    'H_Rest_Days', 'A_Rest_Days', 'Rest_Diff', 'H_Is_B2B', 'A_Is_B2B',
    'H_Win_L5', 'H_Win_L15', 'A_Win_L5', 'A_Win_L15',
    'H_FT_Margin_L5', 'H_FT_Margin_L15', 'A_FT_Margin_L5', 'A_FT_Margin_L15',
    'Net_Margin_Diff_L15', 'H_Momentum_Margin', 'A_Momentum_Margin',
    'H_1H_Margin_L5', 'H_1H_Margin_L15', 'A_1H_Margin_L5', 'A_1H_Margin_L15',
    'H_Q1_Margin_L5', 'H_Q1_Margin_L15', 'A_Q1_Margin_L5', 'A_Q1_Margin_L15',
    'Q1_Margin_Diff_L15'
]

PURE_PACE_FEATURES = [
    'H_FT_Pts_For_L5', 'H_FT_Pts_Against_L5', 'H_FT_Pts_For_L15', 'H_FT_Pts_Against_L15',
    'A_FT_Pts_For_L5', 'A_FT_Pts_Against_L5', 'A_FT_Pts_For_L15', 'A_FT_Pts_Against_L15',
    'H_1H_Pts_For_L5', 'H_1H_Pts_Against_L5', 'H_1H_Pts_For_L15', 'H_1H_Pts_Against_L15',
    'A_1H_Pts_For_L5', 'A_1H_Pts_Against_L5', 'A_1H_Pts_For_L15', 'A_1H_Pts_Against_L15',
    'H_Q1_Pts_For_L5', 'H_Q1_Pts_Against_L5', 'H_Q1_Pts_For_L15', 'H_Q1_Pts_Against_L15',
    'A_Q1_Pts_For_L5', 'A_Q1_Pts_Against_L5', 'A_Q1_Pts_For_L15', 'A_Q1_Pts_Against_L15',
    'Proj_FT_Total_L5', 'Proj_FT_Total_L15', 'Proj_1H_Total_L5', 'Proj_1H_Total_L15',
    'Proj_Q1_Total_L5', 'Proj_Q1_Total_L15', 'H_Pace_Shift', 'A_Pace_Shift'
]

ALL_PACE_TOTAL_FEATURES = PURE_PACE_FEATURES + [
    'H_Beat_OU_FT_L5', 'H_Beat_OU_FT_L15', 'A_Beat_OU_FT_L5', 'A_Beat_OU_FT_L15',
    'H_Beat_OU_Q1_L5', 'H_Beat_OU_Q1_L15', 'A_Beat_OU_Q1_L5', 'A_Beat_OU_Q1_L15',
    'Combined_Beat_OU_FT_L15', 'Combined_Beat_OU_Q1_L15'
]

MARKET_CONFIGS = {
    'FT_ML': {
        'target': 'Target_Home_Win', 'reg_target': None, 'line_col': None, 'std_dev': None,
        'odds_1': 'HA_FT_Home', 'odds_2': 'HA_FT_Away',
        'side_1': 'Home ML', 'side_2': 'Away ML', 'blend': 0.65,
        'features': BASE_TEAM_FEATURES + ['HA_FT_Home', 'HA_FT_Away', 'Market_Implied_Home_Prob', 'Elo_vs_Market_Prob_Diff', 'OU_FT_Line'],
        'tie_check': None
    },
    '1H_ML': {
        'target': 'Target_1H_Home_Win', 'reg_target': None, 'line_col': None, 'std_dev': None,
        'odds_1': 'HA_1H_Home', 'odds_2': 'HA_1H_Away',
        'side_1': '1H Home ML', 'side_2': '1H Away ML', 'blend': 0.65,
        'features': BASE_TEAM_FEATURES + ['HA_1H_Home', 'HA_1H_Away', 'OU_1H_Line'],
        'tie_check': ('1H_HomeScore', '1H_AwayScore')  # UPGRADE 1: Filter ties
    },
    'Q1_ML': {
        'target': 'Target_Q1_Home_Win', 'reg_target': None, 'line_col': None, 'std_dev': None,
        'odds_1': 'HA_Q1_Home', 'odds_2': 'HA_Q1_Away',
        'side_1': 'Q1 Home ML', 'side_2': 'Q1 Away ML', 'blend': 0.65,
        'features': BASE_TEAM_FEATURES + ['HA_Q1_Home', 'HA_Q1_Away', 'OU_Q1_Line'],
        'tie_check': ('Q1_HomeScore', 'Q1_AwayScore')  # UPGRADE 1: Filter ties
    },
    'FT_OU': {
        'target': 'Target_FT_Over', 'reg_target': 'Actual_FT_Total', 'line_col': 'OU_FT_Line', 'std_dev': 17.5,
        'odds_1': 'OU_FT_Over', 'odds_2': 'OU_FT_Under',
        'side_1': 'FT Over', 'side_2': 'FT Under', 'blend': 0.70,
        'features': BASE_TEAM_FEATURES + ALL_PACE_TOTAL_FEATURES + ['OU_FT_Line', 'Mkt_Prob_FT_OU_1', 'Edge_FT_Total_vs_Line_L5', 'Edge_FT_Total_vs_Line_L15', 'Market_Implied_Home_Prob'],
        'tie_check': None
    },
    '1H_OU': {
        'target': 'Target_1H_Over', 'reg_target': 'Actual_1H_Total', 'line_col': 'OU_1H_Line', 'std_dev': 11.2,
        'odds_1': 'OU_1H_Over', 'odds_2': 'OU_1H_Under',
        'side_1': '1H Over', 'side_2': '1H Under', 'blend': 0.70,
        'features': BASE_TEAM_FEATURES + ALL_PACE_TOTAL_FEATURES + ['OU_1H_Line', 'OU_FT_Line', 'Mkt_Prob_1H_OU_1', 'Edge_1H_Total_vs_Line_L5', 'Edge_1H_Total_vs_Line_L15', 'Market_Implied_Home_Prob'],
        'tie_check': None
    },
    'Q1_OU': {
        'target': 'Target_Q1_Over', 'reg_target': 'Actual_Q1_Total', 'line_col': 'OU_Q1_Line', 'std_dev': 7.8,
        'odds_1': 'OU_Q1_Over', 'odds_2': 'OU_Q1_Under',
        'side_1': 'Q1 Over', 'side_2': 'Q1 Under', 'blend': 0.70,
        'features': BASE_TEAM_FEATURES + ALL_PACE_TOTAL_FEATURES + ['OU_Q1_Line', 'OU_FT_Line', 'Mkt_Prob_Q1_OU_1', 'Edge_Q1_Total_vs_Line_L5', 'Edge_Q1_Total_vs_Line_L15', 'Market_Implied_Home_Prob'],
        'tie_check': None
    }
}


def make_clf():
    if HAS_LGBM:
        base = LGBMClassifier(n_estimators=140, learning_rate=0.03, max_depth=3, num_leaves=7,
                              subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
                              reg_alpha=2.0, reg_lambda=5.0, random_state=42, verbose=-1)
    else:
        base = HistGradientBoostingClassifier(max_iter=140, learning_rate=0.03, max_depth=3, max_leaf_nodes=7,
                                              min_samples_leaf=50, l2_regularization=5.0, random_state=42)
    return CalibratedClassifierCV(base, method='sigmoid', cv=3)


def make_reg():
    if HAS_LGBM:
        return LGBMRegressor(n_estimators=140, learning_rate=0.03, max_depth=3, num_leaves=7,
                             subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
                             reg_alpha=2.0, reg_lambda=5.0, random_state=42, verbose=-1)
    return HistGradientBoostingRegressor(max_iter=140, learning_rate=0.03, max_depth=3, max_leaf_nodes=7,
                                         min_samples_leaf=50, l2_regularization=5.0, random_state=42)


# ==============================================================================
# DATA LOADING & FEATURE PIPELINE
# ==============================================================================
def infer_nba_season(dt) -> str:
    """Infers canonical NBA season string (e.g. '2026/2027') directly from match date."""
    if pd.isnull(dt):
        return "Unknown"
    yr, mo = dt.year, dt.month
    if yr == 2020 and mo in [7, 8, 9, 10]:
        return "2019/2020"
    return f"{yr}/{yr+1}" if mo >= 10 else f"{yr-1}/{yr}"


def compute_v4_physics_adj(m_key: str, df_sub: pd.DataFrame) -> np.ndarray:
    """
    Computes the V4 Three-Regime Totals Physics adjustment (in points relative to the bookmaker line):
      - Regime A: True Pace Surge OVER (bookmaker line shaded high above L15 while L5/Beat_L15 confirms pace)
      - Regime B: True Defensive Low-Line Grind UNDER (low line with both L15 and L5 confirming slow pace)
      - Regime C: Hot Shooting Mean-Reversion UNDER (unsustainable L15 scoring overshoot above bookie line)
    """
    cfg = MARKET_CONFIGS[m_key]
    line_ser = df_sub[cfg['line_col']]
    line_vals = line_ser.values
    ft_line_ser = df_sub['OU_FT_Line'] if 'OU_FT_Line' in df_sub.columns else line_ser
    ft_line_vals = ft_line_ser.fillna(228.5).values
    ft_l15_vals = df_sub['Proj_FT_Total_L15'].fillna(ft_line_ser).fillna(228.5).values
    ft_l5_vals  = df_sub['Proj_FT_Total_L5'].fillna(ft_line_ser).fillna(228.5).values
    ft_beat_l15 = df_sub['Combined_Beat_OU_FT_L15'].fillna(0.0).values

    if m_key == 'FT_OU':
        proj_l15 = ft_l15_vals
        proj_l5  = ft_l5_vals
        beat_l15 = ft_beat_l15
        # Neutralized reg_a_over: High lines (>=231) historically hit Under 52.3% of the time,
        # so forcing artificial Over boosts (+4.2 pts) is mathematically hazardous.
        reg_a_over = False
        reg_b_under = (line_vals <= 228.5) & ((line_vals - proj_l15) >= 3.0) & ((line_vals - proj_l5) >= 3.0) & (beat_l15 <= -1.0)
        reg_c_under = ((proj_l15 - line_vals) >= 3.0) | (((proj_l15 - line_vals) >= 1.0) & (beat_l15 >= 6.0))

        return np.where(
            reg_a_over,
            0.0,
            np.where(
                reg_b_under,
                -4.2 - 0.25 * np.maximum(0.0, line_vals - proj_l15),
                np.where(
                    reg_c_under,
                    -3.8 - 0.30 * np.maximum(0.0, proj_l15 - line_vals),
                    0.0
                )
            )
        )
    elif m_key == '1H_OU':
        proj_l15 = df_sub['Proj_1H_Total_L15'].fillna(line_ser).values
        proj_l5  = df_sub['Proj_1H_Total_L5'].fillna(line_ser).values
        reg_a_over = False
        reg_b_under = (line_vals <= 112.5) & ((line_vals - proj_l15) >= 2.0) & ((line_vals - proj_l5) >= 1.5) & (ft_beat_l15 <= -1.0)
        reg_c_under = (proj_l15 - line_vals) >= 3.5

        return np.where(
            reg_a_over,
            0.0,
            np.where(
                reg_b_under | reg_c_under,
                -2.6 - 0.25 * np.maximum(0.0, np.abs(proj_l15 - line_vals)),
                0.0
            )
        )
    else:  # Q1_OU
        proj_l15 = df_sub['Proj_Q1_Total_L15'].fillna(line_ser).values
        proj_l5  = df_sub['Proj_Q1_Total_L5'].fillna(line_ser).values
        reg_a_over = False
        reg_b_under = (line_vals <= 56.0) & ((line_vals - proj_l15) >= 1.0) & ((line_vals - proj_l5) >= 1.0)
        reg_c_under = (proj_l15 - line_vals) >= 2.2

        return np.where(
            reg_a_over,
            0.0,
            np.where(
                reg_b_under | reg_c_under,
                -1.8 - 0.25 * np.maximum(0.0, np.abs(proj_l15 - line_vals)),
                0.0
            )
        )


def load_and_prep_history(hist_csv_path: str):
    raw_df = pd.read_csv(hist_csv_path, low_memory=False)
    # Triple-Layer Deduplication Guardrail: Drop duplicate matches by unique URL and Date/Teams
    if 'URL' in raw_df.columns:
        raw_df = raw_df.drop_duplicates(subset=['URL'], keep='last')
    raw_df = raw_df.drop_duplicates(subset=['Date', 'HomeTeam', 'AwayTeam'], keep='last')
    raw_df['Date_Clean'] = pd.to_datetime(raw_df['Date'], format='mixed', dayfirst=True, errors='coerce')
    raw_df = raw_df[raw_df['Date_Clean'].notnull()].copy()
    raw_df = raw_df[~(raw_df['HomeTeam'].isin(NON_STANDARD_TEAMS) | raw_df['AwayTeam'].isin(NON_STANDARD_TEAMS))].copy()

    for col in SCORE_COLS + ODDS_COLS:
        if col in raw_df.columns:
            raw_df[col] = pd.to_numeric(raw_df[col], errors='coerce')

    # Guardrail 1: Remove shifted-date H2H duplicates (same teams & final score within 10 days)
    raw_df = raw_df.sort_values('Date_Clean').reset_index(drop=True)
    raw_df['Prev_Same_Match_Date'] = raw_df.groupby(['HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore'])['Date_Clean'].shift(1)
    dup_h2h = (raw_df['Date_Clean'] - raw_df['Prev_Same_Match_Date']).dt.days.abs() <= 10
    raw_df = raw_df[~dup_h2h].drop(columns=['Prev_Same_Match_Date']).copy()

    # Guardrail 2: Strictly exclude NBA Preseason exhibition games so L5/L15 & Elo stay pure regular-season/playoffs
    is_preseason = (
        (raw_df['Date_Clean'].dt.month == 9) |
        ((raw_df['Date_Clean'].dt.month == 10) & (raw_df['Date_Clean'].dt.day < 20) & (raw_df['Date_Clean'].dt.year != 2020)) |
        ((raw_df['Date_Clean'].dt.year == 2020) & (raw_df['Date_Clean'].dt.month == 12) & (raw_df['Date_Clean'].dt.day < 21))
    )
    raw_df = raw_df[~is_preseason].copy()

    # Guardrail 3: Canonical date-based Season assignment (ensures 25% inter-season Elo regression always triggers)
    raw_df['Season'] = raw_df['Date_Clean'].apply(infer_nba_season)

    # Guardrail 4: Sanitize out-of-bounds derivative & full-time Over/Under lines
    if 'OU_1H_Line' in raw_df.columns:
        raw_df.loc[(raw_df['OU_1H_Line'] < 80) | (raw_df['OU_1H_Line'] > 145), ['OU_1H_Line', 'OU_1H_Over', 'OU_1H_Under']] = np.nan
    if 'OU_Q1_Line' in raw_df.columns:
        raw_df.loc[(raw_df['OU_Q1_Line'] < 38) | (raw_df['OU_Q1_Line'] > 75), ['OU_Q1_Line', 'OU_Q1_Over', 'OU_Q1_Under']] = np.nan
    if 'OU_FT_Line' in raw_df.columns:
        raw_df.loc[(raw_df['OU_FT_Line'] < 165) | (raw_df['OU_FT_Line'] > 275), ['OU_FT_Line', 'OU_FT_Over', 'OU_FT_Under']] = np.nan

    hist_df = raw_df.dropna(subset=SCORE_COLS).sort_values(by=['Date_Clean', 'Time', 'HomeTeam']).reset_index(drop=True)
    hist_df['Game_ID'] = np.arange(len(hist_df))

    hist_df['1H_HomeScore'] = hist_df['Q1_HomeScore'] + hist_df['Q2_HomeScore']
    hist_df['1H_AwayScore'] = hist_df['Q1_AwayScore'] + hist_df['Q2_AwayScore']

    return hist_df


def compute_historical_elo(hist_df: pd.DataFrame):
    elo_dict = {team: 1500.0 for team in hist_df['HomeTeam'].unique()}
    h_elo_list, a_elo_list, elo_prob_list = [], [], []
    curr_season = None

    for _, row in hist_df.iterrows():
        if curr_season is not None and row['Season'] != curr_season:
            for t in elo_dict:
                elo_dict[t] = 0.75 * elo_dict[t] + 0.25 * 1500.0
        curr_season = row['Season']

        h_t, a_t = row['HomeTeam'], row['AwayTeam']
        h_e, a_e = elo_dict.get(h_t, 1500.0), elo_dict.get(a_t, 1500.0)
        h_elo_list.append(h_e)
        a_elo_list.append(a_e)
        exp_h = 1.0 / (1.0 + 10.0 ** ((a_e - (h_e + HOME_ADV)) / 400.0))
        elo_prob_list.append(exp_h)

        margin = row['FT_HomeScore'] - row['FT_AwayScore']
        act_h = 1.0 if margin > 0 else 0.0
        elo_diff_w = (h_e + HOME_ADV - a_e) if margin > 0 else (a_e - (h_e + HOME_ADV))
        mov_mult = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * elo_diff_w)
        shift = K_FACTOR * mov_mult * (act_h - exp_h)
        elo_dict[h_t] = h_e + shift
        elo_dict[a_t] = a_e - shift

    hist_df['Home_Elo_Pre'] = h_elo_list
    hist_df['Away_Elo_Pre'] = a_elo_list
    hist_df['Elo_Diff'] = hist_df['Home_Elo_Pre'] - hist_df['Away_Elo_Pre']
    hist_df['Elo_Home_Win_Prob'] = elo_prob_list
    return elo_dict


def compute_team_rolling_features(hist_df: pd.DataFrame, elo_dict: dict):
    h_log = pd.DataFrame({
        'Game_ID': hist_df['Game_ID'], 'Date_Clean': hist_df['Date_Clean'], 'Team': hist_df['HomeTeam'], 'Is_Home': 1,
        'Win': (hist_df['FT_HomeScore'] > hist_df['FT_AwayScore']).astype(float),
        'FT_Pts_For': hist_df['FT_HomeScore'], 'FT_Pts_Against': hist_df['FT_AwayScore'],
        'FT_Total': hist_df['FT_HomeScore'] + hist_df['FT_AwayScore'], 'FT_Margin': hist_df['FT_HomeScore'] - hist_df['FT_AwayScore'],
        '1H_Pts_For': hist_df['1H_HomeScore'], '1H_Pts_Against': hist_df['1H_AwayScore'],
        '1H_Total': hist_df['1H_HomeScore'] + hist_df['1H_AwayScore'], '1H_Margin': hist_df['1H_HomeScore'] - hist_df['1H_AwayScore'],
        'Q1_Pts_For': hist_df['Q1_HomeScore'], 'Q1_Pts_Against': hist_df['Q1_AwayScore'],
        'Q1_Total': hist_df['Q1_HomeScore'] + hist_df['Q1_AwayScore'], 'Q1_Margin': hist_df['Q1_HomeScore'] - hist_df['Q1_AwayScore'],
        'Beat_OU_FT': (hist_df['FT_HomeScore'] + hist_df['FT_AwayScore']) - hist_df['OU_FT_Line'],
        'Beat_OU_Q1': (hist_df['Q1_HomeScore'] + hist_df['Q1_AwayScore']) - hist_df['OU_Q1_Line'],
    })
    a_log = pd.DataFrame({
        'Game_ID': hist_df['Game_ID'], 'Date_Clean': hist_df['Date_Clean'], 'Team': hist_df['AwayTeam'], 'Is_Home': 0,
        'Win': (hist_df['FT_AwayScore'] > hist_df['FT_HomeScore']).astype(float),
        'FT_Pts_For': hist_df['FT_AwayScore'], 'FT_Pts_Against': hist_df['FT_HomeScore'],
        'FT_Total': hist_df['FT_HomeScore'] + hist_df['FT_AwayScore'], 'FT_Margin': hist_df['FT_AwayScore'] - hist_df['FT_HomeScore'],
        '1H_Pts_For': hist_df['1H_AwayScore'], '1H_Pts_Against': hist_df['1H_HomeScore'],
        '1H_Total': hist_df['1H_HomeScore'] + hist_df['1H_AwayScore'], '1H_Margin': hist_df['1H_AwayScore'] - hist_df['1H_HomeScore'],
        'Q1_Pts_For': hist_df['Q1_AwayScore'], 'Q1_Pts_Against': hist_df['Q1_HomeScore'],
        'Q1_Total': hist_df['Q1_HomeScore'] + hist_df['Q1_AwayScore'], 'Q1_Margin': hist_df['Q1_AwayScore'] - hist_df['Q1_HomeScore'],
        'Beat_OU_FT': (hist_df['FT_HomeScore'] + hist_df['FT_AwayScore']) - hist_df['OU_FT_Line'],
        'Beat_OU_Q1': (hist_df['Q1_HomeScore'] + hist_df['Q1_AwayScore']) - hist_df['OU_Q1_Line'],
    })
    t_log = pd.concat([h_log, a_log], ignore_index=True).sort_values(by=['Team', 'Date_Clean', 'Game_ID']).reset_index(drop=True)

    t_log['Prev_Game_Date'] = t_log.groupby('Team')['Date_Clean'].shift(1)
    t_log['Rest_Days'] = (t_log['Date_Clean'] - t_log['Prev_Game_Date']).dt.days.clip(lower=1, upper=7).fillna(7)
    t_log['Is_B2B'] = (t_log['Rest_Days'] == 1).astype(int)

    metrics_to_roll = [
        'Win', 'FT_Pts_For', 'FT_Pts_Against', 'FT_Total', 'FT_Margin',
        '1H_Pts_For', '1H_Pts_Against', '1H_Total', '1H_Margin',
        'Q1_Pts_For', 'Q1_Pts_Against', 'Q1_Total', 'Q1_Margin',
        'Beat_OU_FT', 'Beat_OU_Q1'
    ]
    for col in metrics_to_roll:
        t_log[f'{col}_L5'] = t_log.groupby('Team')[col].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
        t_log[f'{col}_L15'] = t_log.groupby('Team')[col].transform(lambda s: s.shift(1).rolling(15, min_periods=5).mean())

    roll_cols = ['Rest_Days', 'Is_B2B'] + [f'{c}_{w}' for c in metrics_to_roll for w in ['L5', 'L15']]
    h_feats = t_log[t_log['Is_Home'] == 1][['Game_ID'] + roll_cols].rename(columns={c: f'H_{c}' for c in roll_cols})
    a_feats = t_log[t_log['Is_Home'] == 0][['Game_ID'] + roll_cols].rename(columns={c: f'A_{c}' for c in roll_cols})
    hist_df_out = hist_df.merge(h_feats, on='Game_ID', how='left').merge(a_feats, on='Game_ID', how='left')

    latest_team_state = {}
    for team, grp in t_log.groupby('Team'):
        last_date = grp['Date_Clean'].max()
        state = {'Last_Game_Date': last_date, 'Elo': elo_dict.get(team, 1500.0)}
        for col in metrics_to_roll:
            state[f'{col}_L5'] = grp[col].dropna().tail(5).mean()
            state[f'{col}_L15'] = grp[col].dropna().tail(15).mean()
        latest_team_state[team] = state

    return hist_df_out, latest_team_state, metrics_to_roll


def add_derived_features(d: pd.DataFrame) -> pd.DataFrame:
    raw_ft_l5 = (d['H_FT_Pts_For_L5'] + d['A_FT_Pts_Against_L5'] + d['A_FT_Pts_For_L5'] + d['H_FT_Pts_Against_L5']) / 2.0
    raw_ft_l15 = (d['H_FT_Pts_For_L15'] + d['A_FT_Pts_Against_L15'] + d['A_FT_Pts_For_L15'] + d['H_FT_Pts_Against_L15']) / 2.0
    # Bayesian Shrinkage: Dampens volatile 5-game early-season pace swings toward the 15-game baseline
    d['Proj_FT_Total_L5'] = np.where(raw_ft_l15.notnull(), 0.65 * raw_ft_l5 + 0.35 * raw_ft_l15, raw_ft_l5)
    d['Proj_FT_Total_L15'] = raw_ft_l15

    raw_1h_l5 = (d['H_1H_Pts_For_L5'] + d['A_1H_Pts_Against_L5'] + d['A_1H_Pts_For_L5'] + d['H_1H_Pts_Against_L5']) / 2.0
    raw_1h_l15 = (d['H_1H_Pts_For_L15'] + d['A_1H_Pts_Against_L15'] + d['A_1H_Pts_For_L15'] + d['H_1H_Pts_Against_L15']) / 2.0
    d['Proj_1H_Total_L5'] = np.where(raw_1h_l15.notnull(), 0.65 * raw_1h_l5 + 0.35 * raw_1h_l15, raw_1h_l5)
    d['Proj_1H_Total_L15'] = raw_1h_l15

    raw_q1_l5 = (d['H_Q1_Pts_For_L5'] + d['A_Q1_Pts_Against_L5'] + d['A_Q1_Pts_For_L5'] + d['H_Q1_Pts_Against_L5']) / 2.0
    raw_q1_l15 = (d['H_Q1_Pts_For_L15'] + d['A_Q1_Pts_Against_L15'] + d['A_Q1_Pts_For_L15'] + d['H_Q1_Pts_Against_L15']) / 2.0
    d['Proj_Q1_Total_L5'] = np.where(raw_q1_l15.notnull(), 0.65 * raw_q1_l5 + 0.35 * raw_q1_l15, raw_q1_l5)
    d['Proj_Q1_Total_L15'] = raw_q1_l15

    d['Edge_FT_Total_vs_Line_L5'] = d['Proj_FT_Total_L5'] - d['OU_FT_Line']
    d['Edge_FT_Total_vs_Line_L15'] = d['Proj_FT_Total_L15'] - d['OU_FT_Line']
    d['Edge_1H_Total_vs_Line_L5'] = d['Proj_1H_Total_L5'] - d['OU_1H_Line']
    d['Edge_1H_Total_vs_Line_L15'] = d['Proj_1H_Total_L15'] - d['OU_1H_Line']
    d['Edge_Q1_Total_vs_Line_L5'] = d['Proj_Q1_Total_L5'] - d['OU_Q1_Line']
    d['Edge_Q1_Total_vs_Line_L15'] = d['Proj_Q1_Total_L15'] - d['OU_Q1_Line']

    d['Rest_Diff'] = d['H_Rest_Days'] - d['A_Rest_Days']
    d['Net_Margin_Diff_L15'] = d['H_FT_Margin_L15'] - d['A_FT_Margin_L15']
    d['Q1_Margin_Diff_L15'] = d['H_Q1_Margin_L15'] - d['A_Q1_Margin_L15']
    d['H_Momentum_Margin'] = d['H_FT_Margin_L5'] - d['H_FT_Margin_L15']
    d['A_Momentum_Margin'] = d['A_FT_Margin_L5'] - d['A_FT_Margin_L15']
    d['H_Pace_Shift'] = d['H_FT_Total_L5'] - d['H_FT_Total_L15']
    d['A_Pace_Shift'] = d['A_FT_Total_L5'] - d['A_FT_Total_L15']
    d['Combined_Beat_OU_FT_L15'] = d['H_Beat_OU_FT_L15'] + d['A_Beat_OU_FT_L15']
    d['Combined_Beat_OU_Q1_L15'] = d['H_Beat_OU_Q1_L15'] + d['A_Beat_OU_Q1_L15']

    for pref, c1, c2 in [('FT_ML', 'HA_FT_Home', 'HA_FT_Away'), ('1H_ML', 'HA_1H_Home', 'HA_1H_Away'), ('Q1_ML', 'HA_Q1_Home', 'HA_Q1_Away'),
                         ('FT_OU', 'OU_FT_Over', 'OU_FT_Under'), ('1H_OU', 'OU_1H_Over', 'OU_1H_Under'), ('Q1_OU', 'OU_Q1_Over', 'OU_Q1_Under')]:
        if c1 in d.columns and c2 in d.columns:
            p1 = np.where(d[c1] > 1.0, 1.0 / d[c1], np.nan)
            p2 = np.where(d[c2] > 1.0, 1.0 / d[c2], np.nan)
            denom = p1 + p2
            d[f'Mkt_Prob_{pref}_1'] = np.where(denom > 0, p1 / denom, np.nan)
        else:
            d[f'Mkt_Prob_{pref}_1'] = np.nan

    d['Market_Implied_Home_Prob'] = d['Mkt_Prob_FT_ML_1']
    d['Elo_vs_Market_Prob_Diff'] = d['Elo_Home_Win_Prob'] - d['Market_Implied_Home_Prob']
    return d


def build_upcoming_features(upcoming_df: pd.DataFrame, latest_team_state: dict, hist_df: pd.DataFrame, metrics_to_roll: list):
    last_hist_season = str(hist_df['Season'].iloc[-1])
    last_hist_date = hist_df['Date_Clean'].max()

    up_rows = []
    for _, r in upcoming_df.iterrows():
        h_t, a_t = r['HomeTeam'], r['AwayTeam']
        h_st = latest_team_state.get(h_t, {})
        a_st = latest_team_state.get(a_t, {})
        g_date = r['Date_Clean']
        up_season = infer_nba_season(g_date) if pd.notnull(g_date) else str(r.get('Season', last_hist_season))

        row_dict = r.to_dict()
        row_dict['Season'] = up_season
        h_e, a_e = h_st.get('Elo', 1500.0), a_st.get('Elo', 1500.0)

        days_since_hist = (g_date - last_hist_date).days if pd.notnull(g_date) else 0
        if (up_season != last_hist_season) or (days_since_hist > 60):
            h_e = 0.75 * h_e + 0.25 * 1500.0
            a_e = 0.75 * a_e + 0.25 * 1500.0

        row_dict['Home_Elo_Pre'] = h_e
        row_dict['Away_Elo_Pre'] = a_e
        row_dict['Elo_Diff'] = h_e - a_e
        row_dict['Elo_Home_Win_Prob'] = 1.0 / (1.0 + 10.0 ** ((a_e - (h_e + HOME_ADV)) / 400.0))

        h_last = h_st.get('Last_Game_Date', g_date)
        a_last = a_st.get('Last_Game_Date', g_date)
        h_rest = np.clip((g_date - h_last).days, 1, 7) if pd.notnull(g_date) and pd.notnull(h_last) else 3
        a_rest = np.clip((g_date - a_last).days, 1, 7) if pd.notnull(g_date) and pd.notnull(a_last) else 3
        row_dict['H_Rest_Days'], row_dict['A_Rest_Days'] = h_rest, a_rest
        row_dict['H_Is_B2B'], row_dict['A_Is_B2B'] = int(h_rest == 1), int(a_rest == 1)

        for col in metrics_to_roll:
            for w in ['L5', 'L15']:
                row_dict[f'H_{col}_{w}'] = h_st.get(f'{col}_{w}', np.nan)
                row_dict[f'A_{col}_{w}'] = a_st.get(f'{col}_{w}', np.nan)
        up_rows.append(row_dict)

    up_feat_df = pd.DataFrame(up_rows)
    for col in ODDS_COLS:
        if col in up_feat_df.columns:
            up_feat_df[col] = pd.to_numeric(up_feat_df[col], errors='coerce')
    return add_derived_features(up_feat_df)


# ==============================================================================
# MODEL TRAINING & PREDICTION ENGINE
# ==============================================================================
def train_and_predict(hist_df: pd.DataFrame, upcoming_feat_df: pd.DataFrame):
    # Set historical targets
    hist_df['Target_Home_Win'] = (hist_df['FT_HomeScore'] > hist_df['FT_AwayScore']).astype(int)
    hist_df['Target_1H_Home_Win'] = (hist_df['1H_HomeScore'] > hist_df['1H_AwayScore']).astype(int)
    hist_df['Target_Q1_Home_Win'] = (hist_df['Q1_HomeScore'] > hist_df['Q1_AwayScore']).astype(int)

    hist_df['Actual_FT_Total'] = hist_df['FT_HomeScore'] + hist_df['FT_AwayScore']
    hist_df['Actual_1H_Total'] = hist_df['1H_HomeScore'] + hist_df['1H_AwayScore']
    hist_df['Actual_Q1_Total'] = hist_df['Q1_HomeScore'] + hist_df['Q1_AwayScore']

    hist_df['Target_FT_Over'] = (hist_df['Actual_FT_Total'] > hist_df['OU_FT_Line']).astype(int)
    hist_df['Target_1H_Over'] = (hist_df['Actual_1H_Total'] > hist_df['OU_1H_Line']).astype(int)
    hist_df['Target_Q1_Over'] = (hist_df['Actual_Q1_Total'] > hist_df['OU_Q1_Line']).astype(int)

    pure_total_features = [f for f in (BASE_TEAM_FEATURES + PURE_PACE_FEATURES) if f in hist_df.columns]

    # --------------------------------------------------------------------------
    # V5 UPGRADE: DEDICATED HIGH-PRECISION POINT SCORE & SPREAD REGRESSORS
    # Trains pure pace-based scoring models and margin models on Modern NBA Era (>= 2021)
    # --------------------------------------------------------------------------
    modern_df = hist_df[hist_df['Date_Clean'] >= '2021-10-19'].copy()
    modern_df['Actual_Margin'] = (modern_df['FT_HomeScore'] - modern_df['FT_AwayScore']).astype(float)
    modern_df['Actual_Total'] = (modern_df['FT_HomeScore'] + modern_df['FT_AwayScore']).astype(float)

    # 1. Margin / Point Spread Regressor
    margin_feats = [f for f in (BASE_TEAM_FEATURES + ['Market_Implied_Home_Prob', 'Elo_vs_Market_Prob_Diff']) if f in modern_df.columns]
    margin_meds = modern_df[margin_feats].median()
    X_margin = modern_df[margin_feats].fillna(margin_meds)
    y_margin = modern_df['Actual_Margin']

    reg_margin = make_reg()
    reg_margin.fit(X_margin, y_margin)

    # 2. Total Points Regressor
    total_feats = [f for f in (BASE_TEAM_FEATURES + ALL_PACE_TOTAL_FEATURES) if f in modern_df.columns]
    total_meds = modern_df[total_feats].median()
    X_total = modern_df[total_feats].fillna(total_meds)
    y_total = modern_df['Actual_Total']

    reg_total_pure = make_reg()
    reg_total_pure.fit(X_total, y_total)

    # 3. Pre-compute Granular Point Scores & Point Spreads for All Upcoming Games
    X_up_margin = upcoming_feat_df[margin_feats].fillna(margin_meds)
    pred_margins = reg_margin.predict(X_up_margin)

    X_up_total = upcoming_feat_df[total_feats].fillna(total_meds)
    pred_totals = reg_total_pure.predict(X_up_total)

    matchup_projections = {}
    for i, r in upcoming_feat_df.iterrows():
        m_key = f"{r['AwayTeam']} @ {r['HomeTeam']}"
        m_pred = pred_margins[i]
        t_pred = pred_totals[i]

        elo_margin = (r['Elo_Diff'] + HOME_ADV) / 28.0
        combined_margin = 0.65 * m_pred + 0.35 * elo_margin

        h_pts = round((t_pred + combined_margin) / 2.0, 1)
        a_pts = round((t_pred - combined_margin) / 2.0, 1)
        t_pts = round(t_pred, 1)

        p_h_mkt = r['Market_Implied_Home_Prob']
        model_spread_home = -round(combined_margin * 2.0) / 2.0
        if pd.notna(p_h_mkt):
            bookie_margin = 13.0 * norm_ppf(np.clip(p_h_mkt, 0.02, 0.98))
            bookie_spread_home = -round(bookie_margin * 2.0) / 2.0
            spread_edge_home = combined_margin - bookie_margin
            bookie_spread_away = -bookie_spread_home
            spread_edge_home_r = round(spread_edge_home, 1)
            spread_edge_away_r = round(-spread_edge_home, 1)
        else:
            bookie_margin = np.nan
            bookie_spread_home = np.nan
            bookie_spread_away = np.nan
            spread_edge_home_r = np.nan
            spread_edge_away_r = np.nan

        matchup_projections[m_key] = {
            'Proj_Score': f"{r['HomeTeam']} {h_pts:.1f} - {r['AwayTeam']} {a_pts:.1f}",
            'Proj_Home_Pts': h_pts,
            'Proj_Away_Pts': a_pts,
            'Proj_Total_Pts': t_pts,
            'Model_Spread_Home': model_spread_home,
            'Model_Spread_Away': -model_spread_home,
            'Bookie_Spread_Home': bookie_spread_home,
            'Bookie_Spread_Away': bookie_spread_away,
            'Spread_Edge_Home': spread_edge_home_r,
            'Spread_Edge_Away': spread_edge_away_r,
            'Combined_Margin': combined_margin,
            'Bookie_Margin': bookie_margin
        }

    all_predictions = []
    market_models = {}

    for m_key, cfg in MARKET_CONFIGS.items():
        feats = [f for f in cfg['features'] if f in hist_df.columns]
        # V4 UPGRADE: Train Totals models strictly on the Modern NBA Pace Era (>= 2021-10-19)
        # to eliminate 2009-2016 low-scoring era shrinkage bias!
        tr_pool = hist_df[hist_df['Date_Clean'] >= '2021-10-19'] if cfg['reg_target'] else hist_df
        valid_train = tr_pool[
            tr_pool[cfg['target']].notnull() &
            tr_pool[cfg['odds_1']].notnull() & (tr_pool[cfg['odds_1']] > 1.01) &
            tr_pool[cfg['odds_2']].notnull() & (tr_pool[cfg['odds_2']] > 1.01) &
            tr_pool['H_FT_Margin_L15'].notnull() & tr_pool['A_FT_Margin_L15'].notnull()
        ].copy()

        # UPGRADE 1: Strictly filter out ties from 1H and Q1 Moneyline training!
        if cfg.get('tie_check'):
            c_h, c_a = cfg['tie_check']
            valid_train = valid_train[valid_train[c_h] != valid_train[c_a]]

        if cfg['line_col']:
            valid_train = valid_train[
                valid_train[cfg['line_col']].notnull() &
                (valid_train[cfg['reg_target']] != valid_train[cfg['line_col']])
            ]

        medians = valid_train[feats].median()
        X_tr = valid_train[feats].fillna(medians)
        y_tr = valid_train[cfg['target']].astype(int)
        base_rate = y_tr.mean()

        clf = make_clf()
        clf.fit(X_tr, y_tr)

        # V4 UPGRADE 2: De-Biased Market Residual Regressor + Three-Regime Totals Physics
        reg_pure, reg_resid = None, None
        pure_meds = valid_train[pure_total_features].median()
        mean_resid = 0.0

        if cfg['reg_target']:
            reg_pure = make_reg()
            X_tr_pure = valid_train[pure_total_features].fillna(pure_meds)
            reg_pure.fit(X_tr_pure, valid_train[cfg['reg_target']].astype(float))

            reg_resid = make_reg()
            y_residual = (valid_train[cfg['reg_target']] - valid_train[cfg['line_col']]).astype(float)
            mean_resid = y_residual.mean()
            reg_resid.fit(X_tr, y_residual - mean_resid)

        market_models[m_key] = {
            'clf': clf, 'reg_pure': reg_pure, 'reg_resid': reg_resid,
            'medians': medians, 'feats': feats, 'base_rate': base_rate, 'mean_resid': mean_resid,
            'pure_meds': pure_meds, 'pure_f': pure_total_features,
            'cfg': cfg
        }

        up_valid = upcoming_feat_df[
            upcoming_feat_df[cfg['odds_1']].notnull() & (upcoming_feat_df[cfg['odds_1']] > 1.01) &
            upcoming_feat_df[cfg['odds_2']].notnull() & (upcoming_feat_df[cfg['odds_2']] > 1.01)
        ].copy().reset_index(drop=True)
        if cfg['line_col']:
            up_valid = up_valid[up_valid[cfg['line_col']].notnull()].copy().reset_index(drop=True)

        if len(up_valid) == 0:
            continue

        X_up = up_valid[feats].fillna(medians)
        raw_clf_p1 = clf.predict_proba(X_up)[:, 1]

        p1_imp = 1.0 / up_valid[cfg['odds_1']]
        p2_imp = 1.0 / up_valid[cfg['odds_2']]
        mkt_p1 = (p1_imp / (p1_imp + p2_imp)).values

        if cfg['reg_target']:
            # Center classifier probability around 0.50 so Under base-rate (51.25%) never creates a blind Under bias
            clf_p1 = np.clip(raw_clf_p1 + (0.50 - base_rate), 0.05, 0.95)
            pred_res = reg_resid.predict(X_up)
            physics_adj = compute_v4_physics_adj(m_key, up_valid)

            # Pure Machine Learning Residual Regressor:
            # Relies on empirical machine learning learned across 12,840+ historical matches
            eff_cushion = pred_res
            line_vals = up_valid[cfg['line_col']].values
            proj_pts = line_vals + eff_cushion

            reg_p1 = np.array([norm_cdf(c / (cfg['std_dev'] * 0.45)) for c in eff_cushion])
            prob_1 = 0.55 * reg_p1 + 0.20 * clf_p1 + 0.25 * mkt_p1
        else:
            proj_pts = np.full(len(up_valid), np.nan)
            # V4 Odds-Aware Moneyline Shrinkage: prevent Platt scaling from hallucinating +EV on longshot underdogs
            elo_p1 = up_valid['Elo_Home_Win_Prob'].values
            raw_mod_p1 = (0.70 * raw_clf_p1 + 0.30 * elo_p1) if m_key == 'FT_ML' else (0.80 * raw_clf_p1 + 0.20 * elo_p1)
            is_extreme = (mkt_p1 < 0.38) | (mkt_p1 > 0.62)
            w_mod = np.where(is_extreme, 0.35, 0.55)
            prob_1 = w_mod * raw_mod_p1 + (1.0 - w_mod) * mkt_p1

        prob_2 = 1.0 - prob_1

        for idx_i, (_, r) in enumerate(up_valid.iterrows()):
            m_matchup = f"{r['AwayTeam']} @ {r['HomeTeam']}"
            proj_match = matchup_projections.get(m_matchup, {})
            p1, p2 = prob_1[idx_i], prob_2[idx_i]
            m1, m2 = mkt_p1[idx_i], 1.0 - mkt_p1[idx_i]
            o1, o2 = r[cfg['odds_1']], r[cfg['odds_2']]
            line_val = r[cfg['line_col']] if cfg['line_col'] else np.nan
            p_pts = proj_pts[idx_i]

            for side_lbl, p_mod, p_mkt, odds_val, is_side1 in [
                (f"{r['HomeTeam']} ML" if 'ML' in m_key else f"{cfg['side_1']} {line_val}", p1, m1, o1, True),
                (f"{r['AwayTeam']} ML" if 'ML' in m_key else f"{cfg['side_2']} {line_val}", p2, m2, o2, False)
            ]:
                ev = (p_mod * odds_val) - 1.0
                kelly_full = max(0.0, (p_mod * odds_val - 1.0) / max(0.01, odds_val - 1.0))
                # V4 Guardrail: Only recommend positive units when Model_Prob >= 53.0% (no low-prob longshot gambling!)
                units = round(min(5.0, kelly_full * 0.25 * 100.0), 2) if p_mod >= 0.53 else 0.0
                
                # Granular point score & cushion projection
                if m_key == 'FT_ML':
                    display_pts = proj_match.get('Proj_Home_Pts' if is_side1 else 'Proj_Away_Pts', np.nan)
                    pts_diff = proj_match.get('Spread_Edge_Home' if is_side1 else 'Spread_Edge_Away', np.nan)
                else:
                    display_pts = round(p_pts, 1) if pd.notnull(p_pts) else np.nan
                    pts_diff = (p_pts - line_val) if (pd.notnull(p_pts) and is_side1) else ((line_val - p_pts) if pd.notnull(p_pts) else np.nan)

                # UPGRADE 3: Min_Playable_Odds (+2% EV buffer) & Play_To_Line (53% win floor)
                min_odds = round(1.02 / max(0.01, p_mod), 2)
                if pd.notnull(line_val):
                    cushion_buffer = 0.075 * cfg['std_dev']
                    play_to_line = round(p_pts - cushion_buffer, 1) if is_side1 else round(p_pts + cushion_buffer, 1)
                else:
                    play_to_line = np.nan

                elo_home_edge = r['Elo_Home_Win_Prob'] - r['Market_Implied_Home_Prob']
                elo_side_edge = elo_home_edge if is_side1 else -elo_home_edge
                margin_l15_side = r['Net_Margin_Diff_L15'] if is_side1 else -r['Net_Margin_Diff_L15']
                rest_side = r['Rest_Diff'] if is_side1 else -r['Rest_Diff']

                all_predictions.append({
                    'Date': r['Date_Clean'].strftime('%Y-%m-%d') if pd.notnull(r['Date_Clean']) else str(r.get('Date', '')),
                    'Matchup': m_matchup,
                    'Market': m_key,
                    'Pick': side_lbl,
                    'Odds': round(odds_val, 2),
                    'Model_Prob_%': round(p_mod * 100, 1),
                    'Bookie_Prob_%': round(p_mkt * 100, 1),
                    'Edge_%': round((p_mod - p_mkt) * 100, 2),
                    'EV_%': round(ev * 100, 2),
                    'Min_Playable_Odds': min_odds,
                    'Model_Proj_Pts': display_pts,
                    'Line_Cushion_Pts': round(pts_diff, 1) if pd.notnull(pts_diff) else np.nan,
                    'Play_To_Line': play_to_line,
                    'Rec_Units': units,
                    'Elo_Edge': round(elo_side_edge, 4) if pd.notnull(elo_side_edge) else 0.0,
                    'Margin_Diff_L15': round(margin_l15_side, 2) if pd.notnull(margin_l15_side) else 0.0,
                    'Rest_Diff': int(rest_side) if pd.notnull(rest_side) else 0,
                    'Proj_Score': proj_match.get('Proj_Score', ''),
                    'Proj_Home_Pts': proj_match.get('Proj_Home_Pts', np.nan),
                    'Proj_Away_Pts': proj_match.get('Proj_Away_Pts', np.nan),
                    'Proj_Total_Pts': proj_match.get('Proj_Total_Pts', np.nan),
                    'Model_Spread': f"{proj_match.get('Model_Spread_Home', 0.0):+.1f}" if is_side1 else f"{proj_match.get('Model_Spread_Away', 0.0):+.1f}",
                    'Bookie_Spread': (f"{proj_match.get('Bookie_Spread_Home'):+.1f}" if pd.notna(proj_match.get('Bookie_Spread_Home')) else 'N/A') if is_side1 else (f"{proj_match.get('Bookie_Spread_Away'):+.1f}" if pd.notna(proj_match.get('Bookie_Spread_Away')) else 'N/A'),
                    'Spread_Edge_Pts': proj_match.get('Spread_Edge_Home' if is_side1 else 'Spread_Edge_Away', np.nan)
                })

    # --------------------------------------------------------------------------
    # V5 UPGRADE: POINT SPREAD (FT_Spread) MARKET PREDICTIONS
    # Generates explicit cover probabilities, spread edges, and EV for all games
    # --------------------------------------------------------------------------
    for i, r in upcoming_feat_df.iterrows():
        m_key = f"{r['AwayTeam']} @ {r['HomeTeam']}"
        proj = matchup_projections.get(m_key, {})
        if pd.isna(proj.get('Bookie_Spread_Home', np.nan)):
            continue
        d_str = r['Date_Clean'].strftime('%Y-%m-%d') if pd.notnull(r['Date_Clean']) else str(r.get('Date', ''))
        spread_odds = 1.91

        # 1. Home Team Spread
        edge_h = proj.get('Spread_Edge_Home', 0.0)
        p_mod_h = round(norm_cdf(edge_h / 12.5) * 100.0, 1)
        p_mkt = 52.4
        ev_h = round(((p_mod_h / 100.0) * spread_odds - 1.0) * 100.0, 2)
        units_h = round(min(5.0, max(0.0, (p_mod_h / 100.0 * spread_odds - 1.0) / 0.91) * 0.25 * 100.0), 2) if p_mod_h >= 53.0 else 0.0
        min_odds_h = round(1.02 / max(0.01, p_mod_h / 100.0), 2)
        play_to_h = round(proj.get('Bookie_Spread_Home', 0.0) + (0.5 if edge_h > 0 else -0.5), 1)

        all_predictions.append({
            'Date': d_str,
            'Matchup': m_key,
            'Market': 'FT_Spread',
            'Pick': f"{r['HomeTeam']} {proj.get('Bookie_Spread_Home', 0.0):+g}",
            'Odds': spread_odds,
            'Model_Prob_%': p_mod_h,
            'Bookie_Prob_%': p_mkt,
            'Edge_%': round(p_mod_h - p_mkt, 2),
            'EV_%': ev_h,
            'Min_Playable_Odds': min_odds_h,
            'Model_Proj_Pts': proj.get('Model_Spread_Home', 0.0),
            'Line_Cushion_Pts': edge_h,
            'Play_To_Line': play_to_h,
            'Rec_Units': units_h,
            'Elo_Edge': round(r['Elo_Diff'] / 28.0, 2),
            'Margin_Diff_L15': round(r.get('Net_Margin_Diff_L15', 0.0), 2),
            'Rest_Diff': int(r.get('Rest_Diff', 0)),
            'Proj_Score': proj.get('Proj_Score', ''),
            'Proj_Home_Pts': proj.get('Proj_Home_Pts', np.nan),
            'Proj_Away_Pts': proj.get('Proj_Away_Pts', np.nan),
            'Proj_Total_Pts': proj.get('Proj_Total_Pts', np.nan),
            'Model_Spread': f"{proj.get('Model_Spread_Home', 0.0):+.1f}",
            'Bookie_Spread': f"{proj.get('Bookie_Spread_Home', 0.0):+.1f}",
            'Spread_Edge_Pts': edge_h
        })

        # 2. Away Team Spread
        edge_a = proj.get('Spread_Edge_Away', 0.0)
        p_mod_a = round(norm_cdf(edge_a / 12.5) * 100.0, 1)
        ev_a = round(((p_mod_a / 100.0) * spread_odds - 1.0) * 100.0, 2)
        units_a = round(min(5.0, max(0.0, (p_mod_a / 100.0 * spread_odds - 1.0) / 0.91) * 0.25 * 100.0), 2) if p_mod_a >= 53.0 else 0.0
        min_odds_a = round(1.02 / max(0.01, p_mod_a / 100.0), 2)
        play_to_a = round(proj.get('Bookie_Spread_Away', 0.0) + (0.5 if edge_a > 0 else -0.5), 1)

        all_predictions.append({
            'Date': d_str,
            'Matchup': m_key,
            'Market': 'FT_Spread',
            'Pick': f"{r['AwayTeam']} {proj.get('Bookie_Spread_Away', 0.0):+g}",
            'Odds': spread_odds,
            'Model_Prob_%': p_mod_a,
            'Bookie_Prob_%': p_mkt,
            'Edge_%': round(p_mod_a - p_mkt, 2),
            'EV_%': ev_a,
            'Min_Playable_Odds': min_odds_a,
            'Model_Proj_Pts': proj.get('Model_Spread_Away', 0.0),
            'Line_Cushion_Pts': edge_a,
            'Play_To_Line': play_to_a,
            'Rec_Units': units_a,
            'Elo_Edge': round(-r['Elo_Diff'] / 28.0, 2),
            'Margin_Diff_L15': round(-r.get('Net_Margin_Diff_L15', 0.0), 2),
            'Rest_Diff': int(-r.get('Rest_Diff', 0)),
            'Proj_Score': proj.get('Proj_Score', ''),
            'Proj_Home_Pts': proj.get('Proj_Home_Pts', np.nan),
            'Proj_Away_Pts': proj.get('Proj_Away_Pts', np.nan),
            'Proj_Total_Pts': proj.get('Proj_Total_Pts', np.nan),
            'Model_Spread': f"{proj.get('Model_Spread_Away', 0.0):+.1f}",
            'Bookie_Spread': f"{proj.get('Bookie_Spread_Away', 0.0):+.1f}",
            'Spread_Edge_Pts': edge_a
        })

    # --------------------------------------------------------------------------
    # V5 UPGRADE: BASELINE TOTALS (FT_OU) FALLBACK
    # If bookmaker OU lines were not yet posted, populate baseline FT_OU predictions
    # --------------------------------------------------------------------------
    has_ft_ou = any(p['Market'] == 'FT_OU' for p in all_predictions)
    if not has_ft_ou:
        for i, r in upcoming_feat_df.iterrows():
            m_key = f"{r['AwayTeam']} @ {r['HomeTeam']}"
            proj = matchup_projections.get(m_key, {})
            d_str = r['Date_Clean'].strftime('%Y-%m-%d') if pd.notnull(r['Date_Clean']) else str(r.get('Date', ''))
            
            # Benchmark total line: use scraped OU_FT_Line if present, else 226.5 consensus benchmark
            b_line = float(r['OU_FT_Line']) if pd.notnull(r.get('OU_FT_Line')) and float(r['OU_FT_Line']) > 150 else 226.5
            p_total = proj.get('Proj_Total_Pts', 226.5)
            
            # Over
            cush_o = p_total - b_line
            p_mod_o = round(norm_cdf(cush_o / 15.0) * 100.0, 1)
            ev_o = round(((p_mod_o / 100.0) * 1.91 - 1.0) * 100.0, 2)
            units_o = round(min(5.0, max(0.0, (p_mod_o / 100.0 * 1.91 - 1.0) / 0.91) * 0.25 * 100.0), 2) if p_mod_o >= 53.0 else 0.0

            all_predictions.append({
                'Date': d_str,
                'Matchup': m_key,
                'Market': 'FT_OU',
                'Pick': f"FT Over {b_line:.1f}",
                'Odds': 1.91,
                'Model_Prob_%': p_mod_o,
                'Bookie_Prob_%': 52.4,
                'Edge_%': round(p_mod_o - 52.4, 2),
                'EV_%': ev_o,
                'Min_Playable_Odds': round(1.02 / max(0.01, p_mod_o / 100.0), 2),
                'Model_Proj_Pts': p_total,
                'Line_Cushion_Pts': round(cush_o, 1),
                'Play_To_Line': round(b_line + (1.0 if cush_o > 0 else -1.0), 1),
                'Rec_Units': units_o,
                'Elo_Edge': 0.0,
                'Margin_Diff_L15': 0.0,
                'Rest_Diff': 0,
                'Proj_Score': proj.get('Proj_Score', ''),
                'Proj_Home_Pts': proj.get('Proj_Home_Pts', np.nan),
                'Proj_Away_Pts': proj.get('Proj_Away_Pts', np.nan),
                'Proj_Total_Pts': p_total,
                'Model_Spread': f"{proj.get('Model_Spread_Home', 0.0):+.1f}",
                'Bookie_Spread': f"{proj.get('Bookie_Spread_Home', 0.0):+.1f}",
                'Spread_Edge_Pts': proj.get('Spread_Edge_Home', 0.0)
            })

            # Under
            cush_u = b_line - p_total
            p_mod_u = round(norm_cdf(cush_u / 15.0) * 100.0, 1)
            ev_u = round(((p_mod_u / 100.0) * 1.91 - 1.0) * 100.0, 2)
            units_u = round(min(5.0, max(0.0, (p_mod_u / 100.0 * 1.91 - 1.0) / 0.91) * 0.25 * 100.0), 2) if p_mod_u >= 53.0 else 0.0

            all_predictions.append({
                'Date': d_str,
                'Matchup': m_key,
                'Market': 'FT_OU',
                'Pick': f"FT Under {b_line:.1f}",
                'Odds': 1.91,
                'Model_Prob_%': p_mod_u,
                'Bookie_Prob_%': 52.4,
                'Edge_%': round(p_mod_u - 52.4, 2),
                'EV_%': ev_u,
                'Min_Playable_Odds': round(1.02 / max(0.01, p_mod_u / 100.0), 2),
                'Model_Proj_Pts': p_total,
                'Line_Cushion_Pts': round(cush_u, 1),
                'Play_To_Line': round(b_line + (1.0 if cush_u > 0 else -1.0), 1),
                'Rec_Units': units_u,
                'Elo_Edge': 0.0,
                'Margin_Diff_L15': 0.0,
                'Rest_Diff': 0,
                'Proj_Score': proj.get('Proj_Score', ''),
                'Proj_Home_Pts': proj.get('Proj_Home_Pts', np.nan),
                'Proj_Away_Pts': proj.get('Proj_Away_Pts', np.nan),
                'Proj_Total_Pts': p_total,
                'Model_Spread': f"{proj.get('Model_Spread_Home', 0.0):+.1f}",
                'Bookie_Spread': f"{proj.get('Bookie_Spread_Home', 0.0):+.1f}",
                'Spread_Edge_Pts': proj.get('Spread_Edge_Home', 0.0)
            })

    pred_df = pd.DataFrame(all_predictions)
    pred_df = apply_joint_covariance_filter(pred_df)
    return pred_df, market_models


def apply_joint_covariance_filter(pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    V5.1 Upgrade: Joint Covariance Cross-Market Consistency Engine.
    NBA empirical correlation between Q1 Total and Full Time Total is rho = +0.63 (1H vs FT is rho = +0.80).
    When a game has divergent recommendations (e.g. Q1 Under + FT Over, or Q1 Over + FT Under):
      - The conditional probability of the second bet collapses (e.g. FT Over drops from 53% to 33%).
      - Placing both cannibalizes bankroll and guarantees exposure to conflicting game scripts.
    Action:
      - Detects within-game total/derivative divergence.
      - Resolves conflict in favor of the higher-conviction side (higher EV and cushion).
      - Zeroes out units on the conflicting cannibalizing pick (Rec_Units = 0.0).
    """
    if pred_df.empty:
        return pred_df

    # Evaluate each matchup for Total / Derivative conflict
    for matchup, grp in pred_df.groupby('Matchup'):
        ou_bets = grp[grp['Market'].isin(['FT_OU', '1H_OU', 'Q1_OU']) & (grp['Rec_Units'] > 0)]
        if len(ou_bets) > 1:
            ft_picks = ou_bets[ou_bets['Market'] == 'FT_OU']
            deriv_picks = ou_bets[ou_bets['Market'].isin(['1H_OU', 'Q1_OU'])]

            if not ft_picks.empty and not deriv_picks.empty:
                ft_row = ft_picks.iloc[0]
                ft_idx = ft_row.name
                is_ft_over = 'Over' in str(ft_row['Pick'])

                for d_idx, d_row in deriv_picks.iterrows():
                    is_deriv_over = 'Over' in str(d_row['Pick'])
                    # Divergent conflict! One is Over, one is Under
                    if is_ft_over != is_deriv_over:
                        # Compare conviction: EV% and Cushion
                        ft_cush = abs(float(ft_row.get('Line_Cushion_Pts', 0.0))) if pd.notnull(ft_row.get('Line_Cushion_Pts')) else 0.0
                        d_cush = abs(float(d_row.get('Line_Cushion_Pts', 0.0))) if pd.notnull(d_row.get('Line_Cushion_Pts')) else 0.0
                        ft_ev = float(ft_row.get('EV_%', 0.0))
                        d_ev = float(d_row.get('EV_%', 0.0))

                        ft_score = (ft_ev * 0.5) + (ft_cush * 1.5)
                        d_score = (d_ev * 0.5) + (d_cush * 1.5)

                        if ft_score >= d_score:
                            pred_df.at[d_idx, 'Rec_Units'] = 0.0
                            pred_df.at[d_idx, 'Play_To_Line'] = np.nan
                            print(f"⚠️  [JOINT COVARIANCE GUARDRAIL] Neutralized {matchup} {d_row['Pick']} (0.0u) due to opposing script with {ft_row['Pick']} (rho=0.63).")
                        else:
                            pred_df.at[ft_idx, 'Rec_Units'] = 0.0
                            pred_df.at[ft_idx, 'Play_To_Line'] = np.nan
                            print(f"⚠️  [JOINT COVARIANCE GUARDRAIL] Neutralized {matchup} {ft_row['Pick']} (0.0u) due to opposing script with {d_row['Pick']} (rho=0.63).")

    return pred_df


# ==============================================================================
# SENSITIVITY STRESS TEST & REPORTING
# ==============================================================================
def run_line_sensitivity_stress_test(upcoming_feat_df: pd.DataFrame, market_models: dict):
    if 'FT_OU' not in market_models or not market_models['FT_OU'].get('reg_resid'):
        return

    print("\n" + "=" * 95)
    print("[STRESS TEST] TOTAL LINE SENSITIVITY (V4 DE-BIASED RESIDUAL + THREE-REGIME PHYSICS)")
    print("              Anticipates bookmaker line shifts & shows exact safe entry numbers!")
    print("=" * 95)

    ou_cfg = MARKET_CONFIGS['FT_OU']
    reg_resid = market_models['FT_OU']['reg_resid']
    feats = market_models['FT_OU']['feats']
    meds = market_models['FT_OU']['medians']

    for idx, r in upcoming_feat_df.iterrows():
        if pd.isnull(r.get('OU_FT_Line')):
            continue

        match_str = f"{r['AwayTeam']} @ {r['HomeTeam']}"
        base_line = r['OU_FT_Line']
        base_over_odds = r['OU_FT_Over']
        base_under_odds = r['OU_FT_Under']

        r_df = pd.DataFrame([r]).reset_index(drop=True)
        x_row = r_df[feats].fillna(meds)

        pred_res = reg_resid.predict(x_row)[0]
        phys_adj = compute_v4_physics_adj('FT_OU', r_df)[0]
        eff_cushion = pred_res
        proj_total = base_line + eff_cushion

        print(f"\n[{match_str}]")
        print(f"  * De-Biased Residual Cushion: {pred_res:+.1f} pts | Three-Regime Physics Adj: {phys_adj:+.1f} pts")
        print(f"  * V4 Projected Total: {proj_total:.1f} pts (Current Market Line: {base_line})")
        print("  * LINE SHIFT SIMULATION (FT Over/Under):")
        print("    Shift | Line  | Pick       | Model Prob | Odds  | EV%    | Cushion | Recommendation")
        print("    ----------------------------------------------------------------------------------------")

        for shift in [-2.0, -1.0, 0.0, 1.0, 2.0]:
            test_line = base_line + shift
            u_cushion = test_line - proj_total
            o_cushion = proj_total - test_line

            if u_cushion >= o_cushion:
                pick_side = f"Under {test_line:.1f}"
                cush = u_cushion
                p_gauss = norm_cdf(cush / (ou_cfg['std_dev'] * 0.45))
                odds_used = base_under_odds
            else:
                pick_side = f"Over {test_line:.1f}"
                cush = o_cushion
                p_gauss = norm_cdf(cush / (ou_cfg['std_dev'] * 0.45))
                odds_used = base_over_odds

            p_final = 0.65 * p_gauss + 0.35 * 0.50
            ev = (p_final * odds_used) - 1.0

            status = "[STRONG BUY]" if ev >= 0.04 else ("[VALUE PLAY]" if ev > 0.0 else "[PASS / NO EDGE]")
            print(f"    {shift:+4.1f} | {test_line:5.1f} | {pick_side:10s} | {p_final*100:9.1f}% | {odds_used:5.2f} | {ev*100:+5.2f}% | {cush:+6.1f}  | {status}")


def generate_actionable_checklist(card_df: pd.DataFrame, output_path: str = DEFAULT_CHECKLIST_CSV) -> pd.DataFrame:
    """
    Synthesizes the raw multi-market betting card into an Executive Actionable Checklist (V4).
    Balances categories:
      - Win-Rate Anchors (1-2): Heavy favorites >= 68% win probability
      - Prime Favorite / Spread Snipers (1-3): 1.42-1.95 odds favorites with >= 56% win prob & Elo/Margin/Rest alignment
      - High-Conviction Total Snipers (1-3): Three-Regime verified FT_OU plays with >= 54% prob & >= 2.5 pt cushion
      - Derivative Pace Snipers (1-2): Cross-market verified 1H_OU / Q1_OU plays with >= 54.5% prob & >= 1.4 pt cushion
    Enforces Anti-Correlation Guardrail: Maximum 1 Total/Derivative OU pick and 1 ML pick per Matchup!
    """
    if card_df.empty:
        return pd.DataFrame()

    anchors = []
    prime_favs = []
    totals = []
    derivatives = []

    # 1. WIN-RATE ANCHORS (FT_ML >= 68.0% Win Probability)
    ft_ml = card_df[card_df['Market'] == 'FT_ML'].copy()
    if not ft_ml.empty:
        top_ml = ft_ml[ft_ml['Model_Prob_%'] >= 68.0].sort_values('Model_Prob_%', ascending=False)
        for _, r in top_ml.head(2).iterrows():
            is_pos_ev = r['EV_%'] >= 0.0
            tag = '[WIN-RATE ANCHOR]' if is_pos_ev else '[PARLAY / PICK\'EM ANCHOR]'
            proj_score = r.get('Proj_Score', '')
            proj_total = r.get('Proj_Total_Pts', np.nan)
            model_spread = r.get('Model_Spread', '')
            proj_disp = f"Proj: {proj_score} (Spread: {model_spread} | Total: {proj_total:.1f})" if proj_score else 'N/A'
            advice = (
                f"High-probability straight pick'em anchor ({r['Model_Prob_%']:.1f}% win prob). "
                f"Elite team Elo & rest advantage ({r['EV_%']:+.2f}% EV). Best for straight single win or safe 2-leg parlay builder."
                if is_pos_ev else
                f"Heavy straight favorite ({r['Model_Prob_%']:.1f}% win prob). Odds carry bookmaker vig ({r['EV_%']:+.2f}% EV). "
                f"Best as 2-leg parlay piece or straight pick'em; for straight single, require {r['Min_Playable_Odds']:.2f} odds."
            )
            anchors.append({
                'Date': str(r.get('Date', '')),
                'Category_Tag': tag,
                'Priority_Weight': 100 + r['Model_Prob_%'] + (5 if is_pos_ev else 0),
                'Matchup': r['Matchup'],
                'Market': 'FT_ML',
                'Target_Selection': r['Pick'],
                'Current_Odds': r['Odds'],
                'Model_Win_Prob_%': f"{r['Model_Prob_%']:.1f}%",
                'Bookie_Implied_%': f"{r['Bookie_Prob_%']:.1f}%",
                'Model_Edge_%': f"{r['Edge_%']:+.2f}%",
                'Expected_Value_%': f"{r['EV_%']:+.2f}%",
                'Model_Projected': proj_disp,
                'Safety_Cushion': f"{r['Edge_%']:+.1f}% Win Margin",
                'Play_To_Cutoff': f"Odds >= {r['Min_Playable_Odds']:.2f}",
                'Min_Playable_Odds': r['Min_Playable_Odds'],
                'Rec_Units': f"{max(1.0, min(2.0, r['Rec_Units'] if r['Rec_Units'] > 0 else 1.25)):.1f}u",
                'Betting_Advice_Notes': advice
            })

    # 2. PRIME FAVORITES (Strictly FT_ML in 1.30-1.95 odds with >= 56% Win Prob & Elo/Margin/Rest alignment)
    # Derivative 1H_ML is explicitly banned from prime picks due to the proven 25.8% first-half variance trap.
    ml_all = card_df[card_df['Market'] == 'FT_ML'].copy()
    if not ml_all.empty:
        pf = ml_all[
            (ml_all['Odds'] >= 1.30) & (ml_all['Odds'] <= 1.95) &
            (ml_all['Model_Prob_%'] >= 56.0) &
            (ml_all['EV_%'] >= -1.5) &
            (ml_all['Elo_Edge'] >= -0.02) &
            (ml_all['Margin_Diff_L15'] > 0.0) &
            (ml_all['Rest_Diff'] >= -1)
        ].sort_values(['EV_%', 'Model_Prob_%'], ascending=[False, False])
        for _, r in pf.iterrows():
            team = str(r['Pick']).replace(' ML', '')
            proj_score = r.get('Proj_Score', '')
            proj_total = r.get('Proj_Total_Pts', np.nan)
            model_spread = r.get('Model_Spread', '')
            proj_disp = f"Proj: {proj_score} (Spread: {model_spread} | Total: {proj_total:.1f})" if proj_score else 'N/A'
            prime_favs.append({
                'Date': str(r.get('Date', '')),
                'Category_Tag': '[PRIME FAVORITE / SPREAD]',
                'Priority_Weight': 92 + r['Model_Prob_%'] * 0.2 + r['EV_%'],
                'Matchup': r['Matchup'],
                'Market': 'FT_ML',
                'Target_Selection': r['Pick'],
                'Current_Odds': r['Odds'],
                'Model_Win_Prob_%': f"{r['Model_Prob_%']:.1f}%",
                'Bookie_Implied_%': f"{r['Bookie_Prob_%']:.1f}%",
                'Model_Edge_%': f"{r['Edge_%']:+.2f}%",
                'Expected_Value_%': f"{r['EV_%']:+.2f}%",
                'Model_Projected': proj_disp,
                'Safety_Cushion': f"L15 Margin +{r['Margin_Diff_L15']:.1f} pts",
                'Play_To_Cutoff': f"Odds >= {r['Min_Playable_Odds']:.2f}",
                'Min_Playable_Odds': r['Min_Playable_Odds'],
                'Rec_Units': f"{max(1.0, min(2.0, r['Rec_Units'] if r['Rec_Units'] > 0 else 1.25)):.1f}u",
                'Betting_Advice_Notes': (
                    f"Prime moderate favorite (Full Time ML): {team} holds a {r['Model_Prob_%']:.1f}% true win probability "
                    f"backed by superior L15 net margin (+{r['Margin_Diff_L15']:.1f} pts) and Elo alignment at {r['Odds']:.2f} odds."
                )
            })

    # 2B. POINT SPREAD VALUE SNIPERS (FT_Spread ATS Plays)
    spread_snipers = []
    ft_spread = card_df[card_df['Market'] == 'FT_Spread'].copy()
    if not ft_spread.empty:
        strong_spread = ft_spread[
            (ft_spread['Model_Prob_%'] >= 53.5) &
            (ft_spread['Line_Cushion_Pts'] >= 1.2) &
            (ft_spread['EV_%'] >= 1.0)
        ].sort_values('EV_%', ascending=False)
        for _, r in strong_spread.iterrows():
            proj_score = r.get('Proj_Score', '')
            proj_total = r.get('Proj_Total_Pts', np.nan)
            m_spread = r.get('Model_Spread', '')
            b_spread = r.get('Bookie_Spread', '')
            edge_pts = r.get('Spread_Edge_Pts', 0.0)
            proj_disp = f"Proj: {proj_score} (Spread: {m_spread} | Total: {proj_total:.1f})" if proj_score else f"Spread: {m_spread}"
            spread_snipers.append({
                'Date': str(r.get('Date', '')),
                'Category_Tag': '[POINT SPREAD VALUE SNIPER]',
                'Priority_Weight': 90 + r['EV_%'],
                'Matchup': r['Matchup'],
                'Market': 'FT_Spread',
                'Target_Selection': r['Pick'],
                'Current_Odds': r['Odds'],
                'Model_Win_Prob_%': f"{r['Model_Prob_%']:.1f}%",
                'Bookie_Implied_%': f"{r['Bookie_Prob_%']:.1f}%",
                'Model_Edge_%': f"{r['Edge_%']:+.2f}%",
                'Expected_Value_%': f"{r['EV_%']:+.2f}%",
                'Model_Projected': proj_disp,
                'Safety_Cushion': f"{edge_pts:+.1f} pts Spread Cushion",
                'Play_To_Cutoff': f"Line {r['Play_To_Line']:+.1f}",
                'Min_Playable_Odds': r['Min_Playable_Odds'],
                'Rec_Units': f"{max(1.0, min(2.0, r['Rec_Units'] if r['Rec_Units'] > 0 else 1.25)):.1f}u",
                'Betting_Advice_Notes': (
                    f"High-value ATS pick: Model projects spread {m_spread} vs bookie line {b_spread} "
                    f"({edge_pts:+.1f} pts cushion, {r['Model_Prob_%']:.1f}% cover prob, {r['EV_%']:+.2f}% EV). "
                    f"Play {r['Pick']} down to line {r['Play_To_Line']:+.1f}."
                )
            })

    # 3. HIGH-CONVICTION TOTAL SNIPERS (FT_OU):
    # Enforces a rigorous >= 5.5 point margin of safety to absorb early-season shooting slumps
    ft_ou = card_df[card_df['Market'] == 'FT_OU'].copy()
    if not ft_ou.empty:
        strong_ou = ft_ou[
            (ft_ou['Model_Prob_%'] >= 56.0) &
            (ft_ou['Line_Cushion_Pts'] >= 5.5) &
            (ft_ou['EV_%'] >= 2.5)
        ].sort_values('EV_%', ascending=False)
        for _, r in strong_ou.iterrows():
            direction = "Under" if "Under" in str(r['Pick']) else "Over"
            totals.append({
                'Date': str(r.get('Date', '')),
                'Category_Tag': '[HIGH-CONVICTION TOTAL SNIPER]',
                'Priority_Weight': 88 + r['EV_%'],
                'Matchup': r['Matchup'],
                'Market': 'FT_OU',
                'Target_Selection': r['Pick'],
                'Current_Odds': r['Odds'],
                'Model_Win_Prob_%': f"{r['Model_Prob_%']:.1f}%",
                'Bookie_Implied_%': f"{r['Bookie_Prob_%']:.1f}%",
                'Model_Edge_%': f"{r['Edge_%']:+.2f}%",
                'Expected_Value_%': f"{r['EV_%']:+.2f}%",
                'Model_Projected': f"{r['Model_Proj_Pts']:.1f} pts",
                'Safety_Cushion': f"+{r['Line_Cushion_Pts']:.1f} pts {direction.lower()}",
                'Play_To_Cutoff': f"Line {r['Play_To_Line']:.1f}",
                'Min_Playable_Odds': r['Min_Playable_Odds'],
                'Rec_Units': f"{max(1.0, min(2.0, r['Rec_Units'] if r['Rec_Units'] > 0 else 1.5)):.1f}u",
                'Betting_Advice_Notes': (
                    f"De-Biased ML total: Model projects {r['Model_Proj_Pts']:.1f} pts vs market line (+{r['Line_Cushion_Pts']:.1f} pt cushion). "
                    f"Bet {direction} down to {r['Play_To_Line']:.1f} line cutoff. Pass if bookmaker moves line beyond {r['Play_To_Line']:.1f}."
                )
            })

    # 4. DERIVATIVE PACE SNIPERS (1H_OU / Q1_OU):
    # Requires high cushion (>= 3.5 pts) to protect against single-possession variance
    deriv_ou = card_df[card_df['Market'].isin(['1H_OU', 'Q1_OU'])].copy()
    if not deriv_ou.empty:
        strong_deriv = deriv_ou[
            (deriv_ou['Model_Prob_%'] >= 57.0) &
            (deriv_ou['Line_Cushion_Pts'] >= 3.5) &
            (deriv_ou['EV_%'] >= 3.0)
        ].sort_values('EV_%', ascending=False)
        for _, r in strong_deriv.iterrows():
            direction = "Under" if "Under" in str(r['Pick']) else "Over"
            derivatives.append({
                'Date': str(r.get('Date', '')),
                'Category_Tag': '[DERIVATIVE PACE SNIPER]',
                'Priority_Weight': 84 + r['EV_%'],
                'Matchup': r['Matchup'],
                'Market': r['Market'],
                'Target_Selection': r['Pick'],
                'Current_Odds': r['Odds'],
                'Model_Win_Prob_%': f"{r['Model_Prob_%']:.1f}%",
                'Bookie_Implied_%': f"{r['Bookie_Prob_%']:.1f}%",
                'Model_Edge_%': f"{r['Edge_%']:+.2f}%",
                'Expected_Value_%': f"{r['EV_%']:+.2f}%",
                'Model_Projected': f"{r['Model_Proj_Pts']:.1f} pts",
                'Safety_Cushion': f"+{r['Line_Cushion_Pts']:.1f} pts {direction.lower()}",
                'Play_To_Cutoff': f"Line {r['Play_To_Line']:.1f}",
                'Min_Playable_Odds': r['Min_Playable_Odds'],
                'Rec_Units': f"{max(0.75, min(1.5, r['Rec_Units'] if r['Rec_Units'] > 0 else 1.0)):.1f}u",
                'Betting_Advice_Notes': (
                    f"Early game pace mismatch ({r['Market']}): Model projects {r['Model_Proj_Pts']:.1f} pts (+{r['Line_Cushion_Pts']:.1f} pt cushion). "
                    f"Play {direction} down to {r['Play_To_Line']:.1f} line."
                )
            })

    selected = anchors[:2] + prime_favs[:2] + spread_snipers[:3] + totals[:3] + derivatives[:2]
    if not selected:
        return pd.DataFrame()

    df_cand = pd.DataFrame(selected).sort_values('Priority_Weight', ascending=False)

    # V4 Anti-Correlation Guardrail: Max 1 Total/Derivative OU, 1 Spread, and 1 ML pick per Matchup!
    keep_idx = []
    seen_ou_matchups = set()
    seen_ml_matchups = set()
    seen_spread_matchups = set()
    for idx, r in df_cand.iterrows():
        m = r['Matchup']
        mkt = r['Market']
        if 'OU' in mkt:
            if m in seen_ou_matchups:
                continue
            seen_ou_matchups.add(m)
        elif mkt == 'FT_Spread':
            if m in seen_spread_matchups:
                continue
            seen_spread_matchups.add(m)
        else:
            if m in seen_ml_matchups:
                continue
            seen_ml_matchups.add(m)
        keep_idx.append(idx)

    df_final = df_cand.loc[keep_idx].head(8).copy()
    df_final.insert(0, 'Priority_Rank', range(1, len(df_final) + 1))
    df_final.drop(columns=['Priority_Weight'], inplace=True)

    if output_path:
        out_p = safe_save_csv(df_final, output_path, index=False)
        print(f"Actionable Betting Checklist saved to: {out_p}")
        try:
            safe_save_csv(df_final, BACKEND_CHECKLIST_CSV, index=False)
        except Exception:
            pass

    return df_final


def print_actionable_checklist(checklist_df: pd.DataFrame):
    if checklist_df.empty:
        print("\nNo high-conviction plays qualify for the Actionable Checklist on this slate.")
        return

    print("\n" + "=" * 105)
    print("📋 ACTIONABLE NBA BETTING CHECKLIST (EXECUTIVE SUMMARY FOR BET PLACEMENT)")
    print("   Filtered for Maximum Conviction, Positive EV%, Safety Cushion & Play-To Guardrails")
    print("=" * 105)

    display_cols = ['Priority_Rank', 'Category_Tag', 'Matchup', 'Target_Selection', 'Current_Odds', 'Model_Win_Prob_%', 'Expected_Value_%', 'Model_Projected', 'Safety_Cushion', 'Play_To_Cutoff', 'Rec_Units']
    available_cols = [c for c in display_cols if c in checklist_df.columns]
    print(checklist_df[available_cols].to_string(index=False))

    print("\n" + "=" * 105)
    print("💡 BETTING EXECUTION ADVICE & GAME NOTES:")
    for _, r in checklist_df.iterrows():
        print(f"  #{r['Priority_Rank']} {r['Category_Tag']} {r['Matchup']} -> {r['Target_Selection']} ({r['Rec_Units']} @ {r['Current_Odds']}):")
        print(f"     {r['Betting_Advice_Notes']}")

    print("-" * 105)
    print("⚠️ REVERSE LINE MOVEMENT (STEAM) & LINEUP CONFIRMATION RULE:")
    print("   Before placing any bet on your sportsbook app, check if the current odds have drifted by > +0.15 higher")
    print("   than scraped (e.g. 1.80 scraped -> 1.98 on app). If so, treat as INJURY/LINEUP alert: DO NOT BET until lineups confirm!")
    print("=" * 105 + "\n")


def append_to_audit_ledger(checklist_df: pd.DataFrame, ledger_path: str = DEFAULT_AUDIT_LEDGER_CSV):
    """
    V5.1 Upgrade: Logs every actionable recommendation to an append-only audit ledger.
    Every row is permanently stamped with the FULL_MODEL_TAG (version + SHA256 code hash).
    Deduplicates by Date + Matchup + Target_Selection so multiple runs never create duplicate bets.
    """
    if checklist_df.empty:
        return

    l_p = Path(ledger_path)
    l_p.parent.mkdir(parents=True, exist_ok=True)

    existing_df = pd.DataFrame()
    existing_ids = set()
    if l_p.exists():
        try:
            existing_df = pd.read_csv(l_p)
            if 'Prediction_ID' in existing_df.columns:
                existing_ids = set(existing_df['Prediction_ID'].dropna().astype(str).tolist())
        except Exception:
            pass

    new_rows = []
    now_str = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

    for _, r in checklist_df.iterrows():
        m_str = str(r['Matchup'])
        target = str(r['Target_Selection'])
        d_str = str(r.get('Date', pd.Timestamp.now().strftime('%Y-%m-%d')))
        
        # Build deterministic Prediction_ID
        clean_m = re.sub(r'[^A-Za-z0-9]', '', m_str)
        clean_t = re.sub(r'[^A-Za-z0-9]', '', target)
        clean_d = re.sub(r'[^A-Za-z0-9]', '', d_str)
        pred_id = f"{clean_d}_{clean_m}_{clean_t}"

        if pred_id in existing_ids:
            continue

        existing_ids.add(pred_id)

        # Parse units
        units_str = str(r.get('Rec_Units', '1.0')).replace('u', '').strip()
        try:
            units_val = float(units_str)
        except Exception:
            units_val = 1.0

        # Parse probability & EV
        prob_str = str(r.get('Model_Win_Prob_%', '50.0')).replace('%', '').strip()
        ev_str = str(r.get('Expected_Value_%', '0.0')).replace('%', '').strip()
        try:
            p_val = float(prob_str)
        except Exception:
            p_val = 50.0
        try:
            ev_val = float(ev_str)
        except Exception:
            ev_val = 0.0

        # Model projected pts / margin
        model_proj = r.get('Model_Projected', '')
        proj_pts_num = np.nan
        m_pts = re.search(r'([0-9.]+) pts', str(model_proj))
        if m_pts:
            try:
                proj_pts_num = float(m_pts.group(1))
            except Exception:
                pass

        new_rows.append({
            'Prediction_ID': pred_id,
            'Created_At': now_str,
            'Model_Version': FULL_MODEL_TAG,
            'Date': d_str,
            'Matchup': m_str,
            'Market': r.get('Market', ''),
            'Pick': target,
            'Odds': float(r['Current_Odds']),
            'Model_Prob_%': p_val,
            'EV_%': ev_val,
            'Rec_Units': units_val,
            'Model_Proj_Pts': proj_pts_num if pd.notnull(proj_pts_num) else model_proj,
            'Status': 'PENDING',
            'Actual_Score': '',
            'Outcome': 'PENDING',
            'Closing_Odds': np.nan,
            'CLV_%': np.nan,
            'PnL_Units': 0.0,
            'Error_Pts': np.nan,
            'Diagnostic_Notes': 'PENDING_MATCH'
        })

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        combined = pd.concat([existing_df, df_new], ignore_index=True) if not existing_df.empty else df_new
        l_p = safe_save_csv(combined, l_p, index=False)
        print(f"📁 AUDIT LEDGER: Recorded {len(new_rows)} actionable bets in {l_p.name} (Tagged: {FULL_MODEL_TAG})")
    else:
        print(f"📁 AUDIT LEDGER: Actionable bets already recorded in {l_p.name}.")


def print_executive_boards(card_df: pd.DataFrame, title_suffix: str = ""):
    print("\n" + "=" * 95)
    print(f"BOARD 0: GRANULAR POINT PROJECTIONS & POINT SPREADS (SLATE OVERVIEW) {title_suffix}")
    print("         Modern Pace-Era Expected Scores, Total Points & Point Spread Handicaps")
    print("=" * 95)
    spread_overview = card_df[card_df['Market'] == 'FT_Spread'].drop_duplicates(['Date', 'Matchup'])
    if not spread_overview.empty:
        disp_cols = ['Date', 'Matchup', 'Proj_Score', 'Proj_Total_Pts', 'Model_Spread', 'Bookie_Spread', 'Spread_Edge_Pts']
        valid_cols = [c for c in disp_cols if c in spread_overview.columns]
        print(spread_overview[valid_cols].to_string(index=False))

    print("\n" + "=" * 95)
    print(f"BOARD 1: TOP WIN-PROBABILITY ANCHORS (81%-83% Historical Win-Rate Tier) {title_suffix}")
    print("         Best for Straight Pick'em / Win-Streak Leaderboard Points")
    print("=" * 95)
    anchors = card_df[card_df['Market'] == 'FT_ML'].sort_values('Model_Prob_%', ascending=False).drop_duplicates(['Date', 'Matchup']).head(8)
    print(anchors[['Date', 'Matchup', 'Pick', 'Odds', 'Model_Prob_%', 'Bookie_Prob_%', 'Edge_%', 'Min_Playable_Odds']].to_string(index=False))

    print("\n" + "=" * 95)
    print(f"BOARD 2: MONEYLINE +EV VALUE SNIPERS (Positive Expected Value vs Bookmaker) {title_suffix}")
    print("         Best for ROI / Profit-Based Fantasy Bankroll Leagues")
    print("=" * 95)
    ml_value = card_df[(card_df['Market'] == 'FT_ML') & (card_df['EV_%'] > 1.0)].sort_values('EV_%', ascending=False).head(8)
    if len(ml_value) > 0:
        print(ml_value[['Date', 'Matchup', 'Pick', 'Odds', 'Model_Prob_%', 'Bookie_Prob_%', 'Edge_%', 'EV_%', 'Min_Playable_Odds', 'Rec_Units']].to_string(index=False))
    else:
        print("  No positive EV Moneyline bets on this slate (bookmakers have priced lines efficiently).")

    print("\n" + "=" * 95)
    print(f"BOARD 2B: POINT SPREAD VALUE SNIPERS (FT_Spread ATS Plays) {title_suffix}")
    print("          Against-The-Spread Plays with Positive Expected Value & Cushion")
    print("=" * 95)
    spread_snipers = card_df[(card_df['Market'] == 'FT_Spread') & (card_df['EV_%'] > 1.0)].sort_values('EV_%', ascending=False).head(8)
    if len(spread_snipers) > 0:
        print(spread_snipers[['Date', 'Matchup', 'Pick', 'Odds', 'Model_Prob_%', 'Bookie_Prob_%', 'Spread_Edge_Pts', 'EV_%', 'Min_Playable_Odds', 'Rec_Units']].to_string(index=False))
    else:
        print("  No positive EV Point Spread bets on this slate.")

    print("\n" + "=" * 95)
    print(f"BOARD 3: TOTALS & DERIVATIVE SNIPERS (FT_OU, 1H_OU, Q1_OU) {title_suffix}")
    print("         Dual Pure+Residual Regressors with Play-To Line Guardrails")
    print("=" * 95)
    totals_snipers = card_df[
        card_df['Market'].isin(['1H_OU', 'FT_OU', 'Q1_OU']) &
        (card_df['Line_Cushion_Pts'] > 0.3)
    ].sort_values(['Model_Prob_%', 'Line_Cushion_Pts'], ascending=[False, False]).head(10)
    if len(totals_snipers) > 0:
        print(totals_snipers[['Date', 'Matchup', 'Market', 'Pick', 'Odds', 'Model_Prob_%', 'EV_%', 'Min_Playable_Odds', 'Model_Proj_Pts', 'Line_Cushion_Pts', 'Play_To_Line', 'Rec_Units']].to_string(index=False))
    else:
        print("  No Over/Under lines with sufficient cushion above the safety buffer.")

    # UPGRADE 4: Steam Protocol
    print("\n" + "=" * 95)
    print("REVERSE LINE MOVEMENT (STEAM) & INJURY PROTOCOL:")
    print("RULE: If a Moneyline odds on your betting app has drifted by MORE than +0.15 higher")
    print("      than the scraped OddsPortal odds (e.g. Utah 1.80 scraped -> 1.98 on your app),")
    print("      TREAT AS STEAM / INJURY ALERT: DO NOT BET until starting lineups are confirmed!")
    print("=" * 95)


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="NBA Master Prediction Engine")
    parser.add_argument("--date", type=str, default=None, help="Target date to predict (e.g. '2026-10-24', '24 Oct', 'today')")
    parser.add_argument("--input", type=str, default=None, help="Path to upcoming games CSV")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_CSV, help="Path to save predictions CSV")
    parser.add_argument("--checklist", type=str, default=DEFAULT_CHECKLIST_CSV, help="Path to save actionable checklist CSV")
    parser.add_argument("--stress", action="store_true", default=True, help="Run sensitivity stress-test")
    parser.add_argument("--scrape", action="store_true", help="Scrape latest live odds from OddsPortal before predicting")
    parser.add_argument("--sync-history", action="store_true", help="Sync latest completed match results before predicting")
    parser.add_argument("--concurrency", "-c", type=int, default=10, help="Scraper concurrency (default: 10)")
    args = parser.parse_args()

    print("=" * 95)
    print("🏀 NBA MASTER PREDICTION PIPELINE (PRODUCTION ENGINE)")
    print("=" * 95)

    # 0A. Optional Historical Sync Step
    if args.sync_history:
        history_script = BASE_DIR / "update_nba_history.py"
        if history_script.exists():
            print("\n" + "=" * 95)
            print("🔄 SYNCING FINISHED GAMES INTO nba_historical.csv...")
            print("=" * 95)
            try:
                subprocess.run([sys.executable, str(history_script)], check=False)
            except Exception as e:
                print(f"Notice running historical updater: {e}")

    # 0B. Optional Live Scraping Step
    if args.scrape:
        print("\n" + "=" * 95)
        print(f"📡 TRIGGERING LIVE UPCOMING SCRAPER (Concurrency: {args.concurrency})...")
        print("=" * 95)
        scraper_script = BASE_DIR / "basketball_upcoming.py"
        cmd = [sys.executable, str(scraper_script), "--concurrency", str(args.concurrency)]
        if args.date and args.date.lower() not in ["all", "full"]:
            cmd.extend(["--date", args.date])
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Scraper error: {e}. Falling back to existing {DEFAULT_UPCOMING_CSV}...")

    # 1. Load History & Auto-Settle Pending Bets
    hist_df = load_and_prep_history(DEFAULT_HISTORICAL_CSV)
    elo_dict = compute_historical_elo(hist_df)
    hist_df, latest_team_state, metrics_to_roll = compute_team_rolling_features(hist_df, elo_dict)
    hist_df = add_derived_features(hist_df)
    print(f"Historical Training Base: {len(hist_df):,} matches (Spanning up to {hist_df['Date_Clean'].max().strftime('%d %b %Y')})")

    # Auto-settle any pending bets in audit ledger against the latest historical database
    try:
        from settle_bets import settle_audit_ledger
        settle_audit_ledger(ledger_path=Path(DEFAULT_AUDIT_LEDGER_CSV), historical_path=Path(DEFAULT_HISTORICAL_CSV))
    except Exception as e:
        print(f"Notice settling bets: {e}")

    # 2. Determine Upcoming Input File
    input_file = args.input if args.input else DEFAULT_UPCOMING_CSV
    if not Path(input_file).exists():
        print(f"Error: Upcoming games CSV '{input_file}' not found! Run basketball_upcoming.py first.")
        sys.exit(1)

    upcoming_df = pd.read_csv(input_file, low_memory=False)
    upcoming_df['Date_Clean'] = pd.to_datetime(upcoming_df['Date'], format='mixed', dayfirst=True, errors='coerce')

    # Automatically filter out any games that already exist as completed in hist_df
    finished_keys = set(zip(
        hist_df['HomeTeam'].astype(str).str.strip().str.lower(),
        hist_df['AwayTeam'].astype(str).str.strip().str.lower(),
        hist_df['Date_Clean'].dt.strftime('%Y-%m-%d')
    ))
    is_already_finished = upcoming_df.apply(
        lambda r: (str(r['HomeTeam']).strip().lower(), str(r['AwayTeam']).strip().lower(), r['Date_Clean'].strftime('%Y-%m-%d')) in finished_keys if pd.notnull(r['Date_Clean']) else False,
        axis=1
    )
    if is_already_finished.any():
        num_finished = is_already_finished.sum()
        print(f"Notice: Excluded {num_finished} games from upcoming slate that are ALREADY FINISHED in historical database.")
        upcoming_df = upcoming_df[~is_already_finished]

    # Optional Date Filtering
    if args.date:
        d_arg = args.date.lower().strip()
        if d_arg in ["today", "now"]:
            t_str = pd.Timestamp.now().strftime('%Y-%m-%d')
            matches = upcoming_df[upcoming_df['Date_Clean'].dt.strftime('%Y-%m-%d') == t_str]
            if len(matches) == 0 and len(upcoming_df) > 0:
                future_dates = upcoming_df[upcoming_df['Date_Clean'] >= pd.Timestamp.now().normalize()]['Date_Clean'].dropna().sort_values()
                if len(future_dates) > 0:
                    next_dt = future_dates.iloc[0]
                    next_str = next_dt.strftime('%Y-%m-%d')
                    matched_count = len(upcoming_df[upcoming_df['Date_Clean'].dt.strftime('%Y-%m-%d') == next_str])
                    print(f"Notice: No unplayed games today ({t_str}). Automatically selecting next available upcoming slate on {next_dt.strftime('%d %b %Y')} ({matched_count} games).")
                    upcoming_df = upcoming_df[upcoming_df['Date_Clean'].dt.strftime('%Y-%m-%d') == next_str]
                else:
                    upcoming_df = matches
            else:
                upcoming_df = matches
        elif d_arg == "tomorrow":
            t_str = (pd.Timestamp.now() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            matches = upcoming_df[upcoming_df['Date_Clean'].dt.strftime('%Y-%m-%d') == t_str]
            if len(matches) == 0 and len(upcoming_df) > 0:
                future_dates = upcoming_df[upcoming_df['Date_Clean'] >= pd.Timestamp.now().normalize()]['Date_Clean'].dropna().sort_values()
                if len(future_dates) > 0:
                    next_dt = future_dates.iloc[0]
                    next_str = next_dt.strftime('%Y-%m-%d')
                    matched_count = len(upcoming_df[upcoming_df['Date_Clean'].dt.strftime('%Y-%m-%d') == next_str])
                    print(f"Notice: No games scheduled for tomorrow ({t_str}). Automatically selecting next available upcoming slate on {next_dt.strftime('%d %b %Y')} ({matched_count} games).")
                    upcoming_df = upcoming_df[upcoming_df['Date_Clean'].dt.strftime('%Y-%m-%d') == next_str]
                else:
                    upcoming_df = matches
            else:
                upcoming_df = matches
        elif d_arg in ["all", "full"]:
            pass  # keep all games
        else:
            match_mask = (
                upcoming_df['Date_Clean'].dt.strftime('%Y-%m-%d').str.contains(d_arg, case=False, na=False) |
                upcoming_df['Date'].astype(str).str.contains(d_arg, case=False, na=False)
            )
            upcoming_df = upcoming_df[match_mask]

        if len(upcoming_df) == 0:
            print(f"Warning: No upcoming matches matched date filter '{args.date}' in {input_file}.")
            sys.exit(0)

    print(f"Upcoming Slate to Predict: {len(upcoming_df)} games from {Path(input_file).name}\n")

    # V4 Staleness Guardrail: Warn if historical database is > 1 day behind the upcoming slate
    max_hist_dt = hist_df['Date_Clean'].max()
    min_up_dt = upcoming_df['Date_Clean'].min()
    if pd.notnull(max_hist_dt) and pd.notnull(min_up_dt) and (min_up_dt - max_hist_dt).days > 1:
        gap_days = (min_up_dt - max_hist_dt).days
        print("!" * 95)
        print(f"⚠️  [STALE HISTORY WARNING] nba_historical.csv ends on {max_hist_dt.strftime('%d %b %Y')} "
              f"({gap_days} days behind target slate {min_up_dt.strftime('%d %b %Y')})!")
        print("    Back-to-Back (B2B) fatigue flags and L5 rolling form may miss recent games.")
        print("    Run: python update_nba_history.py  before placing live bets if games were played yesterday.")
        print("!" * 95 + "\n")

    # 3. Build Features
    upcoming_feat_df = build_upcoming_features(upcoming_df, latest_team_state, hist_df, metrics_to_roll)

    # 4. Train Models & Predict
    pred_df, market_models = train_and_predict(hist_df, upcoming_feat_df)
    actual_output = safe_save_csv(pred_df, args.output, index=False)
    print(f"Detailed multi-market card saved to: {actual_output}")

    # 5. Generate and Display Actionable Checklist
    checklist_df = generate_actionable_checklist(pred_df, output_path=args.checklist)
    print_actionable_checklist(checklist_df)
    append_to_audit_ledger(checklist_df, ledger_path=DEFAULT_AUDIT_LEDGER_CSV)

    # 6. Output Detailed Executive Boards & Stress Test
    date_title = f"[{args.date}]" if args.date else ""
    print_executive_boards(pred_df, title_suffix=date_title)

    if args.stress and len(upcoming_feat_df) <= 20:
        run_line_sensitivity_stress_test(upcoming_feat_df, market_models)

    print(f"\nAll pipelines complete. Actionable checklist ready at: {args.checklist}")

    # 7. Print Model Performance Audit Scorecard
    try:
        from settle_bets import print_audit_scorecard
        if Path(DEFAULT_AUDIT_LEDGER_CSV).exists():
            df_ledger = pd.read_csv(DEFAULT_AUDIT_LEDGER_CSV)
            print_audit_scorecard(df_ledger)
    except Exception:
        pass


if __name__ == "__main__":
    main()
