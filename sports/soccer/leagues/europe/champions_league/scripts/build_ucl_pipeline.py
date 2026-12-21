"""
build_ucl_pipeline.py
========================================================================================
UEFA Champions League: Data Cleansing, Partitioning & 23-Feature Domain Pipeline
========================================================================================
Implements:
- Law 1: The 300 Out-of-Sample Match Law (test_slate_300.csv vs train_slate.csv)
- Law 4: The 9.0-Day Rest Saturation Ceiling & Ring Rust Alert
- European Classic Rivalry Matrix & Cross-Border Travel Dynamics
- Zero-leakage chronological scaling and caching to domain_features_cache.npz
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league")
DATA_DIR = BASE_DIR / "data"
CLEAN_CSV = DATA_DIR / "champions_league_clean.csv"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"

# European Classic Rivalry Matrix (Matches with high tactical familiarity & compression)
EURO_CLASSIC_PAIRS = {
    frozenset(['Real Madrid', 'Bayern Munich']): 'European Classic',
    frozenset(['Real Madrid', 'Barcelona']): 'El Clasico Continental',
    frozenset(['Real Madrid', 'Atl. Madrid']): 'Madrid Derby European Final',
    frozenset(['Real Madrid', 'Liverpool']): 'European Final Rivalry',
    frozenset(['Real Madrid', 'Manchester City']): 'Modern Superclub Clash',
    frozenset(['Bayern Munich', 'Barcelona']): 'Powerhouse Rivalry',
    frozenset(['Inter', 'AC Milan']): 'Euroderby della Madonnina',
    frozenset(['Chelsea', 'Barcelona']): 'Historic Stamford Bridge Feud',
    frozenset(['Juventus', 'Real Madrid']): 'Mediterranean Classic',
    frozenset(['Arsenal', 'Bayern Munich']): 'North London vs Bavaria',
}

class ChampionsLeagueDomainTracker:
    def __init__(self, k_base: float = 24.0, decay_lambda: float = 0.0035):
        self.k_base = k_base
        self.decay_lambda = decay_lambda
        self.elo = {}
        self.last_match_date = {}
        self.match_history = {}
        self.h2h_history = {}

    def get_elo(self, team: str) -> float:
        return self.elo.get(team, 1500.0)

    def get_raw_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        last_d = self.last_match_date.get(team)
        if last_d is None or pd.isnull(last_d):
            return 7.0
        return float((current_date - last_d).total_seconds() / 86400.0)

    def get_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        """Law 4: Athletic recovery plateaus at 9.0 days; additional rest yields zero marginal advantage."""
        raw = self.get_raw_rest_days(team, current_date)
        return float(min(9.0, max(1.0, raw)))

    def get_team_stats(self, team: str, current_date: pd.Timestamp) -> dict:
        history = self.match_history.get(team, [])
        if not history:
            return {'att': 1.0, 'def': 1.0, 'mom_vel': 0.0, 'l5_diff': 0.0, 'streak_unbeaten': 0, 'sh_ratio': 0.50}

        w_att, w_def, w_tot = 0.0, 0.0, 0.0
        pts_list = []
        sh_scored, sh_conceded = 0, 0
        streak = 0
        broken_streak = False

        for m in reversed(history):
            days_ago = max(0.0, (current_date - m['date']).total_seconds() / 86400.0)
            weight = math.exp(-self.decay_lambda * days_ago)
            w_att += weight * m['scored']
            w_def += weight * m['conceded']
            w_tot += weight
            if len(pts_list) < 5:
                pts_list.append(m['points'])
            if m.get('sh_scored') is not None:
                sh_scored += m['sh_scored']
                sh_conceded += (m['conceded'] if m['conceded'] is not None else 1)
            if not broken_streak:
                if m['points'] >= 1:
                    streak += 1
                else:
                    broken_streak = True

        # Champions League continental averages: 1.66 Home Goals / 1.21 Away Goals
        att = (w_att / w_tot) / 1.44 if w_tot > 0 else 1.0
        deff = (w_def / w_tot) / 1.21 if w_tot > 0 else 1.0
        l5_diff = sum(pts_list) if pts_list else 5.0
        mom_vel = (pts_list[0] - pts_list[-1]) / max(1, len(pts_list) - 1) if len(pts_list) >= 2 else 0.0
        tot_sh = sh_scored + sh_conceded
        sh_ratio = (sh_scored / tot_sh) if tot_sh > 0 else 0.50

        return {
            'att': max(0.2, att), 'def': max(0.2, deff),
            'mom_vel': mom_vel, 'l5_diff': l5_diff,
            'streak_unbeaten': streak, 'sh_ratio': sh_ratio
        }

    def get_h2h_stats(self, home: str, away: str) -> dict:
        key = frozenset([home, away])
        h2h_list = self.h2h_history.get(key, [])
        if not h2h_list:
            return {'h2h_count': 0, 'h2h_goal_diff': 0.0, 'h2h_draw_smoothed': 0.205}
        recent = h2h_list[-5:]
        count = len(recent)
        diffs = [m['h_goals'] - m['a_goals'] if m['home'] == home else m['a_goals'] - m['h_goals'] for m in recent]
        draw_cnt = sum(1 for m in recent if m['h_goals'] == m['a_goals'])
        h2h_draw_smoothed = (draw_cnt + 5.0 * 0.205) / (count + 5.0)
        return {
            'h2h_count': count,
            'h2h_goal_diff': float(np.mean(diffs)),
            'h2h_draw_smoothed': h2h_draw_smoothed
        }

    def update(self, home: str, away: str, date: pd.Timestamp, h_goals: int, a_goals: int, sh_h: int = None, sh_a: int = None, home_adv: float = 65.0):
        r_h = self.get_elo(home)
        r_a = self.get_elo(away)
        exp_h = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + home_adv)) / 400.0))
        exp_a = 1.0 - exp_h

        if h_goals > a_goals: s_h, s_a, pts_h, pts_a = 1.0, 0.0, 3, 0
        elif h_goals == a_goals: s_h, s_a, pts_h, pts_a = 0.5, 0.5, 1, 1
        else: s_h, s_a, pts_h, pts_a = 0.0, 1.0, 0, 3

        goal_diff = abs(h_goals - a_goals)
        g_mult = 1.0 if goal_diff <= 1 else (1.5 if goal_diff == 2 else (1.75 + (goal_diff - 3) / 8.0))

        self.elo[home] = r_h + self.k_base * g_mult * (s_h - exp_h)
        self.elo[away] = r_a + self.k_base * g_mult * (s_a - exp_a)

        self.last_match_date[home] = date
        self.last_match_date[away] = date

        self.match_history.setdefault(home, []).append({'date': date, 'scored': h_goals, 'conceded': a_goals, 'sh_scored': sh_h, 'points': pts_h})
        self.match_history.setdefault(away, []).append({'date': date, 'scored': a_goals, 'conceded': h_goals, 'sh_scored': sh_a, 'points': pts_a})
        self.h2h_history.setdefault(frozenset([home, away]), []).append({'date': date, 'home': home, 'away': away, 'h_goals': h_goals, 'a_goals': a_goals})

FEATURE_COLS = [
    'elo_diff', 'att_diff', 'def_diff', 'base_h', 'base_a',
    'mom_vel_h', 'mom_vel_a', 'mom_diff', 'l5_diff', 'streak_unbeaten_diff',
    'rest_h', 'rest_a', 'rest_diff', 'is_fatigued_away', 'both_congested',
    'is_derby', 'derby_elo_diff', 'parity_score', 'h2h_count', 'h2h_goal_diff',
    'h2h_draw_smoothed', 'combined_sh_ratio', 'high_tempo_match'
]

def compute_single_feature_vector(tracker: ChampionsLeagueDomainTracker, home: str, away: str, current_date: pd.Timestamp) -> dict:
    elo_h = tracker.get_elo(home)
    elo_a = tracker.get_elo(away)
    is_derby = 1.0 if frozenset([home, away]) in EURO_CLASSIC_PAIRS else 0.0
    elo_diff = (elo_h - elo_a) * (0.80 if is_derby == 1.0 else 1.0)
    derby_elo_diff = (elo_h - elo_a) * 0.80 if is_derby == 1.0 else 0.0

    st_h = tracker.get_team_stats(home, current_date)
    st_a = tracker.get_team_stats(away, current_date)

    rest_h = tracker.get_rest_days(home, current_date)
    rest_a = tracker.get_rest_days(away, current_date)
    rest_diff = rest_h - rest_a

    h2h = tracker.get_h2h_stats(home, away)
    base_h = max(0.2, 1.66 * st_h['att'] * st_a['def'] * (1.0 + elo_diff / 800.0))
    base_a = max(0.2, 1.21 * st_a['att'] * st_h['def'] * (1.0 - elo_diff / 800.0))

    return {
        'elo_diff': elo_diff, 'att_diff': st_h['att'] - st_a['att'], 'def_diff': st_h['def'] - st_a['def'],
        'base_h': base_h, 'base_a': base_a,
        'mom_vel_h': st_h['mom_vel'], 'mom_vel_a': st_a['mom_vel'], 'mom_diff': st_h['mom_vel'] - st_a['mom_vel'],
        'l5_diff': st_h['l5_diff'] - st_a['l5_diff'], 'streak_unbeaten_diff': st_h['streak_unbeaten'] - st_a['streak_unbeaten'],
        'rest_h': rest_h, 'rest_a': rest_a, 'rest_diff': rest_diff,
        'is_fatigued_away': 1.0 if (rest_a <= 3.5 and rest_h >= 6.0) else 0.0,
        'both_congested': 1.0 if (rest_h <= 3.5 and rest_a <= 3.5) else 0.0,
        'is_derby': is_derby, 'derby_elo_diff': derby_elo_diff,
        'parity_score': 1.0 / (1.0 + abs(elo_diff) / 100.0),
        'h2h_count': h2h['h2h_count'], 'h2h_goal_diff': h2h['h2h_goal_diff'], 'h2h_draw_smoothed': h2h['h2h_draw_smoothed'],
        'combined_sh_ratio': (st_h['sh_ratio'] + st_a['sh_ratio']) / 2.0,
        'high_tempo_match': 1.0 if (st_h['sh_ratio'] >= 0.58 and st_a['sh_ratio'] >= 0.58) else 0.0
    }

def main():
    print("=" * 95)
    print("⚽ BUILDING UEFA CHAMPIONS LEAGUE PRODUCTION PIPELINE")
    print("=" * 95)

    df = pd.read_csv(CLEAN_CSV)
    df = df[df['Is_Completed'] == True].copy()
    df['Date_Parsed'] = pd.to_datetime(df['Date_Parsed'], errors='coerce')
    df = df.dropna(subset=['Date_Parsed', 'FT_HomeScore', 'FT_AwayScore']).copy()
    df = df.sort_values(['Date_Parsed', 'Time'], ascending=[True, True], na_position='last').reset_index(drop=True)

    total_valid = len(df)
    n_test = 300
    n_train = total_valid - n_test
    print(f"Total completed matches: {total_valid:,}")
    print(f"Train matches: {n_train:,} | Test matches: {n_test}")

    train_df = df.iloc[:n_train].copy().reset_index(drop=True)
    test_df = df.iloc[n_train:].copy().reset_index(drop=True)

    # Verify zero leakage
    train_keys = set(train_df['URL'].dropna())
    test_keys = set(test_df['URL'].dropna())
    overlap = train_keys & test_keys
    print(f"Zero-Leakage Verification: Overlap Keys = {len(overlap)} (Must be 0)")
    assert len(overlap) == 0, "FATAL: Overlap detected between train and test slates!"

    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    print(f"✅ Saved train slate ({len(train_df)} matches) to: {TRAIN_CSV}")
    print(f"✅ Saved test slate 300 ({len(test_df)} matches) to: {TEST_CSV}")
    print(f"   Test Slate Date Horizon: {test_df['Date_Parsed'].min().strftime('%Y-%m-%d')} to {test_df['Date_Parsed'].max().strftime('%Y-%m-%d')}")

    # Chronological feature extraction
    tracker = ChampionsLeagueDomainTracker()
    X_train_list, y_h_train, y_a_train = [], [], []

    print("\nExtracting features chronologically across training corpus...")
    for idx, r in train_df.iterrows():
        h = str(r['HomeTeam']).strip()
        a = str(r['AwayTeam']).strip()
        dt = r['Date_Parsed']
        hg = int(r['FT_HomeScore'])
        ag = int(r['FT_AwayScore'])

        f_vec = compute_single_feature_vector(tracker, h, a, dt)
        X_train_list.append([f_vec[c] for c in FEATURE_COLS])
        y_h_train.append(hg)
        y_a_train.append(ag)

        sh_h = int(r['SH_HomeScore']) if pd.notnull(r.get('SH_HomeScore')) else None
        sh_a = int(r['SH_AwayScore']) if pd.notnull(r.get('SH_AwayScore')) else None
        tracker.update(h, a, dt, hg, ag, sh_h, sh_a)

    print("Extracting features chronologically across out-of-sample test slate (N=300)...")
    X_test_list, y_h_test, y_a_test = [], [], []
    for idx, r in test_df.iterrows():
        h = str(r['HomeTeam']).strip()
        a = str(r['AwayTeam']).strip()
        dt = r['Date_Parsed']
        hg = int(r['FT_HomeScore'])
        ag = int(r['FT_AwayScore'])

        f_vec = compute_single_feature_vector(tracker, h, a, dt)
        X_test_list.append([f_vec[c] for c in FEATURE_COLS])
        y_h_test.append(hg)
        y_a_test.append(ag)

        sh_h = int(r['SH_HomeScore']) if pd.notnull(r.get('SH_HomeScore')) else None
        sh_a = int(r['SH_AwayScore']) if pd.notnull(r.get('SH_AwayScore')) else None
        tracker.update(h, a, dt, hg, ag, sh_h, sh_a)

    X_train_raw = np.array(X_train_list, dtype=np.float32)
    X_test_raw = np.array(X_test_list, dtype=np.float32)
    y_h_train_arr = np.array(y_h_train, dtype=np.float32)
    y_a_train_arr = np.array(y_a_train, dtype=np.float32)
    y_h_test_arr = np.array(y_h_test, dtype=np.float32)
    y_a_test_arr = np.array(y_a_test, dtype=np.float32)

    # Standard scaling fit strictly on train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    np.savez_compressed(
        CACHE_NPZ,
        X_train=X_train_scaled,
        X_train_raw=X_train_raw,
        X_test=X_test_scaled,
        X_test_raw=X_test_raw,
        y_h_train=y_h_train_arr,
        y_a_train=y_a_train_arr,
        y_h_test=y_h_test_arr,
        y_a_test=y_a_test_arr,
        feature_cols=FEATURE_COLS
    )
    print(f"\n✅ Cached 23 domain features to: {CACHE_NPZ}")
    print(f"   X_train shape: {X_train_scaled.shape} | X_test shape: {X_test_scaled.shape}")
    print("=" * 95)
    print("🚀 UCL PIPELINE BUILD COMPLETE & VERIFIED")
    print("=" * 95)

if __name__ == '__main__':
    main()
