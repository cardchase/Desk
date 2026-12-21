"""
build_uel_pipeline.py
========================================================================================
UEFA Europa League: Data Partitioning, Domain Tracking & 23-Feature Pipeline
========================================================================================
Implements:
- Law 1: Strict 300 Out-of-Sample Match Law (test_slate_300.csv vs train_slate.csv)
- Law 4: 9.0-Day Rest Saturation Ceiling & Ring Rust Alert
- Dynamic Elo tracking, Attack/Defense decay, and zero-leakage standard scaling
- Caching to domain_features_cache.npz
========================================================================================
"""

import sys
import os
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path("sports/soccer/leagues/europe/europa_league")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR = BASE_DIR / "research"
SCRIPTS_DIR = BASE_DIR / "scripts"

for d in [DATA_DIR, MODELS_DIR, REPORTS_DIR, RESEARCH_DIR, SCRIPTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# European Rivalry / Cross-Border High Familiarity Pairs
EURO_RIVALRIES = {
    frozenset(['Roma', 'Lazio']): 'Derby della Capitale in Europe',
    frozenset(['Sevilla', 'Real Betis']): 'Seville Derby in Europe',
    frozenset(['Arsenal', 'Chelsea']): 'London Derby European Final',
    frozenset(['Porto', 'Braga']): 'Portuguese Europa League Final',
    frozenset(['Ath Bilbao', 'Atl. Madrid']): 'Spanish Europa League Final',
    frozenset(['Man United', 'Liverpool']): 'Northwest Derby in Europe',
    frozenset(['Ajax', 'Feyenoord']): 'De Klassieker in Europe',
}

class EuropaLeagueDomainTracker:
    def __init__(self, k_base: float = 24.0, decay_lambda: float = 0.0035):
        self.k_base = k_base
        self.decay_lambda = decay_lambda
        self.elos = {}
        self.team_history = {}
        self.h2h = {}

    def get_elo(self, team: str) -> float:
        return self.elos.get(team, 1500.0)

    def get_raw_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        hist = self.team_history.get(team, [])
        if not hist:
            return 7.0
        prev_date = hist[-1]['date']
        return max(1.0, (current_date - prev_date).days)

    def get_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        # Law 4: The 9.0-Day Ceiling Law
        raw = self.get_raw_rest_days(team, current_date)
        return min(raw, 9.0)

    def get_team_stats(self, team: str, current_date: pd.Timestamp) -> dict:
        hist = self.team_history.get(team, [])
        if not hist:
            return {
                'att': 1.0, 'def': 1.0, 'mom_vel': 0.0, 'l5_diff': 0.0,
                'streak_unbeaten': 0, 'sh_ratio': 0.50
            }

        w_att, w_def, w_tot = 0.0, 0.0, 0.0
        sh_scored, tot_scored = 0, 0
        l5 = hist[-5:]

        for m in hist:
            dt_diff = (current_date - m['date']).days
            weight = math.exp(-self.decay_lambda * max(0, dt_diff))
            w_att += weight * m['scored']
            w_def += weight * m['conceded']
            w_tot += weight
            sh_scored += m.get('sh_scored', 0)
            tot_scored += m['scored']

        att = (w_att / w_tot) / 1.557 if w_tot > 0 else 1.0
        deff = (w_def / w_tot) / 1.253 if w_tot > 0 else 1.0

        if len(hist) >= 3:
            r1 = hist[-1]['scored'] - hist[-1]['conceded']
            r2 = hist[-2]['scored'] - hist[-2]['conceded']
            r3 = hist[-3]['scored'] - hist[-3]['conceded']
            mom_vel = (r1 * 0.5) + (r2 * 0.3) + (r3 * 0.2)
        else:
            mom_vel = 0.0

        l5_diff = sum(m['scored'] - m['conceded'] for m in l5) / max(len(l5), 1)

        streak = 0
        for m in reversed(hist):
            if m['scored'] >= m['conceded']:
                streak += 1
            else:
                break

        sh_ratio = (sh_scored / tot_scored) if tot_scored > 0 else 0.50

        return {
            'att': np.clip(att, 0.40, 2.80),
            'def': np.clip(deff, 0.40, 2.80),
            'mom_vel': np.clip(mom_vel, -4.0, 4.0),
            'l5_diff': np.clip(l5_diff, -3.0, 3.0),
            'streak_unbeaten': min(streak, 10),
            'sh_ratio': np.clip(sh_ratio, 0.10, 0.90)
        }

    def get_h2h_stats(self, home: str, away: str) -> dict:
        key = frozenset([home, away])
        matches = self.h2h.get(key, [])
        if not matches:
            return {'h2h_count': 0, 'h2h_goal_diff': 0.0, 'h2h_draw_smoothed': 0.177}

        gd = 0
        draws = 0
        for m in matches:
            if m['home'] == home:
                gd += (m['h_goals'] - m['a_goals'])
            else:
                gd += (m['a_goals'] - m['h_goals'])
            if m['h_goals'] == m['a_goals']:
                draws += 1

        draw_smooth = (draws + 1.0) / (len(matches) + 5.0)
        return {
            'h2h_count': len(matches),
            'h2h_goal_diff': gd / len(matches),
            'h2h_draw_smoothed': draw_smooth
        }

    def update(self, home: str, away: str, match_date: pd.Timestamp, h_goals: int, a_goals: int, sh_h: int = 0, sh_a: int = 0):
        # Update Elo
        r_h = self.get_elo(home)
        r_a = self.get_elo(away)
        home_adv = 65.0
        exp_h = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + home_adv)) / 400.0))
        act_h = 1.0 if h_goals > a_goals else (0.5 if h_goals == a_goals else 0.0)

        # Margin of victory multiplier
        mov = math.log(max(abs(h_goals - a_goals), 1) + 1.0)
        delta = self.k_base * mov * (act_h - exp_h)
        self.elos[home] = r_h + delta
        self.elos[away] = r_a - delta

        # Update team history
        if home not in self.team_history: self.team_history[home] = []
        if away not in self.team_history: self.team_history[away] = []

        self.team_history[home].append({'date': match_date, 'scored': h_goals, 'conceded': a_goals, 'sh_scored': sh_h})
        self.team_history[away].append({'date': match_date, 'scored': a_goals, 'conceded': h_goals, 'sh_scored': sh_a})

        # Update H2H
        key = frozenset([home, away])
        if key not in self.h2h: self.h2h[key] = []
        self.h2h[key].append({'home': home, 'away': away, 'h_goals': h_goals, 'a_goals': a_goals})

FEATURE_COLS = [
    'elo_diff', 'att_diff', 'def_diff', 'base_h', 'base_a',
    'mom_vel_h', 'mom_vel_a', 'mom_diff', 'l5_diff', 'streak_unbeaten_diff',
    'rest_h', 'rest_a', 'rest_diff', 'is_fatigued_away', 'both_congested',
    'is_derby', 'derby_elo_diff', 'parity_score', 'h2h_count', 'h2h_goal_diff',
    'h2h_draw_smoothed', 'combined_sh_ratio', 'high_tempo_match'
]

def compute_single_feature_vector(tracker: EuropaLeagueDomainTracker, home: str, away: str, current_date: pd.Timestamp) -> dict:
    elo_h = tracker.get_elo(home)
    elo_a = tracker.get_elo(away)
    is_derby = 1.0 if frozenset([home, away]) in EURO_RIVALRIES else 0.0
    elo_diff = (elo_h - elo_a) * (0.80 if is_derby == 1.0 else 1.0)
    derby_elo_diff = (elo_h - elo_a) * 0.80 if is_derby == 1.0 else 0.0

    st_h = tracker.get_team_stats(home, current_date)
    st_a = tracker.get_team_stats(away, current_date)

    rest_h = tracker.get_rest_days(home, current_date)
    rest_a = tracker.get_rest_days(away, current_date)
    rest_diff = rest_h - rest_a

    h2h = tracker.get_h2h_stats(home, away)
    base_h = max(0.2, 1.557 * st_h['att'] * st_a['def'] * (1.0 + elo_diff / 800.0))
    base_a = max(0.2, 1.253 * st_a['att'] * st_h['def'] * (1.0 - elo_diff / 800.0))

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
    print("=" * 90)
    print("🧬 STAGE 2: BUILDING UEFA EUROPA LEAGUE 23-FEATURE PHYSICAL PIPELINE")
    print("=" * 90)

    train_df = pd.read_csv(DATA_DIR / "train_slate.csv", low_memory=False)
    test_df = pd.read_csv(DATA_DIR / "test_slate_300.csv", low_memory=False)

    for df in [train_df, test_df]:
        df['Date_Clean'] = pd.to_datetime(df['Date'], format='%d %b %Y', errors='coerce')
        if df['Date_Clean'].isnull().sum() > 0:
            df['Date_Clean'] = df['Date_Clean'].fillna(pd.to_datetime(df['Date'], errors='coerce'))

    tracker = EuropaLeagueDomainTracker()

    # Process training fixtures
    train_features = []
    print(f"Rolling forward across {len(train_df):,} training fixtures...")
    for idx, r in train_df.iterrows():
        h, a = r['HomeTeam'], r['AwayTeam']
        dt = r['Date_Clean']
        feats = compute_single_feature_vector(tracker, h, a, dt)
        train_features.append(feats)

        # Update tracker after computing pre-match features
        sh_h = int(r.get('SH_HomeScore', 0)) if pd.notnull(r.get('SH_HomeScore')) else 0
        sh_a = int(r.get('SH_AwayScore', 0)) if pd.notnull(r.get('SH_AwayScore')) else 0
        tracker.update(h, a, dt, int(r['HG']), int(r['AG']), sh_h, sh_a)

    # Process test fixtures
    test_features = []
    print(f"Rolling forward across {len(test_df):,} test fixtures (Law 1)...")
    for idx, r in test_df.iterrows():
        h, a = r['HomeTeam'], r['AwayTeam']
        dt = r['Date_Clean']
        feats = compute_single_feature_vector(tracker, h, a, dt)
        test_features.append(feats)

        sh_h = int(r.get('SH_HomeScore', 0)) if pd.notnull(r.get('SH_HomeScore')) else 0
        sh_a = int(r.get('SH_AwayScore', 0)) if pd.notnull(r.get('SH_AwayScore')) else 0
        tracker.update(h, a, dt, int(r['HG']), int(r['AG']), sh_h, sh_a)

    X_train_raw = pd.DataFrame(train_features)[FEATURE_COLS].values
    X_test_raw = pd.DataFrame(test_features)[FEATURE_COLS].values

    y_h_train = train_df['HG'].values
    y_a_train = train_df['AG'].values
    y_h_test = test_df['HG'].values
    y_a_test = test_df['AG'].values

    # Zero-leakage scaling: fit strictly on train, transform test
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    cache_path = DATA_DIR / "domain_features_cache.npz"
    np.savez_compressed(
        cache_path,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        y_h_train=y_h_train,
        y_a_train=y_a_train,
        y_h_test=y_h_test,
        y_a_test=y_a_test,
        feature_cols=np.array(FEATURE_COLS)
    )

    print(f"✅ Successfully cached 23 scaled physical features to: {cache_path}")
    print(f"Train Shape: {X_train_scaled.shape} | Test Shape: {X_test_scaled.shape}")

if __name__ == '__main__':
    main()
