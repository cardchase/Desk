"""
build_bundesliga_pipeline.py
========================================================================================
German Bundesliga: Data Cleansing, 3-Way Chronological Partitioning & 23-Feature Domain Pipeline
========================================================================================
Implements:
- Institutional 3-Way Chronological Split:
  * Train Slate (Matches 1 .. N-600): Fit base models and StandardScaler
  * Validation Slate (Matches N-599 .. N-300): Hyperparameter tuning & model selection
  * Blind Holdout Vault (Latest 300 Matches): Pure out-of-sample test evaluation
- Eliminates venue-asymmetric baseline normalization bias (pooled overall mean 1.511)
- Eliminates newly promoted club 1500 Elo inflation (calibrated 1385.0 relegation-zone prior)
- Law 4: Recovery saturation plateaus at 9.0 days
- Serializes fitted StandardScaler to models/scaler.joblib for live inference parity
- Caches standardized domain features to data/domain_features_cache.npz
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
import joblib

BASE_DIR = Path("sports/soccer/leagues/germany/bundesliga")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR = BASE_DIR / "research"
SCRIPTS_DIR = BASE_DIR / "scripts"

for d in [DATA_DIR, MODELS_DIR, REPORTS_DIR, RESEARCH_DIR, SCRIPTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CLEAN_CSV = DATA_DIR / "bundesliga_clean.csv"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
VAL_CSV = DATA_DIR / "val_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
SCALER_PATH = MODELS_DIR / "scaler.joblib"

# Classic German Rivalries & Regional Derbies
BUNDESLIGA_RIVALRIES = {
    frozenset(['Bayern Munich', 'Dortmund']): 'Der Klassiker',
    frozenset(['Dortmund', 'Schalke']): 'Revierderby',
    frozenset(['FC Koln', 'B. Monchengladbach']): 'Rheinderby',
    frozenset(['1. FC Koln', 'Borussia Monchengladbach']): 'Rheinderby',
    frozenset(['Bayer Leverkusen', 'FC Koln']): 'Kleines Rheinderby',
    frozenset(['Bayer Leverkusen', '1. FC Koln']): 'Kleines Rheinderby',
    frozenset(['Werder Bremen', 'Hamburger SV']): 'Nordderby',
    frozenset(['Dortmund', 'B. Monchengladbach']): 'Borussen-Derby',
    frozenset(['Borussia Dortmund', 'Borussia Monchengladbach']): 'Borussen-Derby',
    frozenset(['Stuttgart', 'Freiburg']): 'Baden-Wurttemberg-Derby',
    frozenset(['VfB Stuttgart', 'SC Freiburg']): 'Baden-Wurttemberg-Derby',
    frozenset(['Stuttgart', 'Hoffenheim']): 'Schwaben-Hoffenheim Derby',
    frozenset(['Union Berlin', 'Hertha Berlin']): 'Berliner Derby',
    frozenset(['Eintracht Frankfurt', 'Darmstadt']): 'Hessen-Derby',
    frozenset(['Bayern Munich', 'Stuttgart']): 'Sudderby',
    frozenset(['Bayern Munich', 'VfB Stuttgart']): 'Sudderby',
    frozenset(['Bayern Munich', 'Nurnberg']): 'Bayerisches Derby',
    frozenset(['RB Leipzig', 'Dortmund']): 'Modern Title Clash',
    frozenset(['RB Leipzig', 'Bayern Munich']): 'Modern Title Clash',
}

class BundesligaDomainTracker:
    def __init__(self, k_base: float = 24.0, decay_lambda: float = 0.0035, league_mean: float = 1.511):
        self.k_base = k_base
        self.decay_lambda = decay_lambda
        self.league_mean = league_mean
        self.elos = {}
        self.team_history = {}
        self.h2h = {}

    def get_elo(self, team: str) -> float:
        if team not in self.elos:
            # Promoted club initialization at 1385.0 once initial season is seeded
            return 1385.0 if len(self.elos) > 18 else 1500.0
        return self.elos[team]

    def get_raw_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        hist = self.team_history.get(team, [])
        if not hist:
            return 7.0
        prev_date = hist[-1]['date']
        return max(1.0, float((current_date - prev_date).total_seconds() / 86400.0))

    def get_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        """Law 4: Recovery plateaus at 9.0 days; beyond 9.0 days is ring rust / saturation."""
        raw = self.get_raw_rest_days(team, current_date)
        return float(min(9.0, max(1.0, raw)))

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
            dt_diff = max(0.0, (current_date - m['date']).total_seconds() / 86400.0)
            weight = math.exp(-self.decay_lambda * dt_diff)
            w_att += weight * m['scored']
            w_def += weight * m['conceded']
            w_tot += weight
            sh_scored += m.get('sh_scored', 0)
            tot_scored += m['scored']

        # Venue-Symmetric Normalization: normalize pooled goals by overall league mean (1.511)
        att = (w_att / w_tot) / self.league_mean if w_tot > 0 else 1.0
        deff = (w_def / w_tot) / self.league_mean if w_tot > 0 else 1.0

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
            'att': float(np.clip(att, 0.35, 3.0)),
            'def': float(np.clip(deff, 0.35, 3.0)),
            'mom_vel': float(np.clip(mom_vel, -4.0, 4.0)),
            'l5_diff': float(np.clip(l5_diff, -3.5, 3.5)),
            'streak_unbeaten': min(streak, 12),
            'sh_ratio': float(np.clip(sh_ratio, 0.10, 0.90))
        }

    def get_h2h_stats(self, home: str, away: str) -> dict:
        key = frozenset([home, away])
        matches = self.h2h.get(key, [])
        if not matches:
            return {'h2h_count': 0, 'h2h_goal_diff': 0.0, 'h2h_draw_smoothed': 0.236}

        recent = matches[-6:]
        count = len(recent)
        diffs = [m['h_goals'] - m['a_goals'] if m['home'] == home else m['a_goals'] - m['h_goals'] for m in recent]
        draw_cnt = sum(1 for m in recent if m['h_goals'] == m['a_goals'])
        draw_smooth = (draw_cnt + 5.0 * 0.236) / (count + 5.0)

        return {
            'h2h_count': count,
            'h2h_goal_diff': float(np.mean(diffs)),
            'h2h_draw_smoothed': float(draw_smooth)
        }

    def update(self, home: str, away: str, match_date: pd.Timestamp, h_goals: int, a_goals: int, sh_h: int = 0, sh_a: int = 0):
        r_h = self.get_elo(home)
        r_a = self.get_elo(away)
        home_adv = 65.0
        exp_h = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + home_adv)) / 400.0))
        act_h = 1.0 if h_goals > a_goals else (0.5 if h_goals == a_goals else 0.0)

        diff_goals = abs(h_goals - a_goals)
        mov = math.log(max(1, diff_goals) + 1.0)
        self.elos[home] = r_h + self.k_base * mov * (act_h - exp_h)
        self.elos[away] = r_a + self.k_base * mov * ((1.0 - act_h) - (1.0 - exp_h))

        if home not in self.team_history: self.team_history[home] = []
        if away not in self.team_history: self.team_history[away] = []
        self.team_history[home].append({'date': match_date, 'scored': h_goals, 'conceded': a_goals, 'sh_scored': sh_h})
        self.team_history[away].append({'date': match_date, 'scored': a_goals, 'conceded': h_goals, 'sh_scored': sh_a})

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

def compute_single_feature_vector(tracker: BundesligaDomainTracker, home: str, away: str, current_date: pd.Timestamp) -> dict:
    elo_h = tracker.get_elo(home)
    elo_a = tracker.get_elo(away)
    is_derby = 1.0 if frozenset([home, away]) in BUNDESLIGA_RIVALRIES else 0.0
    elo_diff = (elo_h - elo_a) * (0.80 if is_derby == 1.0 else 1.0)
    derby_elo_diff = (elo_h - elo_a) * 0.80 if is_derby == 1.0 else 0.0

    st_h = tracker.get_team_stats(home, current_date)
    st_a = tracker.get_team_stats(away, current_date)

    rest_h = tracker.get_rest_days(home, current_date)
    rest_a = tracker.get_rest_days(away, current_date)
    rest_diff = rest_h - rest_a

    h2h = tracker.get_h2h_stats(home, away)
    base_h = max(0.2, 1.689 * st_h['att'] * st_a['def'] * (1.0 + elo_diff / 800.0))
    base_a = max(0.2, 1.333 * st_a['att'] * st_h['def'] * (1.0 - elo_diff / 800.0))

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
        'high_tempo_match': 1.0 if (st_h['sh_ratio'] >= 0.55 and st_a['sh_ratio'] >= 0.55) else 0.0
    }

def main():
    print("=" * 95)
    print("🇩🇪 BUILDING GERMAN BUNDESLIGA 3-WAY WALK-FORWARD PIPELINE")
    print("=" * 95)

    df = pd.read_csv(CLEAN_CSV, low_memory=False)
    df['Date_Clean'] = pd.to_datetime(df['Date'], format='%d %b %Y', errors='coerce')
    df['Time_Clean'] = df['Time'].fillna('15:30').astype(str)

    df = df.dropna(subset=['Date_Clean', 'FT_HomeScore', 'FT_AwayScore']).copy()
    df['FT_HomeScore'] = df['FT_HomeScore'].astype(int)
    df['FT_AwayScore'] = df['FT_AwayScore'].astype(int)

    df = df.sort_values(by=['Date_Clean', 'Time_Clean', 'HomeTeam']).reset_index(drop=True)
    total_valid = len(df)
    n_test = 300
    n_val = 300
    n_train = total_valid - n_test - n_val

    print(f"Total completed matches: {total_valid:,}")
    print(f"1. Train Slate (1 .. N-600)          : {n_train:,} matches (Base Model Training & Scaler Fitting)")
    print(f"2. Validation Slate (N-599 .. N-300) : {n_val:,} matches (Hyperparameter & Threshold Tuning)")
    print(f"3. 🔒 Blind Holdout Vault (Latest 300): {n_test:,} matches (Untouchable True OOS Evaluation)")

    train_df = df.iloc[:n_train].copy().reset_index(drop=True)
    val_df = df.iloc[n_train:n_train+n_val].copy().reset_index(drop=True)
    test_df = df.iloc[n_train+n_val:].copy().reset_index(drop=True)

    train_df.to_csv(TRAIN_CSV, index=False)
    val_df.to_csv(VAL_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    print(f"✅ Saved train_slate.csv ({len(train_df)}), val_slate.csv ({len(val_df)}), test_slate_300.csv ({len(test_df)}).")

    # Chronological feature replay across all matches with zero leakage
    print("\n--- STAGE 2: DOMAIN FEATURE GENERATION WITH ZERO TARGET LEAKAGE ---")
    tracker = BundesligaDomainTracker()

    def process_partition(sub_df):
        x_list, y_hg, y_ag = [], [], []
        for idx, row in sub_df.iterrows():
            home, away = str(row['HomeTeam']), str(row['AwayTeam'])
            m_date = pd.to_datetime(row['Date_Clean'])
            h_g, a_g = int(row['FT_HomeScore']), int(row['FT_AwayScore'])
            sh_h = int(row['SH_HomeScore']) if pd.notna(row.get('SH_HomeScore')) else 0
            sh_a = int(row['SH_AwayScore']) if pd.notna(row.get('SH_AwayScore')) else 0

            # Compute features strictly BEFORE match outcome update
            f_vec = compute_single_feature_vector(tracker, home, away, m_date)
            x_list.append([f_vec[c] for c in FEATURE_COLS])
            y_hg.append(h_g)
            y_ag.append(a_g)

            tracker.update(home, away, m_date, h_g, a_g, sh_h, sh_a)

        return np.array(x_list, dtype=np.float32), np.array(y_hg, dtype=np.int32), np.array(y_ag, dtype=np.int32)

    X_train_raw, y_train_hg, y_train_ag = process_partition(train_df)
    X_val_raw, y_val_hg, y_val_ag = process_partition(val_df)
    X_test_raw, y_test_hg, y_test_ag = process_partition(test_df)

    # Standardize Features (Fitted EXCLUSIVELY on Train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    joblib.dump(scaler, SCALER_PATH)
    print(f"✅ Serialized fitted StandardScaler to: {SCALER_PATH}")
    print(f"X_train shape: {X_train_scaled.shape} | X_val shape: {X_val_scaled.shape} | X_test shape: {X_test_scaled.shape}")

    # Cache to NPZ
    np.savez_compressed(
        CACHE_NPZ,
        X_train_raw=X_train_raw,
        X_train_scaled=X_train_scaled,
        X_val_raw=X_val_raw,
        X_val_scaled=X_val_scaled,
        X_test_raw=X_test_raw,
        X_test_scaled=X_test_scaled,
        y_train_hg=y_train_hg,
        y_train_ag=y_train_ag,
        y_val_hg=y_val_hg,
        y_val_ag=y_val_ag,
        y_test_hg=y_test_hg,
        y_test_ag=y_test_ag,
        feature_names=np.array(FEATURE_COLS),
        train_dates=train_df['Date_Clean'].astype(str).values,
        val_dates=val_df['Date_Clean'].astype(str).values,
        test_dates=test_df['Date_Clean'].astype(str).values,
        train_home=train_df['HomeTeam'].values,
        train_away=train_df['AwayTeam'].values,
        val_home=val_df['HomeTeam'].values,
        val_away=val_df['AwayTeam'].values,
        test_home=test_df['HomeTeam'].values,
        test_away=test_df['AwayTeam'].values
    )
    print(f"✅ Successfully cached domain features to: {CACHE_NPZ}")
    print("=" * 95)

if __name__ == '__main__':
    main()
