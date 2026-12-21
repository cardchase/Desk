import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import math

TRAIN_CSV = Path(r"D:\Project\Desk\sports\soccer\test_football\data\train_slate.csv")
MODELS_DIR = Path(r"D:\Project\Desk\sports\soccer\test_football\models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

class HistoricalTracker:
    def __init__(self, decay_lambda=0.0035):
        self.decay_lambda = decay_lambda
        self.team_history = {}
        self.elo = {}
        self.last_match_date = {}

    def get_elo(self, team: str) -> float:
        return self.elo.get(team, 1500.0)

    def get_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        last_dt = self.last_match_date.get(team)
        if last_dt is None or pd.isnull(last_dt):
            return 7.0
        diff = (current_date - last_dt).days
        return float(max(2.0, min(21.0, diff)))

    def get_ratings(self, team: str, current_date: pd.Timestamp):
        matches = self.team_history.get(team, [])
        if not matches:
            return 1.0, 1.0, 1.2
        att_w, def_w, w_sum = 0.0, 0.0, 0.0
        recent_g = []
        for dt, gf, ga, is_home in reversed(matches):
            days_ago = max(0.0, (current_date - dt).days)
            w = math.exp(-self.decay_lambda * days_ago)
            norm_gf = (gf / 1.35) if is_home else (gf / 0.95)
            norm_ga = (ga / 0.95) if is_home else (ga / 1.35)
            att_w += w * norm_gf
            def_w += w * norm_ga
            w_sum += w
            if len(recent_g) < 5:
                recent_g.append(gf)
        att = max(0.4, min(2.5, att_w / w_sum)) if w_sum > 0 else 1.0
        def_r = max(0.4, min(2.5, def_w / w_sum)) if w_sum > 0 else 1.0
        l5 = float(np.mean(recent_g)) if recent_g else 1.2
        return att, def_r, l5

    def update(self, h_team, a_team, dt, h_goals, a_goals):
        self.team_history.setdefault(h_team, []).append((dt, h_goals, a_goals, True))
        self.team_history.setdefault(a_team, []).append((dt, a_goals, h_goals, False))
        self.last_match_date[h_team] = dt
        self.last_match_date[a_team] = dt
        elo_h = self.get_elo(h_team)
        elo_a = self.get_elo(a_team)
        e_h = 1.0 / (1.0 + 10.0 ** ((elo_a - (elo_h + 60.0)) / 400.0))
        s_h = 1.0 if h_goals > a_goals else (0.5 if h_goals == a_goals else 0.0)
        self.elo[h_team] = elo_h + 20.0 * (s_h - e_h)
        self.elo[a_team] = elo_a + 20.0 * ((1.0 - s_h) - (1.0 - e_h))

print("Replaying historical tracker to build feature dataset...")
train_df = pd.read_csv(TRAIN_CSV)
train_df['Date_Clean'] = pd.to_datetime(train_df['Date_Clean'])
train_df = train_df.sort_values('Date_Clean').reset_index(drop=True)

tracker = HistoricalTracker()
train_samples = []

for k, row in train_df.iterrows():
    h = str(row['HomeTeam']).strip()
    a = str(row['AwayTeam']).strip()
    dt = row['Date_Clean']
    comp = row['Canonical_Competition']
    h_g = int(row['FT_HomeScore'])
    a_g = int(row['FT_AwayScore'])
    tot_g = h_g + a_g

    elo_h = tracker.get_elo(h)
    elo_a = tracker.get_elo(a)
    att_h, def_h, l5_h = tracker.get_ratings(h, dt)
    att_a, def_a, l5_a = tracker.get_ratings(a, dt)
    rest_h = tracker.get_rest_days(h, dt)
    rest_a = tracker.get_rest_days(a, dt)
    is_serie_a = 1 if comp == 'Serie A' else 0

    base_h = max(0.4, 1.48 * att_h * def_a * (1.0 + (elo_h - elo_a) / 1000.0))
    base_a = max(0.4, 1.05 * att_a * def_h * (1.0 - (elo_h - elo_a) / 1000.0))
    base_tot = base_h + base_a

    odds_btts_no = row.get('BTTS_No')
    if pd.notnull(odds_btts_no) and float(odds_btts_no) >= 1.80:
        o = float(odds_btts_no)
        won = (h_g == 0 or a_g == 0)
        p_btts_no_approx = math.exp(-base_h) + math.exp(-base_a) - math.exp(-base_tot)
        p_btts_no_approx = max(0.05, min(0.95, p_btts_no_approx))
        ev_gen = (p_btts_no_approx * o) - 1.0

        train_samples.append({
            'is_btts_no': 1, 'odds': o, 'imp_prob': 1.0 / o, 'p_gen': p_btts_no_approx, 'ev_gen': ev_gen,
            'elo_diff': elo_h - elo_a, 'att_h': att_h, 'def_h': def_h, 'att_a': att_a, 'def_a': def_a,
            'def_mult': def_h * def_a, 'l5_diff': l5_h - l5_a, 'rest_diff': rest_h - rest_a,
            'is_serie_a': is_serie_a, 'base_tot': base_tot, 'won': 1 if won else 0
        })

    odds_u25 = row.get('OU25_Under')
    if pd.notnull(odds_u25) and float(odds_u25) >= 1.80:
        o = float(odds_u25)
        won = (tot_g < 2.5)
        p_u25_approx = math.exp(-base_tot) * (1.0 + base_tot + (base_tot**2) / 2.0)
        p_u25_approx = max(0.05, min(0.95, p_u25_approx))
        ev_gen = (p_u25_approx * o) - 1.0

        train_samples.append({
            'is_btts_no': 0, 'odds': o, 'imp_prob': 1.0 / o, 'p_gen': p_u25_approx, 'ev_gen': ev_gen,
            'elo_diff': elo_h - elo_a, 'att_h': att_h, 'def_h': def_h, 'att_a': att_a, 'def_a': def_a,
            'def_mult': def_h * def_a, 'l5_diff': l5_h - l5_a, 'rest_diff': rest_h - rest_a,
            'is_serie_a': is_serie_a, 'base_tot': base_tot, 'won': 1 if won else 0
        })

    tracker.update(h, a, dt, h_g, a_g)

df_train_samples = pd.DataFrame(train_samples)
feature_cols = [
    'is_btts_no', 'odds', 'imp_prob', 'p_gen', 'ev_gen',
    'elo_diff', 'att_h', 'def_h', 'att_a', 'def_a', 'def_mult',
    'l5_diff', 'rest_diff', 'is_serie_a', 'base_tot'
]

X_train = df_train_samples[feature_cols].values
y_train = df_train_samples['won'].values

mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    alpha=0.01,
    learning_rate_init=0.001,
    max_iter=200,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=10
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
mlp.fit(X_train_scaled, y_train)

# Save artifacts
joblib.dump(mlp, MODELS_DIR / "nn_edge_detector.joblib")
joblib.dump(scaler, MODELS_DIR / "nn_edge_scaler.joblib")
joblib.dump(tracker, MODELS_DIR / "historical_tracker_state.joblib")
print("✅ Successfully trained and serialized:")
print(f"  - {MODELS_DIR / 'nn_edge_detector.joblib'}")
print(f"  - {MODELS_DIR / 'nn_edge_scaler.joblib'}")
print(f"  - {MODELS_DIR / 'historical_tracker_state.joblib'}")

