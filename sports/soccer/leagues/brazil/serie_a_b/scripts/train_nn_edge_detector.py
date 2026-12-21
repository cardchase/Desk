import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import math

TRAIN_CSV = Path(r"D:\Project\Desk\sports\soccer\test_football\data\train_slate.csv")
TEST_CSV = Path(r"D:\Project\Desk\sports\soccer\test_football\data\test_slate_2months.csv")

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

print("Step 1: Extracting features from 14,175 historical matches...")
train_df = pd.read_csv(TRAIN_CSV)
train_df['Date_Clean'] = pd.to_datetime(train_df['Date_Clean'])
train_df = train_df.sort_values('Date_Clean').reset_index(drop=True)

test_df = pd.read_csv(TEST_CSV)
test_df['Date_Clean'] = pd.to_datetime(test_df['Date_Clean'])
test_df = test_df.sort_values('Date_Clean').reset_index(drop=True)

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

    # BTTS No candidate
    odds_btts_no = row.get('BTTS_No')
    if pd.notnull(odds_btts_no) and float(odds_btts_no) >= 1.80:
        o = float(odds_btts_no)
        won = (h_g == 0 or a_g == 0)
        p_btts_no_approx = math.exp(-base_h) + math.exp(-base_a) - math.exp(-base_tot)
        p_btts_no_approx = max(0.05, min(0.95, p_btts_no_approx))
        ev_gen = (p_btts_no_approx * o) - 1.0

        train_samples.append({
            'is_btts_no': 1,
            'odds': o,
            'imp_prob': 1.0 / o,
            'p_gen': p_btts_no_approx,
            'ev_gen': ev_gen,
            'elo_diff': elo_h - elo_a,
            'att_h': att_h, 'def_h': def_h, 'att_a': att_a, 'def_a': def_a,
            'def_mult': def_h * def_a,
            'l5_diff': l5_h - l5_a,
            'rest_diff': rest_h - rest_a,
            'is_serie_a': is_serie_a,
            'base_tot': base_tot,
            'won': 1 if won else 0
        })

    # Under 2.5 candidate
    odds_u25 = row.get('OU25_Under')
    if pd.notnull(odds_u25) and float(odds_u25) >= 1.80:
        o = float(odds_u25)
        won = (tot_g < 2.5)
        p_u25_approx = math.exp(-base_tot) * (1.0 + base_tot + (base_tot**2) / 2.0)
        p_u25_approx = max(0.05, min(0.95, p_u25_approx))
        ev_gen = (p_u25_approx * o) - 1.0

        train_samples.append({
            'is_btts_no': 0,
            'odds': o,
            'imp_prob': 1.0 / o,
            'p_gen': p_u25_approx,
            'ev_gen': ev_gen,
            'elo_diff': elo_h - elo_a,
            'att_h': att_h, 'def_h': def_h, 'att_a': att_a, 'def_a': def_a,
            'def_mult': def_h * def_a,
            'l5_diff': l5_h - l5_a,
            'rest_diff': rest_h - rest_a,
            'is_serie_a': is_serie_a,
            'base_tot': base_tot,
            'won': 1 if won else 0
        })

    tracker.update(h, a, dt, h_g, a_g)

df_train_samples = pd.DataFrame(train_samples)
print(f"Training set: {len(df_train_samples):,} candidate bets (Odds >= 1.80)")

feature_cols = [
    'is_btts_no', 'odds', 'imp_prob', 'p_gen', 'ev_gen',
    'elo_diff', 'att_h', 'def_h', 'att_a', 'def_a', 'def_mult',
    'l5_diff', 'rest_diff', 'is_serie_a', 'base_tot'
]

X_train = df_train_samples[feature_cols].values
y_train = df_train_samples['won'].values

print("Step 2: Training Deep Neural Network (MLPClassifier)...")
# Multilayer Perceptron: 64 -> 32 architecture with L2 penalty alpha=0.01 and early stopping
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
print(f"Neural Network trained successfully in {mlp.n_iter_} iterations.")

print("\nStep 3: Sequential Walk-Forward Out-of-Sample Evaluation on 186 Test Matches...")
test_candidate_bets = []

for k, row in test_df.iterrows():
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

    # BTTS No candidate
    odds_btts_no = row.get('BTTS_No')
    if pd.notnull(odds_btts_no) and float(odds_btts_no) >= 1.80:
        o = float(odds_btts_no)
        won = (h_g == 0 or a_g == 0)
        p_btts_no_approx = math.exp(-base_h) + math.exp(-base_a) - math.exp(-base_tot)
        p_btts_no_approx = max(0.05, min(0.95, p_btts_no_approx))
        ev_gen = (p_btts_no_approx * o) - 1.0

        feat_vec = np.array([[
            1, o, 1.0 / o, p_btts_no_approx, ev_gen,
            elo_h - elo_a, att_h, def_h, att_a, def_a, def_h * def_a,
            l5_h - l5_a, rest_h - rest_a, is_serie_a, base_tot
        ]])
        feat_scaled = scaler.transform(feat_vec)
        nn_p_win = float(mlp.predict_proba(feat_scaled)[0, 1])
        nn_ev = (nn_p_win * o) - 1.0

        test_candidate_bets.append({
            'date': dt.strftime('%Y-%m-%d'),
            'match': f"{h} vs {a}",
            'comp': comp,
            'market': 'BTTS No',
            'odds': o,
            'p_gen': p_btts_no_approx,
            'ev_gen': ev_gen,
            'nn_p_win': nn_p_win,
            'nn_ev': nn_ev,
            'won': won,
            'pnl': (o - 1.0) if won else -1.0
        })

    # Under 2.5 candidate
    odds_u25 = row.get('OU25_Under')
    if pd.notnull(odds_u25) and float(odds_u25) >= 1.80:
        o = float(odds_u25)
        won = (tot_g < 2.5)
        p_u25_approx = math.exp(-base_tot) * (1.0 + base_tot + (base_tot**2) / 2.0)
        p_u25_approx = max(0.05, min(0.95, p_u25_approx))
        ev_gen = (p_u25_approx * o) - 1.0

        feat_vec = np.array([[
            0, o, 1.0 / o, p_u25_approx, ev_gen,
            elo_h - elo_a, att_h, def_h, att_a, def_a, def_h * def_a,
            l5_h - l5_a, rest_h - rest_a, is_serie_a, base_tot
        ]])
        feat_scaled = scaler.transform(feat_vec)
        nn_p_win = float(mlp.predict_proba(feat_scaled)[0, 1])
        nn_ev = (nn_p_win * o) - 1.0

        test_candidate_bets.append({
            'date': dt.strftime('%Y-%m-%d'),
            'match': f"{h} vs {a}",
            'comp': comp,
            'market': 'Under 2.5',
            'odds': o,
            'p_gen': p_u25_approx,
            'ev_gen': ev_gen,
            'nn_p_win': nn_p_win,
            'nn_ev': nn_ev,
            'won': won,
            'pnl': (o - 1.0) if won else -1.0
        })

    tracker.update(h, a, dt, h_g, a_g)

df_test_bets = pd.DataFrame(test_candidate_bets)
print(f"Total test candidate bets (odds >= 1.80): {len(df_test_bets)}")
print(f"Unfiltered win rate: {df_test_bets['won'].mean()*100:.2f}% | Blind PnL: {df_test_bets['pnl'].sum():+.2f}u | Blind ROI: {df_test_bets['pnl'].sum()/len(df_test_bets)*100:+.2f}%\n")

print("=== NEURAL NETWORK EDGE FILTER RESULTS (ODDS >= 1.80) ===")
print("Evaluating across different NN Confidence / NN EV thresholds:")

for nn_ev_t in [0.0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15]:
    sub = df_test_bets[df_test_bets['nn_ev'] >= nn_ev_t]
    if len(sub) > 0:
        w_rate = sub['won'].mean() * 100
        pnl = sub['pnl'].sum()
        roi = pnl / len(sub) * 100
        print(f"NN EV >= {nn_ev_t*100:4.1f}% | Bets: {len(sub):3d} | Win Rate: {w_rate:5.1f}% | Net PnL: {pnl:+6.2f}u | ROI: {roi:+6.2f}%")

print("\n=== DUAL FILTER: PHYSICS EV >= 5% AND NEURAL NET CONFIDENCE ===")
for nn_p_t in [0.48, 0.50, 0.52, 0.54, 0.56]:
    sub = df_test_bets[(df_test_bets['ev_gen'] >= 0.05) & (df_test_bets['nn_p_win'] >= nn_p_t)]
    if len(sub) > 0:
        w_rate = sub['won'].mean() * 100
        pnl = sub['pnl'].sum()
        roi = pnl / len(sub) * 100
        print(f"Physics EV >= 5% + NN P(Win) >= {nn_p_t*100:4.1f}% | Bets: {len(sub):3d} | Win Rate: {w_rate:5.1f}% | Net PnL: {pnl:+6.2f}u | ROI: {roi:+6.2f}%")

# Save detailed results to CSV
OUT_CSV = Path(r"D:\Project\Desk\sports\soccer\test_football\data\nn_high_odds_edge_eval.csv")
df_test_bets.to_csv(OUT_CSV, index=False)
print(f"\nSaved detailed evaluation to {OUT_CSV}")

