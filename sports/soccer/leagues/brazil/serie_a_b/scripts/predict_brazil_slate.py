import sys
import math
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Import tracker class definition for joblib unpickling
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


def evaluate_slate(input_csv: Path, min_odds: float = 1.80):
    print("=" * 95)
    print("⚽ BRAZIL FOOTBALL QUANT DECISION ENGINE: HIGH-ODDS CHERRY-PICKING")
    print("=" * 95)

    mlp = joblib.load(MODELS_DIR / "nn_edge_detector.joblib")
    scaler = joblib.load(MODELS_DIR / "nn_edge_scaler.joblib")
    tracker = joblib.load(MODELS_DIR / "historical_tracker_state.joblib")

    df = pd.read_csv(input_csv)
    if 'Date_Clean' in df.columns:
        df['Date_Clean'] = pd.to_datetime(df['Date_Clean'])
    else:
        df['Date_Clean'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date_Clean').reset_index(drop=True)

    tier1_bets = []
    tier2_leans = []
    pass_matches = []

    for k, row in df.iterrows():
        h = str(row['HomeTeam']).strip()
        a = str(row['AwayTeam']).strip()
        dt = row['Date_Clean']
        comp = row.get('Canonical_Competition', row.get('Competition', 'Serie B'))
        is_serie_a = 1 if 'Serie A' in str(comp) else 0

        elo_h = tracker.get_elo(h)
        elo_a = tracker.get_elo(a)
        att_h, def_h, l5_h = tracker.get_ratings(h, dt)
        att_a, def_a, l5_a = tracker.get_ratings(a, dt)
        rest_h = tracker.get_rest_days(h, dt)
        rest_a = tracker.get_rest_days(a, dt)

        base_h = max(0.4, 1.48 * att_h * def_a * (1.0 + (elo_h - elo_a) / 1000.0))
        base_a = max(0.4, 1.05 * att_a * def_h * (1.0 - (elo_h - elo_a) / 1000.0))
        base_tot = base_h + base_a

        # 1. BTTS No Evaluation
        odds_btts_no = row.get('BTTS_No')
        btts_decision = None
        if pd.notnull(odds_btts_no) and float(odds_btts_no) >= min_odds:
            o_btts = float(odds_btts_no)
            p_btts_no = max(0.05, min(0.95, math.exp(-base_h) + math.exp(-base_a) - math.exp(-base_tot)))
            ev_btts_phys = (p_btts_no * o_btts) - 1.0

            feat_vec_b = np.array([[
                1, o_btts, 1.0 / o_btts, p_btts_no, ev_btts_phys,
                elo_h - elo_a, att_h, def_h, att_a, def_a, def_h * def_a,
                l5_h - l5_a, rest_h - rest_a, is_serie_a, base_tot
            ]])
            nn_p_btts = float(mlp.predict_proba(scaler.transform(feat_vec_b))[0, 1])
            ev_btts_nn = (nn_p_btts * o_btts) - 1.0

            # Grading Rules
            if is_serie_a == 0 and ev_btts_phys >= 0.10 and ev_btts_nn >= 0.05:
                btts_decision = {
                    'grade': 'GRADE A+ (TIER 1)',
                    'action': 'BET 1.0 UNIT',
                    'date': dt.strftime('%Y-%m-%d'),
                    'league': comp,
                    'match': f"{h} vs {a}",
                    'market': 'BTTS No',
                    'odds': o_btts,
                    'phys_ev': ev_btts_phys,
                    'nn_ev': ev_btts_nn,
                    'nn_prob': nn_p_btts,
                    'reason': f"Série B high defensive product ({def_h*def_a:.2f}) with massive edge."
                }
                tier1_bets.append(btts_decision)
            elif ev_btts_phys >= 0.08 and ev_btts_nn >= 0.0:
                tier2_leans.append({
                    'grade': 'GRADE B (TIER 2)',
                    'action': 'WATCHLIST / LEAN 0.25u',
                    'date': dt.strftime('%Y-%m-%d'),
                    'league': comp,
                    'match': f"{h} vs {a}",
                    'market': 'BTTS No',
                    'odds': o_btts,
                    'phys_ev': ev_btts_phys,
                    'nn_ev': ev_btts_nn,
                    'nn_prob': nn_p_btts,
                    'reason': "Positive physics edge but borderline Neural Net confirmation."
                })

        # 2. Under 2.5 Goals Evaluation
        odds_u25 = row.get('OU25_Under')
        if pd.notnull(odds_u25) and float(odds_u25) >= min_odds:
            o_u25 = float(odds_u25)
            p_u25 = max(0.05, min(0.95, math.exp(-base_tot) * (1.0 + base_tot + (base_tot**2) / 2.0)))
            ev_u25_phys = (p_u25 * o_u25) - 1.0

            feat_vec_u = np.array([[
                0, o_u25, 1.0 / o_u25, p_u25, ev_u25_phys,
                elo_h - elo_a, att_h, def_h, att_a, def_a, def_h * def_a,
                l5_h - l5_a, rest_h - rest_a, is_serie_a, base_tot
            ]])
            nn_p_u25 = float(mlp.predict_proba(scaler.transform(feat_vec_u))[0, 1])
            ev_u25_nn = (nn_p_u25 * o_u25) - 1.0

            if is_serie_a == 0 and ev_u25_phys >= 0.10 and ev_u25_nn >= 0.05:
                tier1_bets.append({
                    'grade': 'GRADE A+ (TIER 1)',
                    'action': 'BET 1.0 UNIT',
                    'date': dt.strftime('%Y-%m-%d'),
                    'league': comp,
                    'match': f"{h} vs {a}",
                    'market': 'Under 2.5',
                    'odds': o_u25,
                    'phys_ev': ev_u25_phys,
                    'nn_ev': ev_u25_nn,
                    'nn_prob': nn_p_u25,
                    'reason': f"Série B low expected pace ({base_tot:.2f} goals) with double-model edge."
                })
            elif ev_u25_phys >= 0.08 and ev_u25_nn >= 0.0:
                tier2_leans.append({
                    'grade': 'GRADE B (TIER 2)',
                    'action': 'WATCHLIST / LEAN 0.25u',
                    'date': dt.strftime('%Y-%m-%d'),
                    'league': comp,
                    'match': f"{h} vs {a}",
                    'market': 'Under 2.5',
                    'odds': o_u25,
                    'phys_ev': ev_u25_phys,
                    'nn_ev': ev_u25_nn,
                    'nn_prob': nn_p_u25,
                    'reason': "Positive physics edge but borderline Neural Net confirmation."
                })

        # Update tracker incrementally if actual scores exist (walk-forward mode)
        if pd.notnull(row.get('FT_HomeScore')) and pd.notnull(row.get('FT_AwayScore')):
            tracker.update(h, a, dt, int(row['FT_HomeScore']), int(row['FT_AwayScore']))

    # Print Executive Report
    print(f"\n🎯 [TIER 1] DUAL CONSENSUS VALUE SELECTIONS ({len(tier1_bets)} BETS)")
    print("Action: BET 1.0 UNIT Flat Stake (Both Physics and Neural Net agree with high conviction)")
    print("-" * 105)
    print(f"{'Date':10s} | {'League':7s} | {'Match':28s} | {'Market':9s} | {'Odds':5s} | {'Phys EV':7s} | {'NN EV':7s} | {'Reason'}")
    print("-" * 105)
    for b in tier1_bets:
        print(f"{b['date']:10s} | {b['league']:7s} | {b['match']:28s} | {b['market']:9s} | {b['odds']:5.2f} | {b['phys_ev']*100:+6.1f}% | {b['nn_ev']*100:+6.1f}% | {b['reason']}")

    print(f"\n🟡 [TIER 2] SECONDARY WATCHLIST / LEANS ({len(tier2_leans)} LEANS)")
    print("Action: PASS or REDUCED 0.25u STAKE (Physics edge present, but lacked full neural net consensus)")
    print("-" * 105)
    for b in tier2_leans[:10]:
        print(f"{b['date']:10s} | {b['league']:7s} | {b['match']:28s} | {b['market']:9s} | {b['odds']:5.2f} | {b['phys_ev']*100:+6.1f}% | {b['nn_ev']*100:+6.1f}% | {b['reason']}")
    if len(tier2_leans) > 10:
        print(f"... and {len(tier2_leans) - 10} more.")

    print(f"\n🔴 [REJECT / PASS] ALL OTHER MATCHES & MARKETS")
    print("Action: NO BET (Filtered out: 1X2 market, negative EV, low odds < 1.80, or model conflict).")
    print("=" * 95)


if __name__ == "__main__":
    test_csv = DATA_DIR / "test_slate_2months.csv"
    evaluate_slate(test_csv)

