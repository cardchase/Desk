"""
STAGE 2: DEEP MLP NEURAL NETWORK HIGH-ODDS ALPHA CLASSIFIER
===========================================================
Trains a Multi-Layer Perceptron (14 Features -> 64 -> 32 -> 1) on historical candidate bets
(Under 2.5, BTTS No, BTTS Yes, Draw at Odds >= 1.80).
Evaluates true predictive edge, calibration, and Kelly/Dual-Consensus yield on the 300 OOS matches.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import math
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import poisson

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
EVAL_OUT_CSV = DATA_DIR / "nn_high_odds_edge_eval.csv"

# Dixon-Coles helper
def build_dc_matrix(lambda_h: float, lambda_a: float, rho: float = -0.075, max_goals: int = 10) -> np.ndarray:
    matrix = np.zeros((max_goals + 1, max_goals + 1))
    for x in range(max_goals + 1):
        for y in range(max_goals + 1):
            matrix[x, y] = poisson.pmf(x, lambda_h) * poisson.pmf(y, lambda_a)
    tau_00 = max(0.0, 1.0 - lambda_h * lambda_a * rho)
    tau_10 = max(0.0, 1.0 + lambda_a * rho)
    tau_01 = max(0.0, 1.0 + lambda_h * rho)
    tau_11 = max(0.0, 1.0 - rho)
    matrix[0, 0] *= tau_00
    matrix[1, 0] *= tau_10
    matrix[0, 1] *= tau_01
    matrix[1, 1] *= tau_11
    s = matrix.sum()
    if s > 0:
        matrix /= s
    return matrix


def run_stage2_training():
    print("=" * 85)
    print("🧠 STAGE 2: TRAINING DEEP MLP ALPHA CLASSIFIER (ENGLAND PREMIER LEAGUE)")
    print("=" * 85)

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    train_df['Date_Clean'] = pd.to_datetime(train_df['Date_Clean'])
    test_df['Date_Clean'] = pd.to_datetime(test_df['Date_Clean'])

    train_df = train_df.sort_values(by=['Date_Clean', 'Time']).reset_index(drop=True)
    test_df = test_df.sort_values(by=['Date_Clean', 'Time']).reset_index(drop=True)

    # Re-run a clean tracker on train_df to generate leak-free features for candidate bets
    from collections import defaultdict
    class ReplayTracker:
        def __init__(self, decay_lambda=0.0035):
            self.decay_lambda = decay_lambda
            self.elo = {}
            self.last_date = {}
            self.history = defaultdict(list)
        def get_elo(self, t): return self.elo.get(t, 1500.0)
        def get_rest(self, t, dt):
            last = self.last_date.get(t)
            if last is None: return 7.0
            return max(1.0, min(21.0, (dt - last).total_seconds() / 86400.0))
        def get_ratings(self, t, dt):
            hist = self.history.get(t, [])
            if not hist: return 1.0, 1.0, 0.0
            w_sum, sc_w, con_w, diffs = 0.0, 0.0, 0.0, []
            for m in hist:
                days = max(0.0, (dt - m['dt']).total_seconds() / 86400.0)
                w = math.exp(-self.decay_lambda * days)
                w_sum += w
                sc_w += m['sc'] * w
                con_w += m['con'] * w
                diffs.append(m['sc'] - m['con'])
            if w_sum <= 0: return 1.0, 1.0, 0.0
            att = max(0.4, min(2.5, (sc_w / w_sum) / 1.37))
            defn = max(0.4, min(2.5, (con_w / w_sum) / 1.37))
            l5 = float(np.mean(diffs[-5:])) if diffs else 0.0
            return att, defn, l5
        def update(self, h, a, dt, hg, ag):
            eh, ea = self.get_elo(h), self.get_elo(a)
            exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 60.0)) / 400.0))
            sh = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            k = 24.0 * (1.0 + math.log(abs(hg - ag) + 1.0) / 2.0)
            self.elo[h] = eh + k * (sh - exp_h)
            self.elo[a] = ea + k * ((1.0 - sh) - (1.0 - exp_h))
            self.last_date[h] = dt
            self.last_date[a] = dt
            self.history[h].append({'dt': dt, 'sc': hg, 'con': ag})
            self.history[a].append({'dt': dt, 'sc': ag, 'con': hg})

    rep = ReplayTracker()
    print(f"Generating Stage 2 candidate training dataset across {len(train_df):,} matches...")

    train_candidates = []
    for idx, row in train_df.iterrows():
        h, a = str(row['HomeTeam']).strip(), str(row['AwayTeam']).strip()
        dt = row['Date_Clean']
        hg, ag = int(row['FT_HomeScore']), int(row['FT_AwayScore'])

        eh, ea = rep.get_elo(h), rep.get_elo(a)
        atth, defh, l5h = rep.get_ratings(h, dt)
        atta, defa, l5a = rep.get_ratings(a, dt)
        resth, resta = rep.get_rest(h, dt), rep.get_rest(a, dt)

        base_h = max(0.4, 1.54 * atth * defa * (1.0 + (eh - ea) / 1000.0))
        base_a = max(0.4, 1.20 * atta * defh * (1.0 - (eh - ea) / 1000.0))
        tot_goals = hg + ag

        # Dixon-Coles probs
        mat = build_dc_matrix(base_h, base_a)
        x_idx, y_idx = np.indices(mat.shape)
        p_u25 = float(np.sum(mat[x_idx + y_idx < 2.5]))
        p_o25 = float(np.sum(mat[x_idx + y_idx > 2.5]))
        p_btts_yes = float(np.sum(mat[1:, 1:]))
        p_btts_no = float(1.0 - p_btts_yes)
        p_draw = float(np.sum(np.diag(mat)))

        base_feat = {
            'elo_diff': eh - ea,
            'att_h': atth, 'def_h': defh, 'att_a': atta, 'def_a': defa,
            'def_product': defh * defa,
            'l5_diff': l5h - l5a,
            'rest_diff': resth - resta,
            'base_tot': base_h + base_a
        }

        # Market 1: Under 2.5
        o_u25 = row.get('OU25_Under')
        if pd.notnull(o_u25) and float(o_u25) >= 1.80:
            odds = float(o_u25)
            won = 1 if tot_goals < 2.5 else 0
            train_candidates.append({
                'market_code': 1, 'odds': odds, 'imp_prob': 1.0 / odds,
                'p_gen': p_u25, 'ev_gen': (p_u25 * odds) - 1.0,
                **base_feat, 'target_won': won
            })

        # Market 2: BTTS No
        o_btts_no = row.get('BTTS_No')
        if pd.notnull(o_btts_no) and float(o_btts_no) >= 1.80:
            odds = float(o_btts_no)
            won = 1 if (hg == 0 or ag == 0) else 0
            train_candidates.append({
                'market_code': 2, 'odds': odds, 'imp_prob': 1.0 / odds,
                'p_gen': p_btts_no, 'ev_gen': (p_btts_no * odds) - 1.0,
                **base_feat, 'target_won': won
            })

        # Market 3: BTTS Yes
        o_btts_yes = row.get('BTTS_Yes')
        if pd.notnull(o_btts_yes) and float(o_btts_yes) >= 1.80:
            odds = float(o_btts_yes)
            won = 1 if (hg > 0 and ag > 0) else 0
            train_candidates.append({
                'market_code': 3, 'odds': odds, 'imp_prob': 1.0 / odds,
                'p_gen': p_btts_yes, 'ev_gen': (p_btts_yes * odds) - 1.0,
                **base_feat, 'target_won': won
            })

        # Market 4: Draw
        o_draw = row.get('FT_DrawOdds')
        if pd.notnull(o_draw) and float(o_draw) >= 2.80:
            odds = float(o_draw)
            won = 1 if (hg == ag) else 0
            train_candidates.append({
                'market_code': 4, 'odds': odds, 'imp_prob': 1.0 / odds,
                'p_gen': p_draw, 'ev_gen': (p_draw * odds) - 1.0,
                **base_feat, 'target_won': won
            })

        rep.update(h, a, dt, hg, ag)

    df_cand_train = pd.DataFrame(train_candidates)
    print(f"Extracted {len(df_cand_train):,} candidate bets for training:")
    print(df_cand_train['market_code'].value_counts().rename({1: 'Under 2.5', 2: 'BTTS No', 3: 'BTTS Yes', 4: 'Draw'}).to_string())

    # Fit Scaler & MLPClassifier
    features = [
        'market_code', 'odds', 'imp_prob', 'p_gen', 'ev_gen',
        'elo_diff', 'att_h', 'def_h', 'att_a', 'def_a', 'def_product',
        'l5_diff', 'rest_diff', 'base_tot'
    ]
    X_train = df_cand_train[features]
    y_train = df_cand_train['target_won']

    scaler_path = MODELS_DIR / "nn_edge_scaler.joblib"
    mlp_path = MODELS_DIR / "nn_edge_detector.joblib"

    if scaler_path.exists() and mlp_path.exists():
        print("\nLoading pre-trained MLPClassifier and Scaler from disk...")
        scaler = joblib.load(scaler_path)
        mlp = joblib.load(mlp_path)
    else:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        print("\nTraining MLPClassifier (Hidden Layers: 64, 32 | ReLU | Adam | Alpha=0.01)...")
        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.01,
            max_iter=300,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10
        )
        mlp.fit(X_train_scaled, y_train)

        joblib.dump(scaler, scaler_path)
        joblib.dump(mlp, mlp_path)
        print("Saved Neural Net and Scaler to:", MODELS_DIR)

    # 4. Out-of-Sample Inference across the 300 Test Matches
    print("\n" + "=" * 85)
    print("🔬 RUNNING NEURAL NET EDGE DETECTOR ON 300 OUT-OF-SAMPLE MATCHES")
    print("=" * 85)

    test_candidates = []
    for idx, row in test_df.iterrows():
        h, a = str(row['HomeTeam']).strip(), str(row['AwayTeam']).strip()
        dt = row['Date_Clean']
        hg, ag = int(row['FT_HomeScore']), int(row['FT_AwayScore'])

        eh, ea = rep.get_elo(h), rep.get_elo(a)
        atth, defh, l5h = rep.get_ratings(h, dt)
        atta, defa, l5a = rep.get_ratings(a, dt)
        resth, resta = rep.get_rest(h, dt), rep.get_rest(a, dt)

        base_h = max(0.4, 1.54 * atth * defa * (1.0 + (eh - ea) / 1000.0))
        base_a = max(0.4, 1.20 * atta * defh * (1.0 - (eh - ea) / 1000.0))
        tot_goals = hg + ag

        mat = build_dc_matrix(base_h, base_a)
        x_idx, y_idx = np.indices(mat.shape)
        p_u25 = float(np.sum(mat[x_idx + y_idx < 2.5]))
        p_btts_yes = float(np.sum(mat[1:, 1:]))
        p_btts_no = float(1.0 - p_btts_yes)
        p_draw = float(np.sum(np.diag(mat)))

        base_feat = {
            'elo_diff': eh - ea,
            'att_h': atth, 'def_h': defh, 'att_a': atta, 'def_a': defa,
            'def_product': defh * defa,
            'l5_diff': l5h - l5a,
            'rest_diff': resth - resta,
            'base_tot': base_h + base_a
        }

        # Markets to test
        mkts = [
            (1, 'Under 2.5', row.get('OU25_Under'), p_u25, tot_goals < 2.5),
            (2, 'BTTS No', row.get('BTTS_No'), p_btts_no, (hg == 0 or ag == 0)),
            (3, 'BTTS Yes', row.get('BTTS_Yes'), p_btts_yes, (hg > 0 and ag > 0)),
            (4, 'Draw', row.get('FT_DrawOdds'), p_draw, (hg == ag))
        ]

        for m_code, m_name, odds_val, p_gen, actual_won in mkts:
            if pd.notnull(odds_val):
                o = float(odds_val)
                min_o = 2.80 if m_code == 4 else 1.80
                if o >= min_o:
                    test_candidates.append({
                        'Date': row['Date'],
                        'HomeTeam': h,
                        'AwayTeam': a,
                        'Market': m_name,
                        'market_code': m_code,
                        'odds': o,
                        'imp_prob': 1.0 / o,
                        'p_gen': round(p_gen, 4),
                        'ev_gen': round((p_gen * o) - 1.0, 4),
                        'Odds': o,
                        'Imp_Prob': 1.0 / o,
                        'P_Gen': round(p_gen, 4),
                        'EV_Gen': round((p_gen * o) - 1.0, 4),
                        **base_feat,
                        'True_Score': f"{hg}-{ag}",
                        'Won': 1 if actual_won else 0
                    })

        rep.update(h, a, dt, hg, ag)

    df_test_cand = pd.DataFrame(test_candidates)
    X_test_scaled = scaler.transform(df_test_cand[features])
    probs_nn = mlp.predict_proba(X_test_scaled)[:, 1]

    df_test_cand['P_NN'] = probs_nn.round(4)
    df_test_cand['EV_NN'] = ((df_test_cand['P_NN'] * df_test_cand['Odds']) - 1.0).round(4)

    df_test_cand.to_csv(EVAL_OUT_CSV, index=False)
    print(f"\nEvaluated {len(df_test_cand)} candidate bets on 300 test matches.")
    print(f"Saved candidate evaluation ledger to: {EVAL_OUT_CSV.name}")

if __name__ == "__main__":
    run_stage2_training()
