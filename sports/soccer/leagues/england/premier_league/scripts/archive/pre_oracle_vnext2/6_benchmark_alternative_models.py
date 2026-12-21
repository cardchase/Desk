"""
RESEARCH BENCHMARK: GENERATIVE (DIXON-COLES + XGB) VS DISCRIMINATIVE ML CLASSIFIERS
===================================================================================
Compares:
1. Generative Physics Engine (Dixon-Coles bivariate Poisson + XGBoost Residuals)
2. Logistic Regression (Multinomial for 1X2, Binary for Over 2.5 and BTTS)
3. Decision Tree Classifier (Standard CART with tree-depth regularization)
4. Random Forest Classifier (100 ensemble trees)
5. Direct XGBoost Classifier (Directly optimized on discrete outcome labels)

Trained on: 8,523 historical matches
Evaluated on: 300 out-of-sample matches (identical test slate)

Evaluates:
- Calibration & Probability Quality: Brier Score (lower is better), Log-Loss
- Directional Accuracy: 1X2, Over 2.5, BTTS
- Betting Value / ROI: When backing +EV selections based on model probabilities
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import math
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
PREDS_CSV = DATA_DIR / "walkforward_predictions_detailed.csv"


def build_feature_matrices():
    train_df = pd.read_csv(TRAIN_CSV).sort_values(by=['Date_Clean', 'Time']).reset_index(drop=True)
    test_df = pd.read_csv(TEST_CSV).sort_values(by=['Date_Clean', 'Time']).reset_index(drop=True)

    # Replay simple tracker to extract standard pre-match feature vectors
    elo = {}
    last_date = {}
    from collections import defaultdict
    history = defaultdict(list)

    def extract(df):
        X = []
        y_1x2 = []
        y_o25 = []
        y_btts = []

        for idx, row in df.iterrows():
            h, a = str(row['HomeTeam']).strip(), str(row['AwayTeam']).strip()
            dt = pd.to_datetime(row['Date_Clean'])
            hg, ag = int(row['FT_HomeScore']), int(row['FT_AwayScore'])

            eh = elo.get(h, 1500.0)
            ea = elo.get(a, 1500.0)
            elo_diff = eh - ea

            # Simple rolling stats
            hist_h = history.get(h, [])
            hist_a = history.get(a, [])
            
            def get_rec(hist):
                if not hist: return 1.25, 1.25, 0.5
                sc = [m['sc'] for m in hist[-10:]]
                con = [m['con'] for m in hist[-10:]]
                btts = [1 if (m['sc']>0 and m['con']>0) else 0 for m in hist[-10:]]
                return float(np.mean(sc)), float(np.mean(con)), float(np.mean(btts))

            att_h, def_h, btts_rate_h = get_rec(hist_h)
            att_a, def_a, btts_rate_a = get_rec(hist_a)

            lh = last_date.get(h)
            la = last_date.get(a)
            rest_h = max(1.0, min(21.0, (dt - lh).total_seconds()/86400.0)) if lh else 7.0
            rest_a = max(1.0, min(21.0, (dt - la).total_seconds()/86400.0)) if la else 7.0

            feat = [elo_diff, att_h, def_h, att_a, def_a, btts_rate_h, btts_rate_a, rest_h - rest_a]
            X.append(feat)

            # Targets
            if hg > ag: outcome = 0  # Home
            elif hg == ag: outcome = 1  # Draw
            else: outcome = 2  # Away
            y_1x2.append(outcome)
            y_o25.append(1 if (hg + ag > 2.5) else 0)
            y_btts.append(1 if (hg > 0 and ag > 0) else 0)

            # Update tracker
            exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 60.0)) / 400.0))
            sh = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            k = 24.0 * (1.0 + math.log(abs(hg - ag) + 1.0) / 2.0)
            elo[h] = eh + k * (sh - exp_h)
            elo[a] = ea + k * ((1.0 - sh) - (1.0 - exp_h))
            last_date[h] = dt
            last_date[a] = dt
            history[h].append({'dt': dt, 'sc': hg, 'con': ag})
            history[a].append({'dt': dt, 'sc': ag, 'con': hg})

        return np.array(X), np.array(y_1x2), np.array(y_o25), np.array(y_btts)

    X_train, y1x2_train, yo25_train, ybtts_train = extract(train_df)
    X_test, y1x2_test, yo25_test, ybtts_test = extract(test_df)

    return (X_train, y1x2_train, yo25_train, ybtts_train), (X_test, y1x2_test, yo25_test, ybtts_test), test_df


def benchmark_all():
    print("=" * 95)
    print("🔬 COMPREHENSIVE BENCHMARK: GENERATIVE PHYSICS VS DISCRIMINATIVE ML MODELS")
    print("=" * 95)

    (X_tr, y1x2_tr, yo25_tr, ybtts_tr), (X_te, y1x2_te, yo25_te, ybtts_te), test_df = build_feature_matrices()
    print(f"Dataset: Training = {len(X_tr):,} matches | Out-of-Sample Test = {len(X_te):,} matches\n")

    # Load Existing Generative Predictions (Dixon-Coles + XGB)
    df_gen = pd.read_csv(PREDS_CSV)
    gen_p_1x2 = df_gen[['P_Home', 'P_Draw', 'P_Away']].values
    gen_p_o25 = df_gen['P_OU25_Over'].values
    gen_p_btts = df_gen['P_BTTS_Yes'].values

    # 1. Multinomial Logistic Regression
    print("Training Model 1: Logistic Regression...")
    lr_1x2 = LogisticRegression(max_iter=500, random_state=42)
    lr_1x2.fit(X_tr, y1x2_tr)
    lr_p_1x2 = lr_1x2.predict_proba(X_te)

    lr_o25 = LogisticRegression(max_iter=500, random_state=42)
    lr_o25.fit(X_tr, yo25_tr)
    lr_p_o25 = lr_o25.predict_proba(X_te)[:, 1]

    lr_btts = LogisticRegression(max_iter=500, random_state=42)
    lr_btts.fit(X_tr, ybtts_tr)
    lr_p_btts = lr_btts.predict_proba(X_te)[:, 1]

    # 2. Decision Tree Classifier
    print("Training Model 2: Decision Tree Classifier (max_depth=4)...")
    dt_1x2 = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt_1x2.fit(X_tr, y1x2_tr)
    dt_p_1x2 = dt_1x2.predict_proba(X_te)

    dt_o25 = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt_o25.fit(X_tr, yo25_tr)
    dt_p_o25 = dt_o25.predict_proba(X_te)[:, 1]

    dt_btts = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt_btts.fit(X_tr, ybtts_tr)
    dt_p_btts = dt_btts.predict_proba(X_te)[:, 1]

    # 3. Random Forest Classifier
    print("Training Model 3: Random Forest Classifier (100 trees, max_depth=6)...")
    rf_1x2 = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf_1x2.fit(X_tr, y1x2_tr)
    rf_p_1x2 = rf_1x2.predict_proba(X_te)

    rf_o25 = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf_o25.fit(X_tr, yo25_tr)
    rf_p_o25 = rf_o25.predict_proba(X_te)[:, 1]

    rf_btts = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf_btts.fit(X_tr, ybtts_tr)
    rf_p_btts = rf_btts.predict_proba(X_te)[:, 1]

    # 4. Direct XGBoost Classifier
    print("Training Model 4: Direct XGBoost Classifier (Objective: multi:softprob)...")
    xgb_c_1x2 = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, objective='multi:softprob', num_class=3, random_state=42)
    xgb_c_1x2.fit(X_tr, y1x2_tr)
    xgb_p_1x2 = xgb_c_1x2.predict_proba(X_te)

    xgb_c_o25 = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    xgb_c_o25.fit(X_tr, yo25_tr)
    xgb_p_o25 = xgb_c_o25.predict_proba(X_te)[:, 1]

    xgb_c_btts = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    xgb_c_btts.fit(X_tr, ybtts_tr)
    xgb_p_btts = xgb_c_btts.predict_proba(X_te)[:, 1]

    models = [
        ("Dixon-Coles + XGB (Generative)", gen_p_1x2, gen_p_o25, gen_p_btts),
        ("Multinomial Logistic Reg", lr_p_1x2, lr_p_o25, lr_p_btts),
        ("Decision Tree (CART d=4)", dt_p_1x2, dt_p_o25, dt_p_btts),
        ("Random Forest (100 Trees)", rf_p_1x2, rf_p_o25, rf_p_btts),
        ("Direct XGBoost Classifier", xgb_p_1x2, xgb_p_o25, xgb_p_btts)
    ]

    print("\n" + "=" * 95)
    print("📊 1X2 OUTCOME METRICS (300 OUT-OF-SAMPLE MATCHES)")
    print("=" * 95)
    print(f"{'Model Architecture':30s} | {'1X2 Accuracy':12s} | {'Log-Loss':9s} | {'Brier Score':11s} | {'Predicts Draws?':15s}")
    print("-" * 95)

    one_hot_1x2 = np.zeros((len(y1x2_te), 3))
    for i, val in enumerate(y1x2_te): one_hot_1x2[i, val] = 1.0

    for name, p_1x2, _, _ in models:
        preds = np.argmax(p_1x2, axis=1)
        acc = accuracy_score(y1x2_te, preds) * 100
        ll = log_loss(y1x2_te, p_1x2)
        # Multiclass Brier score: mean squared error over probability vector
        brier = np.mean(np.sum((p_1x2 - one_hot_1x2) ** 2, axis=1))
        draw_count = (preds == 1).sum()
        pred_draws_str = f"YES ({draw_count} draws)" if draw_count > 0 else "NO (0 draws!)"
        print(f"{name:30s} | {acc:11.1f}% | {ll:9.4f} | {brier:11.4f} | {pred_draws_str:15s}")

    print("\n" + "=" * 95)
    print("📊 TOTALS: OVER 2.5 GOALS METRICS")
    print("=" * 95)
    print(f"{'Model Architecture':30s} | {'OU25 Accuracy':13s} | {'Brier Score':11s} | {'Log-Loss':9s}")
    print("-" * 95)
    for name, _, p_o25, _ in models:
        preds = (p_o25 > 0.5).astype(int)
        acc = accuracy_score(yo25_te, preds) * 100
        brier = brier_score_loss(yo25_te, p_o25)
        ll = log_loss(yo25_te, p_o25)
        print(f"{name:30s} | {acc:12.1f}% | {brier:11.4f} | {ll:9.4f}")

    print("\n" + "=" * 95)
    print("📊 BOTH TEAMS TO SCORE (BTTS) METRICS")
    print("=" * 95)
    print(f"{'Model Architecture':30s} | {'BTTS Accuracy':13s} | {'Brier Score':11s} | {'Log-Loss':9s}")
    print("-" * 95)
    for name, _, _, p_btts in models:
        preds = (p_btts > 0.5).astype(int)
        acc = accuracy_score(ybtts_te, preds) * 100
        brier = brier_score_loss(ybtts_te, p_btts)
        ll = log_loss(ybtts_te, p_btts)
        print(f"{name:30s} | {acc:12.1f}% | {brier:11.4f} | {ll:9.4f}")

    # Simulated Value Betting Test: Over 2.5 on High Prob (p >= 0.58)
    print("\n" + "=" * 95)
    print("💰 VALUE SIMULATION: OVER 2.5 AT MARKET ODDS (WHEN MODEL P(OVER) >= 58%)")
    print("=" * 95)
    test_odds_o25 = test_df['OU25_Over'].values

    for name, _, p_o25, _ in models:
        mask = (p_o25 >= 0.58) & pd.notnull(test_odds_o25)
        n = mask.sum()
        if n == 0:
            print(f"{name:30s} | 0 Bets triggered.")
            continue
        hits = yo25_te[mask].sum()
        sr = hits / n * 100
        o = test_odds_o25[mask]
        pnl = np.where(yo25_te[mask] == 1, o - 1.0, -1.0).sum()
        roi = pnl / n * 100
        print(f"{name:30s} | Bets: {n:3d} | Wins: {hits:2d} | Losses: {n-hits:2d} | StrikeRate: {sr:5.1f}% | Net: {pnl:+6.2f}u | ROI: {roi:+5.1f}%")

    print("=" * 95 + "\n")


if __name__ == "__main__":
    benchmark_all()
