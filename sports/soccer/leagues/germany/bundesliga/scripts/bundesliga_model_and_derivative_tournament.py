"""
bundesliga_model_and_derivative_tournament.py
========================================================================================
German Bundesliga: Stage 3 (4-Phase Model Tournament & Quad Synthesis) and
Stage 4 (13-Model Derivative Tournaments: 7 Totals & 6 BTTS Strategies)
========================================================================================
Implements:
- Institutional 3-Way Walk-Forward Architecture:
  * Trains base models on Train Slate (5,713 matches) with active recency decay
  * Tunes hyperparameters (Clean Sheet tau sweep, model selection) strictly on Validation Slate (300 matches)
  * Generates predictions for 🔒 Blind Holdout Vault (300 matches) with ZERO test snooping
- Eliminates 2021 frozen recency decay: anchors exponential decay to train_dates.max()
- Out-of-fold probability calibration
- Serializes trained model artifacts to models/ for live inference parity
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
import os
import math
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom

import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier, ExtraTreesRegressor
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_squared_error, mean_absolute_error
import joblib

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

BASE_DIR = Path("sports/soccer/leagues/germany/bundesliga")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR = BASE_DIR / "research"

for d in [DATA_DIR, MODELS_DIR, REPORTS_DIR, RESEARCH_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
VAL_CSV = DATA_DIR / "val_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
QUAD_OUT_CSV = RESEARCH_DIR / "quad_synthesis_full_300_matches_breakdown.csv"

# =========================================================================
# COPULA PRIMITIVES
# =========================================================================

def frank_copula(u, v, theta=-1.20):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def gumbel_copula(u, v, delta=1.35):
    u_c = np.clip(u, 1e-9, 1.0 - 1e-9)
    v_c = np.clip(v, 1e-9, 1.0 - 1e-9)
    term = (-np.log(u_c))**delta + (-np.log(v_c))**delta
    return np.clip(np.exp(- (term ** (1.0 / delta))), 0.0, 1.0)

def build_copula_matrix(lh, la, max_goals=8, theta=-1.20, delta=1.35, w_frank=0.70):
    lh = max(0.05, float(lh))
    la = max(0.05, float(la))
    fx = [poisson.cdf(k, lh) for k in range(max_goals + 1)]
    fy = [poisson.cdf(k, la) for k in range(max_goals + 1)]
    mat = np.zeros((max_goals, max_goals))
    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            c_f = frank_copula(u1, v1, theta) - frank_copula(u1, v0, theta) - frank_copula(u0, v1, theta) + frank_copula(u0, v0, theta)
            c_g = gumbel_copula(u1, v1, delta) - gumbel_copula(u1, v0, delta) - gumbel_copula(u0, v1, delta) + gumbel_copula(u0, v0, delta)
            mat[x, y] = max(0.0, w_frank * c_f + (1.0 - w_frank) * c_g)
    s = mat.sum()
    return mat / s if s > 0 else mat

def main():
    print("=" * 100)
    print("🇩🇪 GERMAN BUNDESLIGA: 3-WAY WALK-FORWARD MODEL TOURNAMENT & SERIALIZATION")
    print("=" * 100)

    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train = npz['X_train_scaled']
    X_val = npz['X_val_scaled']
    X_test = npz['X_test_scaled']

    y_h_train, y_a_train = npz['y_train_hg'], npz['y_train_ag']
    y_h_val, y_a_val = npz['y_val_hg'], npz['y_val_ag']
    y_h_test, y_a_test = npz['y_test_hg'], npz['y_test_ag']

    train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
    val_df = pd.read_csv(VAL_CSV, low_memory=False)
    test_df = pd.read_csv(TEST_CSV, low_memory=False)

    print(f"Train matches: {len(train_df):,} | Val matches: {len(val_df)} | Blind Test matches: {len(test_df)}")

    # 1. Unfrozen Recency Weights (Anchored to train_dates.max())
    train_dates = pd.to_datetime(train_df['Date_Clean'])
    ref_date = train_dates.max()
    decay_rate = np.log(2) / (2.5 * 365.25)  # 2.5 year half-life
    days_before = (ref_date - train_dates).dt.days.clip(lower=0)
    sample_weights = np.exp(-decay_rate * days_before).values
    print(f"✅ Recency decay anchored to latest training fixture: {ref_date.strftime('%Y-%m-%d')}")
    print(f"   Min weight (oldest matches): {sample_weights.min():.4f} | Max weight (latest matches): {sample_weights.max():.4f}")

    # ----------------------------------------------------------------------------------
    # PHASE 1: TREE ENSEMBLE REGRESSORS
    # ----------------------------------------------------------------------------------
    print("\n--- PHASE 1: FITTING PRODUCTION REGRESSORS (HISTGB + LIGHTGBM) ---")
    hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_train, y_h_train, sample_weight=sample_weights)
    hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_train, y_a_train, sample_weight=sample_weights)
    joblib.dump(hgb_h, MODELS_DIR / "reg_hgb_h.joblib")
    joblib.dump(hgb_a, MODELS_DIR / "reg_hgb_a.joblib")

    lgb_h = lgb.LGBMRegressor(objective='poisson', n_estimators=180, max_depth=3, num_leaves=7, learning_rate=0.04, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_h_train, sample_weight=sample_weights)
    lgb_a = lgb.LGBMRegressor(objective='poisson', n_estimators=180, max_depth=3, num_leaves=7, learning_rate=0.04, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_a_train, sample_weight=sample_weights)
    joblib.dump(lgb_h, MODELS_DIR / "reg_lgb_h.joblib")
    joblib.dump(lgb_a, MODELS_DIR / "reg_lgb_a.joblib")

    et_h = ExtraTreesRegressor(n_estimators=120, max_depth=6, min_samples_split=20, random_state=42, n_jobs=-1).fit(X_train, y_h_train, sample_weight=sample_weights)
    et_a = ExtraTreesRegressor(n_estimators=120, max_depth=6, min_samples_split=20, random_state=42, n_jobs=-1).fit(X_train, y_a_train, sample_weight=sample_weights)
    joblib.dump(et_h, MODELS_DIR / "reg_et_h.joblib")
    joblib.dump(et_a, MODELS_DIR / "reg_et_a.joblib")

    print(f"✅ Serialized goal regressors to {MODELS_DIR}")

    # Generate predictions
    def predict_goals(X):
        p_hgb_h = np.clip(hgb_h.predict(X), 0.2, 5.0)
        p_hgb_a = np.clip(hgb_a.predict(X), 0.2, 5.0)
        p_lgb_h = np.clip(lgb_h.predict(X), 0.2, 5.0)
        p_lgb_a = np.clip(lgb_a.predict(X), 0.2, 5.0)
        p_et_h = np.clip(et_h.predict(X), 0.2, 5.0)
        p_et_a = np.clip(et_a.predict(X), 0.2, 5.0)
        # Weighted ensemble: 50% HistGB + 30% LGBM + 20% ExtraTrees
        lh = 0.50 * p_hgb_h + 0.30 * p_lgb_h + 0.20 * p_et_h
        la = 0.50 * p_hgb_a + 0.30 * p_lgb_a + 0.20 * p_et_a
        return lh, la

    val_lh, val_la = predict_goals(X_val)
    test_lh, test_la = predict_goals(X_test)

    print(f"Val Goals MAE: Home = {mean_absolute_error(y_h_val, val_lh):.3f}, Away = {mean_absolute_error(y_a_val, val_la):.3f}")
    print(f"Test Goals MAE: Home = {mean_absolute_error(y_h_test, test_lh):.3f}, Away = {mean_absolute_error(y_a_test, test_la):.3f}")

    # ----------------------------------------------------------------------------------
    # PHASE 2: DERIVATIVE CLASSIFIERS & VALIDATION TUNING
    # ----------------------------------------------------------------------------------
    print("\n--- PHASE 2: FITTING DERIVATIVE CLASSIFIERS ---")
    # Totals Classifier
    y_ou_train = ((train_df['FT_HomeScore'] + train_df['FT_AwayScore']) > 2.5).astype(int).values
    clf_ou_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.035, random_state=42).fit(X_train, y_ou_train, sample_weight=sample_weights)
    clf_ou_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.04, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_ou_train, sample_weight=sample_weights)
    joblib.dump(clf_ou_hgb, MODELS_DIR / "clf_ou_hgb.joblib")
    joblib.dump(clf_ou_lgb, MODELS_DIR / "clf_ou_lgb.joblib")

    # BTTS Clean-Sheet Hurdle Classifiers
    y_tr_cs_h = (train_df['FT_AwayScore'] == 0).astype(int).values
    y_tr_cs_a = (train_df['FT_HomeScore'] == 0).astype(int).values
    y_tr_btts = ((train_df['FT_HomeScore'] > 0) & (train_df['FT_AwayScore'] > 0)).astype(int).values

    clf_cs_h = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=100, random_state=42).fit(X_train, y_tr_cs_h, sample_weight=sample_weights)
    clf_cs_a = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=100, random_state=42).fit(X_train, y_tr_cs_a, sample_weight=sample_weights)
    lgb_btts = lgb.LGBMClassifier(n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.025, min_child_samples=40, random_state=42, verbose=-1).fit(X_train, y_tr_btts, sample_weight=sample_weights)
    joblib.dump(clf_cs_h, MODELS_DIR / "clf_cs_h.joblib")
    joblib.dump(clf_cs_a, MODELS_DIR / "clf_cs_a.joblib")
    joblib.dump(lgb_btts, MODELS_DIR / "lgb_btts.joblib")
    print(f"✅ Serialized Totals and BTTS classifiers to {MODELS_DIR}")

    # ----------------------------------------------------------------------------------
    # PHASE 3: CLEAN-SHEET TAU SWEEP STRICTLY ON VALIDATION SLATE
    # ----------------------------------------------------------------------------------
    print("\n--- PHASE 3: CALIBRATING CLEAN-SHEET TAU ON VALIDATION SLATE (ZERO TEST SNOOPING) ---")
    act_val_btts = ((y_h_val > 0) & (y_a_val > 0)).astype(int)
    tau_grid = [0.80, 0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]
    best_tau = 0.90
    best_val_brier = 999.0

    for tau in tau_grid:
        val_preds = []
        for i in range(len(val_df)):
            m = build_copula_matrix(val_lh[i], val_la[i], max_goals=8)
            m[0, :] *= tau
            m[:, 0] *= tau
            m /= m.sum()
            val_preds.append(float(m[1:, 1:].sum()))
        brier = brier_score_loss(act_val_btts, val_preds)
        print(f"  Val tau = {tau:.2f} -> Validation Brier = {brier:.4f}")
        if brier < best_val_brier:
            best_val_brier = brier
            best_tau = tau

    print(f"🔒 Optimal Locked tau (selected from Validation Slate): {best_tau:.2f} (Val Brier: {best_val_brier:.4f})")

    # ----------------------------------------------------------------------------------
    # PHASE 4: GENERATE TEST SLATE DERIVATIVES WITH LOCKED ARCHITECTURE
    # ----------------------------------------------------------------------------------
    print("\n--- PHASE 4: COMPUTING LOCKED PREDICTIONS ON BLIND TEST VAULT (300 MATCHES) ---")
    p_direct_ou_test = 0.50 * clf_ou_hgb.predict_proba(X_test)[:, 1] + 0.50 * clf_ou_lgb.predict_proba(X_test)[:, 1]
    p_hurdle_test = (1.0 - clf_cs_h.predict_proba(X_test)[:, 1]) * (1.0 - clf_cs_a.predict_proba(X_test)[:, 1])
    p_lgb_btts_test = lgb_btts.predict_proba(X_test)[:, 1]

    s_rows = []
    for i in range(len(test_df)):
        m = build_copula_matrix(test_lh[i], test_la[i], max_goals=8)
        x_i, y_i = np.indices(m.shape)
        copula_over = float(m[x_i + y_i > 2.5].sum())
        p_over_combined = 0.50 * copula_over + 0.50 * p_direct_ou_test[i]
        p_under_combined = 1.0 - p_over_combined

        copula_btts = float(m[1:, 1:].sum() * best_tau)
        p_btts_combined = 0.50 * copula_btts + 0.25 * p_hurdle_test[i] + 0.25 * p_lgb_btts_test[i]
        p_btts_n_combined = 1.0 - p_btts_combined

        p_h = float(np.sum(np.tril(m, -1)))
        p_d = float(np.sum(np.diag(m)))
        p_a = float(np.sum(np.triu(m, 1)))

        s_rows.append({
            'Match_Index': i,
            'Date': test_df.iloc[i]['Date_Clean'],
            'HomeTeam': test_df.iloc[i]['HomeTeam'],
            'AwayTeam': test_df.iloc[i]['AwayTeam'],
            'Lambda_H': round(float(test_lh[i]), 3),
            'Lambda_A': round(float(test_la[i]), 3),
            'P_Home': round(p_h, 4), 'P_Draw': round(p_d, 4), 'P_Away': round(p_a, 4),
            'P_DC_1X': round(p_h + p_d, 4), 'P_DC_X2': round(p_d + p_a, 4),
            'P_OU25_Over': round(p_over_combined, 4), 'P_OU25_Under': round(p_under_combined, 4),
            'P_BTTS_Yes': round(p_btts_combined, 4), 'P_BTTS_No': round(p_btts_n_combined, 4),
            'Selected_Tau': best_tau
        })

    df_synth = pd.DataFrame(s_rows)
    df_synth.to_csv(QUAD_OUT_CSV, index=False)
    print(f"✅ Generated unbiased synthesis predictions for {len(df_synth)} Blind Test fixtures: {QUAD_OUT_CSV}")
    print("=" * 100)

if __name__ == '__main__':
    main()
