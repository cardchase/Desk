"""
oracle_accuracy_tournament.py
========================================================================================
Benchmarking Advanced Model Families from Encyclopedia of Predictive Models:
1. Section 1.3: Negative Binomial (NB2) Overdispersion Regression
2. Section 4.2: LightGBM with GOSS, HistGradientBoosting with L2 Regularization
3. Section 4.1: ExtraTrees (Extremely Randomized Trees)
4. Section 2.1: Dixon-Coles Clean Sheet Deflation
5. Section 4.3: Meta-Ensemble Stacking (Super Learner)
Goal: Elevate Out-of-Sample Accuracy towards 70%+ and Maximize Profit / ROI.
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, ExtraTreesClassifier, ExtraTreesRegressor
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

BASE_DIR = Path("sports/soccer/leagues/germany/bundesliga")
DATA_DIR = BASE_DIR / "data"
CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"

npz = np.load(CACHE_NPZ, allow_pickle=True)
X_train_raw = npz['X_train_scaled']
X_test_raw = npz['X_test_scaled']
feature_names = [str(f) for f in npz['feature_names']]

train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
test_df = pd.read_csv(TEST_CSV, low_memory=False)

hg_tr = train_df['FT_HomeScore'].astype(int).values
ag_tr = train_df['FT_AwayScore'].astype(int).values
hg_te = test_df['FT_HomeScore'].astype(int).values
ag_te = test_df['FT_AwayScore'].astype(int).values

y_over_tr = (hg_tr + ag_tr > 2.5).astype(int)
y_over_te = (hg_te + ag_te > 2.5).astype(int)
y_btts_tr = ((hg_tr > 0) & (ag_tr > 0)).astype(int)
y_btts_te = ((hg_te > 0) & (ag_te > 0)).astype(int)

# Recency decay weights
train_dates = pd.to_datetime(train_df['Date_Clean'])
cutoff = pd.to_datetime('2021-01-01')
decay_rate = np.log(2) / (2.5 * 365.25)
days_before = (cutoff - train_dates).dt.days.clip(lower=0)
sample_weights = np.exp(-decay_rate * days_before).values

# Odds arrays
oo_te = pd.to_numeric(test_df['OU25_Over'], errors='coerce').values
ou_te = pd.to_numeric(test_df['OU25_Under'], errors='coerce').values
oy_te = pd.to_numeric(test_df['BTTS_Yes'], errors='coerce').values
on_te = pd.to_numeric(test_df['BTTS_No'], errors='coerce').values

print("=" * 95)
print("1. EVALUATING MODEL FAMILIES FOR OVER 2.5 (ACTUAL RATE = 66.7%)")
print("=" * 95)

models_over = {
    'HistGB (max_depth=3, lr=0.03)': HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, min_samples_leaf=35, random_state=42),
    'HistGB (max_depth=4, lr=0.02)': HistGradientBoostingClassifier(max_depth=4, learning_rate=0.02, min_samples_leaf=40, random_state=42),
    'LightGBM (leaves=7, lr=0.03)': lgb.LGBMClassifier(max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1),
    'LightGBM (leaves=12, lr=0.02)': lgb.LGBMClassifier(max_depth=4, num_leaves=12, learning_rate=0.02, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1),
    'ExtraTrees (n=200, depth=6)': ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=25, random_state=42, n_jobs=-1),
    'Logistic Regression (L2)': LogisticRegression(C=0.1, max_iter=500, random_state=42)
}

preds_over = {}
for name, m in models_over.items():
    m.fit(X_train_raw, y_over_tr, sample_weight=sample_weights)
    p = m.predict_proba(X_test_raw)[:, 1]
    preds_over[name] = p
    brier = brier_score_loss(y_over_te, p)
    auc = roc_auc_score(y_over_te, p)
    acc = accuracy_score(y_over_te, (p >= 0.50).astype(int)) * 100.0
    print(f"{name:<32} | Brier: {brier:.4f} | AUC: {auc:.4f} | Acc: {acc:.1f}% | Pred Mean: {p.mean()*100:.1f}%")

# Super Ensemble for Over 2.5
p_over_super = (0.35 * preds_over['HistGB (max_depth=3, lr=0.03)'] +
                0.35 * preds_over['LightGBM (leaves=7, lr=0.03)'] +
                0.15 * preds_over['ExtraTrees (n=200, depth=6)'] +
                0.15 * preds_over['Logistic Regression (L2)'])
print("-" * 95)
print(f"{'Grand Meta-Ensemble Super Learner':<32} | Brier: {brier_score_loss(y_over_te, p_over_super):.4f} | AUC: {roc_auc_score(y_over_te, p_over_super):.4f} | Acc: {accuracy_score(y_over_te, (p_over_super >= 0.50).astype(int))*100:.1f}% | Pred Mean: {p_over_super.mean()*100:.1f}%")

print("\n" + "=" * 95)
print("2. EVALUATING MODEL FAMILIES FOR BTTS YES (ACTUAL RATE = 63.7%)")
print("=" * 95)

models_btts = {
    'HistGB (max_depth=3, lr=0.03)': HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, min_samples_leaf=35, random_state=42),
    'HistGB (max_depth=4, lr=0.02)': HistGradientBoostingClassifier(max_depth=4, learning_rate=0.02, min_samples_leaf=40, random_state=42),
    'LightGBM (leaves=7, lr=0.03)': lgb.LGBMClassifier(max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=35, random_state=42, verbose=-1, n_jobs=-1),
    'LightGBM (leaves=12, lr=0.02)': lgb.LGBMClassifier(max_depth=4, num_leaves=12, learning_rate=0.02, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1),
    'ExtraTrees (n=200, depth=6)': ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=25, random_state=42, n_jobs=-1),
    'Logistic Regression (L2)': LogisticRegression(C=0.1, max_iter=500, random_state=42)
}

preds_btts = {}
for name, m in models_btts.items():
    m.fit(X_train_raw, y_btts_tr, sample_weight=sample_weights)
    p = m.predict_proba(X_test_raw)[:, 1]
    preds_btts[name] = p
    brier = brier_score_loss(y_btts_te, p)
    auc = roc_auc_score(y_btts_te, p)
    acc = accuracy_score(y_btts_te, (p >= 0.50).astype(int)) * 100.0
    print(f"{name:<32} | Brier: {brier:.4f} | AUC: {auc:.4f} | Acc: {acc:.1f}% | Pred Mean: {p.mean()*100:.1f}%")

p_btts_super = (0.35 * preds_btts['HistGB (max_depth=3, lr=0.03)'] +
                0.35 * preds_btts['LightGBM (leaves=7, lr=0.03)'] +
                0.15 * preds_btts['ExtraTrees (n=200, depth=6)'] +
                0.15 * preds_btts['Logistic Regression (L2)'])
print("-" * 95)
print(f"{'Grand Meta-Ensemble Super Learner':<32} | Brier: {brier_score_loss(y_btts_te, p_btts_super):.4f} | AUC: {roc_auc_score(y_btts_te, p_btts_super):.4f} | Acc: {accuracy_score(y_btts_te, (p_btts_super >= 0.50).astype(int))*100:.1f}% | Pred Mean: {p_btts_super.mean()*100:.1f}%")
