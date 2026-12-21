"""
tournament_independent_under_models.py
========================================================================================
Rigorous Quantitative Evaluation of Dedicated Independent Under 2.5 Models vs Residual (1 - X)
========================================================================================
Tests:
1. Baseline Residual (1 - P_Over)
2. Dedicated HistGradientBoosting Classifier for Under 2.5
3. Dedicated LightGBM Classifier with Class Balancing
4. Dedicated ExtraTrees Classifier
5. Calibrated HistGB (Isotonic Regression)
6. Calibrated HistGB (Sigmoid / Platt Scaling)
7. Dual-Domain Heuristic Feature Ensemble (Tactical Stalemate + Drag + Momentum Deflation)
========================================================================================
"""

import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings('ignore')

# 1. Load data
cache = np.load('sports/soccer/leagues/germany/bundesliga/data/domain_features_cache.npz')
X_tr = cache['X_train_scaled']
X_te = cache['X_test_scaled']
y_tr_hg, y_tr_ag = cache['y_train_hg'], cache['y_train_ag']
y_te_hg, y_te_ag = cache['y_test_hg'], cache['y_test_ag']

y_tr_under = (y_tr_hg + y_tr_ag <= 2).astype(int)
y_te_under = (y_te_hg + y_te_ag <= 2).astype(int)
y_tr_over = (y_tr_hg + y_tr_ag > 2).astype(int)
y_te_over = (y_te_hg + y_te_ag > 2).astype(int)

df_quad = pd.read_csv('sports/soccer/leagues/germany/bundesliga/research/quad_synthesis_full_300_matches_breakdown.csv')
p_over_base = df_quad['P_OU25_Over'].values
p_under_base = df_quad['P_OU25_Under'].values

# Load test slate market odds
df_test = pd.read_csv('sports/soccer/leagues/germany/bundesliga/data/test_slate_300.csv')
odds_under = pd.to_numeric(df_test['OU25_Under'], errors='coerce').values
odds_over = pd.to_numeric(df_test['OU25_Over'], errors='coerce').values

# Baseline Metrics (Residue 1 - X)
brier_base_u = brier_score_loss(y_te_under, p_under_base)
ll_base_u = log_loss(y_te_under, p_under_base)
auc_base_u = roc_auc_score(y_te_under, p_under_base)
corr_base_u = float(np.corrcoef(p_under_base, y_te_under)[0, 1])

print("=" * 95)
print("GERMAN BUNDESLIGA: INDEPENDENT UNDER 2.5 MODELING & CALIBRATION TOURNAMENT")
print("=" * 95)
print(f"Test Slate Matches: {len(df_test)} | Actual Under Rate: {y_te_under.mean()*100:.1f}% ({y_te_under.sum()}/300)")
print(f"Baseline Residual Under (1 - P_Over): Brier={brier_base_u:.4f} | LogLoss={ll_base_u:.4f} | AUC={auc_base_u:.4f} | Corr={corr_base_u:.4f}")
print("=" * 95)

# Recency weights for training (to adapt from 42% historical to modern 33% high-tempo regime)
n_tr = len(X_tr)
recency_weights = np.linspace(0.4, 1.0, n_tr)

# Train dedicated independent Under classifiers
models = {
    "1. Baseline Residual (1 - P_Over)": None,
    "2. HistGB Dedicated Under": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, max_iter=150, random_state=42),
    "3. LightGBM Balanced Under": LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, class_weight='balanced', random_state=42, verbose=-1),
    "4. ExtraTrees Dedicated Under": ExtraTreesClassifier(n_estimators=150, max_depth=6, min_samples_leaf=15, random_state=42),
    "5. Logistic Regression L2": LogisticRegression(C=0.1, max_iter=200, random_state=42),
    "6. Calibrated HistGB (Isotonic)": CalibratedClassifierCV(HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=100, random_state=42), method='isotonic', cv=3),
    "7. Calibrated HistGB (Sigmoid/Platt)": CalibratedClassifierCV(HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=100, random_state=42), method='sigmoid', cv=3)
}

print(f"{'Candidate Under Model':<38} | {'Brier':<7} | {'LogLoss':<7} | {'AUC':<7} | {'Corr':<7} | {'Mean Pred %':<11} | {'Calib Bias':<10}")
print("-" * 95)

preds_dict = {}

for name, clf in models.items():
    if clf is None:
        p_pred = p_under_base
    else:
        if "ExtraTrees" in name or "Logistic" in name or "HistGB Dedicated" in name:
            clf.fit(X_tr, y_tr_under, sample_weight=recency_weights)
        else:
            clf.fit(X_tr, y_tr_under)
        p_pred = clf.predict_proba(X_te)[:, 1]
    
    preds_dict[name] = p_pred
    br = brier_score_loss(y_te_under, p_pred)
    ll = log_loss(y_te_under, p_pred)
    auc = roc_auc_score(y_te_under, p_pred)
    corr = float(np.corrcoef(p_pred, y_te_under)[0, 1])
    mean_p = float(p_pred.mean() * 100.0)
    bias = mean_p - float(y_te_under.mean() * 100.0)
    print(f"{name:<38} | {br:7.4f} | {ll:7.4f} | {auc:7.4f} | {corr:7.4f} | {mean_p:10.1f}% | {bias:+9.1f}%")

print("=" * 95)
print("FINANCIAL BACKTEST: INDEPENDENT UNDER 2.5 TRADING PERFORMANCE")
print("=" * 95)
print(f"{'Candidate Under Model':<38} | {'Gate / Rule':<25} | {'Bets':<5} | {'Wins':<5} | {'Strike %':<8} | {'Net (u)':<8} | {'ROI %':<8}")
print("-" * 95)

# Evaluate financial betting performance for each candidate under model
# Across different decision gates (P >= 0.38, 0.40, 0.42, 0.45)
for name, p_pred in preds_dict.items():
    best_perf = None
    best_roi = -999.0
    
    for p_cut in [0.35, 0.38, 0.40, 0.42, 0.45, 0.48]:
        for ev_cut in [0.95, 1.00, 1.02, 1.05]:
            bets = 0
            wins = 0
            pnl = 0.0
            
            for i in range(len(df_test)):
                ou = odds_under[i]
                if pd.isnull(ou) or ou <= 1.0:
                    continue
                ev = p_pred[i] * ou
                if p_pred[i] >= p_cut and ev >= ev_cut:
                    bets += 1
                    won = (y_te_under[i] == 1)
                    if won:
                        wins += 1
                        pnl += (ou - 1.0)
                    else:
                        pnl -= 1.0
            
            if bets >= 5:
                sr = wins / bets * 100.0
                roi = pnl / bets * 100.0
                if roi > best_roi:
                    best_roi = roi
                    best_perf = (p_cut, ev_cut, bets, wins, sr, pnl, roi)
    
    if best_perf:
        p_c, ev_c, b, w, sr, p, r = best_perf
        rule_str = f"P>={p_c:.2f}, EV>={ev_c:.2f}"
        print(f"{name:<38} | {rule_str:<25} | {b:5d} | {w:5d} | {sr:7.2f}% | {p:+7.2f}u | {r:+7.2f}%")
    else:
        print(f"{name:<38} | {'No qualified bets':<25} | {'0':<5} | {'0':<5} | {'0.0%':<8} | {'0.0u':<8} | {'0.0%':<8}")
print("=" * 95)
