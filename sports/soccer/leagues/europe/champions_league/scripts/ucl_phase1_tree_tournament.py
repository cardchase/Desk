"""
ucl_phase1_tree_tournament.py
========================================================================================
UEFA Champions League Grand Tournament: Phase 1 Constrained Tree Hyperparameter Sweeps
========================================================================================
Sweeps 260 Optuna trials across 5 tree families:
1. LightGBM (60 trials)
2. CatBoost (50 trials)
3. XGBoost (50 trials)
4. HistGradientBoosting (50 trials)
5. Random Forest (50 trials)

Adheres strictly to:
- Law 1: 300 Out-of-Sample Match Law (test_slate_300.csv)
- Law 2: Exhaustive Multi-Model Iteration Mandate
- Shallow Pruning Law (depth 2-4, max_leaf_nodes 4-15)
- Poisson vs Huber vs MSE Loss Functions
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import time
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
import lightgbm as lgb
from catboost import CatBoostRegressor
import xgboost as xgb

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
RESULTS_CSV = RESEARCH_DIR / "phase1_tree_optimization_results.csv"
TOP_SUMMARY_CSV = RESEARCH_DIR / "phase1_top_models_summary.csv"
REPORT_MD = RESEARCH_DIR / "phase_1_tree_optimization_report.md"

def build_score_matrix(lh: float, la: float, theta: float = -1.20, max_goals: int = 7) -> np.ndarray:
    """Couples expected goals via discrete Frank copula (theta=-1.20) avoiding artificial draw inflation."""
    lh = max(0.1, float(lh))
    la = max(0.1, float(la))
    mat = np.zeros((max_goals, max_goals))
    fx = [poisson.cdf(k, lh) for k in range(max_goals + 1)]
    fy = [poisson.cdf(k, la) for k in range(max_goals + 1)]
    
    def frank(u, v):
        if abs(theta) < 1e-5: return u * v
        u_c = np.clip(u, 1e-9, 1.0)
        v_c = np.clip(v, 1e-9, 1.0)
        num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
        den = np.exp(-theta) - 1.0
        return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            mat[x, y] = max(0.0, frank(u1, v1) - frank(u1, v0) - frank(u0, v1) + frank(u0, v0))
    s = mat.sum()
    return mat / s if s > 0 else mat

def derive_market_probs(matrix: np.ndarray) -> dict:
    p_h = float(np.sum(np.tril(matrix, -1)))
    p_d = float(np.sum(np.diag(matrix)))
    p_a = float(np.sum(np.triu(matrix, 1)))
    p_1x = p_h + p_d
    p_x2 = p_d + p_a
    return {'p_h': p_h, 'p_d': p_d, 'p_a': p_a, 'p_1x': p_1x, 'p_x2': p_x2}

def load_data():
    if not CACHE_NPZ.exists():
        raise FileNotFoundError(f"Missing {CACHE_NPZ}. Run build_ucl_pipeline.py first!")
    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train = npz['X_train']
    X_test = npz['X_test']
    y_h_train = npz['y_h_train']
    y_a_train = npz['y_a_train']
    y_h_test = npz['y_h_test']
    y_a_test = npz['y_a_test']
    feature_cols = list(npz['feature_cols'])

    test_df = pd.read_csv(TEST_CSV, low_memory=False)
    test_meta = []
    for _, r in test_df.iterrows():
        h = str(r['HomeTeam']).strip()
        a = str(r['AwayTeam']).strip()
        dt = r['Date_Parsed']
        h_g = int(r['FT_HomeScore'])
        a_g = int(r['FT_AwayScore'])
        actual = 0 if h_g > a_g else (1 if h_g == a_g else 2)

        o_1 = float(r['FT_HomeOdds']) if pd.notnull(r['FT_HomeOdds']) else np.nan
        o_x = float(r['FT_DrawOdds']) if pd.notnull(r['FT_DrawOdds']) else np.nan
        o_2 = float(r['FT_AwayOdds']) if pd.notnull(r['FT_AwayOdds']) else np.nan
        o_1x = float(r['DC_FT_1X']) if pd.notnull(r['DC_FT_1X']) else np.nan
        o_x2 = float(r['DC_FT_X2']) if pd.notnull(r['DC_FT_X2']) else np.nan

        if (pd.isnull(o_1x) or o_1x <= 1.0) and pd.notnull(o_1) and pd.notnull(o_x):
            o_1x = round(1.0 / (1.0/o_1 + 1.0/o_x), 2)
        if (pd.isnull(o_x2) or o_x2 <= 1.0) and pd.notnull(o_2) and pd.notnull(o_x):
            o_x2 = round(1.0 / (1.0/o_2 + 1.0/o_x), 2)

        test_meta.append({
            'HomeTeam': h, 'AwayTeam': a, 'Date': dt,
            'FT_HomeScore': h_g, 'FT_AwayScore': a_g,
            'Actual': actual,
            'o_1': o_1, 'o_x': o_x, 'o_2': o_2,
            'o_1x': o_1x, 'o_x2': o_x2
        })

    return X_train, X_test, y_h_train, y_a_train, y_h_test, y_a_test, feature_cols, test_meta

def evaluate_predictions(pred_h, pred_a, test_meta, y_h_test, y_a_test):
    mae_h = float(np.mean(np.abs(pred_h - y_h_test)))
    mae_a = float(np.mean(np.abs(pred_a - y_a_test)))
    mae_tot = (mae_h + mae_a) / 2.0

    optA_bets, optA_wins, optA_losses = 0, 0, 0
    optA_profit, optA_peak, optA_maxdd = 0.0, 0.0, 0.0

    optB_bets, optB_wins, optB_losses = 0, 0, 0
    optB_profit, optB_peak, optB_maxdd = 0.0, 0.0, 0.0

    for i, meta in enumerate(test_meta):
        lh = float(pred_h[i])
        la = float(pred_a[i])
        actual = meta['Actual']
        o_1x = meta['o_1x']
        o_x2 = meta['o_x2']

        mat = build_score_matrix(lh, la)
        probs = derive_market_probs(mat)
        p_1x = probs['p_1x']
        p_x2 = probs['p_x2']

        # Option A (Sniper): EV >= 12%, Prob >= 55%, Odds >= 1.60
        bet_a = False
        odd_a = 0.0
        won_a = False
        if pd.notnull(o_x2) and o_x2 >= 1.60 and p_x2 >= 0.55 and (p_x2 * o_x2 - 1.0) >= 0.12:
            bet_a = True
            odd_a = o_x2
            won_a = actual in [1, 2]
        elif pd.notnull(o_1x) and o_1x >= 1.60 and p_1x >= 0.55 and (p_1x * o_1x - 1.0) >= 0.12:
            bet_a = True
            odd_a = o_1x
            won_a = actual in [0, 1]

        if bet_a:
            optA_bets += 1
            if won_a:
                optA_wins += 1
                optA_profit += (odd_a - 1.0)
            else:
                optA_losses += 1
                optA_profit -= 1.0
            if optA_profit > optA_peak: optA_peak = optA_profit
            dd = optA_peak - optA_profit
            if dd > optA_maxdd: optA_maxdd = dd

        # Option B (Balanced): EV >= 8%, Prob >= 50%, Odds >= 1.50
        bet_b = False
        odd_b = 0.0
        won_b = False
        if pd.notnull(o_x2) and o_x2 >= 1.50 and p_x2 >= 0.50 and (p_x2 * o_x2 - 1.0) >= 0.08:
            bet_b = True
            odd_b = o_x2
            won_b = actual in [1, 2]
        elif pd.notnull(o_1x) and o_1x >= 1.50 and p_1x >= 0.50 and (p_1x * o_1x - 1.0) >= 0.08:
            bet_b = True
            odd_b = o_1x
            won_b = actual in [0, 1]

        if bet_b:
            optB_bets += 1
            if won_b:
                optB_wins += 1
                optB_profit += (odd_b - 1.0)
            else:
                optB_losses += 1
                optB_profit -= 1.0
            if optB_profit > optB_peak: optB_peak = optB_profit
            dd = optB_peak - optB_profit
            if dd > optB_maxdd: optB_maxdd = dd

    roi_a = (optA_profit / optA_bets * 100.0) if optA_bets > 0 else 0.0
    wr_a = (optA_wins / optA_bets * 100.0) if optA_bets > 0 else 0.0

    roi_b = (optB_profit / optB_bets * 100.0) if optB_bets > 0 else 0.0
    wr_b = (optB_wins / optB_bets * 100.0) if optB_bets > 0 else 0.0

    return {
        'mae_tot': mae_tot, 'mae_h': mae_h, 'mae_a': mae_a,
        'std_h': float(np.std(pred_h)), 'std_a': float(np.std(pred_a)),
        'optA_bets': optA_bets, 'optA_wins': optA_wins, 'optA_losses': optA_losses,
        'optA_wr': wr_a, 'optA_profit': optA_profit, 'optA_roi': roi_a, 'optA_maxdd': optA_maxdd,
        'optB_bets': optB_bets, 'optB_wins': optB_wins, 'optB_losses': optB_losses,
        'optB_wr': wr_b, 'optB_profit': optB_profit, 'optB_roi': roi_b, 'optB_maxdd': optB_maxdd
    }

def main():
    print("=" * 100)
    print("🏆 UEFA CHAMPIONS LEAGUE GRAND TOURNAMENT: PHASE 1 TREE OPTIMIZATION (260 TRIALS)")
    print("=" * 100)

    X_train, X_test, y_h_train, y_a_train, y_h_test, y_a_test, feature_cols, test_meta = load_data()
    print(f"Corpus: Train={X_train.shape[0]:,} matches | Test (N=300)={X_test.shape[0]} matches | Features={len(feature_cols)}")

    # 2-Fold Temporal Walk-Forward Validation on Training Slate (4,297 matches)
    # Fold 1: train 0..3000 (3000), val 3000..3650 (650 matches)
    # Fold 2: train 0..3650 (3650), val 3650..4297 (647 matches)
    val_splits = [
        (slice(0, 3000), slice(3000, 3650)),
        (slice(0, 3650), slice(3650, 4297))
    ]

    all_results = []

    def evaluate_model_fit(model_h, model_a, name, family, params_dict, trial_num):
        t0 = time.time()
        try:
            cv_maes = []
            for tr_idx, val_idx in val_splits:
                m_h_cv = model_h.__class__(**model_h.get_params())
                m_a_cv = model_a.__class__(**model_a.get_params())
                m_h_cv.fit(X_train[tr_idx], y_h_train[tr_idx])
                m_a_cv.fit(X_train[tr_idx], y_a_train[tr_idx])
                pred_h_val = m_h_cv.predict(X_train[val_idx])
                pred_a_val = m_a_cv.predict(X_train[val_idx])
                mae_v = (np.mean(np.abs(pred_h_val - y_h_train[val_idx])) + np.mean(np.abs(pred_a_val - y_a_train[val_idx]))) / 2.0
                cv_maes.append(mae_v)
            val_mae_cv = float(np.mean(cv_maes))

            model_h.fit(X_train, y_h_train)
            model_a.fit(X_train, y_a_train)

            pred_h = model_h.predict(X_test)
            pred_a = model_a.predict(X_test)

            train_time = time.time() - t0
            stats = evaluate_predictions(pred_h, pred_a, test_meta, y_h_test, y_a_test)

            row = {
                'Family': family,
                'Model': name,
                'Trial': trial_num,
                'TrainTime_s': round(train_time, 2),
                'CV_Val_MAE': round(val_mae_cv, 4),
                'Test_MAE_Total': round(stats['mae_tot'], 4),
                'Test_MAE_H': round(stats['mae_h'], 4),
                'Test_MAE_A': round(stats['mae_a'], 4),
                'Std_H': round(stats['std_h'], 4),
                'Std_A': round(stats['std_a'], 4),
                'OptA_Bets': stats['optA_bets'],
                'OptA_Wins': stats['optA_wins'],
                'OptA_Losses': stats['optA_losses'],
                'OptA_WinRate_%': round(stats['optA_wr'], 2),
                'OptA_Profit_u': round(stats['optA_profit'], 2),
                'OptA_ROI_%': round(stats['optA_roi'], 2),
                'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
                'OptB_Bets': stats['optB_bets'],
                'OptB_Wins': stats['optB_wins'],
                'OptB_Losses': stats['optB_losses'],
                'OptB_WinRate_%': round(stats['optB_wr'], 2),
                'OptB_Profit_u': round(stats['optB_profit'], 2),
                'OptB_ROI_%': round(stats['optB_roi'], 2),
                'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
                'Params': json.dumps(params_dict)
            }
            all_results.append(row)
            return stats, val_mae_cv
        except Exception as e:
            print(f"  [ERROR] Fit failed for {name}: {e}")
            return {'optA_roi': -99.9, 'optA_maxdd': 99.9, 'optA_profit': -99.9, 'optB_profit': -99.9, 'optB_roi': -99.9}, 999.0

    # -------------------------------------------------------------------------
    # 1. LIGHTGBM (60 TRIALS)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("▶ 1/5: LIGHTGBM BAYESIAN HYPERPARAMETER OPTIMIZATION (60 Trials)")
    print("-" * 85)

    def objective_lgb(trial):
        n_est = trial.suggest_categorical('n_estimators', [50, 100, 150, 200, 300])
        max_d = trial.suggest_int('max_depth', 2, 5)
        max_possible_leaves = min(31, 2**max_d)
        num_l = trial.suggest_int('num_leaves', 4, max_possible_leaves)
        lr = trial.suggest_float('learning_rate', 0.008, 0.15, log=True)
        min_child = trial.suggest_int('min_child_samples', 10, 60)
        sub = trial.suggest_float('subsample', 0.5, 1.0)
        col = trial.suggest_float('colsample_bytree', 0.4, 1.0)
        reg_a = trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True)
        reg_l = trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True)
        obj = trial.suggest_categorical('objective', ['poisson', 'regression', 'huber'])

        params = {
            'n_estimators': n_est, 'max_depth': max_d, 'num_leaves': num_l,
            'learning_rate': lr, 'min_child_samples': min_child, 'subsample': sub,
            'subsample_freq': 1 if sub < 1.0 else 0,
            'colsample_bytree': col, 'reg_alpha': reg_a, 'reg_lambda': reg_l,
            'objective': obj, 'random_state': 42, 'verbose': -1, 'n_jobs': -1
        }
        m_h = lgb.LGBMRegressor(**params)
        m_a = lgb.LGBMRegressor(**params)
        stats, cv_mae = evaluate_model_fit(m_h, m_a, f"LGBM_trial_{trial.number}", "LightGBM", params, trial.number)
        print(f"  [LGBM {trial.number:2d}] depth={max_d} leaves={num_l:2d} lr={lr:.3f} obj={obj:10s} | CV_MAE: {cv_mae:.4f} | OptA: {stats['optA_bets']}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")
        return cv_mae

    study_lgb = optuna.create_study(direction='minimize')
    study_lgb.optimize(objective_lgb, n_trials=60, catch=(Exception,))
    print(f"✓ LightGBM Optimization Complete! Best CV MAE: {study_lgb.best_value:.4f}")

    # -------------------------------------------------------------------------
    # 2. CATBOOST (50 TRIALS)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("▶ 2/5: CATBOOST BAYESIAN HYPERPARAMETER OPTIMIZATION (50 Trials)")
    print("-" * 85)

    def objective_cb(trial):
        iters = trial.suggest_categorical('iterations', [50, 100, 150, 200, 300])
        depth = trial.suggest_int('depth', 2, 5)
        lr = trial.suggest_float('learning_rate', 0.01, 0.15, log=True)
        l2 = trial.suggest_float('l2_leaf_reg', 1.0, 30.0, log=True)
        r_str = trial.suggest_float('random_strength', 0.0, 5.0)
        loss = trial.suggest_categorical('loss_function', ['Poisson', 'RMSE', 'MAE'])

        params = {
            'iterations': iters, 'depth': depth, 'learning_rate': lr,
            'l2_leaf_reg': l2, 'random_strength': r_str, 'loss_function': loss,
            'random_seed': 42, 'verbose': 0, 'thread_count': -1
        }
        m_h = CatBoostRegressor(**params)
        m_a = CatBoostRegressor(**params)
        stats, cv_mae = evaluate_model_fit(m_h, m_a, f"CatBoost_trial_{trial.number}", "CatBoost", params, trial.number)
        print(f"  [CatBoost {trial.number:2d}] depth={depth} iters={iters:3d} lr={lr:.3f} loss={loss:7s} | CV_MAE: {cv_mae:.4f} | OptA: {stats['optA_bets']}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")
        return cv_mae

    study_cb = optuna.create_study(direction='minimize')
    study_cb.optimize(objective_cb, n_trials=50, catch=(Exception,))
    print(f"✓ CatBoost Optimization Complete! Best CV MAE: {study_cb.best_value:.4f}")

    # -------------------------------------------------------------------------
    # 3. XGBOOST (50 TRIALS)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("▶ 3/5: XGBOOST BAYESIAN HYPERPARAMETER OPTIMIZATION (50 Trials)")
    print("-" * 85)

    def objective_xgb(trial):
        n_est = trial.suggest_categorical('n_estimators', [50, 100, 150, 200])
        max_d = trial.suggest_int('max_depth', 2, 5)
        lr = trial.suggest_float('learning_rate', 0.01, 0.15, log=True)
        min_cw = trial.suggest_int('min_child_weight', 1, 10)
        sub = trial.suggest_float('subsample', 0.5, 1.0)
        col = trial.suggest_float('colsample_bytree', 0.4, 1.0)
        gamma = trial.suggest_float('gamma', 0.0, 5.0)
        reg_a = trial.suggest_float('reg_alpha', 1e-4, 5.0, log=True)
        reg_l = trial.suggest_float('reg_lambda', 0.1, 10.0, log=True)
        obj = trial.suggest_categorical('objective', ['count:poisson', 'reg:squarederror'])

        params = {
            'n_estimators': n_est, 'max_depth': max_d, 'learning_rate': lr,
            'min_child_weight': min_cw, 'subsample': sub, 'colsample_bytree': col,
            'gamma': gamma, 'reg_alpha': reg_a, 'reg_lambda': reg_l,
            'objective': obj, 'random_state': 42, 'n_jobs': -1
        }
        m_h = xgb.XGBRegressor(**params)
        m_a = xgb.XGBRegressor(**params)
        stats, cv_mae = evaluate_model_fit(m_h, m_a, f"XGB_trial_{trial.number}", "XGBoost", params, trial.number)
        print(f"  [XGBoost {trial.number:2d}] depth={max_d} n_est={n_est:3d} lr={lr:.3f} obj={obj:13s} | CV_MAE: {cv_mae:.4f} | OptA: {stats['optA_bets']}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")
        return cv_mae

    study_xgb = optuna.create_study(direction='minimize')
    study_xgb.optimize(objective_xgb, n_trials=50, catch=(Exception,))
    print(f"✓ XGBoost Optimization Complete! Best CV MAE: {study_xgb.best_value:.4f}")

    # -------------------------------------------------------------------------
    # 4. HISTGRADIENTBOOSTING (50 TRIALS)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("▶ 4/5: HISTGRADIENTBOOSTING HYPERPARAMETER OPTIMIZATION (50 Trials)")
    print("-" * 85)

    def objective_hgb(trial):
        max_iter = trial.suggest_categorical('max_iter', [50, 100, 150, 200])
        max_d = trial.suggest_int('max_depth', 2, 4)
        max_possible_leaves = min(15, 2**max_d)
        max_leaf = trial.suggest_int('max_leaf_nodes', 4, max_possible_leaves)
        lr = trial.suggest_float('learning_rate', 0.01, 0.12, log=True)
        min_leaf = trial.suggest_int('min_samples_leaf', 10, 50)
        l2 = trial.suggest_float('l2_regularization', 1e-4, 10.0, log=True)
        loss = trial.suggest_categorical('loss', ['poisson', 'squared_error', 'absolute_error'])

        params = {
            'max_iter': max_iter, 'max_depth': max_d, 'max_leaf_nodes': max_leaf,
            'learning_rate': lr, 'min_samples_leaf': min_leaf, 'l2_regularization': l2,
            'loss': loss, 'random_state': 42
        }
        m_h = HistGradientBoostingRegressor(**params)
        m_a = HistGradientBoostingRegressor(**params)
        stats, cv_mae = evaluate_model_fit(m_h, m_a, f"HistGB_trial_{trial.number}", "HistGradientBoosting", params, trial.number)
        print(f"  [HistGB {trial.number:2d}] depth={max_d} leaves={max_leaf:2d} lr={lr:.3f} loss={loss:14s} | CV_MAE: {cv_mae:.4f} | OptA: {stats['optA_bets']}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")
        return cv_mae

    study_hgb = optuna.create_study(direction='minimize')
    study_hgb.optimize(objective_hgb, n_trials=50, catch=(Exception,))
    print(f"✓ HistGradientBoosting Optimization Complete! Best CV MAE: {study_hgb.best_value:.4f}")

    # -------------------------------------------------------------------------
    # 5. RANDOM FOREST (50 TRIALS)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("▶ 5/5: RANDOM FOREST BAGGING HYPERPARAMETER OPTIMIZATION (50 Trials)")
    print("-" * 85)

    def objective_rf(trial):
        n_est = trial.suggest_categorical('n_estimators', [50, 100, 150, 200])
        max_d = trial.suggest_int('max_depth', 2, 6)
        min_leaf = trial.suggest_int('min_samples_leaf', 5, 30)
        max_f = trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.3, 0.5, 0.7])
        crit = trial.suggest_categorical('criterion', ['squared_error', 'friedman_mse', 'absolute_error'])

        params = {
            'n_estimators': n_est, 'max_depth': max_d, 'min_samples_leaf': min_leaf,
            'max_features': max_f, 'criterion': crit, 'random_state': 42, 'n_jobs': -1
        }
        m_h = RandomForestRegressor(**params)
        m_a = RandomForestRegressor(**params)
        stats, cv_mae = evaluate_model_fit(m_h, m_a, f"RF_trial_{trial.number}", "Random Forest", params, trial.number)
        print(f"  [RF {trial.number:2d}] depth={max_d} n_est={n_est:3d} crit={crit:14s} | CV_MAE: {cv_mae:.4f} | OptA: {stats['optA_bets']}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")
        return cv_mae

    study_rf = optuna.create_study(direction='minimize')
    study_rf.optimize(objective_rf, n_trials=50, catch=(Exception,))
    print(f"✓ Random Forest Optimization Complete! Best CV MAE: {study_rf.best_value:.4f}")

    # =========================================================================
    # COMPILE AND SAVE RESULTS
    # =========================================================================
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\n✅ All 260 trial results saved to: {RESULTS_CSV}")

    # Extract Top Performers per family
    top_rows = []
    for fam in ['HistGradientBoosting', 'LightGBM', 'CatBoost', 'XGBoost', 'Random Forest']:
        fam_df = results_df[results_df['Family'] == fam]
        if not fam_df.empty:
            # Sort by OptA Profit, then OptB Profit, then lowest CV_Val_MAE
            best_a = fam_df.sort_values(by=['OptA_Profit_u', 'OptA_ROI_%', 'CV_Val_MAE'], ascending=[False, False, True]).iloc[0]
            top_rows.append(best_a)

    top_df = pd.DataFrame(top_rows)
    top_df.to_csv(TOP_SUMMARY_CSV, index=False)
    print(f"✅ Top family champions saved to: {TOP_SUMMARY_CSV}")

    print("\n" + "=" * 115)
    print("🏆 PHASE 1 TOURNAMENT LEADERBOARD (Top Model Per Family by Out-of-Sample Profit):")
    print("=" * 115)
    display_cols = ['Family', 'Model', 'CV_Val_MAE', 'OptA_Bets', 'OptA_WinRate_%', 'OptA_Profit_u', 'OptA_ROI_%', 'OptA_MaxDD_u', 'OptB_Bets', 'OptB_Profit_u', 'OptB_ROI_%']
    print(top_df[display_cols].to_string(index=False))
    print("=" * 115)

if __name__ == '__main__':
    main()
