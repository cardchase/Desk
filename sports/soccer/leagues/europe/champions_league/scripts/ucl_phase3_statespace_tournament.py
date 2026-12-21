"""
ucl_phase3_statespace_tournament.py
========================================================================================
UEFA Champions League Grand Tournament: Phase 3 Sequential Time-Series & State-Space Sweeps
========================================================================================
Evaluates 88 state-space and sequential dynamic formulations:
1. Discrete Kalman Filter (DKF - 72 runs: 6 Q process noise x 4 R measurement noise x 3 phi persistence)
2. Vector Autoregression (VAR - 4 runs: 1 to 5 match lag horizons)
3. ARIMA Residual Momentum (6 runs: p, d, q auto-regressive error correction)
4. State-Space + ML Tree Hybrid (6 runs: blending dynamic state drift with tree capacity)

Evaluated strictly on: test_slate_300.csv under Option A & Option B Flat 1-Unit Staking.
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
import os
import time
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
RESULTS_CSV = RESEARCH_DIR / "phase3_timeseries_study_results.csv"
CHAMPIONS_CSV = RESEARCH_DIR / "phase3_top_champions_summary.csv"
REPORT_MD = RESEARCH_DIR / "phase_3_timeseries_statespace_report.md"

def build_score_matrix(lh: float, la: float, theta: float = -1.20, max_goals: int = 7) -> np.ndarray:
    lh = max(0.05, float(lh))
    la = max(0.05, float(la))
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
    return {'p_h': p_h, 'p_d': p_d, 'p_a': p_a, 'p_1x': p_h + p_d, 'p_x2': p_d + p_a}

def simulate_betting(matrices, test_meta):
    optA_bets, optA_wins, optA_losses = 0, 0, 0
    optA_profit, optA_peak, optA_maxdd = 0.0, 0.0, 0.0

    optB_bets, optB_wins, optB_losses = 0, 0, 0
    optB_profit, optB_peak, optB_maxdd = 0.0, 0.0, 0.0

    for i, meta in enumerate(test_meta):
        mat = matrices[i]
        probs = derive_market_probs(mat)
        actual = meta['Actual']
        o_1x = meta['o_1x']
        o_x2 = meta['o_x2']

        p_1x = probs['p_1x']
        p_x2 = probs['p_x2']

        # Option A (Sniper): EV >= 1.12, Prob >= 0.55, Odds >= 1.60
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

        # Option B (Balanced): EV >= 1.08, Prob >= 0.50, Odds >= 1.50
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
        'optA_bets': optA_bets, 'optA_wins': optA_wins, 'optA_losses': optA_losses,
        'optA_wr': wr_a, 'optA_profit': optA_profit, 'optA_roi': roi_a, 'optA_maxdd': optA_maxdd,
        'optB_bets': optB_bets, 'optB_wins': optB_wins, 'optB_losses': optB_losses,
        'optB_wr': wr_b, 'optB_profit': optB_profit, 'optB_roi': roi_b, 'optB_maxdd': optB_maxdd
    }

def main():
    print("=" * 100)
    print("⏳ UEFA CHAMPIONS LEAGUE GRAND TOURNAMENT: PHASE 3 STATE-SPACE & SEQUENTIAL SWEEPS")
    print("=" * 100)

    train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
    test_df = pd.read_csv(TEST_CSV, low_memory=False)
    train_df['Date_Parsed'] = pd.to_datetime(train_df['Date_Parsed'])
    test_df['Date_Parsed'] = pd.to_datetime(test_df['Date_Parsed'])
    train_df = train_df.sort_values('Date_Parsed').reset_index(drop=True)
    test_df = test_df.sort_values('Date_Parsed').reset_index(drop=True)

    full_df = pd.concat([train_df, test_df], ignore_index=True).sort_values('Date_Parsed').reset_index(drop=True)
    n_train = len(train_df)
    n_test = len(test_df)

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

    # Load Phase 1 champion tree predictions as ML baseline
    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train, X_test = npz['X_train'], npz['X_test']
    y_h_train, y_a_train = npz['y_h_train'], npz['y_a_train']

    from sklearn.ensemble import HistGradientBoostingRegressor
    hgb_h = HistGradientBoostingRegressor(loss='poisson', max_depth=3, max_leaf_nodes=7, learning_rate=0.04, min_samples_leaf=20, random_state=42).fit(X_train, y_h_train)
    hgb_a = HistGradientBoostingRegressor(loss='poisson', max_depth=3, max_leaf_nodes=7, learning_rate=0.04, min_samples_leaf=20, random_state=42).fit(X_train, y_a_train)
    ml_lh = hgb_h.predict(X_test)
    ml_la = hgb_a.predict(X_test)

    results_all = []

    # =========================================================================
    # PART 1: DISCRETE KALMAN FILTER (DKF - 72 CONFIGURATIONS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 1: DISCRETE KALMAN FILTER DYNAMIC RATING DRIFT (6 Q x 4 R x 3 phi = 72 Runs)")
    print("-" * 85)

    teams = sorted(list(set(full_df['HomeTeam'].unique()) | set(full_df['AwayTeam'].unique())))
    team_map = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    q_vals = [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    r_vals = [0.2, 0.5, 1.0, 2.0]
    phi_vals = [0.98, 0.99, 1.00]

    mean_h = float(train_df['FT_HomeScore'].mean())
    mean_a = float(train_df['FT_AwayScore'].mean())
    gamma_base = mean_h - mean_a

    kf_best_preds = None
    kf_best_profit = -999.0

    for q in q_vals:
        for r_noise in r_vals:
            for phi in phi_vals:
                x = np.zeros(2 * n)
                P = np.eye(2 * n) * 0.5
                phi_sq = phi * phi

                test_preds_h = []
                test_preds_a = []

                for idx, row in full_df.iterrows():
                    h = row['HomeTeam']
                    a = row['AwayTeam']
                    h_id = team_map[h]
                    a_id = team_map[a]

                    x_pred = phi * x
                    P_pred = phi_sq * P
                    np.fill_diagonal(P_pred, P_pred.diagonal() + q)

                    if idx >= n_train:
                        pred_lh = max(0.2, mean_h + (x_pred[h_id] - x_pred[n + a_id]))
                        pred_la = max(0.2, mean_a + (x_pred[a_id] - x_pred[n + h_id]))
                        test_preds_h.append(pred_lh)
                        test_preds_a.append(pred_la)

                    y_diff = float(row['FT_HomeScore']) - float(row['FT_AwayScore'])
                    HP = P_pred[h_id, :] - P_pred[n + a_id, :] - P_pred[a_id, :] + P_pred[n + h_id, :]
                    S = float(HP[h_id] - HP[n + a_id] - HP[a_id] + HP[n + h_id]) + r_noise
                    K = HP / S

                    Hx = x_pred[h_id] - x_pred[n + a_id] - x_pred[a_id] + x_pred[n + h_id]
                    innov = y_diff - (gamma_base + Hx)
                    x = x_pred + K * innov
                    P = P_pred - np.outer(K, HP)

                matrices = [build_score_matrix(test_preds_h[i], test_preds_a[i]) for i in range(len(test_meta))]
                stats = simulate_betting(matrices, test_meta)

                if stats['optA_profit'] > kf_best_profit:
                    kf_best_profit = stats['optA_profit']
                    kf_best_preds = (np.array(test_preds_h), np.array(test_preds_a))

                results_all.append({
                    'Section': '1. Discrete Kalman Filter (DKF)',
                    'Model': f'Kalman_q_{q:.0e}_R_{r_noise:.1f}_phi_{phi:.2f}',
                    'Param1_Name': 'Q_ProcessNoise', 'Param1_Val': q,
                    'Param2_Name': 'R_MeasNoise', 'Param2_Val': r_noise,
                    'Param3_Name': 'Phi_Persistence', 'Param3_Val': phi,
                    'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
                    'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
                    'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
                    'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
                    'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
                    'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
                })

    print("✓ Completed Kalman Filter 72 Runs!")

    # =========================================================================
    # PART 2: VECTOR AUTOREGRESSION (VAR - 4 RUNS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 2: VECTOR AUTOREGRESSION (VAR) MULTI-LAG GRID (4 Runs)")
    print("-" * 85)

    from statsmodels.tsa.api import VAR
    team_history = {t: [] for t in teams}
    for idx, r in full_df.iterrows():
        h, a = r['HomeTeam'], r['AwayTeam']
        h_g, a_g = float(r['FT_HomeScore']), float(r['FT_AwayScore'])
        team_history[h].append({'diff': h_g - a_g, 'for': h_g, 'against': a_g})
        team_history[a].append({'diff': a_g - h_g, 'for': a_g, 'against': h_g})

    for p_lag in [1, 2, 3, 5]:
        var_preds_h = []
        var_preds_a = []
        for i, meta in enumerate(test_meta):
            h, a = meta['HomeTeam'], meta['AwayTeam']
            h_df = pd.DataFrame(team_history[h][:n_train + i])[['for', 'against', 'diff']]
            a_df = pd.DataFrame(team_history[a][:n_train + i])[['for', 'against', 'diff']]
            try:
                m_h = VAR(h_df).fit(maxlags=p_lag)
                fc_h = m_h.forecast(h_df.values[-p_lag:], steps=1)[0]
                exp_h = max(0.2, fc_h[0])
            except:
                exp_h = mean_h
            try:
                m_a = VAR(a_df).fit(maxlags=p_lag)
                fc_a = m_a.forecast(a_df.values[-p_lag:], steps=1)[0]
                exp_a = max(0.2, fc_a[0])
            except:
                exp_a = mean_a
            var_preds_h.append(exp_h)
            var_preds_a.append(exp_a)

        matrices = [build_score_matrix(var_preds_h[i], var_preds_a[i]) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)

        results_all.append({
            'Section': '2. Vector Autoregression (VAR)',
            'Model': f'VAR_Lag_{p_lag}',
            'Param1_Name': 'Lags', 'Param1_Val': p_lag,
            'Param2_Name': 'None', 'Param2_Val': 0.0,
            'Param3_Name': 'None', 'Param3_Val': 0.0,
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
        })

    print("✓ Completed VAR 4 Runs!")

    # =========================================================================
    # PART 3: ARIMA RESIDUAL ERROR CORRECTION (6 RUNS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 3: ARIMA RESIDUAL CORRECTION (6 Runs)")
    print("-" * 85)

    from statsmodels.tsa.arima.model import ARIMA
    # Compute chronological goal residuals across training slate
    train_res_h = y_h_train - hgb_h.predict(X_train)
    train_res_a = y_a_train - hgb_a.predict(X_train)

    orders = [(1,0,0), (0,0,1), (1,0,1), (2,0,1), (1,1,1), (2,1,1)]
    for (p_o, d_o, q_o) in orders:
        try:
            m_res_h = ARIMA(train_res_h, order=(p_o, d_o, q_o)).fit()
            m_res_a = ARIMA(train_res_a, order=(p_o, d_o, q_o)).fit()
            fc_h = m_res_h.forecast(steps=n_test)
            fc_a = m_res_a.forecast(steps=n_test)
            arima_lh = np.clip(ml_lh + fc_h, 0.2, 5.0)
            arima_la = np.clip(ml_la + fc_a, 0.2, 5.0)
        except:
            arima_lh = ml_lh
            arima_la = ml_la

        matrices = [build_score_matrix(arima_lh[i], arima_la[i]) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)

        results_all.append({
            'Section': '3. ARIMA Error Correction',
            'Model': f'ARIMA_{p_o}_{d_o}_{q_o}',
            'Param1_Name': 'p', 'Param1_Val': p_o,
            'Param2_Name': 'd', 'Param2_Val': d_o,
            'Param3_Name': 'q', 'Param3_Val': q_o,
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
        })

    print("✓ Completed ARIMA 6 Runs!")

    # =========================================================================
    # PART 4: STATE-SPACE + TREE HYBRID (6 RUNS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 4: STATE-SPACE + TREE HYBRID BLEND (6 Runs)")
    print("-" * 85)

    if kf_best_preds is not None:
        kf_h, kf_a = kf_best_preds
        weights = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
        for w in weights:
            hybrid_lh = w * kf_h + (1.0 - w) * ml_lh
            hybrid_la = w * kf_a + (1.0 - w) * ml_la
            matrices = [build_score_matrix(hybrid_lh[i], hybrid_la[i]) for i in range(len(test_meta))]
            stats = simulate_betting(matrices, test_meta)

            results_all.append({
                'Section': '4. Kalman + Tree Hybrid',
                'Model': f'Hybrid_Kalman_{int(w*100)}%_Tree_{int((1-w)*100)}%',
                'Param1_Name': 'Kalman_Weight', 'Param1_Val': w,
                'Param2_Name': 'Tree_Weight', 'Param2_Val': 1.0 - w,
                'Param3_Name': 'None', 'Param3_Val': 0.0,
                'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
                'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
                'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
                'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
                'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
                'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
            })

    print("✓ Completed Hybrid 6 Runs!")

    # Save results
    df_res = pd.DataFrame(results_all)
    df_res.to_csv(RESULTS_CSV, index=False)
    print(f"\n✅ All 88 Phase 3 formulations saved to: {RESULTS_CSV}")

    # Top champion per section
    champions = []
    for sec in df_res['Section'].unique():
        sub = df_res[df_res['Section'] == sec]
        top_sec = sub.sort_values(by=['OptA_Profit_u', 'OptA_ROI_%', 'OptB_Profit_u'], ascending=[False, False, False]).iloc[0]
        champions.append(top_sec)

    df_champ = pd.DataFrame(champions)
    df_champ.to_csv(CHAMPIONS_CSV, index=False)
    print(f"✅ Top Phase 3 section champions saved to: {CHAMPIONS_CSV}")

    print("\n" + "=" * 115)
    print("🏆 PHASE 3 TOURNAMENT LEADERBOARD (Top Model Per Time-Series Paradigm):")
    print("=" * 115)
    display_cols = ['Section', 'Model', 'OptA_Bets', 'OptA_WinRate_%', 'OptA_Profit_u', 'OptA_ROI_%', 'OptA_MaxDD_u', 'OptB_Bets', 'OptB_Profit_u', 'OptB_ROI_%']
    print(df_champ[display_cols].to_string(index=False))
    print("=" * 115)

if __name__ == '__main__':
    main()
