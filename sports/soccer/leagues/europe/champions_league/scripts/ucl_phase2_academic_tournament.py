"""
ucl_phase2_academic_tournament.py
========================================================================================
UEFA Champions League Grand Tournament: Phase 2 Academic Count & Copula Sweeps
========================================================================================
Evaluates 117 generative scoreline probability matrix formulations:
1. Dynamic Dixon-Coles MLE Surface Sweep (49 runs: 7 time decays x 7 rho couplings)
2. Karlis & Ntzoufras Bivariate Poisson (24 runs: fixed vs dynamic tempo covariance shocks)
3. Discrete Bivariate Copulas (28 runs: Frank, Clayton, Gumbel, Gaussian)
4. Negative Binomial (NB2) Overdispersion (16 runs: dispersion alpha x rho coupling)

Tests the Sovereign Rule: Eliminating artificial draw inflation in continental play.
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
from scipy.stats import poisson, norm
from scipy.optimize import minimize

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
RESULTS_CSV = RESEARCH_DIR / "phase2_academic_study_results.csv"
CHAMPIONS_CSV = RESEARCH_DIR / "phase2_top_champions_summary.csv"
REPORT_MD = RESEARCH_DIR / "phase_2_academic_models_report.md"

# =========================================================================
# SCORE MATRIX BUILDERS
# =========================================================================

def build_dixon_coles_matrix(lh: float, la: float, rho: float = -0.13, max_goals: int = 7) -> np.ndarray:
    """Canonical Dixon-Coles (1997) coupled Poisson matrix."""
    lh = max(0.05, float(lh))
    la = max(0.05, float(la))
    matrix = np.zeros((max_goals, max_goals))
    for x in range(max_goals):
        for y in range(max_goals):
            p = poisson.pmf(x, lh) * poisson.pmf(y, la)
            tau = 1.0
            if x == 0 and y == 0:
                tau = 1.0 - (lh * la * rho)
            elif x == 0 and y == 1:
                tau = 1.0 + (lh * rho)
            elif x == 1 and y == 0:
                tau = 1.0 + (la * rho)
            elif x == 1 and y == 1:
                tau = 1.0 - rho
            matrix[x, y] = max(0.0, p * max(0.0, tau))
    s = matrix.sum()
    return matrix / s if s > 0 else matrix

def build_bivariate_poisson_matrix(lh: float, la: float, l3: float = 0.10, max_goals: int = 7) -> np.ndarray:
    """Karlis & Ntzoufras (2003) bivariate Poisson with shared covariance shock l3."""
    lh = max(0.05, float(lh))
    la = max(0.05, float(la))
    l3 = min(min(lh, la) * 0.95, max(0.0, float(l3)))
    matrix = np.zeros((max_goals, max_goals))
    l1 = max(0.02, lh - l3)
    l2 = max(0.02, la - l3)
    term_base = math.exp(-(l1 + l2 + l3))

    for x in range(max_goals):
        for y in range(max_goals):
            val = 0.0
            for k in range(min(x, y) + 1):
                num = (l1 ** (x - k)) * (l2 ** (y - k)) * (l3 ** k)
                den = math.factorial(x - k) * math.factorial(y - k) * math.factorial(k)
                val += num / den
            matrix[x, y] = term_base * val
    s = matrix.sum()
    return matrix / s if s > 0 else matrix

def frank_copula(u, v, theta):
    if abs(theta) < 1e-5:
        return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    val = - (1.0 / theta) * np.log(1.0 + num / den)
    return np.clip(val, 0.0, 1.0)

def clayton_copula(u, v, theta):
    if u <= 1e-9 or v <= 1e-9: return 0.0
    if u >= 1.0: return v
    if v >= 1.0: return u
    if theta <= 1e-5: return u * v
    term = (u ** (-theta)) + (v ** (-theta)) - 1.0
    if term <= 0.0: return 0.0
    return float(term ** (-1.0 / theta))

def gumbel_copula(u, v, theta):
    if u <= 1e-9 or v <= 1e-9: return 0.0
    if u >= 1.0: return v
    if v >= 1.0: return u
    if theta <= 1.0001: return u * v
    t1 = (-np.log(np.clip(u, 1e-9, 1.0))) ** theta
    t2 = (-np.log(np.clip(v, 1e-9, 1.0))) ** theta
    return float(np.exp(-( (t1 + t2) ** (1.0 / theta) )))

def gaussian_copula(u, v, r):
    if abs(r) < 1e-5: return u * v
    u_c = np.clip(u, 1e-7, 1.0 - 1e-7)
    v_c = np.clip(v, 1e-7, 1.0 - 1e-7)
    z1 = norm.ppf(u_c)
    z2 = norm.ppf(v_c)
    from scipy.stats import multivariate_normal
    cov = [[1.0, r], [r, 1.0]]
    return float(multivariate_normal.cdf([z1, z2], mean=[0, 0], cov=cov))

def build_copula_matrix(lh: float, la: float, cop_fn, theta, max_goals: int = 7) -> np.ndarray:
    lh = max(0.05, float(lh))
    la = max(0.05, float(la))
    fx = [poisson.cdf(k, lh) for k in range(max_goals + 1)]
    fy = [poisson.cdf(k, la) for k in range(max_goals + 1)]

    matrix = np.zeros((max_goals, max_goals))
    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            c11 = cop_fn(u1, v1, theta)
            c10 = cop_fn(u1, v0, theta)
            c01 = cop_fn(u0, v1, theta)
            c00 = cop_fn(u0, v0, theta)
            matrix[x, y] = max(0.0, c11 - c10 - c01 + c00)
    s = matrix.sum()
    return matrix / s if s > 0 else matrix

def build_negative_binomial_matrix(lh: float, la: float, alpha: float = 0.10, rho: float = -0.13, max_goals: int = 7) -> np.ndarray:
    from scipy.stats import nbinom
    lh = max(0.05, float(lh))
    la = max(0.05, float(la))

    def nb_pmf(k, mu):
        if alpha <= 1e-5: return poisson.pmf(k, mu)
        r = 1.0 / alpha
        p = 1.0 / (1.0 + alpha * mu)
        return nbinom.pmf(k, r, p)

    matrix = np.zeros((max_goals, max_goals))
    for x in range(max_goals):
        for y in range(max_goals):
            p = nb_pmf(x, lh) * nb_pmf(y, la)
            tau = 1.0
            if x == 0 and y == 0: tau = 1.0 - (lh * la * rho)
            elif x == 0 and y == 1: tau = 1.0 + (lh * rho)
            elif x == 1 and y == 0: tau = 1.0 + (la * rho)
            elif x == 1 and y == 1: tau = 1.0 - rho
            matrix[x, y] = max(0.0, p * max(0.0, tau))
    s = matrix.sum()
    return matrix / s if s > 0 else matrix

# =========================================================================
# MARKET PROBABILITY EXTRACTION & BETTING SIMULATOR
# =========================================================================

def derive_market_probs(matrix: np.ndarray) -> dict:
    p_h = float(np.sum(np.tril(matrix, -1)))
    p_d = float(np.sum(np.diag(matrix)))
    p_a = float(np.sum(np.triu(matrix, 1)))
    return {
        '1X2_Home': p_h, '1X2_Draw': p_d, '1X2_Away': p_a,
        'DC_1X': p_h + p_d, 'DC_X2': p_d + p_a
    }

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

        p_1x = probs['DC_1X']
        p_x2 = probs['DC_X2']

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
    print("🔬 UEFA CHAMPIONS LEAGUE GRAND TOURNAMENT: PHASE 2 ACADEMIC COUNT & COPULA SWEEPS")
    print("=" * 100)

    train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
    test_df = pd.read_csv(TEST_CSV, low_memory=False)
    train_df['Date_Parsed'] = pd.to_datetime(train_df['Date_Parsed'])
    test_df['Date_Parsed'] = pd.to_datetime(test_df['Date_Parsed'])
    train_df = train_df.sort_values('Date_Parsed').reset_index(drop=True)
    test_df = test_df.sort_values('Date_Parsed').reset_index(drop=True)

    max_train_date = train_df['Date_Parsed'].max()
    train_df['days_ago'] = (max_train_date - train_df['Date_Parsed']).dt.total_seconds() / 86400.0

    # Build test metadata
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

    # Load precomputed feature arrays
    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train, X_test = npz['X_train'], npz['X_test']
    y_h_train, y_a_train = npz['y_h_train'], npz['y_a_train']

    from sklearn.ensemble import HistGradientBoostingRegressor
    # Fit HistGB Poisson marginal predictor
    print("Fitting baseline HistGB Poisson marginal predictor...")
    hgb_h = HistGradientBoostingRegressor(loss='poisson', max_depth=3, max_leaf_nodes=7, learning_rate=0.04, min_samples_leaf=20, random_state=42).fit(X_train, y_h_train)
    hgb_a = HistGradientBoostingRegressor(loss='poisson', max_depth=3, max_leaf_nodes=7, learning_rate=0.04, min_samples_leaf=20, random_state=42).fit(X_train, y_a_train)
    ml_lh = hgb_h.predict(X_test)
    ml_la = hgb_a.predict(X_test)
    print(f"Marginal xG generated: Home mean={ml_lh.mean():.3f}, Away mean={ml_la.mean():.3f}")

    results_all = []

    # =========================================================================
    # PART 1: DYNAMIC DIXON-COLES MLE PARAMETER SWEEP (49 RUNS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 1: DIXON-COLES MLE PARAMETER SWEEP (7 xi x 7 rho Grid = 49 Runs)")
    print("-" * 85)

    teams = sorted(list(set(train_df['HomeTeam'].unique()) | set(train_df['AwayTeam'].unique()) | set(test_df['HomeTeam'].unique()) | set(test_df['AwayTeam'].unique())))
    team_map = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)

    home_idx_tr = train_df['HomeTeam'].map(team_map).values
    away_idx_tr = train_df['AwayTeam'].map(team_map).values
    h_goals_tr = train_df['FT_HomeScore'].values.astype(float)
    a_goals_tr = train_df['FT_AwayScore'].values.astype(float)
    days_tr = train_df['days_ago'].values.astype(float)

    xi_values = [0.0000, 0.0005, 0.0010, 0.0018, 0.0030, 0.0050, 0.0080]
    rho_values = [0.00, -0.05, -0.10, -0.13, -0.18, -0.25, 0.05]

    mle_fitted_rates = {}
    for xi in xi_values:
        weights = np.exp(-xi * days_tr)
        def neg_log_lik(params):
            alpha = np.zeros(n_teams)
            alpha[:-1] = params[:n_teams-1]
            alpha[-1] = -np.sum(alpha[:-1])
            beta = params[n_teams-1:2*n_teams-1]
            gamma = params[-1]

            log_lh = alpha[home_idx_tr] - beta[away_idx_tr] + gamma
            log_la = alpha[away_idx_tr] - beta[home_idx_tr]
            lh = np.exp(np.clip(log_lh, -3.0, 3.0))
            la = np.exp(np.clip(log_la, -3.0, 3.0))
            ll = weights * (h_goals_tr * np.log(lh) - lh + a_goals_tr * np.log(la) - la)
            return -np.sum(ll)

        init_p = np.zeros(2 * n_teams)
        init_p[-1] = 0.25
        res = minimize(neg_log_lik, init_p, method='L-BFGS-B', options={'maxiter': 100})

        alpha_fit = np.zeros(n_teams)
        alpha_fit[:-1] = res.x[:n_teams-1]
        alpha_fit[-1] = -np.sum(alpha_fit[:-1])
        beta_fit = res.x[n_teams-1:2*n_teams-1]
        gamma_fit = res.x[-1]

        test_lh, test_la = [], []
        for meta in test_meta:
            h_id = team_map.get(meta['HomeTeam'], 0)
            a_id = team_map.get(meta['AwayTeam'], 0)
            lh = np.exp(alpha_fit[h_id] - beta_fit[a_id] + gamma_fit)
            la = np.exp(alpha_fit[a_id] - beta_fit[h_id])
            test_lh.append(lh)
            test_la.append(la)
        mle_fitted_rates[xi] = (np.array(test_lh), np.array(test_la), gamma_fit)

    for xi in xi_values:
        lh_arr, la_arr, gamma_est = mle_fitted_rates[xi]
        half_life_days = int(math.log(2) / xi) if xi > 0 else 99999
        for rho in rho_values:
            matrices = [build_dixon_coles_matrix(lh_arr[i], la_arr[i], rho=rho) for i in range(len(test_meta))]
            stats = simulate_betting(matrices, test_meta)

            row = {
                'Section': '1. Standalone Dixon-Coles MLE',
                'Model': f'DC_xi_{xi:.4f}_rho_{rho:+.2f}',
                'Param1_Name': 'Xi_Decay', 'Param1_Val': xi,
                'Param2_Name': 'Rho_Coupling', 'Param2_Val': rho,
                'Param3_Name': 'HalfLife_Days', 'Param3_Val': half_life_days,
                'HomeAdv_Gamma': round(gamma_est, 3),
                'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
                'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
                'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
                'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
                'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
                'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2)
            }
            results_all.append(row)

    print("✓ Completed Dixon-Coles MLE 49 Surface Runs!")

    # =========================================================================
    # PART 2: KARLIS & NTZOUFRAS BIVARIATE POISSON (24 RUNS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 2: KARLIS & NTZOUFRAS BIVARIATE POISSON (24 Runs)")
    print("-" * 85)

    fixed_l3_vals = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    for l3 in fixed_l3_vals:
        matrices = [build_bivariate_poisson_matrix(ml_lh[i], ml_la[i], l3=l3) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)
        results_all.append({
            'Section': '2. Bivariate Poisson (Fixed Shock)',
            'Model': f'BivPois_Fixed_l3_{l3:.2f}',
            'Param1_Name': 'Lambda3_Fixed', 'Param1_Val': l3,
            'Param2_Name': 'None', 'Param2_Val': 0.0,
            'Param3_Name': 'None', 'Param3_Val': 0.0,
            'HomeAdv_Gamma': 0.0,
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2)
        })

    dynamic_kappa_vals = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]
    for kappa in dynamic_kappa_vals:
        matrices = [build_bivariate_poisson_matrix(ml_lh[i], ml_la[i], l3=kappa*(ml_lh[i]+ml_la[i])) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)
        results_all.append({
            'Section': '2. Bivariate Poisson (Dynamic Shock)',
            'Model': f'BivPois_Dynamic_kappa_{kappa:.2f}',
            'Param1_Name': 'Kappa_Multiplier', 'Param1_Val': kappa,
            'Param2_Name': 'None', 'Param2_Val': 0.0,
            'Param3_Name': 'None', 'Param3_Val': 0.0,
            'HomeAdv_Gamma': 0.0,
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2)
        })

    print("✓ Completed Bivariate Poisson 24 Runs!")

    # =========================================================================
    # PART 3: DISCRETE BIVARIATE COPULAS (28 RUNS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 3: DISCRETE BIVARIATE COPULAS (28 Runs)")
    print("-" * 85)

    frank_thetas = [-2.5, -2.0, -1.8, -1.5, -1.2, -0.8, -0.6, -0.2]
    for theta in frank_thetas:
        matrices = [build_copula_matrix(ml_lh[i], ml_la[i], frank_copula, theta) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)
        results_all.append({
            'Section': '3. Copula (Frank)',
            'Model': f'Frank_theta_{theta:+.1f}',
            'Param1_Name': 'Theta', 'Param1_Val': theta,
            'Param2_Name': 'None', 'Param2_Val': 0.0,
            'Param3_Name': 'None', 'Param3_Val': 0.0,
            'HomeAdv_Gamma': 0.0,
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2)
        })

    clayton_thetas = [0.05, 0.10, 0.20, 0.30, 0.45, 0.60]
    for theta in clayton_thetas:
        matrices = [build_copula_matrix(ml_lh[i], ml_la[i], clayton_copula, theta) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)
        results_all.append({
            'Section': '3. Copula (Clayton)',
            'Model': f'Clayton_theta_{theta:.2f}',
            'Param1_Name': 'Theta', 'Param1_Val': theta,
            'Param2_Name': 'None', 'Param2_Val': 0.0,
            'Param3_Name': 'None', 'Param3_Val': 0.0,
            'HomeAdv_Gamma': 0.0,
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2)
        })

    gumbel_thetas = [1.05, 1.10, 1.25, 1.40, 1.60, 1.80]
    for theta in gumbel_thetas:
        matrices = [build_copula_matrix(ml_lh[i], ml_la[i], gumbel_copula, theta) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)
        results_all.append({
            'Section': '3. Copula (Gumbel)',
            'Model': f'Gumbel_theta_{theta:.2f}',
            'Param1_Name': 'Theta', 'Param1_Val': theta,
            'Param2_Name': 'None', 'Param2_Val': 0.0,
            'Param3_Name': 'None', 'Param3_Val': 0.0,
            'HomeAdv_Gamma': 0.0,
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2)
        })

    gaussian_rs = [-0.30, -0.20, -0.15, -0.10, -0.05, 0.00, +0.05, +0.10]
    for r in gaussian_rs:
        matrices = [build_copula_matrix(ml_lh[i], ml_la[i], gaussian_copula, r) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)
        results_all.append({
            'Section': '3. Copula (Gaussian)',
            'Model': f'Gaussian_r_{r:+.2f}',
            'Param1_Name': 'Correlation_r', 'Param1_Val': r,
            'Param2_Name': 'None', 'Param2_Val': 0.0,
            'Param3_Name': 'None', 'Param3_Val': 0.0,
            'HomeAdv_Gamma': 0.0,
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2)
        })

    print("✓ Completed Copulas 28 Runs!")

    # =========================================================================
    # PART 4: NEGATIVE BINOMIAL NB2 OVERDISPERSION (16 RUNS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 4: NEGATIVE BINOMIAL (NB2) OVERDISPERSION (16 Runs)")
    print("-" * 85)

    alpha_vals = [0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.25, 0.40]
    nb_rhos = [0.00, -0.13]
    for a in alpha_vals:
        for rho in nb_rhos:
            matrices = [build_negative_binomial_matrix(ml_lh[i], ml_la[i], alpha=a, rho=rho) for i in range(len(test_meta))]
            stats = simulate_betting(matrices, test_meta)
            results_all.append({
                'Section': '4. Negative Binomial NB2',
                'Model': f'NB2_alpha_{a:.2f}_rho_{rho:+.2f}',
                'Param1_Name': 'Alpha_Overdispersion', 'Param1_Val': a,
                'Param2_Name': 'Rho_Coupling', 'Param2_Val': rho,
                'Param3_Name': 'None', 'Param3_Val': 0.0,
                'HomeAdv_Gamma': 0.0,
                'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
                'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
                'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
                'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
                'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
                'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2)
            })

    print("✓ Completed Negative Binomial 16 Runs!")

    # Save full results
    df_res = pd.DataFrame(results_all)
    df_res.to_csv(RESULTS_CSV, index=False)
    print(f"\n✅ All 117 Phase 2 formulations saved to: {RESULTS_CSV}")

    # Extract top champion per section
    champions = []
    for sec in df_res['Section'].unique():
        sub = df_res[df_res['Section'] == sec]
        top_sec = sub.sort_values(by=['OptA_Profit_u', 'OptA_ROI_%', 'OptB_Profit_u'], ascending=[False, False, False]).iloc[0]
        champions.append(top_sec)

    df_champ = pd.DataFrame(champions)
    df_champ.to_csv(CHAMPIONS_CSV, index=False)
    print(f"✅ Top Phase 2 section champions saved to: {CHAMPIONS_CSV}")

    print("\n" + "=" * 115)
    print("🏆 PHASE 2 TOURNAMENT LEADERBOARD (Top Model Per Academic Paradigm):")
    print("=" * 115)
    display_cols = ['Section', 'Model', 'OptA_Bets', 'OptA_WinRate_%', 'OptA_Profit_u', 'OptA_ROI_%', 'OptA_MaxDD_u', 'OptB_Bets', 'OptB_Profit_u', 'OptB_ROI_%']
    print(df_champ[display_cols].to_string(index=False))
    print("=" * 115)

if __name__ == '__main__':
    main()
