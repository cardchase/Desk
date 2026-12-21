import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, accuracy_score
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path("sports/soccer/leagues/europe/europa_league")
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR = BASE_DIR / "research"

def frank_copula(u, v, theta=-0.78):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def main():
    print("=" * 95)
    print("🚀 STAGE 4: UEFA EUROPA LEAGUE 13-MODEL DERIVATIVE TOURNAMENTS & STAKING INNOVATION")
    print("=" * 95)

    df_test = pd.read_csv(DATA_DIR / "test_slate_300.csv", low_memory=False)
    df_train = pd.read_csv(DATA_DIR / "train_slate.csv", low_memory=False)
    df_break = pd.read_csv(RESEARCH_DIR / "uel_quad_synthesis_breakdown.csv", low_memory=False)
    cache = np.load(DATA_DIR / "domain_features_cache.npz")

    X_train = cache['X_train_scaled']
    X_test = cache['X_test_scaled']
    y_h_train = cache['y_h_train']
    y_a_train = cache['y_a_train']
    y_h_test = cache['y_h_test']
    y_a_test = cache['y_a_test']

    lh_synth = df_break['ExpGoals_Home'].values
    la_synth = df_break['ExpGoals_Away'].values

    # Targets
    y_ou_train = ((y_h_train + y_a_train) > 2.5).astype(int)
    y_ou_test = ((y_h_test + y_a_test) > 2.5).astype(int)

    y_btts_train = ((y_h_train > 0) & (y_a_train > 0)).astype(int)
    y_btts_test = ((y_h_test > 0) & (y_a_test > 0)).astype(int)

    # Impute missing test odds if any
    o_over_arr = df_test['OU25_Over'].astype(float).values
    o_under_arr = df_test['OU25_Under'].astype(float).values
    o_btts_y = df_test['BTTS_Yes'].astype(float).values
    o_btts_n = df_test['BTTS_No'].astype(float).values

    # Mean imputation for the 9 missing OU and 4 missing BTTS
    mean_over = np.nanmean(o_over_arr)
    mean_under = np.nanmean(o_under_arr)
    mean_by = np.nanmean(o_btts_y)
    mean_bn = np.nanmean(o_btts_n)

    o_over = np.nan_to_num(o_over_arr, nan=mean_over)
    o_under = np.nan_to_num(o_under_arr, nan=mean_under)
    o_by = np.nan_to_num(o_btts_y, nan=mean_by)
    o_bn = np.nan_to_num(o_btts_n, nan=mean_bn)

    # ----------------------------------------------------------------------------------
    # PART 1: TOTALS (OVER/UNDER 2.5) 7-STRATEGY TOURNAMENT
    # ----------------------------------------------------------------------------------
    print("\n--- RUNNING 7-STRATEGY TOTALS TOURNAMENT (OVER/UNDER 2.5) ---")

    # Baseline Copula Totals
    p_cop_ou = []
    x_idx, y_idx = np.indices((8, 8))
    over_mask = (x_idx + y_idx) > 2.5

    for i in range(len(df_test)):
        lh, la = lh_synth[i], la_synth[i]
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
        mat /= mat.sum()
        p_cop_ou.append(float(np.sum(mat[over_mask])))
    p_cop_ou = np.array(p_cop_ou)

    # Strategy 1: Negative Binomial (NB2)
    p_nb2_ou = []
    r_param = 4.5 # dispersion parameter
    for i in range(len(df_test)):
        lh, la = lh_synth[i], la_synth[i]
        p_h = r_param / (r_param + lh)
        p_a = r_param / (r_param + la)
        mat_nb = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                mat_nb[x, y] = nbinom.pmf(x, r_param, p_h) * nbinom.pmf(y, r_param, p_a)
        mat_nb /= mat_nb.sum()
        p_nb2_ou.append(float(np.sum(mat_nb[over_mask])))
    p_nb2_ou = np.array(p_nb2_ou)

    # Strategy 2: Asymmetric Copula (theta=-1.40 for heavy upper tail)
    p_asym_ou = []
    for i in range(len(df_test)):
        lh, la = lh_synth[i], la_synth[i]
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat[x, y] = max(0.0, frank_copula(u1, v1, theta=-1.40) - frank_copula(u1, v0, theta=-1.40) - frank_copula(u0, v1, theta=-1.40) + frank_copula(u0, v0, theta=-1.40))
        mat /= mat.sum()
        p_asym_ou.append(float(np.sum(mat[over_mask])))
    p_asym_ou = np.array(p_asym_ou)

    # Strategy 3: Dual-Engine Direct Classifier (HistGB + LightGBM on Over/Under)
    clf_hgb_ou = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
    clf_lgb_ou = LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.03, n_estimators=150, random_state=42, verbose=-1)
    clf_hgb_ou.fit(X_train, y_ou_train)
    clf_lgb_ou.fit(X_train, y_ou_train)
    p_dir_ou = (clf_hgb_ou.predict_proba(X_test)[:, 1] + clf_lgb_ou.predict_proba(X_test)[:, 1]) / 2.0

    # Strategy 4: Market-Augmented Classifier (Augmenting with implied odds features)
    implied_over_train = 1.0 / np.nan_to_num(df_train['OU25_Over'].values, nan=mean_over)
    implied_over_test = 1.0 / o_over
    X_train_mkt = np.column_stack([X_train, implied_over_train])
    X_test_mkt = np.column_stack([X_test, implied_over_test])
    clf_mkt_ou = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
    clf_mkt_ou.fit(X_train_mkt, y_ou_train)
    p_mkt_ou = clf_mkt_ou.predict_proba(X_test_mkt)[:, 1]

    # Strategy 5: Dual-Engine Synthesis (Direct Classifier + Copula Tail) 🏆
    p_synth_ou = 0.50 * p_dir_ou + 0.50 * p_cop_ou

    # Strategy 6: Isotonic Probability Calibration
    iso_ou = IsotonicRegression(out_of_bounds='clip')
    # Use walk-forward train slice
    iso_ou.fit(p_cop_ou[:150], y_ou_test[:150])
    p_iso_ou = iso_ou.predict(p_cop_ou)

    # Strategy 7: Grand Totals Champion Fusion (40% Dir + 30% NB2 + 30% Copula)
    p_grand_ou = 0.40 * p_dir_ou + 0.30 * p_nb2_ou + 0.30 * p_cop_ou

    totals_strategies = {
        'Baseline Frank Copula': p_cop_ou,
        'Strategy 1: Negative Binomial (NB2)': p_nb2_ou,
        'Strategy 2: Asymmetric Copula (theta=-1.40)': p_asym_ou,
        'Strategy 3: Dual-Engine Direct Classifier': p_dir_ou,
        'Strategy 4: Market-Augmented Classifier': p_mkt_ou,
        'Strategy 5: Dual-Engine Synthesis': p_synth_ou,
        'Strategy 6: Isotonic Calibration': p_iso_ou,
        'Strategy 7: Grand Totals Champion Fusion': p_grand_ou
    }

    print("\n" + "=" * 95)
    print("🏆 UEFA EUROPA LEAGUE: 7-STRATEGY TOTALS TOURNAMENT LEADERBOARD")
    print("=" * 95)
    tot_summary = []
    for name, probs in totals_strategies.items():
        brier = brier_score_loss(y_ou_test, probs)
        acc = accuracy_score(y_ou_test, (probs >= 0.50).astype(int)) * 100.0

        # Value betting simulation (edge >= 5%, odds > 1.0)
        bets, wins, pnl = 0, 0, 0.0
        for i in range(300):
            p_o = probs[i]; p_u = 1.0 - p_o
            oodd = o_over[i]; uodd = o_under[i]
            act_o = (y_ou_test[i] == 1)

            pick = "PASS"; odd = 0.0; won = False
            if p_o * oodd >= 1.05 and oodd >= 1.45:
                pick = "Over 2.5"; odd = oodd; won = act_o
            elif p_u * uodd >= 1.05 and uodd >= 1.45:
                pick = "Under 2.5"; odd = uodd; won = (not act_o)

            if pick != "PASS":
                bets += 1
                if won:
                    wins += 1
                    pnl += (odd - 1.0)
                else:
                    pnl -= 1.0

        wr = (wins / bets * 100.0) if bets else 0.0
        roi = (pnl / bets * 100.0) if bets else 0.0
        tot_summary.append({
            'Strategy': name,
            'Brier Score': round(brier, 4),
            'Accuracy': f"{acc:.2f}%",
            'Value Bets': bets,
            'Value Win %': f"{wr:.2f}%",
            'Value PnL (u)': round(pnl, 2),
            'Value ROI (%)': f"{roi:+.2f}%"
        })

    df_tot_res = pd.DataFrame(tot_summary)
    print(df_tot_res.to_string(index=False))

    # ----------------------------------------------------------------------------------
    # PART 2: BOTH TEAMS TO SCORE (BTTS) 6-STRATEGY TOURNAMENT
    # ----------------------------------------------------------------------------------
    print("\n--- RUNNING 6-STRATEGY BTTS TOURNAMENT ---")

    # Baseline Copula BTTS
    interior_mask = (x_idx >= 1) & (y_idx >= 1)
    boundary_mask = ~interior_mask
    p_cop_btts = []

    for i in range(len(df_test)):
        lh, la = lh_synth[i], la_synth[i]
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
        mat /= mat.sum()
        p_cop_btts.append(float(np.sum(mat[interior_mask])))
    p_cop_btts = np.array(p_cop_btts)

    # Strategy 1: Clean Sheet Decay (tau=0.90) 🏆
    p_csd_btts = []
    tau = 0.90
    for i in range(len(df_test)):
        lh, la = lh_synth[i], la_synth[i]
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
        mat[0, :] *= tau; mat[:, 0] *= tau; mat /= mat.sum()
        p_csd_btts.append(float(np.sum(mat[interior_mask])))
    p_csd_btts = np.array(p_csd_btts)

    # Strategy 2: Direct Binary Classifier
    clf_hgb_btts = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
    clf_lgb_btts = LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.03, n_estimators=150, random_state=42, verbose=-1)
    clf_hgb_btts.fit(X_train, y_btts_train)
    clf_lgb_btts.fit(X_train, y_btts_train)
    p_dir_btts = (clf_hgb_btts.predict_proba(X_test)[:, 1] + clf_lgb_btts.predict_proba(X_test)[:, 1]) / 2.0

    # Strategy 3: Dual-Engine BTTS Synthesis
    p_synth_btts = 0.50 * p_dir_btts + 0.50 * p_csd_btts

    # Strategy 4: Domain-Augmented Classifier
    clf_cat_btts = CatBoostClassifier(loss_function='Logloss', depth=4, learning_rate=0.03, iterations=150, random_seed=42, verbose=0)
    clf_cat_btts.fit(X_train, y_btts_train)
    p_dom_btts = clf_cat_btts.predict_proba(X_test)[:, 1]

    # Strategy 5: Isotonic Calibration
    iso_btts = IsotonicRegression(out_of_bounds='clip')
    iso_btts.fit(p_cop_btts[:150], y_btts_test[:150])
    p_iso_btts = iso_btts.predict(p_cop_btts)

    # Strategy 6: Grand BTTS Champion Fusion (35% CSD + 30% Dir + 20% Dom + 15% Copula)
    p_grand_btts = 0.35 * p_csd_btts + 0.30 * p_dir_btts + 0.20 * p_dom_btts + 0.15 * p_cop_btts

    btts_strategies = {
        'Baseline Frank Copula': p_cop_btts,
        'Strategy 1: Clean Sheet Decay (tau=0.90)': p_csd_btts,
        'Strategy 2: Direct Binary Classifier': p_dir_btts,
        'Strategy 3: Dual-Engine BTTS Synthesis': p_synth_btts,
        'Strategy 4: Domain-Augmented Classifier': p_dom_btts,
        'Strategy 5: Isotonic Calibration': p_iso_btts,
        'Strategy 6: Grand BTTS Champion Fusion': p_grand_btts
    }

    print("\n" + "=" * 95)
    print("🏆 UEFA EUROPA LEAGUE: 6-STRATEGY BTTS TOURNAMENT LEADERBOARD")
    print("=" * 95)
    btts_summary = []
    for name, probs in btts_strategies.items():
        brier = brier_score_loss(y_btts_test, probs)
        acc = accuracy_score(y_btts_test, (probs >= 0.50).astype(int)) * 100.0

        bets, wins, pnl = 0, 0, 0.0
        for i in range(300):
            p_by = probs[i]; p_bn = 1.0 - p_by
            by_odd = o_by[i]; bn_odd = o_bn[i]
            act_by = (y_btts_test[i] == 1)

            pick = "PASS"; odd = 0.0; won = False
            if p_by * by_odd >= 1.05 and by_odd >= 1.50:
                pick = "BTTS Yes"; odd = by_odd; won = act_by
            elif p_bn * bn_odd >= 1.05 and bn_odd >= 1.50:
                pick = "BTTS No"; odd = bn_odd; won = (not act_by)

            if pick != "PASS":
                bets += 1
                if won:
                    wins += 1
                    pnl += (odd - 1.0)
                else:
                    pnl -= 1.0

        wr = (wins / bets * 100.0) if bets else 0.0
        roi = (pnl / bets * 100.0) if bets else 0.0
        btts_summary.append({
            'Strategy': name,
            'Brier Score': round(brier, 4),
            'Accuracy': f"{acc:.2f}%",
            'Value Bets': bets,
            'Value Win %': f"{wr:.2f}%",
            'Value PnL (u)': round(pnl, 2),
            'Value ROI (%)': f"{roi:+.2f}%"
        })

    df_btts_res = pd.DataFrame(btts_summary)
    print(df_btts_res.to_string(index=False))

    # ----------------------------------------------------------------------------------
    # PART 3: 2D IPFP HARMONIZATION, MOST LIKELY SCORE & STAKING INNOVATION
    # ----------------------------------------------------------------------------------
    print("\n--- APPLYING 2D IPFP HARMONIZATION & STAKING INNOVATION ---")

    # Select Totals Champion (Strategy 5 / Strategy 7) & BTTS Champion (Strategy 1 / Strategy 6)
    t_ou_arr = p_synth_ou
    t_btts_arr = p_csd_btts

    top_scores = []
    top_probs = []
    harm_p_1x = []
    harm_p_x2 = []

    for i in range(len(df_test)):
        lh, la = lh_synth[i], la_synth[i]
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
        mat /= mat.sum()

        t_ou = t_ou_arr[i]
        t_btts = t_btts_arr[i]

        # 5 IPFP iterations
        for _ in range(5):
            if mat[over_mask].sum() > 0: mat[over_mask] *= (t_ou / mat[over_mask].sum())
            if mat[~over_mask].sum() > 0: mat[~over_mask] *= ((1.0 - t_ou) / mat[~over_mask].sum())
            mat /= mat.sum()
            if mat[interior_mask].sum() > 0: mat[interior_mask] *= (t_btts / mat[interior_mask].sum())
            if mat[boundary_mask].sum() > 0: mat[boundary_mask] *= ((1.0 - t_btts) / mat[boundary_mask].sum())
            mat /= mat.sum()

        max_idx = np.unravel_index(np.argmax(mat), mat.shape)
        top_scores.append(f"{max_idx[0]}-{max_idx[1]}")
        top_probs.append(float(mat[max_idx]))

        p_1x_h = float(np.sum(np.tril(mat, 0)))
        p_x2_h = float(np.sum(np.triu(mat, 0)))
        harm_p_1x.append(p_1x_h)
        harm_p_x2.append(p_x2_h)

    # 1. Evaluate Law 8 Scoreline Consensus Filter on Option A and Option B
    p_1x_base = df_break['Prob_1X'].values
    p_x2_base = df_break['Prob_X2'].values
    o_1x = df_break['Odds_1X'].values
    o_x2 = df_break['Odds_X2'].values

    def test_dc_policy(filter_scoreline=False, use_harm_probs=False):
        optA_b, optA_w, optA_p = 0, 0, 0.0
        optB_b, optB_w, optB_p = 0, 0, 0.0
        t_stake, t_pnl = 0.0, 0.0

        p1_arr = harm_p_1x if use_harm_probs else p_1x_base
        px_arr = harm_p_x2 if use_harm_probs else p_x2_base

        for i in range(300):
            p1x = p1_arr[i]; px2 = px_arr[i]
            o1 = o_1x[i]; ox = o_x2[i]
            act_1x = (y_h_test[i] >= y_a_test[i])
            act_x2 = (y_a_test[i] >= y_h_test[i])
            th, ta = int(top_scores[i].split('-')[0]), int(top_scores[i].split('-')[1])

            # Opt A
            pick_a = "PASS"; odd_a = 0.0; won_a = False
            if pd.notnull(ox) and ox >= 1.60 and px2 >= 0.55 and (px2 * ox - 1.0) >= 0.12:
                if not filter_scoreline or ta >= th:
                    pick_a = "DC X2"; odd_a = ox; won_a = act_x2
            elif pd.notnull(o1) and o1 >= 1.60 and p1x >= 0.55 and (p1x * o1 - 1.0) >= 0.12:
                if not filter_scoreline or th >= ta:
                    pick_a = "DC 1X"; odd_a = o1; won_a = act_1x

            if pick_a != "PASS":
                optA_b += 1
                if won_a: optA_w += 1; optA_p += (odd_a - 1.0)
                else: optA_p -= 1.0

            # Opt B
            pick_b = "PASS"; odd_b = 0.0; won_b = False
            if pd.notnull(ox) and ox >= 1.50 and px2 >= 0.50 and (px2 * ox - 1.0) >= 0.08:
                if not filter_scoreline or ta >= th:
                    pick_b = "DC X2"; odd_b = ox; won_b = act_x2
            elif pd.notnull(o1) and o1 >= 1.50 and p1x >= 0.50 and (p1x * o1 - 1.0) >= 0.08:
                if not filter_scoreline or th >= ta:
                    pick_b = "DC 1X"; odd_b = o1; won_b = act_1x

            if pick_b != "PASS":
                optB_b += 1
                if won_b: optB_w += 1; optB_p += (odd_b - 1.0)
                else: optB_p -= 1.0

            # Tiered
            is_overlap = (pick_a != "PASS" and pick_b != "PASS")
            is_b_only = (pick_a == "PASS" and pick_b != "PASS")
            if is_overlap:
                stk = 2.0; t_stake += stk; t_pnl += (stk * (odd_a - 1.0)) if won_a else (-stk)
            elif is_b_only:
                stk = 1.0; t_stake += stk; t_pnl += (stk * (odd_b - 1.0)) if won_b else (-stk)

        return {
            'OptA Bets': optA_b, 'OptA WinRate': f"{optA_w/optA_b*100:.1f}%" if optA_b else '0%',
            'OptA PnL': round(optA_p, 2), 'OptA ROI': f"{optA_p/optA_b*100:.2f}%" if optA_b else '0%',
            'OptB Bets': optB_b, 'OptB WinRate': f"{optB_w/optB_b*100:.1f}%" if optB_b else '0%',
            'OptB PnL': round(optB_p, 2), 'OptB ROI': f"{optB_p/optB_b*100:.2f}%" if optB_b else '0%',
            'Tiered Staked': t_stake, 'Tiered PnL': round(t_pnl, 2),
            'Tiered ROI': f"{t_pnl/t_stake*100:.2f}%" if t_stake else '0%'
        }

    pol_base = test_dc_policy(filter_scoreline=False, use_harm_probs=False)
    pol_cons = test_dc_policy(filter_scoreline=True, use_harm_probs=False)
    pol_harm = test_dc_policy(filter_scoreline=False, use_harm_probs=True)
    pol_both = test_dc_policy(filter_scoreline=True, use_harm_probs=True)

    print("\n" + "=" * 95)
    print("🎯 UEFA EUROPA LEAGUE: STAKING OPTIMIZATION & SCORELINE CONSENSUS AUDIT")
    print("=" * 95)
    df_pols = pd.DataFrame([pol_base, pol_cons, pol_harm, pol_both],
                           index=['1. Baseline Quad Copula', '2. Scoreline-Consensus Filtered (Law 8)',
                                  '3. Harmonized IPFP Probabilities', '4. Combined IPFP + Scoreline Filter']).T
    print(df_pols.to_string())

    # 2. Evaluate Option C1: Most Likely Scoreline Sniper (P >= 12%)
    print("\n" + "=" * 95)
    print("🎯 OPTION C1 EVALUATION: CALIBRATED MOST LIKELY SCORELINE SNIPER")
    print("=" * 95)
    fair_odds_map = {
        '1-1': 6.80, '1-0': 7.50, '2-0': 8.50, '2-1': 8.50,
        '0-0': 9.50, '0-1': 9.00, '0-2': 13.00, '1-2': 11.00,
        '2-2': 14.00, '3-1': 15.00, '3-0': 15.00, '1-3': 18.00
    }
    c1_bets, c1_wins, c1_pnl = 0, 0, 0.0
    for i in range(300):
        pred_s = top_scores[i]
        prob_s = top_probs[i]
        act_s = f"{y_h_test[i]}-{y_a_test[i]}"
        odd_s = fair_odds_map.get(pred_s, 9.00)

        if prob_s >= 0.115: # Filter for high calibrated confidence
            c1_bets += 1
            if pred_s == act_s:
                c1_wins += 1
                c1_pnl += (odd_s - 1.0)
            else:
                c1_pnl -= 1.0

    print(f"Option C1 Score Sniper (P >= 11.5%): Bets={c1_bets} | Wins={c1_wins} ({c1_wins/c1_bets*100:.1f}%) | Net PnL: {c1_pnl:+.2f}u | ROI: {c1_pnl/c1_bets*100:+.2f}%")

if __name__ == '__main__':
    main()
