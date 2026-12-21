"""
RESEARCH EXPERIMENT: TESTING PREMIER LEAGUE DOMAIN FEATURES FOR MATHEMATICAL ALPHA
================================================================================
Evaluates whether adding domain-specific features:
1. Rest Days & Midweek Congestion (Saturday-Tuesday turnover)
2. Extreme Fatigue Deficit (Away team on <=3 days rest vs Home on >=6 days rest)
3. 2nd Half / Late-Game Scoring Bias (SH Goals vs FT Goals decay)
4. Offensive Tempo Covariance (Both teams Rolling BTTS >= 60%)
5. Parity / Draw Compression (Symmetric form & rating)

Compares:
Baseline Model (Pure Physics + Elo + Baseline XGB) vs.
Domain-Enhanced Model (Baseline + Domain Alpha Features)
on the exact 300 out-of-sample matches.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import math
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from scipy.stats import poisson
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"


def extract_features(df, is_train=True, tracker_state=None):
    """
    Sequentially replays matches, calculating both baseline features
    and domain-specific Premier League features with ZERO lookahead bias.
    """
    from collections import defaultdict
    
    if tracker_state is None:
        elo = {}
        last_date = {}
        history = defaultdict(list)
    else:
        elo, last_date, history = tracker_state

    rows = []
    
    for idx, row in df.iterrows():
        h = str(row['HomeTeam']).strip()
        a = str(row['AwayTeam']).strip()
        dt = pd.to_datetime(row['Date_Clean'])
        
        hg = int(row['FT_HomeScore']) if pd.notnull(row.get('FT_HomeScore')) else 0
        ag = int(row['FT_AwayScore']) if pd.notnull(row.get('FT_AwayScore')) else 0
        sh_hg = int(row['SH_HomeScore']) if pd.notnull(row.get('SH_HomeScore')) else None
        sh_ag = int(row['SH_AwayScore']) if pd.notnull(row.get('SH_AwayScore')) else None

        # --- 1. Baseline Ratings ---
        eh = elo.get(h, 1500.0)
        ea = elo.get(a, 1500.0)
        elo_diff = eh - ea

        # Rolling decay weights
        def get_team_stats(team):
            hist = history.get(team, [])
            if not hist:
                return 1.0, 1.0, 0.0, 0.5, 0.5, 0  # att, def, l5_diff, sh_ratio, btts_rate, streak_short_rest
            
            w_sum, sc_w, con_w, diffs = 0.0, 0.0, 0.0, []
            sh_sc_w, sh_con_w = 0.0, 0.0
            btts_cnt, n_recent = 0, 0
            short_rest_streak = 0
            
            for m in reversed(hist):
                days = max(0.0, (dt - m['dt']).total_seconds() / 86400.0)
                w = math.exp(-0.0035 * days)
                w_sum += w
                sc_w += m['sc'] * w
                con_w += m['con'] * w
                diffs.append(m['sc'] - m['con'])
                if m['sh_sc'] is not None and m['sh_con'] is not None:
                    sh_sc_w += m['sh_sc'] * w
                    sh_con_w += m['sh_con'] * w
                if n_recent < 10:
                    if m['sc'] > 0 and m['con'] > 0:
                        btts_cnt += 1
                    n_recent += 1
                if short_rest_streak == len(diffs) - 1 and m['rest_days'] <= 4:
                    short_rest_streak += 1

            if w_sum <= 0:
                return 1.0, 1.0, 0.0, 0.5, 0.5, 0
                
            att = max(0.4, min(2.5, (sc_w / w_sum) / 1.37))
            defn = max(0.4, min(2.5, (con_w / w_sum) / 1.37))
            l5 = float(np.mean(diffs[-5:])) if diffs else 0.0
            tot_sc = max(0.1, sc_w)
            sh_ratio = min(1.0, max(0.0, sh_sc_w / tot_sc))
            btts_rate = btts_cnt / max(1, n_recent)
            return att, defn, l5, sh_ratio, btts_rate, short_rest_streak

        atth, defh, l5h, sh_ratio_h, btts_h, srest_h = get_team_stats(h)
        atta, defa, l5a, sh_ratio_a, btts_a, srest_a = get_team_stats(a)

        # --- 2. Domain Feature 1: Rest & Midweek Congestion ---
        last_h = last_date.get(h)
        last_a = last_date.get(a)
        rest_h = max(1.0, min(21.0, (dt - last_h).total_seconds() / 86400.0)) if last_h else 7.0
        rest_a = max(1.0, min(21.0, (dt - last_a).total_seconds() / 86400.0)) if last_a else 7.0
        rest_diff = rest_h - rest_a

        # Day of week: 1=Tuesday, 2=Wednesday
        is_midweek = 1 if dt.dayofweek in [1, 2] else 0

        # High Fatigue Deficit: Away team on <= 3 days rest travelling mid-week vs rested home team
        away_fatigued_penalty = 1.0 if (rest_a <= 3.5 and rest_h >= 5.5) else 0.0
        both_congested = 1.0 if (rest_a <= 3.5 and rest_h <= 3.5) else 0.0

        # --- 3. Domain Feature 2: Second-Half / Late-Game Decay Bias ---
        # When both teams tire in congested schedules, 2nd half goals expand
        fatigue_goal_expansion = (away_fatigued_penalty * 0.25) + (both_congested * 0.15)
        combined_sh_ratio = (sh_ratio_h + sh_ratio_a) / 2.0

        # --- 4. Domain Feature 3: Offensive Tempo Synchrony (BTTS Covariance) ---
        high_tempo_match = 1.0 if (btts_h >= 0.55 and btts_a >= 0.55) else 0.0
        tempo_product = btts_h * btts_a

        # --- 5. Baseline Physics Expected Goals ---
        base_h = max(0.4, 1.54 * atth * defa * (1.0 + elo_diff / 1000.0))
        base_a = max(0.4, 1.20 * atta * defh * (1.0 - elo_diff / 1000.0))

        feat_dict = {
            # Meta
            'idx': idx, 'Date_Clean': dt, 'HomeTeam': h, 'AwayTeam': a,
            'actual_h_goals': hg, 'actual_a_goals': ag, 'actual_tot_goals': hg + ag,
            'actual_btts': 1 if (hg > 0 and ag > 0) else 0,
            'actual_ou25': 1 if (hg + ag > 2.5) else 0,
            'actual_draw': 1 if (hg == ag) else 0,
            
            # Baseline Features
            'elo_diff': elo_diff,
            'att_diff': atth - atta,
            'def_diff': defh - defa,
            'l5_diff': l5h - l5a,
            'rest_diff': rest_diff,
            'base_h': base_h,
            'base_a': base_a,

            # Domain-Specific Alpha Features
            'is_midweek': is_midweek,
            'rest_h': rest_h,
            'rest_a': rest_a,
            'away_fatigued_penalty': away_fatigued_penalty,
            'both_congested': both_congested,
            'fatigue_goal_expansion': fatigue_goal_expansion,
            'combined_sh_ratio': combined_sh_ratio,
            'high_tempo_match': high_tempo_match,
            'tempo_product': tempo_product,
            'parity_score': 1.0 / (abs(elo_diff) + 10.0),
        }
        rows.append(feat_dict)

        # Update tracker
        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 60.0)) / 400.0))
        sh = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        k = 24.0 * (1.0 + math.log(abs(hg - ag) + 1.0) / 2.0)
        elo[h] = eh + k * (sh - exp_h)
        elo[a] = ea + k * ((1.0 - sh) - (1.0 - exp_h))
        last_date[h] = dt
        last_date[a] = dt
        history[h].append({'dt': dt, 'sc': hg, 'con': ag, 'sh_sc': sh_hg, 'sh_con': sh_ag, 'rest_days': rest_h})
        history[a].append({'dt': dt, 'sc': ag, 'con': hg, 'sh_sc': sh_ag, 'sh_con': sh_hg, 'rest_days': rest_a})

    return pd.DataFrame(rows), (elo, last_date, history)


def run_experiment():
    print("=" * 90)
    print("🔬 RUNNING EXPERIMENTAL AUDIT: DO PREMIER LEAGUE DOMAIN FEATURES CREATE ALPHA?")
    print("=" * 90)

    train_df = pd.read_csv(TRAIN_CSV).sort_values(by=['Date_Clean', 'Time']).reset_index(drop=True)
    test_df = pd.read_csv(TEST_CSV).sort_values(by=['Date_Clean', 'Time']).reset_index(drop=True)

    print(f"Extracting features across Training Slate ({len(train_df)} matches)...")
    df_train_feats, tracker_state = extract_features(train_df, is_train=True)

    print(f"Extracting walk-forward features across Test Slate ({len(test_df)} matches)...")
    df_test_feats, _ = extract_features(test_df, is_train=False, tracker_state=tracker_state)

    baseline_cols = ['elo_diff', 'att_diff', 'def_diff', 'l5_diff', 'rest_diff', 'base_h', 'base_a']
    domain_cols = baseline_cols + [
        'is_midweek', 'away_fatigued_penalty', 'both_congested',
        'fatigue_goal_expansion', 'combined_sh_ratio',
        'high_tempo_match', 'tempo_product', 'parity_score'
    ]

    print(f"\nFeature Set 1 (Baseline)       : {len(baseline_cols)} features: {baseline_cols}")
    print(f"Feature Set 2 (Domain-Enhanced): {len(domain_cols)} features: {domain_cols}\n")

    # --- MODEL A: BASELINE XGBOOST ---
    xgb_base_h = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, objective='reg:squarederror')
    xgb_base_a = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, objective='reg:squarederror')
    xgb_base_h.fit(df_train_feats[baseline_cols], df_train_feats['actual_h_goals'])
    xgb_base_a.fit(df_train_feats[baseline_cols], df_train_feats['actual_a_goals'])

    pred_base_h = xgb_base_h.predict(df_test_feats[baseline_cols])
    pred_base_a = xgb_base_a.predict(df_test_feats[baseline_cols])
    pred_base_tot = pred_base_h + pred_base_a

    # --- MODEL B: DOMAIN-ENHANCED XGBOOST ---
    xgb_dom_h = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, objective='reg:squarederror')
    xgb_dom_a = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, objective='reg:squarederror')
    xgb_dom_h.fit(df_train_feats[domain_cols], df_train_feats['actual_h_goals'])
    xgb_dom_a.fit(df_train_feats[domain_cols], df_train_feats['actual_a_goals'])

    pred_dom_h = xgb_dom_h.predict(df_test_feats[domain_cols])
    pred_dom_a = xgb_dom_a.predict(df_test_feats[domain_cols])
    pred_dom_tot = pred_dom_h + pred_dom_a

    actual_tot = df_test_feats['actual_tot_goals'].values

    # Quantitative Metrics Comparison
    rmse_base = np.sqrt(mean_squared_error(actual_tot, pred_base_tot))
    mae_base = mean_absolute_error(actual_tot, pred_base_tot)
    
    rmse_dom = np.sqrt(mean_squared_error(actual_tot, pred_dom_tot))
    mae_dom = mean_absolute_error(actual_tot, pred_dom_tot)

    print("=" * 60)
    print("📈 OUT-OF-SAMPLE ACCURACY COMPARISON (300 MATCHES)")
    print("=" * 60)
    print(f"Metric        | Baseline Model | Domain-Enhanced Model | Improvement")
    print(f"Total Goals RMSE : {rmse_base:.4f}         | {rmse_dom:.4f}                | {((rmse_base - rmse_dom)/rmse_base)*100:+.2f}%")
    print(f"Total Goals MAE  : {mae_base:.4f}         | {mae_dom:.4f}                | {((mae_base - mae_dom)/mae_base)*100:+.2f}%")

    # Feature Importance of the Domain Features
    importance_h = xgb_dom_h.get_booster().get_score(importance_type='gain')
    importance_a = xgb_dom_a.get_booster().get_score(importance_type='gain')
    
    print("\n--- DOMAIN FEATURE GAIN IMPORTANCE (XGBoost) ---")
    combined_gain = {}
    for k in domain_cols:
        g_h = importance_h.get(k, 0.0)
        g_a = importance_a.get(k, 0.0)
        combined_gain[k] = g_h + g_a
    sorted_gain = sorted(combined_gain.items(), key=lambda x: x[1], reverse=True)
    for feat, gain in sorted_gain:
        prefix = "★ DOMAIN" if feat not in baseline_cols else "  BASE  "
        print(f"[{prefix}] {feat:25s}: {gain:8.2f}")

    # --- BETTING PERFORMANCE COMPARISON: OVER 2.5 GOALS ---
    test_odds = test_df['OU25_Over'].values
    print("\n" + "=" * 60)
    print("💰 BETTING VALUE TEST: OVER 2.5 GOALS (EXP GOALS >= 2.90)")
    print("=" * 60)

    for name, p_tot in [("Baseline Engine", pred_base_tot), ("Domain-Enhanced Engine", pred_dom_tot)]:
        mask = (p_tot >= 2.90) & pd.notnull(test_odds)
        n_bets = mask.sum()
        if n_bets > 0:
            hits = df_test_feats.loc[mask, 'actual_ou25'].sum()
            sr = hits / n_bets * 100
            odds_taken = test_odds[mask]
            pnl = np.where(df_test_feats.loc[mask, 'actual_ou25'] == 1, odds_taken - 1.0, -1.0).sum()
            roi = pnl / n_bets * 100
            print(f"{name:23s}: {n_bets:3d} Bets | {hits:2d} Wins - {n_bets-hits:2d} Losses | Strike Rate: {sr:5.1f}% | Net: {pnl:+6.2f}u | ROI: {roi:+5.1f}%")

    # --- BETTING PERFORMANCE COMPARISON: BTTS YES TEMPO FILTER ---
    btts_odds = test_df['BTTS_Yes'].values
    print("\n" + "=" * 60)
    print("💰 BETTING VALUE TEST: BTTS YES (TEMPO SYNCHRONY FILTER)")
    print("=" * 60)

    # Standard model BTTS vs Domain Tempo Synchrony (tempo_product >= 0.35)
    mask_tempo = (df_test_feats['tempo_product'] >= 0.35) & pd.notnull(btts_odds) & (btts_odds >= 1.70)
    n_tempo = mask_tempo.sum()
    if n_tempo > 0:
        hits_t = df_test_feats.loc[mask_tempo, 'actual_btts'].sum()
        sr_t = hits_t / n_tempo * 100
        o_t = btts_odds[mask_tempo]
        pnl_t = np.where(df_test_feats.loc[mask_tempo, 'actual_btts'] == 1, o_t - 1.0, -1.0).sum()
        roi_t = pnl_t / n_tempo * 100
        print(f"Domain Tempo BTTS Stream : {n_tempo:3d} Bets | {hits_t:2d} Wins - {n_tempo-hits_t:2d} Losses | Strike Rate: {sr_t:5.1f}% | Net: {pnl_t:+6.2f}u | ROI: {roi_t:+5.1f}%")

    # --- BETTING PERFORMANCE COMPARISON: MIDWEEK AWAY FATIGUE ---
    h_win_odds = test_df['FT_HomeOdds'].values
    print("\n" + "=" * 60)
    print("💰 BETTING VALUE TEST: HOME WIN EXPLOITING AWAY FATIGUE")
    print("=" * 60)
    mask_fatigue = (df_test_feats['away_fatigued_penalty'] == 1.0) & pd.notnull(h_win_odds) & (h_win_odds >= 1.50) & (h_win_odds <= 2.80)
    n_fatigue = mask_fatigue.sum()
    if n_fatigue > 0:
        actual_h_win = (df_test_feats['actual_h_goals'] > df_test_feats['actual_a_goals']).astype(int)
        hits_f = actual_h_win[mask_fatigue].sum()
        sr_f = hits_f / n_fatigue * 100
        o_f = h_win_odds[mask_fatigue]
        pnl_f = np.where(actual_h_win[mask_fatigue] == 1, o_f - 1.0, -1.0).sum()
        roi_f = pnl_f / n_fatigue * 100
        print(f"Fatigued Away Fade (Home Win) : {n_fatigue:3d} Bets | {hits_f:2d} Wins - {n_fatigue-hits_f:2d} Losses | Strike Rate: {sr_f:5.1f}% | Net: {pnl_f:+6.2f}u | ROI: {roi_f:+5.1f}%")

    print("\n" + "=" * 90)


if __name__ == "__main__":
    run_experiment()

