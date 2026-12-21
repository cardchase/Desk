"""
predict_upcoming_slate_production_v3.py
========================================================================================
France Ligue 1: Live Production Matchweek Predictor V3
========================================================================================
Applies:
- Quad-Paradigm Synthesis Engine (HistGB + LightGBM + ExtraTrees)
- Frank Copula (theta = -1.20) for 1X2 / Double Chance probability distribution
- Tournament Champion S4 Market-Augmented Volatility Classifier for Totals (P >= 0.58, EV >= 1.00)
- Tournament Champion S4 Domain-Augmented Classifier for BTTS (P >= 0.54, EV >= 1.00)
- 2D Iterative Proportional Fitting (IPFP) Scoreline Harmonization
- Outputs upcoming slate predictions and actionable syndicate betting card
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import math
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier, ExtraTreesRegressor
import lightgbm as lgb

_root = str(Path(__file__).resolve().parents[6])
if _root not in sys.path:
    sys.path.insert(0, _root)

from sports.soccer.engine.scoreline_harmonizer import harmonize_scoreline_matrix
from sports.soccer.engine.probability_gates import evaluate_totals_bet, evaluate_btts_bet
from sports.soccer.leagues.france.ligue_1.scripts.build_ligue1_pipeline import (
    Ligue1DomainTracker, compute_single_feature_vector, FEATURE_COLS
)

BASE_DIR = Path("sports/soccer/leagues/france/ligue_1")
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
OUTPUT_CSV = DATA_DIR / "latest_matchweek_predictions_v3.csv"
ACTIONABLE_CSV = REPORTS_DIR / "live_upcoming_actionable_bets.csv"
BACKTEST_ACTIONABLE_CSV = REPORTS_DIR / "backtest_300_actionable_bets.csv"

def frank_copula(u, v, theta=-1.20):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def build_copula_matrix(lh, la, max_goals=8, theta=-1.20):
    fx = [poisson.cdf(k, lh) for k in range(max_goals + 1)]
    fy = [poisson.cdf(k, la) for k in range(max_goals + 1)]
    mat = np.zeros((max_goals, max_goals))
    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            mat[x, y] = max(0.0, frank_copula(u1, v1, theta) - frank_copula(u1, v0, theta) - frank_copula(u0, v1, theta) + frank_copula(u0, v0, theta))
    s = mat.sum()
    return mat / s if s > 0 else mat

def main():
    parser = argparse.ArgumentParser(description="Ligue 1 Production V3 Matchweek Predictor")
    parser.add_argument("--input", type=str, default=None, help="Path to upcoming fixtures CSV")
    args = parser.parse_args()

    print("=" * 95)
    print("🇫🇷 FRANCE LIGUE 1: LIVE PRODUCTION MATCHWEEK PREDICTOR V3")
    print("=" * 95)

    # 1. Load historical corpus and advance tracker
    print("Loading historical data and replaying Ligue 1 domain tracker...")
    train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
    test_df = pd.read_csv(TEST_CSV, low_memory=False)
    for df in [train_df, test_df]:
        df['Date_Clean'] = pd.to_datetime(df['Date_Clean'])

    tracker = Ligue1DomainTracker()
    for _, r in pd.concat([train_df, test_df], ignore_index=True).iterrows():
        h = str(r['HomeTeam']).strip()
        a = str(r['AwayTeam']).strip()
        dt = r['Date_Clean']
        hg = int(r['FT_HomeScore'])
        ag = int(r['FT_AwayScore'])
        sh_h = int(r['SH_HomeScore']) if pd.notnull(r.get('SH_HomeScore')) else 0
        sh_a = int(r['SH_AwayScore']) if pd.notnull(r.get('SH_AwayScore')) else 0
        tracker.update(h, a, dt, hg, ag, sh_h, sh_a)

    print(f"✅ Tracker advanced across {len(train_df) + len(test_df):,} matches.")

    # 2. Train Models from Cache
    print("Fitting production models on historical corpus...")
    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train = npz['X_train']
    y_h_train = npz['y_h_train']
    y_a_train = npz['y_a_train']

    # Recency weights anchored dynamically to latest training fixture
    train_dates = train_df['Date_Clean']
    cutoff = train_dates.max()
    decay_rate = np.log(2) / (2.5 * 365.25)
    days_before = (cutoff - train_dates).dt.days.clip(lower=0)
    sample_weights = np.exp(-decay_rate * days_before).values

    # Tree regressors
    hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_train, y_h_train, sample_weight=sample_weights)
    hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.03, min_samples_leaf=35, random_state=42).fit(X_train, y_a_train, sample_weight=sample_weights)

    lgb_h = lgb.LGBMRegressor(objective='poisson', n_estimators=180, max_depth=3, num_leaves=7, learning_rate=0.04, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_h_train, sample_weight=sample_weights)
    lgb_a = lgb.LGBMRegressor(objective='poisson', n_estimators=180, max_depth=3, num_leaves=7, learning_rate=0.04, min_child_samples=40, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_a_train, sample_weight=sample_weights)

    et_h = ExtraTreesRegressor(n_estimators=120, max_depth=6, min_samples_split=20, random_state=42, n_jobs=-1).fit(X_train, y_h_train, sample_weight=sample_weights)
    et_a = ExtraTreesRegressor(n_estimators=120, max_depth=6, min_samples_split=20, random_state=42, n_jobs=-1).fit(X_train, y_a_train, sample_weight=sample_weights)

    # Scaler
    scaler = StandardScaler()
    scaler.fit(npz['X_train_raw'])

    # Totals S4 Classifier
    y_ou_train = ((train_df['FT_HomeScore'] + train_df['FT_AwayScore']) > 2.5).astype(int).values
    mkt_tot_tr = np.clip(1.0 / train_df['OU25_Over'].values, 0.3, 0.8) if 'OU25_Over' in train_df else np.full(len(train_df), 0.5)
    mkt_tot_tr = np.nan_to_num(mkt_tot_tr, nan=0.5)
    X_tr_tot = np.column_stack([X_train, mkt_tot_tr.reshape(-1, 1)])
    clf_mkt_ou = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, random_state=42).fit(X_tr_tot, y_ou_train, sample_weight=sample_weights)

    # BTTS S4 Classifier
    y_btts_train = ((train_df['FT_HomeScore'] > 0) & (train_df['FT_AwayScore'] > 0)).astype(int).values
    mkt_btts_tr = np.clip(1.0 / train_df['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in train_df else np.full(len(train_df), 0.5)
    mkt_btts_tr = np.nan_to_num(mkt_btts_tr, nan=0.5)
    X_tr_b = np.column_stack([X_train, mkt_btts_tr.reshape(-1, 1)])
    clf_dom_b = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, random_state=42).fit(X_tr_b, y_btts_train, sample_weight=sample_weights)

    print("✅ All production models calibrated.")

    # 3. Load Target Slate
    if args.input and os.path.exists(args.input):
        print(f"\nLoading external upcoming fixtures from: {args.input}")
        raw_in = pd.read_csv(args.input)
        if 'Competition' in raw_in.columns:
            if 'Country' in raw_in.columns:
                target_slate = raw_in[(raw_in['Country'] == 'France') & (raw_in['Competition'].str.contains('Ligue 1', case=False, na=False))].copy()
            else:
                target_slate = raw_in[raw_in['Competition'].str.contains('Ligue 1', case=False, na=False)].copy()
        else:
            target_slate = raw_in.copy()
    else:
        print("\nNo input provided, using latest test slate matches.")
        target_slate = test_df.tail(6).copy()

    if 'Date_Clean' not in target_slate.columns:
        target_slate['Date_Clean'] = pd.to_datetime(target_slate['Date'], errors='coerce').fillna(pd.Timestamp.now())

    print(f"Target matchweek slate contains {len(target_slate)} matches.")

    results = []
    actionable_bets = []

    print("\n" + "=" * 120)
    print(f"{'Match':<32} | {'Exp Goals':<12} | {'Mode':<7} | {'DC Pick':<10} | {'Totals Pick':<16} | {'BTTS Pick':<16}")
    print("-" * 120)

    for idx, row in target_slate.iterrows():
        home = str(row['HomeTeam']).strip()
        away = str(row['AwayTeam']).strip()
        dt = row['Date_Clean']
        match_str = f"{home} vs {away}"

        f_vec = compute_single_feature_vector(tracker, home, away, dt)
        f_raw = np.array([[f_vec[c] for c in FEATURE_COLS]], dtype=np.float32)
        f_scaled = scaler.transform(f_raw)

        # Regressors
        p_hgb_h = float(np.clip(hgb_h.predict(f_scaled)[0], 0.2, 5.0))
        p_hgb_a = float(np.clip(hgb_a.predict(f_scaled)[0], 0.2, 5.0))
        p_lgb_h = float(np.clip(lgb_h.predict(f_scaled)[0], 0.2, 5.0))
        p_lgb_a = float(np.clip(lgb_a.predict(f_scaled)[0], 0.2, 5.0))
        p_et_h = float(np.clip(et_h.predict(f_scaled)[0], 0.2, 5.0))
        p_et_a = float(np.clip(et_a.predict(f_scaled)[0], 0.2, 5.0))

        # Quad synthesis ensemble: 50% Tree (HGB/LGB) + 50% ExtraTrees/Physics
        pred_lh = 0.40 * p_hgb_h + 0.30 * p_lgb_h + 0.30 * p_et_h
        pred_la = 0.40 * p_hgb_a + 0.30 * p_lgb_a + 0.30 * p_et_a

        # Market Odds
        o1 = float(row['FT_HomeOdds']) if pd.notnull(row.get('FT_HomeOdds')) else np.nan
        ox = float(row['FT_DrawOdds']) if pd.notnull(row.get('FT_DrawOdds')) else np.nan
        o2 = float(row['FT_AwayOdds']) if pd.notnull(row.get('FT_AwayOdds')) else np.nan
        o1x = float(row['DC_FT_1X']) if pd.notnull(row.get('DC_FT_1X')) else np.nan
        ox2 = float(row['DC_FT_X2']) if pd.notnull(row.get('DC_FT_X2')) else np.nan
        oo = float(row['OU25_Over']) if pd.notnull(row.get('OU25_Over')) else np.nan
        ou = float(row['OU25_Under']) if pd.notnull(row.get('OU25_Under')) else np.nan
        oy = float(row['BTTS_Yes']) if pd.notnull(row.get('BTTS_Yes')) else np.nan
        on_ = float(row['BTTS_No']) if pd.notnull(row.get('BTTS_No')) else np.nan

        # Synthetic DC if missing
        if (pd.isnull(o1x) or o1x <= 1.0) and pd.notnull(o1) and pd.notnull(ox):
            o1x = round(1.0 / (1.0/o1 + 1.0/ox), 2)
        if (pd.isnull(ox2) or ox2 <= 1.0) and pd.notnull(o2) and pd.notnull(ox):
            ox2 = round(1.0 / (1.0/o2 + 1.0/ox), 2)

        # Copula 1X2 & DC
        cop_mat = build_copula_matrix(pred_lh, pred_la, max_goals=8, theta=-1.20)
        p_h = float(np.sum(np.tril(cop_mat, -1)))
        p_d = float(np.sum(np.diag(cop_mat)))
        p_a = float(np.sum(np.triu(cop_mat, 1)))
        p_1x = p_h + p_d
        p_x2 = p_d + p_a

        # Totals S4
        mkt_imp_over = 1.0 / oo if pd.notnull(oo) and oo > 1.0 else 0.50
        f_tot = np.column_stack([f_scaled, np.array([[mkt_imp_over]])])
        p_over = float(clf_mkt_ou.predict_proba(f_tot)[0, 1])
        p_under = 1.0 - p_over

        # BTTS S4
        mkt_imp_btts = 1.0 / oy if pd.notnull(oy) and oy > 1.0 else 0.50
        f_btts = np.column_stack([f_scaled, np.array([[mkt_imp_btts]])])
        p_btts_y = float(clf_dom_b.predict_proba(f_btts)[0, 1])
        p_btts_n = 1.0 - p_btts_y

        # Harmonization 2D IPFP
        _, mode_str, mode_prob = harmonize_scoreline_matrix(
            lambda_h=pred_lh, lambda_a=pred_la,
            target_over_25=p_over, target_btts_yes=p_btts_y,
            max_goals=8, max_iter=10
        )

        # Strategy Stream 1: Double Chance (Policy A: Institutional Odds Floor >= 1.50)
        # Option A Sniper: Floor P >= 0.72, EV >= 1.04, Odds >= 1.60
        # Option B Balanced: Floor P >= 0.72, EV >= 1.00, Odds >= 1.50
        dc_pick = "PASS"
        dc_odd = np.nan
        if pd.notnull(o1x) and o1x >= 1.50 and p_1x >= 0.72 and (p_1x * o1x >= 1.00):
            dc_pick = "DC 1X"
            dc_odd = o1x
        elif pd.notnull(ox2) and ox2 >= 1.50 and p_x2 >= 0.72 and (p_x2 * ox2 >= 1.00):
            dc_pick = "DC X2"
            dc_odd = ox2

        # Strategy Stream 2: Totals Over/Under 2.5 (Floor P >= 0.58, EV >= 1.00)
        tot_pick = "PASS"
        tot_odd = np.nan
        if pd.notnull(oo) and pd.notnull(ou):
            t_res = evaluate_totals_bet(p_over, p_under, oo, ou, prob_floor=0.58, min_ev_ratio=1.00)
            tot_pick = t_res['pick']
            if tot_pick != 'PASS':
                tot_odd = float(tot_pick.split('@')[-1].strip())

        # Strategy Stream 3: BTTS (Floor P >= 0.54, EV >= 1.00)
        btts_pick = "PASS"
        btts_odd = np.nan
        if pd.notnull(oy) and pd.notnull(on_):
            b_res = evaluate_btts_bet(p_btts_y, p_btts_n, oy, on_, prob_floor=0.54, min_ev_ratio=1.00)
            btts_pick = b_res['pick']
            if btts_pick != 'PASS':
                btts_odd = float(btts_pick.split('@')[-1].strip())

        act_sc = f"{int(row['FT_HomeScore'])}-{int(row['FT_AwayScore'])}" if pd.notnull(row.get('FT_HomeScore')) and pd.notnull(row.get('FT_AwayScore')) else "TBD"

        print(f"{match_str:<32} | {pred_lh:.2f} - {pred_la:.2f}    | {mode_str:<7} | {dc_pick:<10} | {tot_pick:<16} | {btts_pick:<16}")

        results.append({
            'Date': str(dt)[:10],
            'Match': match_str,
            'HomeTeam': home,
            'AwayTeam': away,
            'Exp_Goals_Home': round(pred_lh, 2),
            'Exp_Goals_Away': round(pred_la, 2),
            'Total_Exp_Goals': round(pred_lh + pred_la, 2),
            'Most_Likely_Score': mode_str,
            'Score_Probability': f"{mode_prob:.1f}%",
            'Prob_Over_2.5_%': round(p_over * 100.0, 1),
            'Prob_Under_2.5_%': round(p_under * 100.0, 1),
            'Prob_BTTS_Yes_%': round(p_btts_y * 100.0, 1),
            'Prob_1X': round(p_1x, 3),
            'Prob_X2': round(p_x2, 3),
            'DC_Pick': dc_pick,
            'DC_Odds': dc_odd,
            'Totals_Pick': tot_pick,
            'Totals_Odds': tot_odd,
            'BTTS_Pick': btts_pick,
            'BTTS_Odds': btts_odd,
            'Actual_Score': act_sc
        })

        # Collect actionable tickets
        if dc_pick != "PASS":
            actionable_bets.append({
                'Date': str(dt)[:10], 'Match': match_str, 'Stream': 'Double Chance',
                'Pick': dc_pick, 'Odds': dc_odd, 'Stake_Units': 1.0, 'Harmonized_Mode': mode_str
            })
        if tot_pick != "PASS":
            actionable_bets.append({
                'Date': str(dt)[:10], 'Match': match_str, 'Stream': 'Totals',
                'Pick': tot_pick, 'Odds': tot_odd, 'Stake_Units': 1.0, 'Harmonized_Mode': mode_str
            })
        if btts_pick != "PASS":
            actionable_bets.append({
                'Date': str(dt)[:10], 'Match': match_str, 'Stream': 'BTTS',
                'Pick': btts_pick, 'Odds': btts_odd, 'Stake_Units': 1.0, 'Harmonized_Mode': mode_str
            })

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved complete Ligue 1 Production V3 predictions to: {OUTPUT_CSV}")

    act_df = pd.DataFrame(actionable_bets)
    act_df.to_csv(ACTIONABLE_CSV, index=False)
    print(f"✅ Saved {len(act_df)} actionable betting tickets to: {ACTIONABLE_CSV}")

if __name__ == '__main__':
    main()
