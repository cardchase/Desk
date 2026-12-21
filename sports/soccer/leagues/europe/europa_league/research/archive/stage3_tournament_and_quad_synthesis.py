import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from pytorch_tabnet.tab_model import TabNetRegressor
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path("sports/soccer/leagues/europe/europa_league")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"

def frank_copula(u, v, theta=-0.78):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def main():
    print("=" * 90)
    print("⚔️ STAGE 3: UEFA EUROPA LEAGUE 4-PHASE TOURNAMENT & QUAD-PARADIGM SYNTHESIS")
    print("=" * 90)

    cache = np.load(DATA_DIR / "domain_features_cache.npz")
    X_train = cache['X_train_scaled']
    X_test = cache['X_test_scaled']
    y_h_train = cache['y_h_train']
    y_a_train = cache['y_a_train']
    y_h_test = cache['y_h_test']
    y_a_test = cache['y_a_test']

    df_test = pd.read_csv(DATA_DIR / "test_slate_300.csv", low_memory=False)

    print("Phase 1: Fitting Constrained Trees (Shallow Pruning Law)...")
    # 1. HistGradientBoosting (Poisson)
    hgb_h = HistGradientBoostingRegressor(loss='poisson', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
    hgb_a = HistGradientBoostingRegressor(loss='poisson', max_depth=3, learning_rate=0.03, max_iter=150, random_state=42)
    hgb_h.fit(X_train, y_h_train); hgb_a.fit(X_train, y_a_train)
    p_hgb_h = hgb_h.predict(X_test); p_hgb_a = hgb_a.predict(X_test)

    # 2. LightGBM (Poisson)
    lgb_h = LGBMRegressor(objective='poisson', max_depth=3, learning_rate=0.03, n_estimators=150, random_state=42, verbose=-1)
    lgb_a = LGBMRegressor(objective='poisson', max_depth=3, learning_rate=0.03, n_estimators=150, random_state=42, verbose=-1)
    lgb_h.fit(X_train, y_h_train); lgb_a.fit(X_train, y_a_train)
    p_lgb_h = lgb_h.predict(X_test); p_lgb_a = lgb_a.predict(X_test)

    # 3. CatBoost (Poisson)
    cb_h = CatBoostRegressor(loss_function='Poisson', depth=4, learning_rate=0.03, iterations=150, random_seed=42, verbose=0)
    cb_a = CatBoostRegressor(loss_function='Poisson', depth=4, learning_rate=0.03, iterations=150, random_seed=42, verbose=0)
    cb_h.fit(X_train, y_h_train); cb_a.fit(X_train, y_a_train)
    p_cb_h = cb_h.predict(X_test); p_cb_a = cb_a.predict(X_test)

    print("Phase 4: Fitting TabNet Attentive Sparse Masking Neural Regressor...")
    tab_h = TabNetRegressor(n_d=8, n_a=8, n_steps=3, gamma=1.3, lambda_sparse=1e-4, verbose=0, seed=42)
    tab_a = TabNetRegressor(n_d=8, n_a=8, n_steps=3, gamma=1.3, lambda_sparse=1e-4, verbose=0, seed=42)
    tab_h.fit(X_train, y_h_train.reshape(-1, 1), max_epochs=25, batch_size=256, virtual_batch_size=64)
    tab_a.fit(X_train, y_a_train.reshape(-1, 1), max_epochs=25, batch_size=256, virtual_batch_size=64)
    p_tab_h = tab_h.predict(X_test).flatten()
    p_tab_a = tab_a.predict(X_test).flatten()

    # Grand Quad-Paradigm Synthesis Ballot:
    # 40% Trees (HGB + LGB + CB) + 30% TabNet + 30% Baseline Physical xG
    p_tree_h = (p_hgb_h + p_lgb_h + p_cb_h) / 3.0
    p_tree_a = (p_hgb_a + p_lgb_a + p_cb_a) / 3.0

    raw_base_h = cache['X_test_raw'][:, 3] # base_h column
    raw_base_a = cache['X_test_raw'][:, 4] # base_a column

    lh_synth = 0.40 * p_tree_h + 0.30 * p_tab_h + 0.30 * raw_base_h
    la_synth = 0.40 * p_tree_a + 0.30 * p_tab_a + 0.30 * raw_base_a

    # Evaluate Quad-Copula across all 300 test matches
    print("\nPhase 5: Constructing Bivariate Frank Copula Matrices (theta=-0.78)...")
    records = []
    
    optA_bets, optA_wins, optA_pnl = 0, 0, 0.0
    optB_bets, optB_wins, optB_pnl = 0, 0, 0.0
    tiered_stake, tiered_pnl = 0.0, 0.0

    for i in range(len(df_test)):
        lh, la = float(lh_synth[i]), float(la_synth[i])
        act_h, act_a = int(y_h_test[i]), int(y_a_test[i])
        
        # Build Frank Copula matrix (8x8)
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
        mat /= mat.sum()

        p_h = float(np.sum(np.tril(mat, -1)))
        p_d = float(np.sum(np.diag(mat)))
        p_a = float(np.sum(np.triu(mat, 1)))
        p_1x = p_h + p_d
        p_x2 = p_d + p_a

        # Double Chance Odds
        o_1x = float(df_test.loc[i, 'DC_FT_1X']) if pd.notnull(df_test.loc[i, 'DC_FT_1X']) else np.nan
        o_x2 = float(df_test.loc[i, 'DC_FT_X2']) if pd.notnull(df_test.loc[i, 'DC_FT_X2']) else np.nan

        # Fallback to 1X2 synthetic if missing
        if pd.isnull(o_1x) or o_1x <= 1.0:
            h_odd = float(df_test.loc[i, 'FT_HomeOdds'])
            d_odd = float(df_test.loc[i, 'FT_DrawOdds'])
            if pd.notnull(h_odd) and pd.notnull(d_odd):
                o_1x = 1.0 / (1.0/h_odd + 1.0/d_odd)

        if pd.isnull(o_x2) or o_x2 <= 1.0:
            a_odd = float(df_test.loc[i, 'FT_AwayOdds'])
            d_odd = float(df_test.loc[i, 'FT_DrawOdds'])
            if pd.notnull(a_odd) and pd.notnull(d_odd):
                o_x2 = 1.0 / (1.0/a_odd + 1.0/d_odd)

        act_1x = (act_h >= act_a)
        act_x2 = (act_a >= act_h)

        # Option A (Sniper: EV >= 12%, Prob >= 55%, Odds >= 1.60)
        pick_a = "PASS"; odd_a = 0.0; won_a = False
        if pd.notnull(o_x2) and o_x2 >= 1.60 and p_x2 >= 0.55 and (p_x2 * o_x2 - 1.0) >= 0.12:
            pick_a = "DC X2"; odd_a = o_x2; won_a = act_x2
        elif pd.notnull(o_1x) and o_1x >= 1.60 and p_1x >= 0.55 and (p_1x * o_1x - 1.0) >= 0.12:
            pick_a = "DC 1X"; odd_a = o_1x; won_a = act_1x

        if pick_a != "PASS":
            optA_bets += 1
            if won_a:
                optA_wins += 1
                optA_pnl += (odd_a - 1.0)
            else:
                optA_pnl -= 1.0

        # Option B (Balanced: EV >= 8%, Prob >= 50%, Odds >= 1.50)
        pick_b = "PASS"; odd_b = 0.0; won_b = False
        if pd.notnull(o_x2) and o_x2 >= 1.50 and p_x2 >= 0.50 and (p_x2 * o_x2 - 1.0) >= 0.08:
            pick_b = "DC X2"; odd_b = o_x2; won_b = act_x2
        elif pd.notnull(o_1x) and o_1x >= 1.50 and p_1x >= 0.50 and (p_1x * o_1x - 1.0) >= 0.08:
            pick_b = "DC 1X"; odd_b = o_1x; won_b = act_1x

        if pick_b != "PASS":
            optB_bets += 1
            if won_b:
                optB_wins += 1
                optB_pnl += (odd_b - 1.0)
            else:
                optB_pnl -= 1.0

        # Tiered Conviction Staking (2u overlap / 1u expansion)
        is_overlap = (pick_a != "PASS" and pick_b != "PASS")
        is_b_only = (pick_a == "PASS" and pick_b != "PASS")
        t_stake = 0.0; t_pnl = 0.0
        if is_overlap:
            t_stake = 2.0
            t_pnl = (t_stake * (odd_a - 1.0)) if won_a else (-t_stake)
        elif is_b_only:
            t_stake = 1.0
            t_pnl = (t_stake * (odd_b - 1.0)) if won_b else (-t_stake)

        tiered_stake += t_stake
        tiered_pnl += t_pnl

        records.append({
            'Match_Index': i + 1,
            'Date': df_test.loc[i, 'Date'],
            'HomeTeam': df_test.loc[i, 'HomeTeam'],
            'AwayTeam': df_test.loc[i, 'AwayTeam'],
            'Actual_Score': f"{act_h}-{act_a}",
            'ExpGoals_Home': round(lh, 3),
            'ExpGoals_Away': round(la, 3),
            'Prob_1X': round(p_1x, 3),
            'Prob_X2': round(p_x2, 3),
            'Odds_1X': round(o_1x, 2) if pd.notnull(o_1x) else np.nan,
            'Odds_X2': round(o_x2, 2) if pd.notnull(o_x2) else np.nan,
            'OptA_Pick': pick_a,
            'OptA_Odds': round(odd_a, 2) if pick_a != "PASS" else np.nan,
            'OptA_Won': won_a if pick_a != "PASS" else np.nan,
            'OptB_Pick': pick_b,
            'OptB_Odds': round(odd_b, 2) if pick_b != "PASS" else np.nan,
            'OptB_Won': won_b if pick_b != "PASS" else np.nan,
            'Tiered_Stake_u': t_stake,
            'Tiered_PnL_u': round(t_pnl, 2)
        })

    df_out = pd.DataFrame(records)
    out_csv = RESEARCH_DIR / "uel_quad_synthesis_breakdown.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"Saved Quad Synthesis breakdown to: {out_csv}")

    print("\n" + "=" * 90)
    print("📈 UEFA EUROPA LEAGUE: BASELINE DOUBLE CHANCE TOURNAMENT SCORECARD (300 Matches)")
    print("=" * 90)
    print(f"Option A (Sniper):       {optA_bets} bets | {optA_wins} wins ({optA_wins/optA_bets*100:.1f}%) | Net PnL: {optA_pnl:+.2f}u | ROI: {optA_pnl/optA_bets*100:+.2f}%")
    print(f"Option B (Balanced):     {optB_bets} bets | {optB_wins} wins ({optB_wins/optB_bets*100:.1f}%) | Net PnL: {optB_pnl:+.2f}u | ROI: {optB_pnl/optB_bets*100:+.2f}%")
    print(f"Tiered Conviction (DC):  {tiered_stake:.1f}u staked across {optB_bets} bets | Net PnL: {tiered_pnl:+.2f}u | ROI: {tiered_pnl/tiered_stake*100:+.2f}%")
    print("=" * 90)

if __name__ == '__main__':
    main()
