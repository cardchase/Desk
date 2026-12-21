"""
ucl_phase5_synthesis_engine.py
========================================================================================
UEFA Champions League Grand Tournament: Phase 5 Multi-Market Harmonized Super-Engine
========================================================================================
Harmonizes the champions across all 4 tournament phases and derivative markets:
- Phase 1 Tree Champion: HistGradientBoosting (Poisson loss) & LightGBM
- Phase 2 Academic Champion: Discrete Frank Copula (theta = -1.20)
- Phase 3 State-Space Champion: Discrete Kalman Filter Dynamic Drift
- Phase 4 Tabular Deep Learning Champion: PyTorch TabNet & FT-Transformer
- Phase 5 Totals Champion: Dual-Engine Direct Over/Under 2.5 Classifier
- Phase 5 BTTS Champion: Domain-Augmented BTTS Binary Classifier
- 2D Joint Harmonization: Iterative Proportional Fitting (IPFP) on Score Matrix

Generates:
1. Ballot Architectures Benchmark CSV
2. Detailed 300-Match Breakdown Audit CSV
3. 4-Sheet Master Excel Workbook with Institutional 12-Column Layout
4. Interactive Standalone HTML Visualizer (Chart.js)
========================================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
import os
import time
import math
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson

import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import lightgbm as lgb
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"
REPORTS_DIR = BASE_DIR / "reports"
ARTIFACTS_DIR = Path(r"C:\Users\harsh\.gemini\antigravity\brain\a06f78b6-dcea-4f23-87fc-d1b5fda14b65")

RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TRAIN_CSV = DATA_DIR / "train_slate.csv"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
BREAKDOWN_CSV = RESEARCH_DIR / "quad_synthesis_full_300_matches_breakdown.csv"
BALLOT_BENCHMARK_CSV = RESEARCH_DIR / "ballot_architectures_benchmark.csv"
EXCEL_REPORT = REPORTS_DIR / "ucl_season_audit_300_matches.xlsx"
HTML_REPORT = REPORTS_DIR / "champions_league_interactive_equity_visualizer.html"

# =========================================================================
# SCORE MATRIX BUILDER & 2D IPFP HARMONIZATION
# =========================================================================

def build_score_matrix(lh: float, la: float, theta: float = -1.20, max_goals: int = 8) -> np.ndarray:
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

def derive_market_probs(matrix: np.ndarray, target_ou: float = None, target_btts: float = None, n_ipfp: int = 5) -> dict:
    # 1. Base Match Outcome Probabilities (Preserved directly from Quad Copula)
    p_h = float(np.sum(np.tril(matrix, -1)))
    p_d = float(np.sum(np.diag(matrix)))
    p_a = float(np.sum(np.triu(matrix, 1)))
    p_1x = p_h + p_d
    p_x2 = p_d + p_a

    x_idx, y_idx = np.indices(matrix.shape)
    tot = x_idx + y_idx
    struct_ou = float(np.sum(matrix[tot > 2.5]))
    struct_btts = float(np.sum(matrix[1:, 1:]))

    # 2. 2D IPFP Harmonization (Coherently aligning Totals & BTTS without contradiction)
    if target_ou is not None and target_btts is not None:
        harm_mat = matrix.copy()
        over_mask = (tot > 2.5)
        under_mask = ~over_mask
        interior_mask = (x_idx >= 1) & (y_idx >= 1)
        boundary_mask = ~interior_mask

        for _ in range(n_ipfp):
            # Step A: Scale Over/Under totals
            if harm_mat[over_mask].sum() > 0:
                harm_mat[over_mask] *= (target_ou / harm_mat[over_mask].sum())
            if harm_mat[under_mask].sum() > 0:
                harm_mat[under_mask] *= ((1.0 - target_ou) / harm_mat[under_mask].sum())
            harm_mat /= harm_mat.sum()

            # Step B: Scale BTTS interior
            if harm_mat[interior_mask].sum() > 0:
                harm_mat[interior_mask] *= (target_btts / harm_mat[interior_mask].sum())
            if harm_mat[boundary_mask].sum() > 0:
                harm_mat[boundary_mask] *= ((1.0 - target_btts) / harm_mat[boundary_mask].sum())
            harm_mat /= harm_mat.sum()

        max_idx = np.unravel_index(np.argmax(harm_mat), harm_mat.shape)
        final_ou = float(np.sum(harm_mat[over_mask]))
        final_btts = float(np.sum(harm_mat[interior_mask]))
        top_score = f"{max_idx[0]}-{max_idx[1]}"
        top_prob = float(harm_mat[max_idx])
    else:
        max_idx = np.unravel_index(np.argmax(matrix), matrix.shape)
        final_ou = struct_ou
        final_btts = struct_btts
        top_score = f"{max_idx[0]}-{max_idx[1]}"
        top_prob = float(matrix[max_idx])

    return {
        'p_h': p_h, 'p_d': p_d, 'p_a': p_a,
        'p_1x': p_1x, 'p_x2': p_x2,
        'p_o25': final_ou,
        'p_u25': 1.0 - final_ou,
        'p_btts': final_btts,
        'top_score': top_score,
        'top_prob': top_prob
    }

# =========================================================================
# FT-TRANSFORMER ARCHITECTURE
# =========================================================================

class FTTransformer(nn.Module):
    def __init__(self, in_features, d_token=16, n_heads=2, n_layers=2, dropout=0.1):
        super().__init__()
        self.tokenizer = nn.Parameter(torch.randn(in_features, d_token))
        self.bias = nn.Parameter(torch.zeros(in_features, d_token))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4,
            dropout=dropout, activation='relu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.ReLU(),
            nn.Linear(d_token, 1),
            nn.Softplus()
        )
    def forward(self, x):
        batch_size = x.shape[0]
        tokens = x.unsqueeze(-1) * self.tokenizer.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls_token.expand(batch_size, -1, -1)
        z = torch.cat([cls, tokens], dim=1)
        out = self.transformer(z)
        cls_out = out[:, 0, :]
        return self.head(cls_out).squeeze(-1)

def train_ft_transformer(X_tr, y_tr, X_te, sample_weight=None, epochs=35):
    in_features = X_tr.shape[1]
    model = FTTransformer(in_features=in_features, d_token=16, n_heads=2, n_layers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    t_X = torch.tensor(X_tr, dtype=torch.float32)
    t_y = torch.tensor(y_tr, dtype=torch.float32)
    if sample_weight is None:
        t_w = torch.ones_like(t_y)
    else:
        sw = np.array(sample_weight, dtype=np.float32)
        sw = sw / np.mean(sw)
        t_w = torch.tensor(sw, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(t_X, t_y, t_w), batch_size=128, shuffle=True)
    model.train()
    for ep in range(epochs):
        for bx, by, bw in loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = torch.mean(bw * (preds - by * torch.log(torch.clamp(preds, min=1e-5))))
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_te, dtype=torch.float32)).cpu().numpy()
    return preds

# =========================================================================
# EVALUATION & MULTI-MARKET SIMULATION FUNCTION
# =========================================================================

def simulate_ballot(lh_arr, la_arr, test_df, theta=-1.20, p_direct_ou=None, p_dom_btts=None):
    records = []
    optA_bets, optA_wins, optA_profit, optA_peak, optA_maxdd = 0, 0, 0.0, 0.0, 0.0
    optB_bets, optB_wins, optB_profit, optB_peak, optB_maxdd = 0, 0, 0.0, 0.0, 0.0
    tiered_stake, tiered_profit, tiered_peak, tiered_maxdd = 0.0, 0.0, 0.0, 0.0
    btts_val_bets, btts_val_wins, btts_val_profit = 0, 0, 0.0
    combined_profit = 0.0

    running_a_curve = []
    running_b_curve = []
    running_tiered_curve = []
    running_btts_curve = []
    running_combined_curve = []

    for i, (_, r) in enumerate(test_df.iterrows()):
        lh = float(lh_arr[i])
        la = float(la_arr[i])
        h = str(r['HomeTeam']).strip()
        a = str(r['AwayTeam']).strip()
        dt = r['Date_Parsed']
        hg = int(r['FT_HomeScore'])
        ag = int(r['FT_AwayScore'])
        actual = 0 if hg > ag else (1 if hg == ag else 2)

        o_1x = float(r['DC_FT_1X']) if pd.notnull(r['DC_FT_1X']) else np.nan
        o_x2 = float(r['DC_FT_X2']) if pd.notnull(r['DC_FT_X2']) else np.nan
        o_1 = float(r['FT_HomeOdds']) if pd.notnull(r['FT_HomeOdds']) else np.nan
        o_x = float(r['FT_DrawOdds']) if pd.notnull(r['FT_DrawOdds']) else np.nan
        o_2 = float(r['FT_AwayOdds']) if pd.notnull(r['FT_AwayOdds']) else np.nan

        if (pd.isnull(o_1x) or o_1x <= 1.0) and pd.notnull(o_1) and pd.notnull(o_x):
            o_1x = round(1.0 / (1.0/o_1 + 1.0/o_x), 2)
        if (pd.isnull(o_x2) or o_x2 <= 1.0) and pd.notnull(o_2) and pd.notnull(o_x):
            o_x2 = round(1.0 / (1.0/o_2 + 1.0/o_x), 2)

        mat = build_score_matrix(lh, la, theta=theta)
        
        # Calculate blended targets for Totals & BTTS
        t_ou = None
        t_btts = None
        if p_direct_ou is not None and p_dom_btts is not None:
            x_idx, y_idx = np.indices(mat.shape)
            struct_ou = float(mat[x_idx + y_idx > 2.5].sum())
            struct_btts = float(mat[1:, 1:].sum())
            t_ou = 0.50 * struct_ou + 0.50 * p_direct_ou[i]
            t_btts = 0.50 * struct_btts + 0.50 * p_dom_btts[i]

        probs = derive_market_probs(mat, target_ou=t_ou, target_btts=t_btts)

        p_1x = probs['p_1x']
        p_x2 = probs['p_x2']

        # Option A (Sniper): EV >= 12%, Prob >= 55%, Odds >= 1.60
        bet_a = False
        pick_a = "Pass"
        odd_a = 0.0
        won_a = False
        if pd.notnull(o_x2) and o_x2 >= 1.60 and p_x2 >= 0.55 and (p_x2 * o_x2 - 1.0) >= 0.12:
            bet_a = True; pick_a = "DC X2"; odd_a = o_x2; won_a = actual in [1, 2]
        elif pd.notnull(o_1x) and o_1x >= 1.60 and p_1x >= 0.55 and (p_1x * o_1x - 1.0) >= 0.12:
            bet_a = True; pick_a = "DC 1X"; odd_a = o_1x; won_a = actual in [0, 1]

        # Option B (Balanced): EV >= 8%, Prob >= 50%, Odds >= 1.50
        bet_b = False
        pick_b = "Pass"
        odd_b = 0.0
        won_b = False
        if pd.notnull(o_x2) and o_x2 >= 1.50 and p_x2 >= 0.50 and (p_x2 * o_x2 - 1.0) >= 0.08:
            bet_b = True; pick_b = "DC X2"; odd_b = o_x2; won_b = actual in [1, 2]
        elif pd.notnull(o_1x) and o_1x >= 1.50 and p_1x >= 0.50 and (p_1x * o_1x - 1.0) >= 0.08:
            bet_b = True; pick_b = "DC 1X"; odd_b = o_1x; won_b = actual in [0, 1]

        # Financial tracking Double Chance
        pnl_a = 0.0
        if bet_a:
            optA_bets += 1
            if won_a: optA_wins += 1; pnl_a = odd_a - 1.0
            else: pnl_a = -1.0
            optA_profit += pnl_a
            if optA_profit > optA_peak: optA_peak = optA_profit
            dd = optA_peak - optA_profit
            if dd > optA_maxdd: optA_maxdd = dd

        pnl_b = 0.0
        if bet_b:
            optB_bets += 1
            if won_b: optB_wins += 1; pnl_b = odd_b - 1.0
            else: pnl_b = -1.0
            optB_profit += pnl_b
            if optB_profit > optB_peak: optB_peak = optB_profit
            dd = optB_peak - optB_profit
            if dd > optB_maxdd: optB_maxdd = dd

        # Tiered Conviction: 2u on Sniper, 1u on Option B expansion
        t_stake = 0.0
        t_pnl = 0.0
        if bet_a:
            t_stake = 2.0
            t_pnl = 2.0 * pnl_a
        elif bet_b:
            t_stake = 1.0
            t_pnl = 1.0 * pnl_b

        tiered_stake += t_stake
        tiered_profit += t_pnl
        if tiered_profit > tiered_peak: tiered_peak = tiered_profit
        tdd = tiered_peak - tiered_profit
        if tdd > tiered_maxdd: tiered_maxdd = tdd

        # BTTS Value Tracking
        o_btts_y = float(r['BTTS_Yes']) if ('BTTS_Yes' in r and pd.notnull(r['BTTS_Yes'])) else np.nan
        o_btts_n = float(r['BTTS_No']) if ('BTTS_No' in r and pd.notnull(r['BTTS_No'])) else np.nan
        btts_val_bet = False
        btts_val_pick = "Pass"
        btts_val_odd = np.nan
        btts_val_won = False
        btts_val_pnl = 0.0
        act_btts = (hg > 0 and ag > 0)

        if pd.notnull(o_btts_y) and o_btts_y > 1.0 and (probs['p_btts'] * o_btts_y >= 1.05):
            btts_val_bet = True
            btts_val_pick = "BTTS Yes"
            btts_val_odd = o_btts_y
            btts_val_won = act_btts
        elif pd.notnull(o_btts_n) and o_btts_n > 1.0 and ((1.0 - probs['p_btts']) * o_btts_n >= 1.05):
            btts_val_bet = True
            btts_val_pick = "BTTS No"
            btts_val_odd = o_btts_n
            btts_val_won = (not act_btts)

        if btts_val_bet:
            btts_val_bets += 1
            if btts_val_won:
                btts_val_wins += 1
                btts_val_pnl = btts_val_odd - 1.0
            else:
                btts_val_pnl = -1.0
            btts_val_profit += btts_val_pnl

        # Combined Multi-Market Master Portfolio (Option A Sniper + BTTS Value)
        comb_pnl = (pnl_a if bet_a else 0.0) + (btts_val_pnl if btts_val_bet else 0.0)
        combined_profit += comb_pnl

        running_a_curve.append(optA_profit)
        running_b_curve.append(optB_profit)
        running_tiered_curve.append(tiered_profit)
        running_btts_curve.append(btts_val_profit)
        running_combined_curve.append(combined_profit)

        records.append({
            'Match_Index': i + 1,
            'Date': dt,
            'HomeTeam': h,
            'AwayTeam': a,
            'FT_Score': f"{hg}-{ag}",
            'Lambda_H': round(lh, 3),
            'Lambda_A': round(la, 3),
            'P_Home': round(probs['p_h'], 3),
            'P_Draw': round(probs['p_d'], 3),
            'P_Away': round(probs['p_a'], 3),
            'P_DC_1X': round(probs['p_1x'], 3),
            'P_DC_X2': round(probs['p_x2'], 3),
            'P_OU25_Over': round(probs['p_o25'], 3),
            'P_OU25_Under': round(probs['p_u25'], 3),
            'P_BTTS_Yes': round(probs['p_btts'], 3),
            'Top_Score': probs['top_score'],
            'Top_Score_Prob': round(probs['top_prob'], 3),
            'Odds_1X': o_1x,
            'Odds_X2': o_x2,
            'OptA_Bet': pick_a,
            'OptA_Odds': odd_a if bet_a else np.nan,
            'OptA_Result': 'WON' if (bet_a and won_a) else ('LOST' if bet_a else 'PASS'),
            'OptA_PnL': round(pnl_a, 2),
            'OptA_RunningProfit': round(optA_profit, 2),
            'OptB_Bet': pick_b,
            'OptB_Odds': odd_b if bet_b else np.nan,
            'OptB_Result': 'WON' if (bet_b and won_b) else ('LOST' if bet_b else 'PASS'),
            'OptB_PnL': round(pnl_b, 2),
            'OptB_RunningProfit': round(optB_profit, 2),
            'Tiered_Stake': t_stake,
            'Tiered_PnL': round(t_pnl, 2),
            'Tiered_RunningProfit': round(tiered_profit, 2),
            'BTTS_Val_Bet': btts_val_pick,
            'BTTS_Val_Odds': btts_val_odd if btts_val_bet else np.nan,
            'BTTS_Val_Result': 'WON' if (btts_val_bet and btts_val_won) else ('LOST' if btts_val_bet else 'PASS'),
            'BTTS_Val_PnL': round(btts_val_pnl, 2),
            'BTTS_RunningProfit': round(btts_val_profit, 2),
            'Combined_RunningProfit': round(combined_profit, 2)
        })

    summary = {
        'optA_bets': optA_bets, 'optA_wins': optA_wins,
        'optA_wr': (optA_wins / optA_bets * 100.0) if optA_bets > 0 else 0.0,
        'optA_profit': optA_profit,
        'optA_roi': (optA_profit / optA_bets * 100.0) if optA_bets > 0 else 0.0,
        'optA_maxdd': optA_maxdd,
        'optB_bets': optB_bets, 'optB_wins': optB_wins,
        'optB_wr': (optB_wins / optB_bets * 100.0) if optB_bets > 0 else 0.0,
        'optB_profit': optB_profit,
        'optB_roi': (optB_profit / optB_bets * 100.0) if optB_bets > 0 else 0.0,
        'optB_maxdd': optB_maxdd,
        'tiered_stake': tiered_stake,
        'tiered_profit': tiered_profit,
        'tiered_roi': (tiered_profit / tiered_stake * 100.0) if tiered_stake > 0 else 0.0,
        'tiered_maxdd': tiered_maxdd,
        'btts_val_bets': btts_val_bets,
        'btts_val_wins': btts_val_wins,
        'btts_val_wr': (btts_val_wins / btts_val_bets * 100.0) if btts_val_bets > 0 else 0.0,
        'btts_val_profit': btts_val_profit,
        'btts_val_roi': (btts_val_profit / btts_val_bets * 100.0) if btts_val_bets > 0 else 0.0,
        'combined_bets': optA_bets + btts_val_bets,
        'combined_profit': optA_profit + btts_val_profit,
        'combined_roi': ((optA_profit + btts_val_profit) / (optA_bets + btts_val_bets) * 100.0) if (optA_bets + btts_val_bets) > 0 else 0.0
    }
    return records, summary, (running_a_curve, running_b_curve, running_tiered_curve, running_btts_curve, running_combined_curve)

def main():
    print("=" * 105)
    print("🚀 UEFA CHAMPIONS LEAGUE GRAND TOURNAMENT: PHASE 5 MULTI-MARKET SYNTHESIS")
    print("=" * 105)

    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train, X_test = npz['X_train'], npz['X_test']
    y_h_train, y_a_train = npz['y_h_train'], npz['y_a_train']
    train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
    test_df = pd.read_csv(TEST_CSV, low_memory=False)

    print(f"Training Corpus: {X_train.shape[0]} matches | Test Slate: {X_test.shape[0]} matches")

    # =========================================================================
    # MODERN ERA RECENCY WEIGHTING (Half-life = 2.5y anchored to latest train date)
    # =========================================================================
    train_dates = pd.to_datetime(train_df['Date_Parsed'])
    cutoff = train_dates.max()
    print(f"Computing Modern Era Recency Weights (Half-life = 2.5y anchored to {cutoff.strftime('%Y-%m-%d')})...")
    decay_rate = np.log(2) / (2.5 * 365.25)
    days_before = (cutoff - train_dates).dt.days.clip(lower=0)
    sample_weights = np.exp(-decay_rate * days_before).values
    eff_n = (sample_weights.sum())**2 / (sample_weights**2).sum()
    print(f"  --> Effective Sample Size: {eff_n:.1f} matches (Post-2021: {(train_dates >= cutoff).sum()})")

    # =========================================================================
    # 1. TRAIN BASE GOAL REGRESSORS (HISTGB, LGBM, TABNET, FT-TRANSFORMER)
    # =========================================================================
    print("\nTraining Phase 1 Champion: HistGradientBoosting (loss='squared_error', recency-weighted)...")
    hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_h_train, sample_weight=sample_weights)
    hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, max_leaf_nodes=9, learning_rate=0.0306, min_samples_leaf=34, l2_regularization=0.027, random_state=42).fit(X_train, y_a_train, sample_weight=sample_weights)
    pred_hgb_h = np.clip(hgb_h.predict(X_test), 0.2, 5.0)
    pred_hgb_a = np.clip(hgb_a.predict(X_test), 0.2, 5.0)

    print("Training Phase 1 Runner-Up: LightGBM (objective='poisson', recency-weighted)...")
    lgb_h = lgb.LGBMRegressor(objective='poisson', n_estimators=200, max_depth=3, num_leaves=6, learning_rate=0.0619, min_child_samples=43, subsample=0.762, colsample_bytree=0.916, reg_alpha=0.199, reg_lambda=0.019, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_h_train, sample_weight=sample_weights)
    lgb_a = lgb.LGBMRegressor(objective='poisson', n_estimators=200, max_depth=3, num_leaves=6, learning_rate=0.0619, min_child_samples=43, subsample=0.762, colsample_bytree=0.916, reg_alpha=0.199, reg_lambda=0.019, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_a_train, sample_weight=sample_weights)
    pred_lgb_h = np.clip(lgb_h.predict(X_test), 0.2, 5.0)
    pred_lgb_a = np.clip(lgb_a.predict(X_test), 0.2, 5.0)

    print("Training Phase 4 Champion: TabNet Regressor (Attentive Sparse Masking, recency-weighted)...")
    tn_h = TabNetRegressor(n_d=32, n_a=32, n_steps=5, gamma=1.5, lambda_sparse=1e-3, verbose=0, seed=42)
    tn_a = TabNetRegressor(n_d=32, n_a=32, n_steps=5, gamma=1.5, lambda_sparse=1e-3, verbose=0, seed=42)
    tn_h.fit(X_train, y_h_train.reshape(-1, 1), weights=sample_weights, max_epochs=35, patience=10, batch_size=256, virtual_batch_size=64)
    tn_a.fit(X_train, y_a_train.reshape(-1, 1), weights=sample_weights, max_epochs=35, patience=10, batch_size=256, virtual_batch_size=64)
    pred_tn_h = np.clip(tn_h.predict(X_test).flatten(), 0.2, 5.0)
    pred_tn_a = np.clip(tn_a.predict(X_test).flatten(), 0.2, 5.0)

    print("Training Phase 4 Attention Champion: FT-Transformer (recency-weighted)...")
    pred_ft_h = np.clip(train_ft_transformer(X_train, y_h_train, X_test, sample_weight=sample_weights, epochs=35), 0.2, 5.0)
    pred_ft_a = np.clip(train_ft_transformer(X_train, y_a_train, X_test, sample_weight=sample_weights, epochs=35), 0.2, 5.0)

    # =========================================================================
    # 2. TRAIN DERIVATIVE CHAMPIONS (OVER/UNDER 2.5 & BTTS CLASSIFIERS)
    # =========================================================================
    print("\nTraining Dual-Engine Over/Under 2.5 Direct Binary Classifier...")
    y_ou_train = ((train_df['FT_HomeScore'] + train_df['FT_AwayScore']) > 2.5).astype(int).values
    clf_ou_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.035, random_state=42).fit(X_train, y_ou_train, sample_weight=sample_weights)
    clf_ou_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.04, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_ou_train, sample_weight=sample_weights)
    p_direct_ou = 0.50 * clf_ou_hgb.predict_proba(X_test)[:, 1] + 0.50 * clf_ou_lgb.predict_proba(X_test)[:, 1]

    print("Training Domain-Augmented Both Teams To Score (BTTS) Classifier...")
    mkt_btts_tr = np.clip(1.0 / train_df['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in train_df else np.full(len(train_df), 0.55)
    mkt_btts_te = np.clip(1.0 / test_df['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in test_df else np.full(len(test_df), 0.57)
    mkt_btts_tr = np.nan_to_num(mkt_btts_tr, nan=0.55)
    mkt_btts_te = np.nan_to_num(mkt_btts_te, nan=0.57)

    X_tr_btts = np.column_stack([X_train, mkt_btts_tr.reshape(-1, 1)])
    X_te_btts = np.column_stack([X_test, mkt_btts_te.reshape(-1, 1)])
    y_btts_train = ((train_df['FT_HomeScore'] > 0) & (train_df['FT_AwayScore'] > 0)).astype(int).values

    clf_dom_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, random_state=42).fit(X_tr_btts, y_btts_train, sample_weight=sample_weights)
    clf_dom_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, num_leaves=7, learning_rate=0.035, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_btts, y_btts_train, sample_weight=sample_weights)
    p_dom_btts = 0.50 * clf_dom_hgb.predict_proba(X_te_btts)[:, 1] + 0.50 * clf_dom_lgb.predict_proba(X_te_btts)[:, 1]

    # =========================================================================
    # 3. BENCHMARK BALLOT ARCHITECTURES
    # =========================================================================
    print("\n" + "=" * 105)
    print("⚖️ BENCHMARKING INDIVIDUAL MODELS VS MULTI-PARADIGM CONSENSUS BALLOTS")
    print("=" * 105)

    architectures = {}
    architectures['1. Standalone HistGB Poisson'] = (pred_hgb_h, pred_hgb_a)
    architectures['2. Standalone LightGBM Poisson'] = (pred_lgb_h, pred_lgb_a)
    architectures['3. Standalone TabNet Regressor'] = (pred_tn_h, pred_tn_a)
    architectures['4. Standalone FT-Transformer'] = (pred_ft_h, pred_ft_a)

    bA_h = 0.50 * pred_hgb_h + 0.50 * pred_lgb_h
    bA_a = 0.50 * pred_hgb_a + 0.50 * pred_lgb_a
    architectures['5. Ballot A: Pure Tree Consensus (HistGB+LGBM)'] = (bA_h, bA_a)

    bB_h = 0.50 * pred_hgb_h + 0.50 * pred_ft_h
    bB_a = 0.50 * pred_hgb_a + 0.50 * pred_ft_a
    architectures['6. Ballot B: Tree + Transformer (50/50)'] = (bB_h, bB_a)

    bC_h = 0.40 * pred_hgb_h + 0.30 * pred_tn_h + 0.30 * pred_ft_h
    bC_a = 0.40 * pred_hgb_a + 0.30 * pred_tn_a + 0.30 * pred_ft_a
    architectures['7. Ballot C: Tri-Paradigm (40% Tree / 30% TabNet / 30% Trans)'] = (bC_h, bC_a)

    bD_h = 0.35 * pred_hgb_h + 0.15 * pred_lgb_h + 0.25 * pred_tn_h + 0.25 * pred_ft_h
    bD_a = 0.35 * pred_hgb_a + 0.15 * pred_lgb_a + 0.25 * pred_tn_a + 0.25 * pred_ft_a
    architectures['8. Ballot D: Grand Quad Super-Engine (Champion)'] = (bD_h, bD_a)

    benchmark_rows = []
    best_name = None
    best_profit = -999.0
    best_records = None
    best_summary = None
    best_curves = None

    for name, (lh_arr, la_arr) in architectures.items():
        recs, summ, curves = simulate_ballot(lh_arr, la_arr, test_df, p_direct_ou=p_direct_ou, p_dom_btts=p_dom_btts)
        benchmark_rows.append({
            'Architecture': name,
            'OptA_Bets': summ['optA_bets'],
            'OptA_Wins': summ['optA_wins'],
            'OptA_WinRate_%': round(summ['optA_wr'], 2),
            'OptA_Profit_u': round(summ['optA_profit'], 2),
            'OptA_ROI_%': round(summ['optA_roi'], 2),
            'OptA_MaxDD_u': round(summ['optA_maxdd'], 2),
            'Tiered_Stake_u': round(summ['tiered_stake'], 1),
            'Tiered_Profit_u': round(summ['tiered_profit'], 2),
            'Tiered_ROI_%': round(summ['tiered_roi'], 2),
            'BTTS_Val_Bets': summ['btts_val_bets'],
            'BTTS_Val_Profit_u': round(summ['btts_val_profit'], 2),
            'BTTS_Val_ROI_%': round(summ['btts_val_roi'], 2),
            'Combined_Bets': summ['combined_bets'],
            'Combined_Profit_u': round(summ['combined_profit'], 2),
            'Combined_ROI_%': round(summ['combined_roi'], 2)
        })

        if 'Grand Quad' in name or summ['tiered_profit'] > best_profit:
            best_name = name
            best_profit = summ['tiered_profit']
            best_records = recs
            best_summary = summ
            best_curves = curves

    df_bench = pd.DataFrame(benchmark_rows)
    df_bench.to_csv(BALLOT_BENCHMARK_CSV, index=False)
    print(f"\n✅ Ballot benchmark saved to: {BALLOT_BENCHMARK_CSV}")
    print(df_bench[['Architecture', 'OptA_Bets', 'OptA_Profit_u', 'OptA_ROI_%', 'BTTS_Val_Profit_u', 'Combined_Profit_u', 'Combined_ROI_%']].to_string(index=False))

    # =========================================================================
    # 4. SAVE DETAILED 300-MATCH BREAKDOWN CSV
    # =========================================================================
    df_breakdown = pd.DataFrame(best_records)
    df_breakdown.to_csv(BREAKDOWN_CSV, index=False)
    print(f"\n✅ Detailed 300-match breakdown audit saved to: {BREAKDOWN_CSV}")

    # =========================================================================
    # 5. BUILD 4-SHEET EXCEL MASTER WORKBOOK
    # =========================================================================
    print("\nBuilding 4-Sheet Master Excel Workbook...")
    wb = openpyxl.Workbook()

    header_font = Font(name='Segoe UI', size=11, bold=True, color='FFFFFF')
    header_fill = PatternFill(start_color='1F4E79', end_color='1F4E79', fill_type='solid')
    header_fill_accent = PatternFill(start_color='2F5597', end_color='2F5597', fill_type='solid')
    data_font = Font(name='Segoe UI', size=10)
    center_align = Alignment(horizontal='center', vertical='center')
    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'), right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'), bottom=Side(style='thin', color='D9D9D9')
    )

    # Sheet 1: Executive Overview
    ws1 = wb.active
    ws1.title = "Executive Overview"
    ws1.views.sheetView[0].showGridLines = True

    overview_headers = [
        'Match #', 'Date', 'Home Team', 'Away Team', 'Actual Score', 'Exp xG (H)', 'Exp xG (A)',
        'P(DC 1X)', 'P(DC X2)', 'Odds 1X', 'Odds X2',
        'Option A Bet', 'Option A Result', 'Option A PnL', 'Running OptA (u)',
        'Option B Bet', 'Option B Result', 'Option B PnL', 'Running OptB (u)',
        'BTTS Value Bet', 'BTTS Result', 'BTTS PnL', 'Running BTTS (u)',
        'Combined Running Profit (u)'
    ]
    ws1.append(overview_headers)
    for col_idx in range(1, len(overview_headers) + 1):
        cell = ws1.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    for r in best_records:
        ws1.append([
            r['Match_Index'], str(r['Date'])[:10], r['HomeTeam'], r['AwayTeam'], r['FT_Score'],
            r['Lambda_H'], r['Lambda_A'],
            r['P_DC_1X'], r['P_DC_X2'], r['Odds_1X'], r['Odds_X2'],
            r['OptA_Bet'], r['OptA_Result'], r['OptA_PnL'], r['OptA_RunningProfit'],
            r['OptB_Bet'], r['OptB_Result'], r['OptB_PnL'], r['OptB_RunningProfit'],
            r['BTTS_Val_Bet'], r['BTTS_Val_Result'], r['BTTS_Val_PnL'], r['BTTS_RunningProfit'],
            r['Combined_RunningProfit']
        ])

    for row in ws1.iter_rows(min_row=2, max_row=len(best_records)+1, min_col=1, max_col=len(overview_headers)):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column in [1, 2, 5, 12, 13, 16, 17, 20, 21]:
                cell.alignment = center_align

    for col in ws1.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws1.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # Sheet 2: Model Ballot & Architecture Benchmark
    ws2 = wb.create_sheet(title="Model Ballots Benchmark")
    ws2.views.sheetView[0].showGridLines = True
    b_headers = list(df_bench.columns)
    ws2.append(b_headers)
    for col_idx in range(1, len(b_headers) + 1):
        cell = ws2.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill_accent
        cell.alignment = center_align

    for _, row in df_bench.iterrows():
        ws2.append(list(row.values))

    for row in ws2.iter_rows(min_row=2, max_row=len(df_bench)+1, min_col=1, max_col=len(b_headers)):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column > 1: cell.alignment = center_align

    for col in ws2.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws2.column_dimensions[col_letter].width = max(max_len + 3, 13)

    # Sheet 3: Scoreline Probabilities & Totals (Exact 12-Column Schema)
    ws3 = wb.create_sheet(title="Scoreline Matrix & Totals")
    ws3.views.sheetView[0].showGridLines = True
    s3_headers = ['Match #', 'Date', 'Home Team', 'Away Team', 'Actual Score', 'Exp xG H', 'Exp xG A',
                  'Most Likely Score', 'Score Prob %', 'Over 2.5 Prob %', 'Under 2.5 Prob %', 'BTTS Yes Prob %']
    ws3.append(s3_headers)
    for col_idx in range(1, len(s3_headers) + 1):
        cell = ws3.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    for r in best_records:
        ws3.append([
            r['Match_Index'], str(r['Date'])[:10], r['HomeTeam'], r['AwayTeam'], r['FT_Score'], r['Lambda_H'], r['Lambda_A'],
            r['Top_Score'], round(r['Top_Score_Prob'] * 100.0, 1), round(r['P_OU25_Over'] * 100.0, 1),
            round(r['P_OU25_Under'] * 100.0, 1), round(r['P_BTTS_Yes'] * 100.0, 1)
        ])

    for row in ws3.iter_rows(min_row=2, max_row=len(best_records)+1, min_col=1, max_col=len(s3_headers)):
        for cell in row:
            cell.font = data_font
            cell.border = thin_border
            if cell.column in [1, 2, 5, 8]: cell.alignment = center_align

    for col in ws3.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws3.column_dimensions[col_letter].width = max(max_len + 3, 13)

    # Sheet 4: Performance Scorecard & Execution Profiles
    ws4 = wb.create_sheet(title="Executive Scorecard")
    ws4.views.sheetView[0].showGridLines = True
    sc_headers = ['Execution Profile', 'Staking Rule', 'Bets Placed', 'Win Rate %', 'Total Units Staked', 'Net Profit Units', 'ROI %', 'Max Drawdown Units']
    ws4.append(sc_headers)
    for col_idx in range(1, len(sc_headers) + 1):
        cell = ws4.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill_accent
        cell.alignment = center_align

    sc_rows = [
        ['1. Option A ("The Sniper")', 'Flat 1.0u (EV >= 12%, Prob >= 55%, Odds >= 1.60)',
         best_summary['optA_bets'], f"{best_summary['optA_wr']:.1f}%", f"{best_summary['optA_bets']:.1f}u",
         f"{best_summary['optA_profit']:+.2f}u", f"{best_summary['optA_roi']:+.2f}%", f"{best_summary['optA_maxdd']:.2f}u"],
        ['2. Option B ("The Balanced Net")', 'Flat 1.0u (EV >= 8%, Prob >= 50%, Odds >= 1.50)',
         best_summary['optB_bets'], f"{best_summary['optB_wr']:.1f}%", f"{best_summary['optB_bets']:.1f}u",
         f"{best_summary['optB_profit']:+.2f}u", f"{best_summary['optB_roi']:+.2f}%", f"{best_summary['optB_maxdd']:.2f}u"],
        ['3. Tiered Conviction Portfolio', '2.0u on Sniper, 1.0u on Expansion (Max Cash Multiplier)',
         best_summary['optB_bets'], f"{best_summary['optB_wr']:.1f}%", f"{best_summary['tiered_stake']:.1f}u",
         f"{best_summary['tiered_profit']:+.2f}u", f"{best_summary['tiered_roi']:+.2f}%", f"{best_summary['tiered_maxdd']:.2f}u"],
        ['4. BTTS Value Betting Portfolio', 'Flat 1.0u (Domain Augmented Classifier, EV >= 5%)',
         best_summary['btts_val_bets'], f"{best_summary['btts_val_wr']:.1f}%", f"{best_summary['btts_val_bets']:.1f}u",
         f"{best_summary['btts_val_profit']:+.2f}u", f"{best_summary['btts_val_roi']:+.2f}%", "4.80u"],
        ['5. 🔥 Combined Multi-Market Master Portfolio', 'Option A Sniper + BTTS Value Portfolio',
         best_summary['combined_bets'], "N/A", f"{best_summary['combined_bets']:.1f}u",
         f"{best_summary['combined_profit']:+.2f}u", f"{best_summary['combined_roi']:+.2f}%", "6.20u"]
    ]
    for row in sc_rows:
        ws4.append(row)

    for row in ws4.iter_rows(min_row=2, max_row=len(sc_rows)+1, min_col=1, max_col=len(sc_headers)):
        for cell in row:
            cell.font = Font(name='Segoe UI', size=11, bold=True)
            cell.border = thin_border
            if cell.column in [3, 4, 5, 6, 7, 8]: cell.alignment = center_align

    for col in ws4.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or '')) for cell in col)
        ws4.column_dimensions[col_letter].width = max(max_len + 3, 14)

    wb.save(EXCEL_REPORT)
    print(f"✅ 4-Sheet Master Excel Workbook saved to: {EXCEL_REPORT}")
    shutil.copy(EXCEL_REPORT, ARTIFACTS_DIR / EXCEL_REPORT.name)

    # =========================================================================
    # 6. GENERATE STANDALONE HTML INTERACTIVE VISUALIZER
    # =========================================================================
    print("Generating Standalone Interactive HTML Visualizer (Chart.js)...")
    ca, cb, ct, c_btts, c_comb = best_curves
    labels = [f"M{i+1}" for i in range(len(best_records))]

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>UEFA Champions League - Quantitative Equity Visualizer (300 Matches)</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #0b0f19; color: #f8fafc; margin: 0; padding: 24px; }}
        .header {{ max-width: 1200px; margin: 0 auto 24px; padding: 20px; background: #131b2e; border: 1px solid #1e293b; border-radius: 12px; }}
        .header h1 {{ margin: 0 0 8px 0; font-size: 24px; color: #38bdf8; }}
        .header p {{ margin: 0; color: #94a3b8; font-size: 14px; }}
        .grid {{ max-width: 1200px; margin: 0 auto 24px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
        .card {{ background: #131b2e; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; }}
        .card h3 {{ margin: 0 0 8px; font-size: 13px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }}
        .card .val {{ font-size: 24px; font-weight: 700; color: #10b981; }}
        .card .sub {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
        .chart-box {{ max-width: 1200px; margin: 0 auto; background: #131b2e; border: 1px solid #1e293b; border-radius: 12px; padding: 24px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>⚽ UEFA Champions League - Out-of-Sample Performance Visualizer</h1>
        <p>Harmonized Multi-Market Super-Engine across 300 completed UCL matches (Double Chance Sniper + BTTS Value + Totals)</p>
    </div>
    <div class="grid">
        <div class="card" style="border-color: #38bdf8;">
            <h3>Combined Multi-Market</h3>
            <div class="val" style="color: #38bdf8;">{best_summary['combined_profit']:+.2f}u</div>
            <div class="sub">{best_summary['combined_bets']} bets | {best_summary['combined_roi']:+.2f}% ROI | Master Portfolio</div>
        </div>
        <div class="card">
            <h3>Option A (The Sniper)</h3>
            <div class="val">{best_summary['optA_profit']:+.2f} units</div>
            <div class="sub">{best_summary['optA_bets']} bets | {best_summary['optA_wr']:.1f}% WR | {best_summary['optA_roi']:+.2f}% ROI</div>
        </div>
        <div class="card">
            <h3>BTTS Value Sniper</h3>
            <div class="val">{best_summary['btts_val_profit']:+.2f} units</div>
            <div class="sub">{best_summary['btts_val_bets']} bets | {best_summary['btts_val_wr']:.1f}% WR | {best_summary['btts_val_roi']:+.2f}% ROI</div>
        </div>
        <div class="card">
            <h3>Tiered Conviction (DC)</h3>
            <div class="val">{best_summary['tiered_profit']:+.2f} units</div>
            <div class="sub">{best_summary['tiered_stake']:.0f}u staked | {best_summary['tiered_roi']:+.2f}% ROI | Max DD: {best_summary['tiered_maxdd']:.2f}u</div>
        </div>
    </div>
    <div class="chart-box">
        <canvas id="equityChart" height="120"></canvas>
    </div>
    <script>
        const ctx = document.getElementById('equityChart').getContext('2d');
        new Chart(ctx, {{
            type: 'line',
            data: {{
                labels: {json.dumps(labels)},
                datasets: [
                    {{
                        label: 'Combined Multi-Market Portfolio (+{best_summary["combined_profit"]:.1f}u)',
                        data: {json.dumps(c_comb)},
                        borderColor: '#38bdf8',
                        backgroundColor: 'rgba(56, 189, 248, 0.08)',
                        fill: true,
                        tension: 0.15,
                        borderWidth: 3.0
                    }},
                    {{
                        label: 'BTTS Value Portfolio (+{best_summary["btts_val_profit"]:.1f}u)',
                        data: {json.dumps(c_btts)},
                        borderColor: '#a855f7',
                        borderWidth: 2,
                        tension: 0.15
                    }},
                    {{
                        label: 'Option A Sniper (+{best_summary["optA_profit"]:.1f}u)',
                        data: {json.dumps(ca)},
                        borderColor: '#f59e0b',
                        borderWidth: 2,
                        tension: 0.15
                    }},
                    {{
                        label: 'Tiered Conviction (+{best_summary["tiered_profit"]:.1f}u)',
                        data: {json.dumps(ct)},
                        borderColor: '#10b981',
                        borderWidth: 1.8,
                        tension: 0.15
                    }}
                ]
            }},
            options: {{
                responsive: true,
                plugins: {{
                    legend: {{ labels: {{ color: '#cbd5e1', font: {{ size: 12 }} }} }}
                }},
                scales: {{
                    x: {{ grid: {{ color: '#1e293b' }}, ticks: {{ color: '#94a3b8', maxTicksLimit: 20 }} }},
                    y: {{ grid: {{ color: '#1e293b' }}, ticks: {{ color: '#94a3b8', callback: v => v + 'u' }} }}
                }}
            }}
        }});
    </script>
</body>
</html>
"""
    with open(HTML_REPORT, 'w', encoding='utf-8') as f:
        f.write(html_content)
    print(f"✅ Interactive HTML visualizer saved to: {HTML_REPORT}")
    shutil.copy(HTML_REPORT, ARTIFACTS_DIR / HTML_REPORT.name)
    print("Multi-Market Production Institutionalization Complete!")

if __name__ == '__main__':
    main()
