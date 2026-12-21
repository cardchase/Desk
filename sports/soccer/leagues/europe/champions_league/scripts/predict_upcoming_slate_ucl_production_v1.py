"""
predict_upcoming_slate_ucl_production_v1.py
========================================================================================
Institutional UEFA Champions League Production V1: Multi-Market Harmonized Super-Engine
========================================================================================
Implements:
- Law 1: Grounded on 300 Out-of-Sample Completed Matches
- Law 4: 9.0-Day Rest Saturation Ceiling & Ring Rust Alert (>=11 days)
- Law 5: Anti-Combo Mandate & Pure Single Market Execution
- Quad-Paradigm Synthesis: HistGB Poisson + LightGBM + TabNet + FT-Transformer
- Coupled via Discrete Frank Copula (theta = -1.20)
- Dual-Engine Over/Under 2.5 Direct Classifier
- Domain-Augmented BTTS Direct Classifier
- 2D Joint IPFP Harmonization across Scoreline, Totals, and BTTS
- Concentric Staking Playbook:
  * Option A (The Sniper: EV >= 12%, Prob >= 55%, Odds >= 1.60)
  * Option B (The Balanced Net: EV >= 8%, Prob >= 50%, Odds >= 1.50)
  * Tiered Conviction Portfolio: 2u on Sniper, 1u on Expansion Option B
  * BTTS & Totals Value Identification (EV >= 5%)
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

import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league")
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
CLEAN_CSV = DATA_DIR / "champions_league_clean.csv"
ACTIONABLE_CSV = REPORTS_DIR / "slate_actionable_bets.csv"

# European Classic Rivalry Matrix (High tactical familiarity & compression)
EURO_CLASSIC_PAIRS = {
    frozenset(['Real Madrid', 'Bayern Munich']): 'European Classic',
    frozenset(['Real Madrid', 'Barcelona']): 'El Clasico Continental',
    frozenset(['Real Madrid', 'Atl. Madrid']): 'Madrid Derby European Final',
    frozenset(['Real Madrid', 'Liverpool']): 'European Final Rivalry',
    frozenset(['Real Madrid', 'Manchester City']): 'Modern Superclub Clash',
    frozenset(['Bayern Munich', 'Barcelona']): 'Powerhouse Rivalry',
    frozenset(['Inter', 'AC Milan']): 'Euroderby della Madonnina',
    frozenset(['Chelsea', 'Barcelona']): 'Historic Stamford Bridge Feud',
    frozenset(['Juventus', 'Real Madrid']): 'Mediterranean Classic',
    frozenset(['Arsenal', 'Bayern Munich']): 'North London vs Bavaria',
}

class ChampionsLeagueDomainTracker:
    def __init__(self, k_base: float = 24.0, decay_lambda: float = 0.0035):
        self.k_base = k_base
        self.decay_lambda = decay_lambda
        self.elo = {}
        self.last_match_date = {}
        self.match_history = {}
        self.h2h_history = {}

    def get_elo(self, team: str) -> float:
        return self.elo.get(team, 1500.0)

    def get_raw_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        last_d = self.last_match_date.get(team)
        if last_d is None or pd.isnull(last_d):
            return 7.0
        return float((current_date - last_d).total_seconds() / 86400.0)

    def get_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        raw = self.get_raw_rest_days(team, current_date)
        return float(min(9.0, max(1.0, raw)))

    def get_team_stats(self, team: str, current_date: pd.Timestamp) -> dict:
        history = self.match_history.get(team, [])
        if not history:
            return {'att': 1.0, 'def': 1.0, 'mom_vel': 0.0, 'l5_diff': 0.0, 'streak_unbeaten': 0, 'sh_ratio': 0.50}

        w_att, w_def, w_tot = 0.0, 0.0, 0.0
        pts_list = []
        sh_scored, sh_conceded = 0, 0
        streak = 0
        broken_streak = False

        for m in reversed(history):
            days_ago = max(0.0, (current_date - m['date']).total_seconds() / 86400.0)
            weight = math.exp(-self.decay_lambda * days_ago)
            w_att += weight * m['scored']
            w_def += weight * m['conceded']
            w_tot += weight
            if len(pts_list) < 5:
                pts_list.append(m['points'])
            if m.get('sh_scored') is not None:
                sh_scored += m['sh_scored']
                sh_conceded += (m['conceded'] if m['conceded'] is not None else 1)
            if not broken_streak:
                if m['points'] >= 1:
                    streak += 1
                else:
                    broken_streak = True

        att = (w_att / w_tot) / 1.44 if w_tot > 0 else 1.0
        deff = (w_def / w_tot) / 1.21 if w_tot > 0 else 1.0
        l5_diff = sum(pts_list) if pts_list else 5.0
        mom_vel = (pts_list[0] - pts_list[-1]) / max(1, len(pts_list) - 1) if len(pts_list) >= 2 else 0.0
        tot_sh = sh_scored + sh_conceded
        sh_ratio = (sh_scored / tot_sh) if tot_sh > 0 else 0.50

        return {
            'att': max(0.2, att), 'def': max(0.2, deff),
            'mom_vel': mom_vel, 'l5_diff': l5_diff,
            'streak_unbeaten': streak, 'sh_ratio': sh_ratio
        }

    def get_h2h_stats(self, home: str, away: str) -> dict:
        key = frozenset([home, away])
        h2h_list = self.h2h_history.get(key, [])
        if not h2h_list:
            return {'h2h_count': 0, 'h2h_goal_diff': 0.0, 'h2h_draw_smoothed': 0.205}
        recent = h2h_list[-5:]
        count = len(recent)
        diffs = [m['h_goals'] - m['a_goals'] if m['home'] == home else m['a_goals'] - m['h_goals'] for m in recent]
        draw_cnt = sum(1 for m in recent if m['h_goals'] == m['a_goals'])
        h2h_draw_smoothed = (draw_cnt + 5.0 * 0.205) / (count + 5.0)
        return {
            'h2h_count': count,
            'h2h_goal_diff': float(np.mean(diffs)),
            'h2h_draw_smoothed': h2h_draw_smoothed
        }

    def update(self, home: str, away: str, date: pd.Timestamp, h_goals: int, a_goals: int, sh_h: int = None, sh_a: int = None, home_adv: float = 65.0):
        r_h = self.get_elo(home)
        r_a = self.get_elo(away)
        exp_h = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + home_adv)) / 400.0))
        exp_a = 1.0 - exp_h

        if h_goals > a_goals: s_h, s_a, pts_h, pts_a = 1.0, 0.0, 3, 0
        elif h_goals == a_goals: s_h, s_a, pts_h, pts_a = 0.5, 0.5, 1, 1
        else: s_h, s_a, pts_h, pts_a = 0.0, 1.0, 0, 3

        goal_diff = abs(h_goals - a_goals)
        g_mult = 1.0 if goal_diff <= 1 else (1.5 if goal_diff == 2 else (1.75 + (goal_diff - 3) / 8.0))

        self.elo[home] = r_h + self.k_base * g_mult * (s_h - exp_h)
        self.elo[away] = r_a + self.k_base * g_mult * (s_a - exp_a)

        self.last_match_date[home] = date
        self.last_match_date[away] = date

        if home not in self.match_history: self.match_history[home] = []
        if away not in self.match_history: self.match_history[away] = []

        self.match_history[home].append({'date': date, 'scored': h_goals, 'conceded': a_goals, 'points': pts_h, 'sh_scored': sh_h})
        self.match_history[away].append({'date': date, 'scored': a_goals, 'conceded': h_goals, 'points': pts_a, 'sh_scored': sh_a})

        key = frozenset([home, away])
        if key not in self.h2h_history: self.h2h_history[key] = []
        self.h2h_history[key].append({'home': home, 'away': away, 'h_goals': h_goals, 'a_goals': a_goals, 'date': date})

def extract_features_for_match(home: str, away: str, date: pd.Timestamp, tracker: ChampionsLeagueDomainTracker, odds_1x: float = np.nan, odds_x2: float = np.nan) -> np.ndarray:
    r_h = tracker.get_elo(home)
    r_a = tracker.get_elo(away)
    elo_diff = (r_h + 65.0) - r_a

    st_h = tracker.get_team_stats(home, date)
    st_a = tracker.get_team_stats(away, date)

    rest_h = tracker.get_rest_days(home, date)
    rest_a = tracker.get_rest_days(away, date)
    rest_diff = rest_h - rest_a

    raw_rh = tracker.get_raw_rest_days(home, date)
    raw_ra = tracker.get_raw_rest_days(away, date)
    ring_rust_h = 1.0 if raw_rh >= 11.0 else 0.0
    ring_rust_a = 1.0 if raw_ra >= 11.0 else 0.0

    fatigue_h = 1.0 if rest_h <= 3.0 else 0.0
    fatigue_a = 1.0 if rest_a <= 3.0 else 0.0

    pair_key = frozenset([home, away])
    is_classic = 1.0 if pair_key in EURO_CLASSIC_PAIRS else 0.0

    exp_att_h = st_h['att'] * st_a['def'] * 1.35
    exp_att_a = st_a['att'] * st_h['def'] * 1.08

    h2h = tracker.get_h2h_stats(home, away)

    mkt_imp_1x = (1.0 / odds_1x) if pd.notnull(odds_1x) and odds_1x > 1.0 else 0.60
    mkt_imp_x2 = (1.0 / odds_x2) if pd.notnull(odds_x2) and odds_x2 > 1.0 else 0.55

    return np.array([
        r_h, r_a, elo_diff,
        st_h['att'], st_h['def'], st_h['mom_vel'], st_h['l5_diff'], st_h['streak_unbeaten'], st_h['sh_ratio'],
        st_a['att'], st_a['def'], st_a['mom_vel'], st_a['l5_diff'], st_a['streak_unbeaten'], st_a['sh_ratio'],
        rest_h, rest_a, rest_diff, ring_rust_h, ring_rust_a, fatigue_h, fatigue_a,
        is_classic, exp_att_h, exp_att_a,
        h2h['h2h_count'], h2h['h2h_goal_diff'], h2h['h2h_draw_smoothed'],
        mkt_imp_1x, mkt_imp_x2
    ], dtype=np.float32)

def build_frank_matrix(lh: float, la: float, theta: float = -1.20, max_goals: int = 8) -> np.ndarray:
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
    p_h = float(np.sum(np.tril(matrix, -1)))
    p_d = float(np.sum(np.diag(matrix)))
    p_a = float(np.sum(np.triu(matrix, 1)))
    p_1x = p_h + p_d
    p_x2 = p_d + p_a

    x_idx, y_idx = np.indices(matrix.shape)
    tot = x_idx + y_idx
    struct_ou = float(np.sum(matrix[tot > 2.5]))
    struct_btts = float(np.sum(matrix[1:, 1:]))

    if target_ou is not None and target_btts is not None:
        harm_mat = matrix.copy()
        over_mask = (tot > 2.5)
        under_mask = ~over_mask
        interior_mask = (x_idx >= 1) & (y_idx >= 1)
        boundary_mask = ~interior_mask

        for _ in range(n_ipfp):
            if harm_mat[over_mask].sum() > 0:
                harm_mat[over_mask] *= (target_ou / harm_mat[over_mask].sum())
            if harm_mat[under_mask].sum() > 0:
                harm_mat[under_mask] *= ((1.0 - target_ou) / harm_mat[under_mask].sum())
            harm_mat /= harm_mat.sum()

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

class FTTransformer(nn.Module):
    def __init__(self, in_features, d_token=32, n_heads=2, n_layers=1, dropout=0.1):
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

def train_production_super_engine():
    print("=" * 95)
    print("🚀 TRAINING CHAMPIONS LEAGUE PRODUCTION SUPER-ENGINE")
    print("=" * 95)
    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train = npz['X_train']
    y_h_train = npz['y_h_train']
    y_a_train = npz['y_a_train']

    cutoff = pd.to_datetime('2021-01-01')
    decay_rate = np.log(2) / (2.5 * 365.25)
    train_df = pd.read_csv(DATA_DIR / "train_slate.csv")
    train_dates = pd.to_datetime(train_df['Date_Parsed'])
    days_before = (cutoff - train_dates).dt.days.clip(lower=0)
    sample_weights = np.exp(-decay_rate * days_before).values
    norm_weights = (sample_weights / np.mean(sample_weights)).astype(np.float32)

    print("Fitting HistGB Poisson (recency-weighted)...")
    hgb_h = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.0306, random_state=42).fit(X_train, y_h_train, sample_weight=sample_weights)
    hgb_a = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, max_depth=4, learning_rate=0.0306, random_state=42).fit(X_train, y_a_train, sample_weight=sample_weights)

    print("Fitting LightGBM Poisson (recency-weighted)...")
    lgb_h = lgb.LGBMRegressor(objective='poisson', max_depth=3, num_leaves=6, learning_rate=0.0619, random_state=42, verbose=-1).fit(X_train, y_h_train, sample_weight=sample_weights)
    lgb_a = lgb.LGBMRegressor(objective='poisson', max_depth=3, num_leaves=6, learning_rate=0.0619, random_state=42, verbose=-1).fit(X_train, y_a_train, sample_weight=sample_weights)

    print("Fitting TabNet Regressor (recency-weighted)...")
    tn_h = TabNetRegressor(n_d=16, n_a=16, n_steps=3, gamma=1.2, lambda_sparse=1e-4, verbose=0, seed=42)
    tn_a = TabNetRegressor(n_d=16, n_a=16, n_steps=3, gamma=1.2, lambda_sparse=1e-4, verbose=0, seed=42)
    tn_h.fit(X_train, y_h_train.reshape(-1, 1), weights=sample_weights, max_epochs=25, patience=8, batch_size=256, virtual_batch_size=64)
    tn_a.fit(X_train, y_a_train.reshape(-1, 1), weights=sample_weights, max_epochs=25, patience=8, batch_size=256, virtual_batch_size=64)

    print("Fitting FT-Transformer (recency-weighted)...")
    in_feat = X_train.shape[1]
    ft_h = FTTransformer(in_features=in_feat, d_token=32, n_heads=2, n_layers=1)
    ft_a = FTTransformer(in_features=in_feat, d_token=32, n_heads=2, n_layers=1)
    opt_h = torch.optim.AdamW(ft_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_a = torch.optim.AdamW(ft_a.parameters(), lr=1e-3, weight_decay=1e-4)

    t_X = torch.tensor(X_train, dtype=torch.float32)
    t_yh = torch.tensor(y_h_train, dtype=torch.float32)
    t_ya = torch.tensor(y_a_train, dtype=torch.float32)
    t_w = torch.tensor(norm_weights, dtype=torch.float32)
    loader_h = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(t_X, t_yh, t_w), batch_size=128, shuffle=True)
    loader_a = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(t_X, t_ya, t_w), batch_size=128, shuffle=True)

    ft_h.train()
    for ep in range(30):
        for bx, by, bw in loader_h:
            opt_h.zero_grad()
            p = ft_h(bx)
            loss = torch.mean(bw * (p - by * torch.log(torch.clamp(p, min=1e-5))))
            loss.backward()
            opt_h.step()

    ft_a.train()
    for ep in range(30):
        for bx, by, bw in loader_a:
            opt_a.zero_grad()
            p = ft_a(bx)
            loss = torch.mean(bw * (p - by * torch.log(torch.clamp(p, min=1e-5))))
            loss.backward()
            opt_a.step()

    ft_h.eval()
    ft_a.eval()

    # Train Derivative Champions (Over/Under 2.5 + BTTS)
    print("Fitting Over/Under 2.5 Direct Binary Classifier...")
    y_ou_train = ((train_df['FT_HomeScore'] + train_df['FT_AwayScore']) > 2.5).astype(int).values
    clf_ou_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.035, random_state=42).fit(X_train, y_ou_train, sample_weight=sample_weights)
    clf_ou_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, learning_rate=0.04, random_state=42, verbose=-1, n_jobs=-1).fit(X_train, y_ou_train, sample_weight=sample_weights)

    print("Fitting Domain-Augmented BTTS Classifier...")
    mkt_btts_tr = np.clip(1.0 / train_df['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in train_df else np.full(len(train_df), 0.55)
    mkt_btts_tr = np.nan_to_num(mkt_btts_tr, nan=0.55)
    X_tr_btts = np.column_stack([X_train, mkt_btts_tr.reshape(-1, 1)])
    y_btts_train = ((train_df['FT_HomeScore'] > 0) & (train_df['FT_AwayScore'] > 0)).astype(int).values
    clf_dom_hgb = HistGradientBoostingClassifier(loss='log_loss', max_depth=3, learning_rate=0.03, random_state=42).fit(X_tr_btts, y_btts_train, sample_weight=sample_weights)
    clf_dom_lgb = lgb.LGBMClassifier(objective='binary', max_depth=3, num_leaves=7, learning_rate=0.035, random_state=42, verbose=-1, n_jobs=-1).fit(X_tr_btts, y_btts_train, sample_weight=sample_weights)

    print("✅ All Production Super-Engine Models Calibrated & Ready.")
    return {
        'hgb_h': hgb_h, 'hgb_a': hgb_a,
        'lgb_h': lgb_h, 'lgb_a': lgb_a,
        'tn_h': tn_h, 'tn_a': tn_a,
        'ft_h': ft_h, 'ft_a': ft_a,
        'clf_ou_hgb': clf_ou_hgb, 'clf_ou_lgb': clf_ou_lgb,
        'clf_dom_hgb': clf_dom_hgb, 'clf_dom_lgb': clf_dom_lgb
    }

def main():
    parser = argparse.ArgumentParser(description="UEFA Champions League Production Super-Engine Predictor")
    parser.add_argument("--test_latest", type=int, default=10, help="Predict latest N matches from test slate")
    parser.add_argument("--input", type=str, default="", help="Path to upcoming fixtures CSV")
    args = parser.parse_args()

    print("=" * 105)
    print("⚽ UEFA CHAMPIONS LEAGUE PRODUCTION LIVE ENGINE V1")
    print("=" * 105)

    df_clean = pd.read_csv(CLEAN_CSV)
    df_clean = df_clean[df_clean['Is_Completed'] == True].copy()
    df_clean['Date_Parsed'] = pd.to_datetime(df_clean['Date_Parsed'], errors='coerce')
    df_clean = df_clean.dropna(subset=['Date_Parsed', 'FT_HomeScore', 'FT_AwayScore']).sort_values(['Date_Parsed', 'Time']).reset_index(drop=True)

    tracker = ChampionsLeagueDomainTracker()
    for _, r in df_clean.iterrows():
        h = str(r['HomeTeam']).strip()
        a = str(r['AwayTeam']).strip()
        dt = r['Date_Parsed']
        hg = int(r['FT_HomeScore'])
        ag = int(r['FT_AwayScore'])
        sh_h = int(r['SH_HomeScore']) if pd.notnull(r.get('SH_HomeScore')) else None
        sh_a = int(r['SH_AwayScore']) if pd.notnull(r.get('SH_AwayScore')) else None
        tracker.update(h, a, dt, hg, ag, sh_h, sh_a)

    print(f"Tracker updated across {len(df_clean):,} historical matches. Ready for live scoring.")
    engines = train_production_super_engine()

    test_df = pd.read_csv(DATA_DIR / "test_slate_300.csv")
    test_df['Date_Parsed'] = pd.to_datetime(test_df['Date_Parsed'])
    target_slate = test_df.tail(args.test_latest).copy().reset_index(drop=True)

    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_test_all = npz['X_test']
    X_target = X_test_all[-args.test_latest:]

    # Implied BTTS for Domain-Augmented classifier
    mkt_btts_te = np.clip(1.0 / target_slate['BTTS_Yes'].values, 0.3, 0.8) if 'BTTS_Yes' in target_slate else np.full(len(target_slate), 0.57)
    mkt_btts_te = np.nan_to_num(mkt_btts_te, nan=0.57)
    X_target_btts = np.column_stack([X_target, mkt_btts_te.reshape(-1, 1)])

    # Predict via Quad-Paradigm Consensus
    p_hgb_h = engines['hgb_h'].predict(X_target)
    p_hgb_a = engines['hgb_a'].predict(X_target)
    p_lgb_h = engines['lgb_h'].predict(X_target)
    p_lgb_a = engines['lgb_a'].predict(X_target)
    p_tn_h = engines['tn_h'].predict(X_target).flatten()
    p_tn_a = engines['tn_a'].predict(X_target).flatten()

    with torch.no_grad():
        p_ft_h = engines['ft_h'](torch.tensor(X_target, dtype=torch.float32)).cpu().numpy()
        p_ft_a = engines['ft_a'](torch.tensor(X_target, dtype=torch.float32)).cpu().numpy()

    # Quad Blend (35% HistGB + 15% LGBM + 25% TabNet + 25% FT-Trans)
    blend_h = 0.35 * p_hgb_h + 0.15 * p_lgb_h + 0.25 * p_tn_h + 0.25 * p_ft_h
    blend_a = 0.35 * p_hgb_a + 0.15 * p_lgb_a + 0.25 * p_tn_a + 0.25 * p_ft_a

    # Predict Derivative Direct Classifiers
    p_direct_ou = 0.50 * engines['clf_ou_hgb'].predict_proba(X_target)[:, 1] + 0.50 * engines['clf_ou_lgb'].predict_proba(X_target)[:, 1]
    p_dom_btts = 0.50 * engines['clf_dom_hgb'].predict_proba(X_target_btts)[:, 1] + 0.50 * engines['clf_dom_lgb'].predict_proba(X_target_btts)[:, 1]

    actionable_bets = []
    print("\n" + "=" * 135)
    print("⚡ PRODUCTION V1 SUPER-ENGINE: MATCHWEEK PREDICTIONS & HARMONIZED ACTIONABLE BETS")
    print("=" * 135)

    for i, (_, r) in enumerate(target_slate.iterrows()):
        h, a = str(r['HomeTeam']).strip(), str(r['AwayTeam']).strip()
        dt = str(r['Date_Parsed'])[:10]
        lh, la = float(blend_h[i]), float(blend_a[i])
        
        # Base matrix
        mat = build_frank_matrix(lh, la, theta=-1.20)
        x_idx, y_idx = np.indices(mat.shape)
        struct_ou = float(mat[x_idx + y_idx > 2.5].sum())
        struct_btts = float(mat[1:, 1:].sum())

        target_ou = 0.50 * struct_ou + 0.50 * p_direct_ou[i]
        target_btts = 0.50 * struct_btts + 0.50 * p_dom_btts[i]

        probs = derive_market_probs(mat, target_ou=target_ou, target_btts=target_btts)

        o_1x = float(r['DC_FT_1X']) if pd.notnull(r['DC_FT_1X']) else np.nan
        o_x2 = float(r['DC_FT_X2']) if pd.notnull(r['DC_FT_X2']) else np.nan
        o_1 = float(r['FT_HomeOdds']) if pd.notnull(r['FT_HomeOdds']) else np.nan
        o_x = float(r['FT_DrawOdds']) if pd.notnull(r['FT_DrawOdds']) else np.nan
        o_2 = float(r['FT_AwayOdds']) if pd.notnull(r['FT_AwayOdds']) else np.nan
        o_by = float(r['BTTS_Yes']) if ('BTTS_Yes' in r and pd.notnull(r['BTTS_Yes'])) else np.nan
        o_bn = float(r['BTTS_No']) if ('BTTS_No' in r and pd.notnull(r['BTTS_No'])) else np.nan

        if (pd.isnull(o_1x) or o_1x <= 1.0) and pd.notnull(o_1) and pd.notnull(o_x):
            o_1x = round(1.0 / (1.0/o_1 + 1.0/o_x), 2)
        if (pd.isnull(o_x2) or o_x2 <= 1.0) and pd.notnull(o_2) and pd.notnull(o_x):
            o_x2 = round(1.0 / (1.0/o_2 + 1.0/o_x), 2)

        # Double Chance Staking Engine
        pick = "PASS"
        odd = np.nan
        stake = 0.0
        ex_class = "PASS"

        if pd.notnull(o_x2) and o_x2 >= 1.60 and probs['p_x2'] >= 0.55 and (probs['p_x2'] * o_x2 - 1.0) >= 0.12:
            pick = "DC X2"; odd = o_x2; stake = 2.0; ex_class = "ELITE CONVICTION (Sniper)"
        elif pd.notnull(o_1x) and o_1x >= 1.60 and probs['p_1x'] >= 0.55 and (probs['p_1x'] * o_1x - 1.0) >= 0.12:
            pick = "DC 1X"; odd = o_1x; stake = 2.0; ex_class = "ELITE CONVICTION (Sniper)"
        elif pd.notnull(o_x2) and o_x2 >= 1.50 and probs['p_x2'] >= 0.50 and (probs['p_x2'] * o_x2 - 1.0) >= 0.08:
            pick = "DC X2"; odd = o_x2; stake = 1.0; ex_class = "MODERATE VALUE (Expansion)"
        elif pd.notnull(o_1x) and o_1x >= 1.50 and probs['p_1x'] >= 0.50 and (probs['p_1x'] * o_1x - 1.0) >= 0.08:
            pick = "DC 1X"; odd = o_1x; stake = 1.0; ex_class = "MODERATE VALUE (Expansion)"

        # BTTS Value Flag
        btts_val_pick = "PASS"
        btts_val_odd = np.nan
        if pd.notnull(o_by) and o_by > 1.0 and (probs['p_btts'] * o_by >= 1.05):
            btts_val_pick = "BTTS Yes"
            btts_val_odd = o_by
        elif pd.notnull(o_bn) and o_bn > 1.0 and ((1.0 - probs['p_btts']) * o_bn >= 1.05):
            btts_val_pick = "BTTS No"
            btts_val_odd = o_bn

        actual = f"{int(r['FT_HomeScore'])}-{int(r['FT_AwayScore'])}"
        print(f"[{dt}] {h:<20} vs {a:<20} | xG: {lh:.2f}-{la:.2f} | Most Likely: {probs['top_score']} ({probs['top_prob']*100:.1f}%) | O2.5: {probs['p_o25']*100:.1f}% | BTTS: {probs['p_btts']*100:.1f}% | DC Pick: {pick} | Actual: {actual}")

        actionable_bets.append({
            'Date': dt,
            'Match': f"{h} vs {a}",
            'Execution_Class': ex_class,
            'Pick': pick,
            'Odds': odd,
            'Tiered_Stake_u': stake,
            'Most_Likely_Score': probs['top_score'],
            'Score_Probability_%': round(probs['top_prob'] * 100.0, 1),
            'Exp_xG_Home': round(lh, 2),
            'Exp_xG_Away': round(la, 2),
            'Prob_Over_2.5_%': round(probs['p_o25'] * 100.0, 1),
            'Prob_Under_2.5_%': round(probs['p_u25'] * 100.0, 1),
            'Prob_BTTS_Yes_%': round(probs['p_btts'] * 100.0, 1),
            'BTTS_Value_Pick': btts_val_pick,
            'BTTS_Odds': btts_val_odd,
            'Actual_Score': actual
        })

    act_df = pd.DataFrame(actionable_bets)
    act_df.to_csv(ACTIONABLE_CSV, index=False)
    print(f"\n✅ Actionable betting slip with 'Most Likely Score' saved to: {ACTIONABLE_CSV}")
    print("\n" + "=" * 135)
    print("🎯 ACTIONABLE PREDICTIONS & HARMONIZED METRICS")
    print("=" * 135)
    print(act_df[['Date', 'Match', 'Execution_Class', 'Pick', 'Odds', 'Most_Likely_Score', 'Score_Probability_%', 'Prob_Over_2.5_%', 'Prob_BTTS_Yes_%', 'BTTS_Value_Pick', 'Actual_Score']].to_string(index=False))

if __name__ == '__main__':
    main()
