"""
ucl_phase4_deep_learning_tournament.py
========================================================================================
UEFA Champions League Grand Tournament: Phase 4 Tabular Deep Learning & Attention Sweeps
========================================================================================
Evaluates 38 modern tabular deep learning & attention formulations:
1. Google Cloud AI TabNet Regressor (12 configs: sparse attentive masking, n_d, n_steps)
2. Feature Tokenizer Transformer - FT-Transformer (8 configs: token dim, heads, layers)
3. Deep Tabular ResNet (12 configs: skip connections, batch norm, Poisson NLL vs Huber)
4. Deep Tabular MLP Baseline (6 configs: multi-layer perceptron with dropout)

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

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from pytorch_tabnet.tab_model import TabNetRegressor

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = Path(r"d:\Project\Desk\sports\soccer\leagues\europe\champions_league")
DATA_DIR = BASE_DIR / "data"
RESEARCH_DIR = BASE_DIR / "research"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_NPZ = DATA_DIR / "domain_features_cache.npz"
TEST_CSV = DATA_DIR / "test_slate_300.csv"
RESULTS_CSV = RESEARCH_DIR / "phase4_deep_learning_study_results.csv"
CHAMPIONS_CSV = RESEARCH_DIR / "phase4_top_champions_summary.csv"
REPORT_MD = RESEARCH_DIR / "phase_4_tabular_deep_learning_report.md"

# =========================================================================
# SCORE MATRIX BUILDER & MARKET PROBS
# =========================================================================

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

# =========================================================================
# NEURAL NETWORK ARCHITECTURES
# =========================================================================

class TabularResNetBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )
    def forward(self, x):
        return x + self.block(x)

class TabularResNet(nn.Module):
    def __init__(self, in_features, hidden_dim=128, n_blocks=3, dropout=0.2):
        super().__init__()
        self.input_layer = nn.Linear(in_features, hidden_dim)
        self.blocks = nn.ModuleList([TabularResNetBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus() # Guarantees lambda > 0
        )
    def forward(self, x):
        h = self.input_layer(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h).squeeze(-1)

class FTTransformer(nn.Module):
    def __init__(self, in_features, d_token=32, n_heads=4, n_layers=2, dropout=0.1):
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

class TabularMLP(nn.Module):
    def __init__(self, in_features, hidden_dim=128, n_layers=2, dropout=0.2):
        super().__init__()
        layers = []
        curr_dim = in_features
        for _ in range(n_layers):
            layers.extend([
                nn.Linear(curr_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            curr_dim = hidden_dim
        layers.extend([nn.Linear(curr_dim, 1), nn.Softplus()])
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(-1)

def train_pytorch_model(model_cls, kwargs, X_tr, y_tr, X_te, epochs=40, batch_size=128, lr=1e-3, loss_type='poisson'):
    device = torch.device('cpu')
    model = model_cls(**kwargs).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    t_X_tr = torch.tensor(X_tr, dtype=torch.float32)
    t_y_tr = torch.tensor(y_tr, dtype=torch.float32)
    loader = DataLoader(TensorDataset(t_X_tr, t_y_tr), batch_size=batch_size, shuffle=True)

    def loss_fn(y_pred, y_true):
        if loss_type == 'poisson':
            return torch.mean(y_pred - y_true * torch.log(torch.clamp(y_pred, min=1e-5)))
        elif loss_type == 'huber':
            return nn.SmoothL1Loss()(y_pred, y_true)
        else:
            return nn.MSELoss()(y_pred, y_true)

    model.train()
    for ep in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = loss_fn(preds, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        test_preds = model(torch.tensor(X_te, dtype=torch.float32)).cpu().numpy()
    return test_preds

def main():
    print("=" * 100)
    print("🧠 UEFA CHAMPIONS LEAGUE GRAND TOURNAMENT: PHASE 4 TABULAR DEEP LEARNING (38 FORMULATIONS)")
    print("=" * 100)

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

    npz = np.load(CACHE_NPZ, allow_pickle=True)
    X_train, X_test = npz['X_train'], npz['X_test']
    y_h_train, y_a_train = npz['y_h_train'], npz['y_a_train']
    n_features = X_train.shape[1]

    results_all = []

    # =========================================================================
    # PART 1: TABNET REGRESSOR (12 CONFIGURATIONS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 1: TABNET ATTENTIVE MASKING REGRESSOR (12 Runs)")
    print("-" * 85)

    tabnet_configs = [
        {'n_d': 8, 'n_a': 8, 'n_steps': 3, 'gamma': 1.2, 'lambda_sparse': 1e-4},
        {'n_d': 8, 'n_a': 8, 'n_steps': 4, 'gamma': 1.5, 'lambda_sparse': 1e-3},
        {'n_d': 16, 'n_a': 16, 'n_steps': 3, 'gamma': 1.2, 'lambda_sparse': 1e-4},
        {'n_d': 16, 'n_a': 16, 'n_steps': 3, 'gamma': 1.5, 'lambda_sparse': 1e-3},
        {'n_d': 16, 'n_a': 16, 'n_steps': 5, 'gamma': 1.2, 'lambda_sparse': 1e-3},
        {'n_d': 24, 'n_a': 24, 'n_steps': 3, 'gamma': 1.2, 'lambda_sparse': 1e-4},
        {'n_d': 24, 'n_a': 24, 'n_steps': 3, 'gamma': 1.3, 'lambda_sparse': 1e-3},
        {'n_d': 24, 'n_a': 24, 'n_steps': 4, 'gamma': 1.5, 'lambda_sparse': 1e-3},
        {'n_d': 32, 'n_a': 32, 'n_steps': 3, 'gamma': 1.2, 'lambda_sparse': 1e-4},
        {'n_d': 32, 'n_a': 32, 'n_steps': 4, 'gamma': 1.3, 'lambda_sparse': 1e-3},
        {'n_d': 32, 'n_a': 32, 'n_steps': 5, 'gamma': 1.5, 'lambda_sparse': 1e-3},
        {'n_d': 32, 'n_a': 32, 'n_steps': 3, 'gamma': 1.5, 'lambda_sparse': 1e-2},
    ]

    for idx, cfg in enumerate(tabnet_configs):
        t0 = time.time()
        tn_h = TabNetRegressor(n_d=cfg['n_d'], n_a=cfg['n_a'], n_steps=cfg['n_steps'], gamma=cfg['gamma'],
                               lambda_sparse=cfg['lambda_sparse'], verbose=0, seed=42)
        tn_a = TabNetRegressor(n_d=cfg['n_d'], n_a=cfg['n_a'], n_steps=cfg['n_steps'], gamma=cfg['gamma'],
                               lambda_sparse=cfg['lambda_sparse'], verbose=0, seed=42)

        tn_h.fit(X_train, y_h_train.reshape(-1, 1), max_epochs=35, patience=10, batch_size=256, virtual_batch_size=64)
        tn_a.fit(X_train, y_a_train.reshape(-1, 1), max_epochs=35, patience=10, batch_size=256, virtual_batch_size=64)

        pred_h = np.clip(tn_h.predict(X_test).flatten(), 0.2, 5.0)
        pred_a = np.clip(tn_a.predict(X_test).flatten(), 0.2, 5.0)
        matrices = [build_score_matrix(pred_h[i], pred_a[i]) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)

        train_time = round(time.time() - t0, 1)
        name = f"TabNet_d{cfg['n_d']}_s{cfg['n_steps']}_g{cfg['gamma']}"
        print(f"  [TabNet {idx+1:2d}/12] {name:22s} ({train_time}s) | OptA: {stats['optA_bets']:2d}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']:2d}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")

        results_all.append({
            'Section': '1. TabNet Regressor',
            'Model': name,
            'Architecture': 'TabNet',
            'Hidden_Dim': cfg['n_d'],
            'Layers_Blocks': cfg['n_steps'],
            'Loss_Function': 'MSE_Sparsemax',
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
        })

    print("✓ Completed TabNet 12 Runs!")

    # =========================================================================
    # PART 2: FT-TRANSFORMER (8 CONFIGURATIONS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 2: FEATURE TOKENIZER TRANSFORMER - FT-TRANSFORMER (8 Runs)")
    print("-" * 85)

    ft_configs = [
        {'d_token': 16, 'n_heads': 2, 'n_layers': 1, 'dropout': 0.1},
        {'d_token': 16, 'n_heads': 2, 'n_layers': 2, 'dropout': 0.1},
        {'d_token': 32, 'n_heads': 2, 'n_layers': 1, 'dropout': 0.1},
        {'d_token': 32, 'n_heads': 4, 'n_layers': 1, 'dropout': 0.15},
        {'d_token': 32, 'n_heads': 4, 'n_layers': 2, 'dropout': 0.2},
        {'d_token': 48, 'n_heads': 4, 'n_layers': 1, 'dropout': 0.1},
        {'d_token': 48, 'n_heads': 4, 'n_layers': 2, 'dropout': 0.2},
        {'d_token': 64, 'n_heads': 4, 'n_layers': 1, 'dropout': 0.15},
    ]

    for idx, cfg in enumerate(ft_configs):
        t0 = time.time()
        kwargs = {'in_features': n_features, 'd_token': cfg['d_token'], 'n_heads': cfg['n_heads'],
                  'n_layers': cfg['n_layers'], 'dropout': cfg['dropout']}
        pred_h = np.clip(train_pytorch_model(FTTransformer, kwargs, X_train, y_h_train, X_test, epochs=35), 0.2, 5.0)
        pred_a = np.clip(train_pytorch_model(FTTransformer, kwargs, X_train, y_a_train, X_test, epochs=35), 0.2, 5.0)

        matrices = [build_score_matrix(pred_h[i], pred_a[i]) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)

        train_time = round(time.time() - t0, 1)
        name = f"FTTrans_tok{cfg['d_token']}_h{cfg['n_heads']}_L{cfg['n_layers']}"
        print(f"  [FTTrans {idx+1:2d}/8]  {name:22s} ({train_time}s) | OptA: {stats['optA_bets']:2d}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']:2d}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")

        results_all.append({
            'Section': '2. FT-Transformer',
            'Model': name,
            'Architecture': 'FT-Transformer',
            'Hidden_Dim': cfg['d_token'],
            'Layers_Blocks': cfg['n_layers'],
            'Loss_Function': 'Poisson_NLL',
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
        })

    print("✓ Completed FT-Transformer 8 Runs!")

    # =========================================================================
    # PART 3: DEEP TABULAR RESNET (12 CONFIGURATIONS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 3: DEEP TABULAR RESNET (12 Runs)")
    print("-" * 85)

    resnet_configs = [
        {'hidden_dim': 64, 'n_blocks': 2, 'dropout': 0.2, 'loss': 'poisson'},
        {'hidden_dim': 64, 'n_blocks': 3, 'dropout': 0.2, 'loss': 'poisson'},
        {'hidden_dim': 128, 'n_blocks': 2, 'dropout': 0.2, 'loss': 'poisson'},
        {'hidden_dim': 128, 'n_blocks': 3, 'dropout': 0.2, 'loss': 'poisson'},
        {'hidden_dim': 128, 'n_blocks': 4, 'dropout': 0.3, 'loss': 'poisson'},
        {'hidden_dim': 256, 'n_blocks': 2, 'dropout': 0.2, 'loss': 'poisson'},
        {'hidden_dim': 256, 'n_blocks': 3, 'dropout': 0.3, 'loss': 'poisson'},
        {'hidden_dim': 256, 'n_blocks': 4, 'dropout': 0.3, 'loss': 'poisson'},
        {'hidden_dim': 128, 'n_blocks': 3, 'dropout': 0.2, 'loss': 'huber'},
        {'hidden_dim': 128, 'n_blocks': 3, 'dropout': 0.2, 'loss': 'mse'},
        {'hidden_dim': 256, 'n_blocks': 3, 'dropout': 0.3, 'loss': 'huber'},
        {'hidden_dim': 256, 'n_blocks': 3, 'dropout': 0.3, 'loss': 'mse'},
    ]

    for idx, cfg in enumerate(resnet_configs):
        t0 = time.time()
        kwargs = {'in_features': n_features, 'hidden_dim': cfg['hidden_dim'], 'n_blocks': cfg['n_blocks'], 'dropout': cfg['dropout']}
        pred_h = np.clip(train_pytorch_model(TabularResNet, kwargs, X_train, y_h_train, X_test, epochs=35, loss_type=cfg['loss']), 0.2, 5.0)
        pred_a = np.clip(train_pytorch_model(TabularResNet, kwargs, X_train, y_a_train, X_test, epochs=35, loss_type=cfg['loss']), 0.2, 5.0)

        matrices = [build_score_matrix(pred_h[i], pred_a[i]) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)

        train_time = round(time.time() - t0, 1)
        name = f"ResNet_h{cfg['hidden_dim']}_b{cfg['n_blocks']}_{cfg['loss']}"
        print(f"  [ResNet {idx+1:2d}/12]  {name:22s} ({train_time}s) | OptA: {stats['optA_bets']:2d}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']:2d}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")

        results_all.append({
            'Section': '3. Deep Tabular ResNet',
            'Model': name,
            'Architecture': 'Tabular_ResNet',
            'Hidden_Dim': cfg['hidden_dim'],
            'Layers_Blocks': cfg['n_blocks'],
            'Loss_Function': cfg['loss'],
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
        })

    print("✓ Completed Deep Tabular ResNet 12 Runs!")

    # =========================================================================
    # PART 4: TABULAR MLP BASELINE (6 CONFIGURATIONS)
    # =========================================================================
    print("\n" + "-" * 85)
    print("▶ PART 4: TABULAR MLP BASELINE (6 Runs)")
    print("-" * 85)

    mlp_configs = [
        {'hidden_dim': 64, 'n_layers': 2, 'dropout': 0.2},
        {'hidden_dim': 64, 'n_layers': 3, 'dropout': 0.2},
        {'hidden_dim': 128, 'n_layers': 2, 'dropout': 0.2},
        {'hidden_dim': 128, 'n_layers': 3, 'dropout': 0.3},
        {'hidden_dim': 256, 'n_layers': 2, 'dropout': 0.3},
        {'hidden_dim': 256, 'n_layers': 3, 'dropout': 0.4},
    ]

    for idx, cfg in enumerate(mlp_configs):
        t0 = time.time()
        kwargs = {'in_features': n_features, 'hidden_dim': cfg['hidden_dim'], 'n_layers': cfg['n_layers'], 'dropout': cfg['dropout']}
        pred_h = np.clip(train_pytorch_model(TabularMLP, kwargs, X_train, y_h_train, X_test, epochs=30), 0.2, 5.0)
        pred_a = np.clip(train_pytorch_model(TabularMLP, kwargs, X_train, y_a_train, X_test, epochs=30), 0.2, 5.0)

        matrices = [build_score_matrix(pred_h[i], pred_a[i]) for i in range(len(test_meta))]
        stats = simulate_betting(matrices, test_meta)

        train_time = round(time.time() - t0, 1)
        name = f"MLP_h{cfg['hidden_dim']}_L{cfg['n_layers']}"
        print(f"  [MLP {idx+1:2d}/6]     {name:22s} ({train_time}s) | OptA: {stats['optA_bets']:2d}b WR:{stats['optA_wr']:.1f}% ROI:{stats['optA_roi']:+6.2f}% P:{stats['optA_profit']:+5.2f}u | OptB: {stats['optB_bets']:2d}b ROI:{stats['optB_roi']:+6.2f}% P:{stats['optB_profit']:+5.2f}u")

        results_all.append({
            'Section': '4. Deep Tabular MLP',
            'Model': name,
            'Architecture': 'Tabular_MLP',
            'Hidden_Dim': cfg['hidden_dim'],
            'Layers_Blocks': cfg['n_layers'],
            'Loss_Function': 'Poisson_NLL',
            'OptA_Bets': stats['optA_bets'], 'OptA_Wins': stats['optA_wins'], 'OptA_Losses': stats['optA_losses'],
            'OptA_WinRate_%': round(stats['optA_wr'], 2), 'OptA_Profit_u': round(stats['optA_profit'], 2),
            'OptA_ROI_%': round(stats['optA_roi'], 2), 'OptA_MaxDD_u': round(stats['optA_maxdd'], 2),
            'OptB_Bets': stats['optB_bets'], 'OptB_Wins': stats['optB_wins'], 'OptB_Losses': stats['optB_losses'],
            'OptB_WinRate_%': round(stats['optB_wr'], 2), 'OptB_Profit_u': round(stats['optB_profit'], 2),
            'OptB_ROI_%': round(stats['optB_roi'], 2), 'OptB_MaxDD_u': round(stats['optB_maxdd'], 2),
        })

    print("✓ Completed MLP Baseline 6 Runs!")

    # Save results
    df_res = pd.DataFrame(results_all)
    df_res.to_csv(RESULTS_CSV, index=False)
    print(f"\n✅ All 38 Phase 4 formulations saved to: {RESULTS_CSV}")

    # Top champion per section
    champions = []
    for sec in df_res['Section'].unique():
        sub = df_res[df_res['Section'] == sec]
        top_sec = sub.sort_values(by=['OptA_Profit_u', 'OptA_ROI_%', 'OptB_Profit_u'], ascending=[False, False, False]).iloc[0]
        champions.append(top_sec)

    df_champ = pd.DataFrame(champions)
    df_champ.to_csv(CHAMPIONS_CSV, index=False)
    print(f"✅ Top Phase 4 section champions saved to: {CHAMPIONS_CSV}")

    print("\n" + "=" * 115)
    print("🏆 PHASE 4 TOURNAMENT LEADERBOARD (Top Model Per Deep Learning Paradigm):")
    print("=" * 115)
    display_cols = ['Section', 'Model', 'OptA_Bets', 'OptA_WinRate_%', 'OptA_Profit_u', 'OptA_ROI_%', 'OptA_MaxDD_u', 'OptB_Bets', 'OptB_Profit_u', 'OptB_ROI_%']
    print(df_champ[display_cols].to_string(index=False))
    print("=" * 115)

if __name__ == '__main__':
    main()
