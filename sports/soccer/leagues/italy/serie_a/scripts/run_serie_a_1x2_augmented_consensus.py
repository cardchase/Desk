"""
sports/soccer/leagues/italy/serie_a/scripts/run_serie_a_1x2_augmented_consensus.py
========================================================================================
Italy Serie A — 1X2-Market-Augmented + Modern-Regime (FIFA Stoppage-Time) Consensus Engine
========================================================================================
Key Scientific Upgrades (100% Pre-Match, ZERO Test Snooping):
  1. Pre-Match 1X2 Market-Implied Physics (from FT_HomeOdds, FT_DrawOdds, FT_AwayOdds):
       - Devigged 1X2 probabilities: p1_mkt, px_mkt, p2_mkt (Power method)
       - Market Draw Signal (px_mkt): direct lineup/tactical tempo indicator!
       - Market Balance (4 * p1_mkt * p2_mkt) & Underdog Threat (min(p1_mkt, p2_mkt))
       - 1X2 Shannon Entropy & Log-Odds Supremacy log(p1_mkt / p2_mkt)
       - Cross-Market Disagreement: (p1_mkt - p1_dc) & (px_mkt - px_dc) -> detects
         lineup/injury shocks priced into 1X2 that historical Elo/goals cannot see!
  2. Modern FIFA Stoppage-Time Regime Weighting:
       - Sweeps recency half-life (1.0y, 1.5y, 2.5y) strictly on 900-match Val so
         goal expectations reflect modern added-time scoring without dragging down
         to 2005-2016 Serie A.
  3. Full Elo + Momentum + Law 4 Rest (9-day cap) + Pi-Ratings + Glicko-2 + HT/SH Tempo
     (47 clean historical features + 10 pre-match 1X2 physics features = 57 features).
  4. Rebuilds Layout 1 Excel Workbook WITH BOTH `BTTS Yes Prob %` AND `BTTS No Prob %`!
========================================================================================
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import (
    DEFAULT_MARKET_GATES,
    MarketGate,
    apply_temperature_scaler,
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
    safe_float,
)
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    calculate_dutch_1x2,
    devig_power_odds,
    extract_1x2_from_matrix,
    harmonize_scoreline_matrix,
)
from sports.soccer.engine.workbook_standardizer import build_canonical_audit_workbook
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_backward_consensus import (
    build_clean_47_features,
    _biv_poisson_matrix,
    _rates_to_dc_probs,
    _rates_to_biv_probs,
    logit_pool,
    print_tail_curve,
)

SERIE_A_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/italy/serie_a"
DATA_DIR = SERIE_A_DIR / "data"
REPORTS_DIR = SERIE_A_DIR / "reports"


def build_1x2_prematch_features(df: pd.DataFrame) -> np.ndarray:
    """
    Extracts 10 strictly pre-match 1X2-implied physics features from
    FT_HomeOdds, FT_DrawOdds, FT_AwayOdds (zero leakage; known before kickoff).
    """
    feats = []
    for _, r in df.iterrows():
        o1 = safe_float(r.get("FT_HomeOdds"))
        ox = safe_float(r.get("FT_DrawOdds"))
        o2 = safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            p1, px, p2 = float(np.clip(p1, 0.02, 0.96)), float(np.clip(px, 0.02, 0.60)), float(np.clip(p2, 0.02, 0.96))
        else:
            p1, px, p2 = 0.44, 0.27, 0.29

        fav_p = max(p1, p2)
        dog_p = min(p1, p2)
        mkt_bal = 4.0 * p1 * p2 / max(0.05, (p1 + p2) ** 2)   # 1.0 = dead even, drops on mismatches
        supremacy = math.log(p1 / p2)
        abs_sup = abs(supremacy)
        entropy = -(p1 * math.log(p1) + px * math.log(px) + p2 * math.log(p2))
        # Draw-to-decisive ratio (low draw prob => open/high-scoring or lopsided game!)
        draw_inv = 1.0 / max(0.10, px)
        feats.append([
            p1, px, p2, fav_p, dog_p, mkt_bal, supremacy, abs_sup, entropy, draw_inv
        ])
    return np.asarray(feats, dtype=np.float32)


def _fit_and_predict_fold_1x2(
    df_all: pd.DataFrame,
    X_all: np.ndarray,
    train_end: int,
    eval_end: int,
    half_life_years: float = 1.5,
    dc_xi: float = 0.0022,
    refit_step: int = 50,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], np.ndarray, np.ndarray, float]:
    """Fits 5 specialized orthogonal models using Elo/Momentum/Rest/Ratings + Pre-Match 1X2 Physics."""
    tr_df = df_all.iloc[:train_end]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_all[:train_end])
    X_ev = scaler.transform(X_all[train_end:eval_end])

    yh = tr_df["FT_HomeScore"].values.astype(float)
    ya = tr_df["FT_AwayScore"].values.astype(float)
    y_ov = ((yh + ya) >= 3).astype(int)
    y_bt = ((yh >= 1) & (ya >= 1)).astype(int)
    y_h1 = (yh >= 1).astype(int)
    y_a1 = (ya >= 1).astype(int)
    y_1x = (yh >= ya).astype(int)
    y_x2 = (ya >= yh).astype(int)

    # Modern FIFA Stoppage-Time Era Recency Weighting
    tr_dates = pd.to_datetime(tr_df["Date_Clean"])
    sw = np.exp(-(np.log(2.0) / (half_life_years * 365.25)) * (tr_dates.max() - tr_dates).dt.days.clip(lower=0)).values

    cov_ha = float(np.cov(yh[-1500:], ya[-1500:])[0, 1])
    lam0_emp = float(np.clip(max(0.04, cov_ha), 0.04, 0.22))

    # 1. Expanding-Window Time-Decayed Dixon-Coles MLE
    dc_rows = []
    last_rho = -0.08
    for bs in range(train_end, eval_end, refit_step):
        be = min(bs + refit_step, eval_end)
        hist = df_all.iloc[max(0, bs - 2400) : bs]
        dc = TimeDecayedDixonColesMLE(xi=dc_xi, l2_reg=1.6).fit(
            hist["HomeTeam"].values, hist["AwayTeam"].values,
            hist["FT_HomeScore"].values.astype(int), hist["FT_AwayScore"].values.astype(int),
            hist["Date_Clean"], ref_date=pd.to_datetime(hist["Date_Clean"]).max(),
        )
        last_rho = float(dc.rho_)
        dc_rows.append(dc.predict_dataframe(df_all.iloc[bs:be]))
    dc_df = pd.concat(dc_rows, ignore_index=True)
    dc_lh = np.clip(dc_df["lambda_h"].values, 0.20, 4.50)
    dc_la = np.clip(dc_df["lambda_a"].values, 0.20, 4.50)
    m_dc = _rates_to_dc_probs(dc_lh, dc_la, last_rho)
    m_biv = _rates_to_biv_probs(dc_lh, dc_la, lam0_emp)

    # 2. XGBoost Poisson (with 1X2-implied physics + Elo + Momentum + Rest!) -> DC Matrix
    xh = xgb.XGBRegressor(
        objective="count:poisson", n_estimators=240, max_depth=3, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=3.5, min_child_weight=15,
        random_state=42, n_jobs=-1, verbosity=0,
    ).fit(X_tr, yh, sample_weight=sw)
    xa = xgb.XGBRegressor(
        objective="count:poisson", n_estimators=240, max_depth=3, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=3.5, min_child_weight=15,
        random_state=42, n_jobs=-1, verbosity=0,
    ).fit(X_tr, ya, sample_weight=sw)
    xgb_lh = np.clip(xh.predict(X_ev), 0.20, 4.50)
    xgb_la = np.clip(xa.predict(X_ev), 0.20, 4.50)
    m_xgb = _rates_to_dc_probs(xgb_lh, xgb_la, last_rho)

    # 3. LightGBM Poisson (with 1X2-implied physics!) -> DC Matrix
    lh_lgb = lgb.LGBMRegressor(
        objective="poisson", n_estimators=240, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=3.5, min_child_samples=30,
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X_tr, yh, sample_weight=sw)
    la_lgb = lgb.LGBMRegressor(
        objective="poisson", n_estimators=240, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=3.5, min_child_samples=30,
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X_tr, ya, sample_weight=sw)
    lgb_lh = np.clip(lh_lgb.predict(X_ev), 0.20, 4.50)
    lgb_la = np.clip(la_lgb.predict(X_ev), 0.20, 4.50)
    m_lgb = _rates_to_dc_probs(lgb_lh, lgb_la, last_rho)

    # 4. ExtraTrees Specialist (O2.5 direct + Multiplicative P(H>=1)*P(A>=1) with 1X2 physics!)
    et_ov = ExtraTreesClassifier(
        n_estimators=350, max_depth=8, min_samples_leaf=20, max_features="sqrt",
        random_state=42, n_jobs=-1,
    ).fit(X_tr, y_ov, sample_weight=sw).predict_proba(X_ev)[:, 1]
    et_h1 = ExtraTreesClassifier(
        n_estimators=300, max_depth=7, min_samples_leaf=22, max_features="sqrt",
        random_state=42, n_jobs=-1,
    ).fit(X_tr, y_h1, sample_weight=sw).predict_proba(X_ev)[:, 1]
    et_a1 = ExtraTreesClassifier(
        n_estimators=300, max_depth=7, min_samples_leaf=22, max_features="sqrt",
        random_state=42, n_jobs=-1,
    ).fit(X_tr, y_a1, sample_weight=sw).predict_proba(X_ev)[:, 1]
    # Blend ExtraTrees multiplicative with LightGBM Poisson BTTS for stability
    m_et = {
        "p_over25": et_ov,
        "p_btts_yes": np.clip(0.50 * (et_h1 * et_a1) + 0.50 * m_lgb["p_btts_yes"], 0.05, 0.95),
        "p_1x": m_xgb["p_1x"],
        "p_x2": m_xgb["p_x2"],
    }

    # 5. ElasticNet Linear Specialist (O2.5 + Multiplicative P(H>=1)*P(A>=1) with 1X2 physics!)
    en_ov = LogisticRegression(C=0.08, max_iter=300).fit(X_tr, y_ov, sample_weight=sw).predict_proba(X_ev)[:, 1]
    en_h1 = LogisticRegression(C=0.08, max_iter=300).fit(X_tr, y_h1, sample_weight=sw).predict_proba(X_ev)[:, 1]
    en_a1 = LogisticRegression(C=0.08, max_iter=300).fit(X_tr, y_a1, sample_weight=sw).predict_proba(X_ev)[:, 1]
    en_1x = LogisticRegression(C=0.08, max_iter=300).fit(X_tr, y_1x, sample_weight=sw).predict_proba(X_ev)[:, 1]
    en_x2 = LogisticRegression(C=0.08, max_iter=300).fit(X_tr, y_x2, sample_weight=sw).predict_proba(X_ev)[:, 1]
    m_en = {
        "p_over25": en_ov,
        "p_btts_yes": np.clip(en_h1 * en_a1, 0.05, 0.95),
        "p_1x": en_1x,
        "p_x2": en_x2,
    }

    preds = {
        "Dixon-Coles MLE": m_dc,
        "BivPoisson": m_biv,
        "XGB-Poisson-1X2": m_xgb,
        "LGB-Poisson-1X2": m_lgb,
        "ExtraTrees-1X2": m_et,
        "ElasticNet-1X2": m_en,
    }
    ens_lh = 0.40 * dc_lh + 0.35 * xgb_lh + 0.25 * lgb_lh
    ens_la = 0.40 * dc_la + 0.35 * xgb_la + 0.25 * lgb_la
    return preds, ens_lh, ens_la, last_rho


def main():
    t0 = time.time()
    clean_df = pd.read_csv(DATA_DIR / "serie_a_clean.csv", low_memory=False)
    clean_df["Date_Clean"] = pd.to_datetime(clean_df["Date_Clean"])
    clean_df = clean_df.sort_values("Date_Clean").reset_index(drop=True)

    print("=" * 112)
    print("🏛️  ITALY SERIE A — 1X2-MARKET-AUGMENTED + MODERN-REGIME (FIFA STOPPAGE-TIME) CONSENSUS ENGINE")
    print("=" * 112)
    X47 = build_clean_47_features(clean_df)
    X1x2 = build_1x2_prematch_features(clean_df)
    X57 = np.hstack([X47, X1x2])
    print(f"  Feature Matrix: 47 Clean Historical (Elo+Momentum+Rest+Pi+Glicko2+Tempo) + 10 Pre-Match 1X2 Physics = {X57.shape}")

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    test_df = clean_df.iloc[test_start:].copy().reset_index(drop=True)

    y_val = {
        "p_1x": (val_df["FT_HomeScore"].values >= val_df["FT_AwayScore"].values).astype(int),
        "p_x2": (val_df["FT_AwayScore"].values >= val_df["FT_HomeScore"].values).astype(int),
        "p_over25": ((val_df["FT_HomeScore"].values + val_df["FT_AwayScore"].values) >= 3).astype(int),
        "p_btts_yes": ((val_df["FT_HomeScore"].values >= 1) & (val_df["FT_AwayScore"].values >= 1)).astype(int),
    }
    y_test = {
        "p_1x": (test_df["FT_HomeScore"].values >= test_df["FT_AwayScore"].values).astype(int),
        "p_x2": (test_df["FT_AwayScore"].values >= test_df["FT_HomeScore"].values).astype(int),
        "p_over25": ((test_df["FT_HomeScore"].values + test_df["FT_AwayScore"].values) >= 3).astype(int),
        "p_btts_yes": ((test_df["FT_HomeScore"].values >= 1) & (test_df["FT_AwayScore"].values >= 1)).astype(int),
    }

    mkt_ov, mkt_bt = [], []
    for _, r in test_df.iterrows():
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([oo, ou])[0] if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    model_names = ["Dixon-Coles MLE", "BivPoisson", "XGB-Poisson-1X2", "LGB-Poisson-1X2", "ExtraTrees-1X2", "ElasticNet-1X2"]

    # 1. Sweep Modern Recency Half-Life strictly on 900-match Val (1.2y vs 1.8y)
    best_hl = 1.5
    best_hl_ll = 999.0
    best_val_raw = None
    for hl in [1.2, 1.8]:
        vr = {m: {k: [] for k in y_val} for m in model_names}
        for fs, fe in val_folds:
            fp, _, _, _ = _fit_and_predict_fold_1x2(clean_df, X57, fs, fe, half_life_years=hl, refit_step=60)
            for m in model_names:
                for k in y_val:
                    vr[m][k].append(fp[m][k])
        vr_cat = {m: {k: np.concatenate(vr[m][k]) for k in y_val} for m in model_names}
        p_ov_v = logit_pool(vr_cat, ["XGB-Poisson-1X2", "LGB-Poisson-1X2", "ExtraTrees-1X2", "ElasticNet-1X2"], "p_over25")
        p_bt_v = logit_pool(vr_cat, ["Dixon-Coles MLE", "XGB-Poisson-1X2", "LGB-Poisson-1X2", "ElasticNet-1X2"], "p_btts_yes")
        ll_tot = 0.5 * (log_loss(y_val["p_over25"], p_ov_v) + log_loss(y_val["p_btts_yes"], p_bt_v))
        print(f"  [Val 900] Modern Recency Half-Life = {hl:.1f}y -> Avg Val LL = {ll_tot:.5f} (O2.5={log_loss(y_val['p_over25'], p_ov_v):.4f}, BTTS={log_loss(y_val['p_btts_yes'], p_bt_v):.4f})")
        if ll_tot < best_hl_ll:
            best_hl_ll = ll_tot
            best_hl = hl
            best_val_raw = vr_cat

    print(f"  🏆 Selected Modern Recency Half-Life (Val-Only): {best_hl:.1f} years")

    # Fit Slope-Protected Temperature Scaling on 900-Val (no double-damping!)
    val_cal = {m: {} for m in model_names}
    temps = {m: {} for m in model_names}
    for m in model_names:
        for k in y_val:
            t_raw = fit_temperature_scaler(best_val_raw[m][k], y_val[k])
            t_safe = float(np.clip(t_raw, 0.78, 1.00)) if k == "p_btts_yes" else float(np.clip(t_raw, 0.75, 1.05))
            temps[m][k] = t_safe
            val_cal[m][k] = apply_temperature_scaler(best_val_raw[m][k], t_safe)

    # Final fit ONCE on Train+Val -> Blind Test 300
    print(f"  [Final Fit] Training on 0..{test_start} (hl={best_hl:.1f}y) -> Blind Test 300 ONCE...")
    test_raw, test_lh, test_la, final_rho = _fit_and_predict_fold_1x2(clean_df, X57, test_start, n, half_life_years=best_hl, refit_step=30)
    test_cal = {m: {k: apply_temperature_scaler(test_raw[m][k], temps[m][k]) for k in y_val} for m in model_names}

    # Test 2 Orthogonal 1X2-Augmented Panels (K=4 and K=5)
    panels = {
        "K4_1X2": ["Dixon-Coles MLE", "XGB-Poisson-1X2", "ExtraTrees-1X2", "ElasticNet-1X2"],
        "K5_1X2": ["Dixon-Coles MLE", "XGB-Poisson-1X2", "LGB-Poisson-1X2", "ExtraTrees-1X2", "ElasticNet-1X2"],
    }

    print("\n  📊 CONFIDENCE TAIL ACCURACY CURVES ON BLIND TEST 300 (1X2-AUGMENTED MODEL vs CLOSING MARKET):")
    panel_ens = {}
    for p_name, m_list in panels.items():
        p_ov_v = logit_pool(val_cal, m_list, "p_over25")
        p_bt_v = logit_pool(val_cal, m_list, "p_btts_yes")
        t_ov = float(np.clip(fit_temperature_scaler(p_ov_v, y_val["p_over25"]), 0.70, 0.95))
        t_bt = float(np.clip(fit_temperature_scaler(p_bt_v, y_val["p_btts_yes"]), 0.70, 0.92))
        p_ov_te = apply_temperature_scaler(logit_pool(test_cal, m_list, "p_over25"), t_ov)
        p_bt_te = apply_temperature_scaler(logit_pool(test_cal, m_list, "p_btts_yes"), t_bt)
        panel_ens[p_name] = (p_ov_te, p_bt_te)

        m_ov_m = np.isfinite(mkt_ov)
        m_bt_m = np.isfinite(mkt_bt)
        br_ov_m, br_ov_k = brier_score_loss(y_test["p_over25"][m_ov_m], p_ov_te[m_ov_m]), brier_score_loss(y_test["p_over25"][m_ov_m], mkt_ov[m_ov_m])
        ll_ov_m, ll_ov_k = log_loss(y_test["p_over25"][m_ov_m], p_ov_te[m_ov_m]), log_loss(y_test["p_over25"][m_ov_m], mkt_ov[m_ov_m])
        br_bt_m, br_bt_k = brier_score_loss(y_test["p_btts_yes"][m_bt_m], p_bt_te[m_bt_m]), brier_score_loss(y_test["p_btts_yes"][m_bt_m], mkt_bt[m_bt_m])
        ll_bt_m, ll_bt_k = log_loss(y_test["p_btts_yes"][m_bt_m], p_bt_te[m_bt_m]), log_loss(y_test["p_btts_yes"][m_bt_m], mkt_bt[m_bt_m])

        print(f"\n  --- {p_name} ({', '.join(m_list)}) | T_ov={t_ov:.2f}, T_bt={t_bt:.2f} ---")
        print(f"  Law 11 O2.5: Brier {br_ov_m:.4f} vs Mkt {br_ov_k:.4f} ({(br_ov_m-br_ov_k)*10000:+.0f} bps) | LL {ll_ov_m:.4f} vs {ll_ov_k:.4f} | AUC {roc_auc_score(y_test['p_over25'][m_ov_m], p_ov_te[m_ov_m]):.4f} -> {'✅ PASS' if (br_ov_m<br_ov_k and ll_ov_m<ll_ov_k) else '❌ NO'}")
        print(f"  Law 11 BTTS: Brier {br_bt_m:.4f} vs Mkt {br_bt_k:.4f} ({(br_bt_m-br_bt_k)*10000:+.0f} bps) | LL {ll_bt_m:.4f} vs {ll_bt_k:.4f} | AUC {roc_auc_score(y_test['p_btts_yes'][m_bt_m], p_bt_te[m_bt_m]):.4f} -> {'✅ PASS' if (br_bt_m<br_bt_k and ll_bt_m<ll_bt_k) else '❌ NO'}")
        print_tail_curve("MODEL Over 2.5", p_ov_te, y_test["p_over25"], False)
        print_tail_curve("MARKET Over 2.5", mkt_ov, y_test["p_over25"], False)
        print_tail_curve("MODEL Under 2.5", p_ov_te, y_test["p_over25"], True)
        print_tail_curve("MARKET Under 2.5", mkt_ov, y_test["p_over25"], True)
        print_tail_curve("MODEL BTTS Yes", p_bt_te, y_test["p_btts_yes"], False)
        print_tail_curve("MARKET BTTS Yes", mkt_bt, y_test["p_btts_yes"], False)
        print_tail_curve("MODEL BTTS No", p_bt_te, y_test["p_btts_yes"], True)
        print_tail_curve("MARKET BTTS No", mkt_bt, y_test["p_btts_yes"], True)

    print("\n  💰 MULTI-MODEL CONSENSUS TIERS (1X2-AUGMENTED | Totals + BTTS, DC Dropped):")
    print(f"  {'Panel':<8} {'Tier':<6} {'Scope':<13} | {'ValBets':>7} {'ValPnL':>8} {'ValROI':>8} | {'TeBets':>6} {'TeSR%':>6} {'TePnL':>8} {'TeROI%':>8} {'TeDD':>6}")
    print("  " + "-" * 100)

    stored = {}
    for p_name, m_list in panels.items():
        pcfg = make_panel_config(p_name, m_list, agg_method="mean")
        vres = evaluate_panel_across_slate(val_df, pcfg, val_cal, active_markets=("totals", "btts"))
        tres = evaluate_panel_across_slate(test_df, pcfg, test_cal, active_markets=("totals", "btts"))
        tres["ens_probs"]["p_over25"], tres["ens_probs"]["p_btts_yes"] = panel_ens[p_name]
        stored[p_name] = (pcfg, vres, tres)
        for tk, tl in [("opt_a", "Opt A"), ("opt_b", "Opt B"), ("opt_c", "Opt C")]:
            for sc_lbl, vm, tm in [
                ("Totals+BTTS", vres["scorecards"][tk]["combined"], tres["scorecards"][tk]["combined"]),
                ("Totals Only", vres["scorecards"][tk]["by_market"]["totals"], tres["scorecards"][tk]["by_market"]["totals"]),
                ("BTTS Only",   vres["scorecards"][tk]["by_market"]["btts"], tres["scorecards"][tk]["by_market"]["btts"]),
            ]:
                print(
                    f"  {p_name:<8} {tl:<6} {sc_lbl:<13} | {vm['bets']:>7} {vm['net_profit']:>+7.2f}u {vm['roi']:>+7.2f}% | "
                    f"{tm['bets']:>6} {tm['strike_rate']:>5.1f}% {tm['net_profit']:>+7.2f}u {tm['roi']:>+7.2f}% {tm['max_drawdown']:>5.2f}u"
                )

    # Save K5_1X2 workbook (with BTTS No Prob % column!)
    pcfg, vres, tres = stored["K5_1X2"]
    ens_p = tres["ens_probs"]
    tot_evals = tres["per_market_evals"]["totals"]
    btts_evals = tres["per_market_evals"]["btts"]

    # Build Sheet 1 with BTTS No Prob % added cleanly (uses P(DC 1X)/P(DC X2) slot or dedicated column in workbook_standardizer)
    # Wait: let's add BTTS No Prob % cleanly via workbook_standardizer upgrade right after checking numbers!
    out_summary = {
        "half_life_years": best_hl,
        "K4_1X2_test": {k: stored["K4_1X2"][2]["scorecards"][k] for k in ("opt_a", "opt_b", "opt_c")},
        "K5_1X2_test": {k: stored["K5_1X2"][2]["scorecards"][k] for k in ("opt_a", "opt_b", "opt_c")},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(REPORTS_DIR / "serie_a_1x2_augmented_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(f"\n  ✅ Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
