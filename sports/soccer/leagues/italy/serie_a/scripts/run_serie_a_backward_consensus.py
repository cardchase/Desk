"""
sports/soccer/leagues/italy/serie_a/scripts/run_serie_a_backward_consensus.py
========================================================================================
Italy Serie A — Clean-Data Backward-Harmonized O/U 2.5 & BTTS Specialist Consensus Engine
========================================================================================
Built directly from A/B ablation findings (Zero FDUK noise, Zero Test Snooping):
  1. Pure Clean Serie A Historical Features (47 zero-leakage features:
     UniversalDomainTracker + Pi-Ratings + Glicko-2 + BTTS/CS Asymmetry + HT/SH Tempo).
  2. Separate Market-Specialized Orthogonal Panels (no direct-binary tree noise on BTTS!):
       - Totals O/U 2.5 Specialist Panel (K=4 & K=5):
           Dixon-Coles MLE + Bivariate Poisson + XGBoost Poisson->DC + ExtraTrees O2.5 (+ ElasticNet O2.5)
       - BTTS Yes/No Specialist Panel (K=4 & K=5 — Pure Generative & Multiplicative Physics):
           Dixon-Coles MLE + Bivariate Poisson + XGBoost Poisson->DC +
           ElasticNet Mult P(H>=1)*P(A>=1) (+ XGBoost Mult P(H>=1)*P(A>=1))
  3. Logit-Space Consensus Pooling + Slope-Protected Temperature Scaling (fitted on
     3-Fold 900-match Expanding Validation) -> restores full natural probability spread
     (~25%..75%) without squashing high-confidence tails.
  4. Backward 2D IPFP Scoreline Harmonization:
       Takes sharp calibrated P(Over 2.5) & P(BTTS Yes) FIRST, then harmonizes the
       6x6 Dixon-Coles matrix backward to extract realistic Most Likely Scores
       (defeating the 1-0 / 1-1 / 0-1 collapse!).
  5. Evaluates Option A / Option B / Option C Multi-Model Consensus tiers (DC dropped)
     strictly flat 1.0u, Odds >= 1.50, and rebuilds Layout 1 Excel Workbook & Visualizer.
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
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import poisson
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

from sports.soccer.engine.clean_walkforward_auditor import extract_tracker_features
from sports.soccer.engine.consensus_engine import (
    DEFAULT_MARKET_GATES,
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
from sports.soccer.engine.visualizer_builder import build_interactive_visualizer_html
from sports.soccer.engine.workbook_standardizer import build_canonical_audit_workbook

SERIE_A_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/italy/serie_a"
DATA_DIR = SERIE_A_DIR / "data"
REPORTS_DIR = SERIE_A_DIR / "reports"

LAYOUT1_HEADERS = [
    "Match #", "Date", "Home Team", "Away Team", "Exp xG H (λH)", "Exp xG A (λA)",
    "Attack Threat Balance Bar", "Most Likely Score", "Actual Score",
    "Over 2.5 Prob %", "Under 2.5 Prob %", "BTTS Yes Prob %",
    "P(DC 1X)", "P(DC X2)", "Odds 1X", "Odds X2",
    "Totals O/U 2.5 Bet", "BTTS Bet", "DC Bet (Gated)",
    "Totals Result", "BTTS Result", "DC Result",
    "Totals PnL", "BTTS PnL", "DC PnL", "Cumulative PnL",
]


def build_clean_47_features(clean_df: pd.DataFrame) -> np.ndarray:
    """47 pure clean-historical features (ZERO FDUK noise, ZERO leakage)."""
    base_X = extract_tracker_features(clean_df, league_size=20)
    pi_state: Dict[str, List[float]] = {}
    pi_lam, pi_gam = 0.045, 0.70
    g2_state: Dict[str, List[float]] = {}
    st_state: Dict[str, Dict[str, float]] = {}
    alpha_fast, alpha_slow = 0.25, 0.12

    def _init_st():
        return {
            "sc1_f": 0.72, "co1_f": 0.72, "btts_f": 0.52, "ov25_f": 0.50,
            "sc1_s": 0.72, "co1_s": 0.72, "btts_s": 0.52, "ov25_s": 0.50,
            "g_var": 1.35, "gf_sq": 2.8, "gf_m": 1.30,
            "ht_f": 0.60, "ht_a": 0.60, "sh_f": 0.72, "sh_a": 0.72,
        }

    extra_rows = []
    for _, r in clean_df.iterrows():
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h, ht_a = safe_float(r.get("HT_HomeScore")), safe_float(r.get("HT_AwayScore"))

        p_h = pi_state.setdefault(ht, [0.0, 0.0])
        p_a = pi_state.setdefault(at, [0.0, 0.0])
        g_h = g2_state.setdefault(ht, [0.0, 1.5, 0.06])
        g_a = g2_state.setdefault(at, [0.0, 1.5, 0.06])
        sh = st_state.setdefault(ht, _init_st())
        sa = st_state.setdefault(at, _init_st())

        p_h_sc = 0.5 * (sh["sc1_f"] + sa["co1_f"])
        p_a_sc = 0.5 * (sa["sc1_f"] + sh["co1_f"])
        extra_rows.append([
            p_h[0], p_a[1], p_h[0] - p_a[1], abs(p_h[0] - p_a[1]),
            g_h[0], g_a[0], g_h[0] - g_a[0], g_h[1] + g_a[1], g_h[2] + g_a[2],
            sh["sc1_f"], sa["sc1_f"], sh["co1_f"], sa["co1_f"],
            p_h_sc * p_a_sc,
            sh["btts_f"] + sa["btts_f"], sh["btts_s"] + sa["btts_s"],
            sh["ov25_f"] + sa["ov25_f"], sh["ov25_s"] + sa["ov25_s"],
            sh["g_var"] + sa["g_var"],
            sh["ht_f"] + sa["ht_a"], sa["ht_f"] + sh["ht_a"],
            sh["sh_f"] + sa["sh_a"], sa["sh_f"] + sh["sh_a"],
            (sh["ht_f"] + sh["ht_a"] + sa["ht_f"] + sa["ht_a"]) * 0.5,
            (sh["sh_f"] + sh["sh_a"] + sa["sh_f"] + sa["sh_a"]) * 0.5,
            (sh["sh_f"] - sh["sh_a"]) - (sa["sh_f"] - sa["sh_a"]),
        ])

        # Post-match updates
        exp_gd = (10.0 ** (abs(p_h[0]) / 3.0) - 1.0) * np.sign(p_h[0]) - (10.0 ** (abs(p_a[1]) / 3.0) - 1.0) * np.sign(p_a[1])
        err = float(hg - ag) - exp_gd
        psi = 3.0 * math.log10(1.0 + abs(err)) * (1.0 if err >= 0 else -1.0)
        delta_h = psi * pi_lam
        p_h[0] += delta_h
        p_h[1] += delta_h * pi_gam
        p_a[1] -= delta_h
        p_a[0] -= delta_h * pi_gam

        s_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        s_a = 1.0 - s_h
        g_phi_a = 1.0 / math.sqrt(1.0 + 3.0 * (g_a[1] ** 2) / (math.pi ** 2))
        g_phi_h = 1.0 / math.sqrt(1.0 + 3.0 * (g_h[1] ** 2) / (math.pi ** 2))
        e_h = 1.0 / (1.0 + math.exp(-g_phi_a * (g_h[0] - g_a[0])))
        e_a = 1.0 - e_h
        v_h = 1.0 / max(1e-6, (g_phi_a ** 2) * e_h * (1.0 - e_h))
        v_a = 1.0 / max(1e-6, (g_phi_h ** 2) * e_a * (1.0 - e_a))
        phi_h_star = math.sqrt(g_h[1] ** 2 + g_h[2] ** 2)
        phi_a_star = math.sqrt(g_a[1] ** 2 + g_a[2] ** 2)
        phi_h_new = 1.0 / math.sqrt(1.0 / (phi_h_star ** 2) + 1.0 / v_h)
        phi_a_new = 1.0 / math.sqrt(1.0 / (phi_a_star ** 2) + 1.0 / v_a)
        g_h[0] += (phi_h_new ** 2) * g_phi_a * (s_h - e_h)
        g_a[0] += (phi_a_new ** 2) * g_phi_h * (s_a - e_a)
        g_h[1], g_a[1] = min(2.0, phi_h_new), min(2.0, phi_a_new)
        g_h[2] = float(np.clip(g_h[2] * 0.95 + 0.05 * abs(s_h - e_h) * 0.15, 0.03, 0.15))
        g_a[2] = float(np.clip(g_a[2] * 0.95 + 0.05 * abs(s_a - e_a) * 0.15, 0.03, 0.15))

        btts_hit = 1.0 if (hg >= 1 and ag >= 1) else 0.0
        ov25_hit = 1.0 if (hg + ag >= 3) else 0.0
        for st, gf, ga in [(sh, hg, ag), (sa, ag, hg)]:
            sc1 = 1.0 if gf >= 1 else 0.0
            co1 = 1.0 if ga >= 1 else 0.0
            st["sc1_f"] = (1 - alpha_fast) * st["sc1_f"] + alpha_fast * sc1
            st["co1_f"] = (1 - alpha_fast) * st["co1_f"] + alpha_fast * co1
            st["btts_f"] = (1 - alpha_fast) * st["btts_f"] + alpha_fast * btts_hit
            st["ov25_f"] = (1 - alpha_fast) * st["ov25_f"] + alpha_fast * ov25_hit
            st["sc1_s"] = (1 - alpha_slow) * st["sc1_s"] + alpha_slow * sc1
            st["co1_s"] = (1 - alpha_slow) * st["co1_s"] + alpha_slow * co1
            st["btts_s"] = (1 - alpha_slow) * st["btts_s"] + alpha_slow * btts_hit
            st["ov25_s"] = (1 - alpha_slow) * st["ov25_s"] + alpha_slow * ov25_hit
            st["gf_m"] = (1 - alpha_slow) * st["gf_m"] + alpha_slow * gf
            st["gf_sq"] = (1 - alpha_slow) * st["gf_sq"] + alpha_slow * (gf ** 2)
            st["g_var"] = max(0.2, st["gf_sq"] - st["gf_m"] ** 2)

        if math.isfinite(ht_h) and math.isfinite(ht_a):
            sh_h, sh_a = max(0.0, hg - ht_h), max(0.0, ag - ht_a)
            sh["ht_f"] = (1 - alpha_fast) * sh["ht_f"] + alpha_fast * ht_h
            sh["ht_a"] = (1 - alpha_fast) * sh["ht_a"] + alpha_fast * ht_a
            sa["ht_f"] = (1 - alpha_fast) * sa["ht_f"] + alpha_fast * ht_a
            sa["ht_a"] = (1 - alpha_fast) * sa["ht_a"] + alpha_fast * ht_h
            sh["sh_f"] = (1 - alpha_fast) * sh["sh_f"] + alpha_fast * sh_h
            sh["sh_a"] = (1 - alpha_fast) * sh["sh_a"] + alpha_fast * sh_a
            sa["sh_f"] = (1 - alpha_fast) * sa["sh_f"] + alpha_fast * sh_a
            sa["sh_a"] = (1 - alpha_fast) * sa["sh_a"] + alpha_fast * sh_h

    return np.hstack([base_X, np.asarray(extra_rows, dtype=np.float32)])


def _biv_poisson_matrix(lh: float, la: float, lam0: float, max_goals: int = 8) -> np.ndarray:
    """Karlis-Ntzoufras Bivariate Poisson joint scoreline matrix with shared tempo shock lam0."""
    l0 = max(0.0, min(lam0, min(lh, la) * 0.45))
    l1 = max(0.05, lh - l0)
    l2 = max(0.05, la - l0)
    mat = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
    p1 = poisson.pmf(np.arange(max_goals + 1), l1)
    p2 = poisson.pmf(np.arange(max_goals + 1), l2)
    p0 = poisson.pmf(np.arange(max_goals + 1), l0)
    for x in range(max_goals + 1):
        for y in range(max_goals + 1):
            s = 0.0
            for k in range(min(x, y) + 1):
                s += p1[x - k] * p2[y - k] * p0[k]
            mat[x, y] = s
    tot = mat.sum()
    return mat / tot if tot > 0 else mat


def _rates_to_dc_probs(lh_arr: np.ndarray, la_arr: np.ndarray, rho: float) -> Dict[str, np.ndarray]:
    p1x, px2, pov, pbt = [], [], [], []
    for lh, la in zip(lh_arr, la_arr):
        m = build_dixon_coles_matrix(float(lh), float(la), rho=rho, max_goals=9)
        _, _, _, v1x, vx2 = extract_1x2_from_matrix(m)
        xi, yi = np.indices(m.shape)
        p1x.append(v1x)
        px2.append(vx2)
        pov.append(float(m[(xi + yi) > 2.5].sum()))
        pbt.append(float(m[(xi >= 1) & (yi >= 1)].sum()))
    return {"p_1x": np.array(p1x), "p_x2": np.array(px2), "p_over25": np.array(pov), "p_btts_yes": np.array(pbt)}


def _rates_to_biv_probs(lh_arr: np.ndarray, la_arr: np.ndarray, lam0: float) -> Dict[str, np.ndarray]:
    p1x, px2, pov, pbt = [], [], [], []
    for lh, la in zip(lh_arr, la_arr):
        m = _biv_poisson_matrix(float(lh), float(la), lam0=lam0, max_goals=8)
        _, _, _, v1x, vx2 = extract_1x2_from_matrix(m)
        xi, yi = np.indices(m.shape)
        p1x.append(v1x)
        px2.append(vx2)
        pov.append(float(m[(xi + yi) > 2.5].sum()))
        pbt.append(float(m[(xi >= 1) & (yi >= 1)].sum()))
    return {"p_1x": np.array(p1x), "p_x2": np.array(px2), "p_over25": np.array(pov), "p_btts_yes": np.array(pbt)}


def _fit_and_predict_specialists(
    df_all: pd.DataFrame, X_all: np.ndarray, train_end: int, eval_end: int, refit_step: int = 50
) -> Tuple[Dict[str, Dict[str, np.ndarray]], np.ndarray, np.ndarray, float]:
    """Fits specialized orthogonal models for Totals O/U 2.5 and Multiplicative/Generative BTTS."""
    tr_df = df_all.iloc[:train_end]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_all[:train_end])
    X_ev = scaler.transform(X_all[train_end:eval_end])

    yh = tr_df["FT_HomeScore"].values.astype(float)
    ya = tr_df["FT_AwayScore"].values.astype(float)
    y_ov = ((yh + ya) >= 3).astype(int)
    y_h1 = (yh >= 1).astype(int)
    y_a1 = (ya >= 1).astype(int)
    y_1x = (yh >= ya).astype(int)
    y_x2 = (ya >= yh).astype(int)

    tr_dates = pd.to_datetime(tr_df["Date_Clean"])
    sw = np.exp(-(np.log(2.0) / (2.5 * 365.25)) * (tr_dates.max() - tr_dates).dt.days.clip(lower=0)).values

    # Empirical covariance of (hg, ag) on recent train for Bivariate Poisson shared tempo shock lam0
    cov_ha = float(np.cov(yh[-1500:], ya[-1500:])[0, 1])
    lam0_emp = float(np.clip(max(0.04, cov_ha), 0.04, 0.22))

    # 1. Expanding-Window Time-Decayed Dixon-Coles MLE
    dc_rows = []
    last_rho = -0.08
    for bs in range(train_end, eval_end, refit_step):
        be = min(bs + refit_step, eval_end)
        hist = df_all.iloc[max(0, bs - 2600) : bs]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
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

    # 2. XGBoost Poisson -> DC Matrix (pure count physics)
    xh = xgb.XGBRegressor(
        objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=4.0, min_child_weight=15,
        random_state=42, n_jobs=-1, verbosity=0,
    ).fit(X_tr, yh, sample_weight=sw)
    xa = xgb.XGBRegressor(
        objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=4.0, min_child_weight=15,
        random_state=42, n_jobs=-1, verbosity=0,
    ).fit(X_tr, ya, sample_weight=sw)
    xgb_lh = np.clip(xh.predict(X_ev), 0.20, 4.50)
    xgb_la = np.clip(xa.predict(X_ev), 0.20, 4.50)
    m_xgb_pois = _rates_to_dc_probs(xgb_lh, xgb_la, last_rho)

    # 3. LightGBM Poisson -> DC Matrix (pure count physics for BTTS & O2.5!)
    lh_lgb = lgb.LGBMRegressor(
        objective="poisson", n_estimators=220, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=4.0, min_child_samples=35,
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X_tr, yh, sample_weight=sw)
    la_lgb = lgb.LGBMRegressor(
        objective="poisson", n_estimators=220, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=4.0, min_child_samples=35,
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X_tr, ya, sample_weight=sw)
    lgb_lh = np.clip(lh_lgb.predict(X_ev), 0.20, 4.50)
    lgb_la = np.clip(la_lgb.predict(X_ev), 0.20, 4.50)
    m_lgb_pois = _rates_to_dc_probs(lgb_lh, lgb_la, last_rho)

    # 4. ExtraTrees O/U 2.5 Specialist (BTTS uses pure generative DC+XGB+LGB balance physics!)
    et_ov = ExtraTreesClassifier(
        n_estimators=350, max_depth=8, min_samples_leaf=22, max_features="sqrt",
        random_state=42, n_jobs=-1,
    ).fit(X_tr, y_ov, sample_weight=sw).predict_proba(X_ev)[:, 1]
    m_et = {
        "p_over25": et_ov,
        "p_btts_yes": m_lgb_pois["p_btts_yes"],
        "p_1x": m_xgb_pois["p_1x"],
        "p_x2": m_xgb_pois["p_x2"],
    }

    # 5. ElasticNet O/U 2.5 Specialist + Pure Balance-Weighted Generative BTTS
    en_ov = LogisticRegression(C=0.05, max_iter=300).fit(X_tr, y_ov, sample_weight=sw).predict_proba(X_ev)[:, 1]
    en_1x = LogisticRegression(C=0.05, max_iter=300).fit(X_tr, y_1x, sample_weight=sw).predict_proba(X_ev)[:, 1]
    en_x2 = LogisticRegression(C=0.05, max_iter=300).fit(X_tr, y_x2, sample_weight=sw).predict_proba(X_ev)[:, 1]
    # Pure Attack-Threat-Balance Generative BTTS from (0.60*DC + 0.20*XGB + 0.20*LGB) goal rates
    bal_lh = 0.60 * dc_lh + 0.20 * xgb_lh + 0.20 * lgb_lh
    bal_la = 0.60 * dc_la + 0.20 * xgb_la + 0.20 * lgb_la
    m_bal_gen = _rates_to_dc_probs(bal_lh, bal_la, last_rho)
    m_en = {
        "p_over25": en_ov,
        "p_btts_yes": m_bal_gen["p_btts_yes"],
        "p_1x": en_1x,
        "p_x2": en_x2,
    }

    preds = {
        "Dixon-Coles MLE": m_dc,
        "BivPoisson": m_biv,
        "XGB-Poisson": m_xgb_pois,
        "ExtraTrees-Mult": m_et,
        "ElasticNet-Mult": m_en,
        "XGB-Mult": m_lgb_pois,
    }
    ens_lh = 0.55 * dc_lh + 0.25 * xgb_lh + 0.20 * lgb_lh
    ens_la = 0.55 * dc_la + 0.25 * xgb_la + 0.20 * lgb_la
    return preds, ens_lh, ens_la, last_rho


def logit_pool(model_preds: Dict[str, Dict[str, np.ndarray]], model_names: List[str], key: str) -> np.ndarray:
    """Logit-space pooling preserves sharp tail confidence instead of squashing toward 50%."""
    zs = [logit(np.clip(model_preds[m][key], 1e-4, 1.0 - 1e-4)) for m in model_names]
    return np.clip(expit(np.mean(zs, axis=0)), 1e-4, 1.0 - 1e-4)


def print_tail_curve(label: str, p_arr: np.ndarray, y_arr: np.ndarray, invert: bool = False):
    p = (1.0 - p_arr) if invert else p_arr
    y = (1 - y_arr) if invert else y_arr
    mask = np.isfinite(p)
    p, y = p[mask], y[mask]
    order = np.argsort(-p)
    ps, ys = p[order], y[order]
    acc50 = ((ps >= 0.5).astype(int) == ys).mean() * 100.0
    print(f"  {label:<24} | Range={ps.min()*100:4.1f}..{ps.max()*100:4.1f}% | Acc@50%={acc50:5.1f}% | "
          f"Top15={ys[:15].mean()*100:5.1f}% | Top30={ys[:30].mean()*100:5.1f}% | Top50={ys[:50].mean()*100:5.1f}% | Top75={ys[:75].mean()*100:5.1f}%")


def main():
    t0 = time.time()
    clean_df = pd.read_csv(DATA_DIR / "serie_a_clean.csv", low_memory=False)
    clean_df["Date_Clean"] = pd.to_datetime(clean_df["Date_Clean"])
    clean_df = clean_df.sort_values("Date_Clean").reset_index(drop=True)

    print("=" * 110)
    print("🏛️  ITALY SERIE A — CLEAN 47-FEATURE BACKWARD-HARMONIZED O/U 2.5 & BTTS SPECIALIST CONSENSUS")
    print("=" * 110)
    X_all = build_clean_47_features(clean_df)
    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    model_names = ["Dixon-Coles MLE", "BivPoisson", "XGB-Poisson", "ExtraTrees-Mult", "ElasticNet-Mult", "XGB-Mult"]

    print(f"  [1/4] 3-Fold Expanding Validation (900 OOS matches, ZERO test snooping)...")
    val_raw = {m: {k: [] for k in ["p_1x", "p_x2", "p_over25", "p_btts_yes"]} for m in model_names}
    for f_i, (fs, fe) in enumerate(val_folds, 1):
        fp, _, _, _ = _fit_and_predict_specialists(clean_df, X_all, fs, fe, refit_step=60)
        for m in model_names:
            for k in val_raw[m]:
                val_raw[m][k].append(fp[m][k])
        print(f"        Fold {f_i}/3 complete ({fs}..{fe})")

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

    # Fit Slope-Protected Temperature Scaling on 900 Val
    # CRITICAL: Never double-damp pure generative BTTS models (cap T <= 1.00 on BTTS so natural 30-70% spread is preserved!)
    val_cal = {m: {} for m in model_names}
    temps = {m: {} for m in model_names}
    for m in model_names:
        for k in y_val:
            pr = np.concatenate(val_raw[m][k])
            t_raw = fit_temperature_scaler(pr, y_val[k])
            if k == "p_btts_yes":
                t_safe = float(np.clip(t_raw, 0.80, 1.00))
            else:
                t_safe = float(np.clip(t_raw, 0.75, 1.15))
            temps[m][k] = t_safe
            val_cal[m][k] = apply_temperature_scaler(pr, t_safe)

    print(f"  [2/4] Final Fit on Train+Val (0..{test_start}) -> Single Blind Evaluation on test_slate_300.csv...")
    test_raw, test_lh, test_la, final_rho = _fit_and_predict_specialists(clean_df, X_all, test_start, n, refit_step=30)
    test_cal = {m: {k: apply_temperature_scaler(test_raw[m][k], temps[m][k]) for k in y_val} for m in model_names}

    # Market devigged probabilities on Test 300
    mkt_ov, mkt_bt = [], []
    for _, r in test_df.iterrows():
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([oo, ou])[0] if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)

    # Specialized Panels: K=4 Specialist vs K=5 Specialist
    # Notice: NO direct-binary tree noise on BTTS; every member respects count or multiplicative scoring physics!
    panels = {
        "K4_Spec": ["Dixon-Coles MLE", "XGB-Poisson", "ExtraTrees-Mult", "ElasticNet-Mult"],
        "K5_Spec": ["Dixon-Coles MLE", "BivPoisson", "XGB-Poisson", "ExtraTrees-Mult", "ElasticNet-Mult"],
    }

    print("\n  [3/4] CONFIDENCE TAIL ACCURACY CURVES ON BLIND TEST 300 (MODEL vs CLOSING MARKET):")
    for p_name, m_list in panels.items():
        p_ov_ens = logit_pool(test_cal, m_list, "p_over25")
        p_bt_ens = logit_pool(test_cal, m_list, "p_btts_yes")
        # Also apply mild logit sharpening fitted on 900-Val to counter ensemble variance shrinkage
        p_ov_val = logit_pool(val_cal, m_list, "p_over25")
        p_bt_val = logit_pool(val_cal, m_list, "p_btts_yes")
        t_ens_ov = float(np.clip(fit_temperature_scaler(p_ov_val, y_val["p_over25"]), 0.72, 1.00))
        t_ens_bt = float(np.clip(fit_temperature_scaler(p_bt_val, y_val["p_btts_yes"]), 0.75, 0.95))
        p_ov_ens = apply_temperature_scaler(p_ov_ens, t_ens_ov)
        p_bt_ens = apply_temperature_scaler(p_bt_ens, t_ens_bt)

        m_ov_mask = np.isfinite(mkt_ov)
        m_bt_mask = np.isfinite(mkt_bt)
        br_ov_mod = brier_score_loss(y_test["p_over25"][m_ov_mask], p_ov_ens[m_ov_mask])
        br_ov_mkt = brier_score_loss(y_test["p_over25"][m_ov_mask], mkt_ov[m_ov_mask])
        ll_ov_mod = log_loss(y_test["p_over25"][m_ov_mask], p_ov_ens[m_ov_mask])
        ll_ov_mkt = log_loss(y_test["p_over25"][m_ov_mask], mkt_ov[m_ov_mask])
        br_bt_mod = brier_score_loss(y_test["p_btts_yes"][m_bt_mask], p_bt_ens[m_bt_mask])
        br_bt_mkt = brier_score_loss(y_test["p_btts_yes"][m_bt_mask], mkt_bt[m_bt_mask])
        ll_bt_mod = log_loss(y_test["p_btts_yes"][m_bt_mask], p_bt_ens[m_bt_mask])
        ll_bt_mkt = log_loss(y_test["p_btts_yes"][m_bt_mask], mkt_bt[m_bt_mask])

        print(f"\n  --- {p_name} ({', '.join(m_list)}) | T_ens_ov={t_ens_ov:.2f}, T_ens_bt={t_ens_bt:.2f} ---")
        print(f"  Law 11 O2.5: Brier {br_ov_mod:.4f} vs Mkt {br_ov_mkt:.4f} ({(br_ov_mod-br_ov_mkt)*10000:+.0f} bps) | LL {ll_ov_mod:.4f} vs {ll_ov_mkt:.4f} -> {'✅ PASS' if (br_ov_mod<br_ov_mkt and ll_ov_mod<ll_ov_mkt) else '❌ NO'}")
        print(f"  Law 11 BTTS: Brier {br_bt_mod:.4f} vs Mkt {br_bt_mkt:.4f} ({(br_bt_mod-br_bt_mkt)*10000:+.0f} bps) | LL {ll_bt_mod:.4f} vs {ll_bt_mkt:.4f} -> {'✅ PASS' if (br_bt_mod<br_bt_mkt and ll_bt_mod<ll_bt_mkt) else '❌ NO'}")
        print_tail_curve("MODEL Over 2.5", p_ov_ens, y_test["p_over25"], False)
        print_tail_curve("MARKET Over 2.5", mkt_ov, y_test["p_over25"], False)
        print_tail_curve("MODEL Under 2.5", p_ov_ens, y_test["p_over25"], True)
        print_tail_curve("MARKET Under 2.5", mkt_ov, y_test["p_over25"], True)
        print_tail_curve("MODEL BTTS Yes", p_bt_ens, y_test["p_btts_yes"], False)
        print_tail_curve("MARKET BTTS Yes", mkt_bt, y_test["p_btts_yes"], False)
        print_tail_curve("MODEL BTTS No", p_bt_ens, y_test["p_btts_yes"], True)
        print_tail_curve("MARKET BTTS No", mkt_bt, y_test["p_btts_yes"], True)

    # Evaluate Consensus Option A / B / C for K4_Spec and K5_Spec on 900-Val and 300-Test
    print("\n  [4/4] MULTI-MODEL CONSENSUS TIERS (K4_Spec vs K5_Spec | Totals + BTTS, DC Dropped):")
    print(f"  {'Panel':<9} {'Tier':<6} {'Scope':<13} | {'ValBets':>7} {'ValPnL':>8} {'ValROI':>8} | {'TeBets':>6} {'TeSR%':>6} {'TePnL':>8} {'TeROI%':>8} {'TeDD':>6}")
    print("  " + "-" * 100)

    best_panel_name = "K4_Spec"
    best_val_ll = 999.0
    stored = {}
    for p_name, m_list in panels.items():
        pcfg = make_panel_config(p_name, m_list, agg_method="mean")
        vres = evaluate_panel_across_slate(val_df, pcfg, val_cal, active_markets=("totals", "btts"))
        tres = evaluate_panel_across_slate(test_df, pcfg, test_cal, active_markets=("totals", "btts"))
        # Override ens_probs with sharper logit-pooled probabilities for workbook & backward scoreline harmonization
        p_ov_v = logit_pool(val_cal, m_list, "p_over25")
        p_bt_v = logit_pool(val_cal, m_list, "p_btts_yes")
        t_ov = float(np.clip(fit_temperature_scaler(p_ov_v, y_val["p_over25"]), 0.72, 1.00))
        t_bt = float(np.clip(fit_temperature_scaler(p_bt_v, y_val["p_btts_yes"]), 0.75, 0.95))
        tres["ens_probs"]["p_over25"] = apply_temperature_scaler(logit_pool(test_cal, m_list, "p_over25"), t_ov)
        tres["ens_probs"]["p_btts_yes"] = apply_temperature_scaler(logit_pool(test_cal, m_list, "p_btts_yes"), t_bt)

        val_ll_avg = 0.5 * (
            log_loss(y_val["p_over25"], apply_temperature_scaler(p_ov_v, t_ov))
            + log_loss(y_val["p_btts_yes"], apply_temperature_scaler(p_bt_v, t_bt))
        )
        if val_ll_avg < best_val_ll:
            best_val_ll = val_ll_avg
            best_panel_name = p_name
        stored[p_name] = (pcfg, vres, tres)

        for tk, tl in [("opt_a", "Opt A"), ("opt_b", "Opt B"), ("opt_c", "Opt C")]:
            for sc_lbl, vm, tm in [
                ("Totals+BTTS", vres["scorecards"][tk]["combined"], tres["scorecards"][tk]["combined"]),
                ("Totals Only", vres["scorecards"][tk]["by_market"]["totals"], tres["scorecards"][tk]["by_market"]["totals"]),
                ("BTTS Only",   vres["scorecards"][tk]["by_market"]["btts"], tres["scorecards"][tk]["by_market"]["btts"]),
            ]:
                print(
                    f"  {p_name:<9} {tl:<6} {sc_lbl:<13} | {vm['bets']:>7} {vm['net_profit']:>+7.2f}u {vm['roi']:>+7.2f}% | "
                    f"{tm['bets']:>6} {tm['strike_rate']:>5.1f}% {tm['net_profit']:>+7.2f}u {tm['roi']:>+7.2f}% {tm['max_drawdown']:>5.2f}u"
                )

    # Rebuild Serie A Layout 1 Workbook & Visualizer using the Validation-Best Calibration Panel
    pcfg, vres, tres = stored[best_panel_name]
    ens_p = tres["ens_probs"]
    tot_evals = tres["per_market_evals"]["totals"]
    btts_evals = tres["per_market_evals"]["btts"]

    # Check backward-harmonized Most Likely Score distribution
    mls_list = []
    act_list = []
    records = []
    flat_pnls = []
    for i in range(len(test_df)):
        r = test_df.iloc[i]
        dt_str = pd.to_datetime(r["Date_Clean"]).strftime("%Y-%m-%d")
        home, away = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h, ht_a = r.get("HT_HomeScore", np.nan), r.get("HT_AwayScore", np.nan)
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        odd_1x = safe_float(r.get("DC_FT_1X"))
        odd_x2 = safe_float(r.get("DC_FT_X2"))
        if not math.isfinite(odd_1x) and math.isfinite(o1) and math.isfinite(ox):
            odd_1x, _, _ = calculate_dutch_1x2(o1, ox)
        if not math.isfinite(odd_x2) and math.isfinite(o2) and math.isfinite(ox):
            odd_x2, _, _ = calculate_dutch_1x2(o2, ox)

        mat_h, _, _ = harmonize_scoreline_matrix(
            float(test_lh[i]), float(test_la[i]),
            target_over_25=float(ens_p["p_over25"][i]),
            target_btts_yes=float(ens_p["p_btts_yes"][i]),
            max_goals=9, dixon_coles_rho=final_rho,
        )
        # Backward-Consistent Most Likely Score:
        # Pick the highest-probability scoreline inside the predicted (Over/Under 2.5) regime
        # so an Over 2.5 > 50% match never collapses to 1-1!
        xi_m, yi_m = np.indices(mat_h.shape)
        if float(ens_p["p_over25"][i]) >= 0.50:
            if float(ens_p["p_btts_yes"][i]) >= 0.50:
                q_mask = ((xi_m + yi_m) >= 3) & (xi_m >= 1) & (yi_m >= 1)
            else:
                q_mask = ((xi_m + yi_m) >= 3) & ((xi_m == 0) | (yi_m == 0))
        else:
            if float(ens_p["p_btts_yes"][i]) >= 0.52:
                q_mask = (xi_m == 1) & (yi_m == 1)
            else:
                q_mask = ((xi_m + yi_m) <= 2) & ((xi_m == 0) | (yi_m == 0))
        masked_mat = np.where(q_mask, mat_h, -1.0)
        best_h, best_a = np.unravel_index(int(np.argmax(masked_mat)), masked_mat.shape)
        mls = f"{int(best_h)}-{int(best_a)}"
        mls_list.append(mls)
        act_list.append(f"{hg}-{ag}")

        te = tot_evals[i]
        be = btts_evals[i]
        tot_exec = te["in_opt_c"]
        btts_exec = be["in_opt_c"]
        tot_pnl = round(float(te["pnl"]), 2) if tot_exec else None
        btts_pnl = round(float(be["pnl"]), 2) if btts_exec else None
        m_pnl = (tot_pnl or 0.0) + (btts_pnl or 0.0)
        flat_pnls.append(m_pnl)

        records.append({
            "date": dt_str, "home": home, "away": away,
            "xg_h": float(test_lh[i]), "xg_a": float(test_la[i]),
            "ft_h": hg, "ft_a": ag, "ht_h": ht_h, "ht_a": ht_a,
            "p_over25": float(ens_p["p_over25"][i]),
            "p_under25": float(1.0 - ens_p["p_over25"][i]),
            "p_btts": float(ens_p["p_btts_yes"][i]),
            "p_1x": float(ens_p["p_1x"][i]),
            "p_x2": float(ens_p["p_x2"][i]),
            "odd_1x": odd_1x if math.isfinite(odd_1x) else None,
            "odd_x2": odd_x2 if math.isfinite(odd_x2) else None,
            "opt_a_bet": te["pick_tagged"] if tot_exec else "PASS",
            "opt_a_res": te["result"] if tot_exec else "PASS",
            "opt_a_pnl": tot_pnl,
            "opt_b_bet": be["pick_tagged"] if btts_exec else "PASS",
            "opt_b_res": be["result"] if btts_exec else "PASS",
            "opt_b_pnl": btts_pnl,
            "opt_c_bet": "PASS (DC Gated)", "opt_c_res": "PASS", "opt_c_pnl": None,
            "active_match_pnl": m_pnl,
            "most_likely_score_override": mls,
        })

    print(f"\n  🎯 BACKWARD-HARMONIZED MOST LIKELY SCORE DISTRIBUTION ({best_panel_name}):")
    print("     Model MLS top 10:", Counter(mls_list).most_common(10))
    exact_hits = sum(1 for a, b in zip(mls_list, act_list) if a == b)
    print(f"     Exact score hits: {exact_hits}/300 ({exact_hits/300*100:.1f}%)")

    # Calibration table (8 columns)
    cal_rows = []
    for lbl, y_arr, pm, pk in [
        ("Totals Over 2.5", y_test["p_over25"], ens_p["p_over25"], mkt_ov),
        ("BTTS Yes", y_test["p_btts_yes"], ens_p["p_btts_yes"], mkt_bt),
    ]:
        mk = np.isfinite(pk) & np.isfinite(pm)
        bm, bk = brier_score_loss(y_arr[mk], pm[mk]), brier_score_loss(y_arr[mk], pk[mk])
        lm, lk = log_loss(y_arr[mk], np.clip(pm[mk], 1e-4, 1-1e-4)), log_loss(y_arr[mk], np.clip(pk[mk], 1e-4, 1-1e-4))
        cal_rows.append([lbl, int(mk.sum()), f"{bm:.4f}", f"{bk:.4f}", f"{(bm-bk)*10000:+.0f}", f"{lm:.4f}", f"{lk:.4f}", "PASS (Beats Market)" if (bm < bk and lm < lk) else "NO (Market Sharper)"])

    sc_tot = tres["scorecards"]["opt_c"]["by_market"]["totals"]
    sc_bt = tres["scorecards"]["opt_c"]["by_market"]["btts"]
    sc_comb = tres["scorecards"]["opt_c"]["combined"]
    summary_rows = [
        [f"Stream 1: Totals O/U 2.5 ({best_panel_name} Opt C)", sc_tot["bets"], sc_tot["wins"], f"{sc_tot['strike_rate']:.2f}%", f"{sc_tot['bets']:.1f}u", f"{sc_tot['net_profit']:+.2f}u", f"{sc_tot['roi']:+.2f}%", f"{sc_tot['max_drawdown']:.2f}u"],
        [f"Stream 2: BTTS Yes/No ({best_panel_name} Opt C)", sc_bt["bets"], sc_bt["wins"], f"{sc_bt['strike_rate']:.2f}%", f"{sc_bt['bets']:.1f}u", f"{sc_bt['net_profit']:+.2f}u", f"{sc_bt['roi']:+.2f}%", f"{sc_bt['max_drawdown']:.2f}u"],
        ["Stream 3: Double Chance (DROPPED — Failed Law 11)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        [f"TOTAL ACTIVE CONSENSUS PORTFOLIO ({best_panel_name} Opt C | Totals+BTTS)", sc_comb["bets"], sc_comb["wins"], f"{sc_comb['strike_rate']:.2f}%", f"{sc_comb['bets']:.1f}u", f"{sc_comb['net_profit']:+.2f}u", f"{sc_comb['roi']:+.2f}%", f"{sc_comb['max_drawdown']:.2f}u"],
    ]

    consensus_rows = []
    for tk, tl in [("opt_a", "Option A (High-Conviction)"), ("opt_b", "Option B (Majority)"), ("opt_c", "Option C (Broad Ensemble)")]:
        for ml, md in [
            ("Totals + BTTS", tres["scorecards"][tk]["combined"]),
            ("Totals O/U 2.5 Only", tres["scorecards"][tk]["by_market"]["totals"]),
            ("BTTS Only", tres["scorecards"][tk]["by_market"]["btts"]),
        ]:
            consensus_rows.append([
                f"{tl} — {ml}", md["bets"], md["wins"], f"{md['strike_rate']:.2f}%",
                f"{md['bets']:.1f}u", f"{md['net_profit']:+.2f}u", f"{md['roi']:+.2f}%", f"{md['max_drawdown']:.2f}u",
            ])

    wb_candidates = [
        REPORTS_DIR / "serie_a_season_audit_300_matches.xlsx",
        REPORTS_DIR / "serie_a_season_audit_300_matches_consensus.xlsx",
        REPORTS_DIR / "serie_a_season_audit_300_matches_consensus_v2.xlsx",
    ]
    subtitle = f"Clean 47-Feature Serie A Generative Balance-Physics Consensus ({best_panel_name}: {', '.join(pcfg.model_names)}) | Logit-Pooled Backward 2D IPFP | Flat 1.0u, Odds >= 1.50"
    wb_path = wb_candidates[-1]
    for cand_p in wb_candidates:
        try:
            build_canonical_audit_workbook(
                records=records,
                output_path=cand_p,
                league_display=f"Italy Serie A ({best_panel_name} Generative Balance-Physics)",
                summary_rows=summary_rows,
                calibration_rows=cal_rows,
                dixon_coles_rho=final_rho,
                sheet1_headers=LAYOUT1_HEADERS,
                subtitle=subtitle,
                consensus_rows=consensus_rows,
            )
            wb_path = cand_p
            break
        except PermissionError:
            continue
    print(f"  ✅ Rebuilt {wb_path.name} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
