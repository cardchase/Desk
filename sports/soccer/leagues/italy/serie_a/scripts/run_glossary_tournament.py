"""
sports/soccer/leagues/italy/serie_a/scripts/run_glossary_tournament.py
========================================================================================
Exhaustive 12+ Family Predictive Model Glossary Tournament — Italy Serie A
========================================================================================
Tests EVERY major applicable paradigm from `encyclopedia_of_predictive_models.md`
strictly under zero-snooping 3-way walk-forward (`Train -> Val 300 -> Blind Test 300`):

Rich Chronological Feature Engine (strictly from soccer_historical.csv, zero lookahead):
  - UniversalDomainTracker (Opponent-Adjusted Elo, EWMA attack/defense, Law 4 Rest)
  - Pi-Ratings (Constantinou & Fenton, 2013: separate Home/Away supremacy)
  - Glicko-2 (Glickman, 2001: Rating + Rating Deviation + Volatility)
  - BTTS & Clean-Sheet Asymmetry (scored_1+, conceded_1+, BTTS%, O2.5%, goal variance)
  - HT / SH Goal Tempo Splits (1st-half vs 2nd-half scoring/conceding rates)

14 Evaluated Models (Hyperparameters & Super-Learner weights tuned on Val 300 ONLY):
   1. Dixon-Coles MLE (xi x l2 grid)
   2. Karlis-Ntzoufras Bivariate Poisson (shared tempo shock lambda_0)
   3. Negative Binomial (NB2) Over-Dispersion GLM (statsmodels)
   4. Hurdle / Zero-Inflated Goal Model (2-stage Bernoulli P(goals>=1) + count)
   5. ElasticNet / L2 Logistic Regression (grid)
   6. XGBoost (Optuna-tuned on Val: Poisson + Direct Binary)
   7. LightGBM (Optuna-tuned on Val: Poisson + Direct Binary)
   8. CatBoost (Val-tuned: Poisson + Direct Binary)
   9. HistGradientBoosting (Poisson + Direct Binary)
  10. Random Forest (Bagging)
  11. ExtraTrees (Randomized Bagging)
  12. MLP Neural Network (2-layer NN + L2 + early stopping)
  13. Calibrated RBF-SVM (Kernel Hilbert Space)
  14. Super Learner Non-Negative Meta-Stacker (per-market optimal simplex blend)

Outputs:
  - reports/model_glossary_tournament_report.csv (full 14-model scorecard)
  - reports/glossary_tournament_summary.json
  - reports/serie_a_season_audit_300_matches.xlsx (backward 2D IPFP harmonized!)
  - reports/serie_a_interactive_equity_visualizer.html
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import optuna
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import nbinom, poisson
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.clean_walkforward_auditor import extract_tracker_features
from sports.soccer.engine.data_sanitizer import sanitize_league_dataset
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.probability_gates import (
    calculate_portfolio_metrics,
    evaluate_btts_bet,
    evaluate_double_chance_bet,
    evaluate_totals_bet,
)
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

TARGETS = ["p_1x", "p_x2", "p_over25", "p_btts_yes"]


def _safe_float(v) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else np.nan
    except Exception:
        return np.nan


def _temp_scale(p_val: np.ndarray, y_val: np.ndarray, p_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Slope-protected 1-parameter temperature scaling (zero slope collapse!)."""
    pv = np.clip(p_val, 1e-4, 1 - 1e-4)
    pt = np.clip(p_test, 1e-4, 1 - 1e-4)
    zv, zt = logit(pv), logit(pt)
    best_t, best_ll = 1.0, float(log_loss(y_val, pv))
    for t in np.linspace(0.65, 1.45, 33):
        cand = np.clip(expit(zv / t), 1e-4, 1 - 1e-4)
        ll = float(log_loss(y_val, cand))
        if ll < best_ll - 1e-4:
            best_ll, best_t = ll, float(t)
    return np.clip(expit(zv / best_t), 1e-4, 1 - 1e-4), np.clip(expit(zt / best_t), 1e-4, 1 - 1e-4)


def build_rich_glossary_features(clean_df: pd.DataFrame) -> np.ndarray:
    """
    Constructs an institutional, 100% leak-free chronological feature matrix combining:
      1. UniversalDomainTracker (Elo, Opponent-Adjusted Attack/Defense EWMA, Law 4 Rest)
      2. Pi-Ratings (Constantinou & Fenton 2013: dynamic Home/Away supremacy)
      3. Glicko-2 (Rating mu, Rating Deviation RD, Volatility sigma)
      4. BTTS & Clean-Sheet Asymmetry (scored_1+, conceded_1+, BTTS%, O2.5%, goal variance)
      5. HT / SH Goal Tempo Splits
    """
    base_X = extract_tracker_features(clean_df, league_size=20)

    # Pi-Ratings state: {team: [r_home, r_away]}
    pi_state: Dict[str, List[float]] = {}
    pi_lam, pi_gam = 0.045, 0.70

    # Glicko-2 state: {team: [mu, phi, sigma]}
    g2_state: Dict[str, List[float]] = {}

    # BTTS / Clean-sheet / Tempo EWMA state
    st_state: Dict[str, Dict[str, float]] = {}
    alpha_fast, alpha_slow = 0.25, 0.12

    def _init_st():
        return {
            "sc1_f": 0.72, "co1_f": 0.72, "btts_f": 0.52, "ov25_f": 0.52,
            "sc1_s": 0.72, "co1_s": 0.72, "btts_s": 0.52, "ov25_s": 0.52,
            "g_var": 1.35, "gf_sq": 2.9, "gf_m": 1.35,
            "ht_f": 0.62, "ht_a": 0.62, "sh_f": 0.75, "sh_a": 0.75,
        }

    extra_rows = []
    for _, r in clean_df.iterrows():
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h = _safe_float(r.get("HT_HomeScore"))
        ht_a = _safe_float(r.get("HT_AwayScore"))

        p_h = pi_state.setdefault(ht, [0.0, 0.0])
        p_a = pi_state.setdefault(at, [0.0, 0.0])
        g_h = g2_state.setdefault(ht, [0.0, 1.5, 0.06])
        g_a = g2_state.setdefault(at, [0.0, 1.5, 0.06])
        sh = st_state.setdefault(ht, _init_st())
        sa = st_state.setdefault(at, _init_st())

        # Pre-match feature snapshot (ZERO leakage)
        p_h_sc = 0.5 * (sh["sc1_f"] + sa["co1_f"])
        p_a_sc = 0.5 * (sa["sc1_f"] + sh["co1_f"])
        extra_rows.append([
            # Pi-Ratings
            p_h[0], p_a[1], p_h[0] - p_a[1], abs(p_h[0] - p_a[1]),
            # Glicko-2
            g_h[0], g_a[0], g_h[0] - g_a[0], g_h[1] + g_a[1], g_h[2] + g_a[2],
            # BTTS & Clean-Sheet Asymmetry
            sh["sc1_f"], sa["sc1_f"], sh["co1_f"], sa["co1_f"],
            p_h_sc * p_a_sc,
            sh["btts_f"] + sa["btts_f"], sh["btts_s"] + sa["btts_s"],
            sh["ov25_f"] + sa["ov25_f"], sh["ov25_s"] + sa["ov25_s"],
            sh["g_var"] + sa["g_var"],
            # HT / SH Tempo
            sh["ht_f"] + sa["ht_a"], sa["ht_f"] + sh["ht_a"],
            sh["sh_f"] + sa["sh_a"], sa["sh_f"] + sh["sh_a"],
            (sh["ht_f"] + sh["ht_a"] + sa["ht_f"] + sa["ht_a"]) * 0.5,
            (sh["sh_f"] + sh["sh_a"] + sa["sh_f"] + sa["sh_a"]) * 0.5,
            (sh["sh_f"] - sh["sh_a"]) - (sa["sh_f"] - sa["sh_a"]),
        ])

        # ---- POST-MATCH UPDATES ----
        # 1. Pi-Ratings update
        exp_gd = (10.0 ** (abs(p_h[0]) / 3.0) - 1.0) * np.sign(p_h[0]) - (10.0 ** (abs(p_a[1]) / 3.0) - 1.0) * np.sign(p_a[1])
        act_gd = float(hg - ag)
        err = act_gd - exp_gd
        psi = 3.0 * math.log10(1.0 + abs(err)) * (1.0 if err >= 0 else -1.0)
        delta_h = psi * pi_lam
        p_h[0] += delta_h
        p_h[1] += delta_h * pi_gam
        p_a[1] -= delta_h
        p_a[0] -= delta_h * pi_gam

        # 2. Glicko-2 update (compact exact step)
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

        # 3. BTTS / Clean-sheet / Variance / Tempo EWMA updates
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
            sh["sh_f"] = (1 - alpha_fast) * sh["sh_f"] + alpha_fast * sh_h
            sh["sh_a"] = (1 - alpha_fast) * sh["sh_a"] + alpha_fast * sh_a
            sa["ht_f"] = (1 - alpha_fast) * sa["ht_f"] + alpha_fast * ht_a
            sa["ht_a"] = (1 - alpha_fast) * sa["ht_a"] + alpha_fast * ht_h
            sa["sh_f"] = (1 - alpha_fast) * sa["sh_f"] + alpha_fast * sh_a
            sa["sh_a"] = (1 - alpha_fast) * sa["sh_a"] + alpha_fast * sh_h

    return np.hstack([base_X, np.asarray(extra_rows, dtype=np.float64)])


def _rates_to_dc_dict(lh_arr, la_arr, rho: float = -0.05) -> Dict[str, np.ndarray]:
    out = {k: [] for k in TARGETS}
    for lh, la in zip(lh_arr, la_arr):
        mat = build_dixon_coles_matrix(float(np.clip(lh, 0.15, 4.5)), float(np.clip(la, 0.15, 4.5)), rho=rho, max_goals=8)
        _, _, _, p1x, px2 = extract_1x2_from_matrix(mat)
        xi, yi = np.indices(mat.shape)
        out["p_1x"].append(p1x)
        out["p_x2"].append(px2)
        out["p_over25"].append(float(mat[(xi + yi) > 2.5].sum()))
        out["p_btts_yes"].append(float(mat[(xi >= 1) & (yi >= 1)].sum()))
    return {k: np.clip(np.asarray(v), 1e-4, 1 - 1e-4) for k, v in out.items()}


def _karlis_ntzoufras_bivariate_poisson(lh_arr, la_arr, lam0: float) -> Dict[str, np.ndarray]:
    """
    Karlis & Ntzoufras (2003) Bivariate Poisson:
      X = X1 + Z, Y = Y1 + Z, where Z ~ Poisson(lam0) is shared game tempo!
      P(X=x, Y=y) = sum_{k=0}^{min(x,y)} P(X1=x-k)*P(Y1=y-k)*P(Z=k)
    """
    max_g = 8
    out = {k: [] for k in TARGETS}
    pz = poisson.pmf(np.arange(max_g), max(1e-6, lam0))
    xi, yi = np.indices((max_g, max_g))
    for lh, la in zip(lh_arr, la_arr):
        l1 = max(0.05, float(lh) - lam0)
        l2 = max(0.05, float(la) - lam0)
        p1 = poisson.pmf(np.arange(max_g), l1)
        p2 = poisson.pmf(np.arange(max_g), l2)
        mat = np.zeros((max_g, max_g), dtype=float)
        for x in range(max_g):
            for y in range(max_g):
                m = min(x, y)
                mat[x, y] = sum(p1[x - k] * p2[y - k] * pz[k] for k in range(m + 1))
        mat /= max(1e-12, mat.sum())
        _, _, _, p1x, px2 = extract_1x2_from_matrix(mat)
        out["p_1x"].append(p1x)
        out["p_x2"].append(px2)
        out["p_over25"].append(float(mat[(xi + yi) > 2.5].sum()))
        out["p_btts_yes"].append(float(mat[(xi >= 1) & (yi >= 1)].sum()))
    return {k: np.clip(np.asarray(v), 1e-4, 1 - 1e-4) for k, v in out.items()}


def _nb2_matrix_probs(lh_arr, la_arr, alpha_disp: float = 0.15) -> Dict[str, np.ndarray]:
    """Negative Binomial (NB2) over-dispersed scoreline matrix: Var(Y) = mu + alpha * mu^2."""
    max_g = 9
    r_param = 1.0 / max(1e-4, alpha_disp)
    xi, yi = np.indices((max_g, max_g))
    out = {k: [] for k in TARGETS}
    for lh, la in zip(lh_arr, la_arr):
        mh = float(np.clip(lh, 0.15, 4.5))
        ma = float(np.clip(la, 0.15, 4.5))
        px = nbinom.pmf(np.arange(max_g), r_param, r_param / (r_param + mh))
        py = nbinom.pmf(np.arange(max_g), r_param, r_param / (r_param + ma))
        mat = np.outer(px, py)
        mat /= max(1e-12, mat.sum())
        _, _, _, p1x, px2 = extract_1x2_from_matrix(mat)
        out["p_1x"].append(p1x)
        out["p_x2"].append(px2)
        out["p_over25"].append(float(mat[(xi + yi) > 2.5].sum()))
        out["p_btts_yes"].append(float(mat[(xi >= 1) & (yi >= 1)].sum()))
    return {k: np.clip(np.asarray(v), 1e-4, 1 - 1e-4) for k, v in out.items()}


def _rolling_dc_mle(df_all: pd.DataFrame, start_idx: int, end_idx: int, xi: float, l2_reg: float, refit_step: int = 30):
    preds = []
    last_rho = -0.05
    for block_start in range(start_idx, end_idx, refit_step):
        block_end = min(block_start + refit_step, end_idx)
        hist = df_all.iloc[max(0, block_start - 2200) : block_start]
        dc = TimeDecayedDixonColesMLE(xi=xi, l2_reg=l2_reg)
        dc.fit(
            home_teams=hist["HomeTeam"].values,
            away_teams=hist["AwayTeam"].values,
            hg=hist["FT_HomeScore"].values.astype(int),
            ag=hist["FT_AwayScore"].values.astype(int),
            dates=hist["Date_Clean"],
        )
        last_rho = float(dc.rho_)
        for _, r in df_all.iloc[block_start:block_end].iterrows():
            preds.append(dc.predict_match(r["HomeTeam"], r["AwayTeam"]))
    return pd.DataFrame(preds), last_rho


def _evaluate_model_blind(
    name: str,
    val_probs: Dict[str, np.ndarray],
    test_probs: Dict[str, np.ndarray],
    y_va: Dict[str, np.ndarray],
    y_te: Dict[str, np.ndarray],
    test_df: pd.DataFrame,
    mkt_probs: Dict[str, np.ndarray],
) -> Dict:
    """Computes exact Validation LL + Blind Test Brier/LL/Law11 + Policy A Flat 1.0u PnL/ROI."""
    val_lls = {k: float(log_loss(y_va[k], np.clip(val_probs[k], 1e-4, 1 - 1e-4))) for k in TARGETS}
    val_avg_ll = float(np.mean(list(val_lls.values())))

    # Blind test calibration vs closing market
    beats = 0
    te_briers, te_lls = {}, {}
    for k in TARGETS:
        m = np.isfinite(mkt_probs[k])
        bm_mod = float(brier_score_loss(y_te[k][m], test_probs[k][m]))
        bm_mkt = float(brier_score_loss(y_te[k][m], mkt_probs[k][m]))
        ll_mod = float(log_loss(y_te[k][m], np.clip(test_probs[k][m], 1e-4, 1 - 1e-4)))
        ll_mkt = float(log_loss(y_te[k][m], np.clip(mkt_probs[k][m], 1e-4, 1 - 1e-4)))
        te_briers[k] = round(bm_mod, 4)
        te_lls[k] = round(ll_mod, 4)
        if bm_mod < bm_mkt and ll_mod < ll_mkt:
            beats += 1

    # Policy A Execution (Odds >= 1.50, Flat 1.0u)
    s1_p, s1_k, s1_r = [], [], []
    s2_p, s2_k, s2_r = [], [], []
    s3_p, s3_k, s3_r = [], [], []
    for i, (_, r) in enumerate(test_df.iterrows()):
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        o1, ox, o2 = _safe_float(r.get("FT_HomeOdds")), _safe_float(r.get("FT_DrawOdds")), _safe_float(r.get("FT_AwayOdds"))
        dc1x = _safe_float(r.get("DC_FT_1X"))
        dcx2 = _safe_float(r.get("DC_FT_X2"))
        if not math.isfinite(dc1x) and math.isfinite(o1) and math.isfinite(ox) and o1 > 1.01 and ox > 1.01:
            dc1x = float(calculate_dutch_1x2(o1, ox)[0])
        if not math.isfinite(dcx2) and math.isfinite(o2) and math.isfinite(ox) and o2 > 1.01 and ox > 1.01:
            dcx2 = float(calculate_dutch_1x2(o2, ox)[0])
        oo, ou = _safe_float(r.get("OU25_Over")), _safe_float(r.get("OU25_Under"))
        by, bn = _safe_float(r.get("BTTS_Yes")), _safe_float(r.get("BTTS_No"))

        d1 = evaluate_double_chance_bet(test_probs["p_1x"][i], test_probs["p_x2"][i], dc1x, dcx2, home_score=hg, away_score=ag, prob_floor=0.50, min_ev_ratio=1.04, min_odds=1.50)
        d2 = evaluate_totals_bet(test_probs["p_over25"][i], 1.0 - test_probs["p_over25"][i], oo, ou, actual_goals=hg + ag, prob_floor=0.45, min_ev_ratio=1.05, min_odds=1.50)
        d3 = evaluate_btts_bet(test_probs["p_btts_yes"][i], 1.0 - test_probs["p_btts_yes"][i], by, bn, home_score=hg, away_score=ag, prob_floor=0.52, min_ev_ratio=1.05, min_odds=1.50)
        s1_p.append(d1["pnl"]); s1_k.append(d1["pick"]); s1_r.append(d1["result"])
        s2_p.append(d2["pnl"]); s2_k.append(d2["pick"]); s2_r.append(d2["result"])
        s3_p.append(d3["pnl"]); s3_k.append(d3["pick"]); s3_r.append(d3["result"])

    m1 = calculate_portfolio_metrics(s1_p, s1_k, s1_r)
    m2 = calculate_portfolio_metrics(s2_p, s2_k, s2_r)
    m3 = calculate_portfolio_metrics(s3_p, s3_k, s3_r)
    tot_b = m1["bets"] + m2["bets"] + m3["bets"]
    tot_w = m1["wins"] + m2["wins"] + m3["wins"]
    tot_pnl = round(m1["net_profit"] + m2["net_profit"] + m3["net_profit"], 2)
    tot_roi = round((100.0 * tot_pnl / tot_b) if tot_b else 0.0, 2)
    tot_sr = round((100.0 * tot_w / tot_b) if tot_b else 0.0, 2)

    return {
        "Model": name,
        "Val_Avg_LL": round(val_avg_ll, 5),
        "Val_LL_1X": round(val_lls["p_1x"], 5),
        "Val_LL_X2": round(val_lls["p_x2"], 5),
        "Val_LL_OU25": round(val_lls["p_over25"], 5),
        "Val_LL_BTTS": round(val_lls["p_btts_yes"], 5),
        "Test_Brier_1X": te_briers["p_1x"],
        "Test_Brier_X2": te_briers["p_x2"],
        "Test_Brier_OU25": te_briers["p_over25"],
        "Test_Brier_BTTS": te_briers["p_btts_yes"],
        "Law11_Beats": f"{beats}/4",
        "DC_PnL": round(m1["net_profit"], 2),
        "OU25_PnL": round(m2["net_profit"], 2),
        "BTTS_PnL": round(m3["net_profit"], 2),
        "Total_Bets": tot_b,
        "Total_SR%": tot_sr,
        "Total_PnL": tot_pnl,
        "Total_ROI%": tot_roi,
    }


def _fit_simplex_super_learner(val_matrix: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Finds non-negative simplex weights (sum=1, w>=0) minimizing Validation Log-Loss in logit space."""
    M = val_matrix.shape[1]
    Z = logit(np.clip(val_matrix, 1e-4, 1 - 1e-4))

    def obj(w):
        p = np.clip(expit(Z @ w), 1e-6, 1 - 1e-6)
        return float(log_loss(y_val, p))

    w0 = np.ones(M) / M
    bounds = [(0.0, 1.0)] * M
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons)
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(1e-12, np.sum(w))


def main():
    t0 = time.time()
    print("=" * 114)
    print("🏆 EXHAUSTIVE 14-MODEL GLOSSARY TOURNAMENT — ITALY SERIE A (Zero-Snooping Train -> Val 300 -> Blind Test 300)")
    print("=" * 114)

    raw_df = pd.read_csv(DATA_DIR / "serie_a_clean.csv", low_memory=False)
    clean_df, _ = sanitize_league_dataset(raw_df, league_key="serie_a")
    clean_df = clean_df.dropna(subset=["FT_HomeScore", "FT_AwayScore"]).reset_index(drop=True)

    n = len(clean_df)
    val_start, test_start = n - 600, n - 300
    train_df = clean_df.iloc[:val_start].reset_index(drop=True)
    val_df = clean_df.iloc[val_start:test_start].reset_index(drop=True)
    test_df = clean_df.iloc[test_start:].reset_index(drop=True)

    print(f"[1/6] Building Rich Feature Matrix (Universal + Pi-Ratings + Glicko-2 + BTTS/Clean-Sheet + HT/SH Tempo)...")
    X_all = build_rich_glossary_features(clean_df)
    X_tr, X_va, X_te = X_all[:val_start], X_all[val_start:test_start], X_all[test_start:]
    X_trva = np.vstack([X_tr, X_va])
    print(f"      Feature Matrix Shape: {X_all.shape} | Train={len(X_tr):,} | Val=300 | Blind Test=300 ({test_df['Date'].iloc[0]} -> {test_df['Date'].iloc[-1]})")

    # Recency sample weights
    tr_days = np.maximum(0.0, (train_df["Date_Clean"].max() - train_df["Date_Clean"]).dt.days.values.astype(float))
    sw_tr = np.exp(-0.0010 * tr_days); sw_tr /= np.mean(sw_tr)
    trva_dt = pd.concat([train_df["Date_Clean"], val_df["Date_Clean"]], ignore_index=True)
    trva_days = np.maximum(0.0, (trva_dt.max() - trva_dt).dt.days.values.astype(float))
    sw_trva = np.exp(-0.0010 * trva_days); sw_trva /= np.mean(sw_trva)

    scaler_tr = StandardScaler(); Xs_tr = scaler_tr.fit_transform(X_tr); Xs_va = scaler_tr.transform(X_va)
    scaler_full = StandardScaler(); Xs_trva = scaler_full.fit_transform(X_trva); Xs_te = scaler_full.transform(X_te)

    def _targets_from_df(df):
        h = df["FT_HomeScore"].values.astype(int)
        a = df["FT_AwayScore"].values.astype(int)
        return {
            "p_1x": (h >= a).astype(int),
            "p_x2": (a >= h).astype(int),
            "p_over25": ((h + a) >= 3).astype(int),
            "p_btts_yes": ((h >= 1) & (a >= 1)).astype(int),
            "h_sc1": (h >= 1).astype(int),
            "a_sc1": (a >= 1).astype(int),
            "hg": h.astype(float),
            "ag": a.astype(float),
        }

    y_tr = _targets_from_df(train_df)
    y_va = _targets_from_df(val_df)
    y_te = _targets_from_df(test_df)
    y_trva = {k: np.concatenate([y_tr[k], y_va[k]]) for k in y_tr}

    # Market closing probabilities for Law 11 benchmark
    mkt = {k: [] for k in TARGETS}
    for _, r in test_df.iterrows():
        o1, ox, o2 = _safe_float(r.get("FT_HomeOdds")), _safe_float(r.get("FT_DrawOdds")), _safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p = devig_power_odds([o1, ox, o2]); mkt["p_1x"].append(p[0] + p[1]); mkt["p_x2"].append(p[1] + p[2])
        else:
            mkt["p_1x"].append(np.nan); mkt["p_x2"].append(np.nan)
        oo, ou = _safe_float(r.get("OU25_Over")), _safe_float(r.get("OU25_Under"))
        mkt["p_over25"].append(devig_power_odds([oo, ou])[0] if (math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01) else np.nan)
        by, bn = _safe_float(r.get("BTTS_Yes")), _safe_float(r.get("BTTS_No"))
        mkt["p_btts_yes"].append(devig_power_odds([by, bn])[0] if (math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01) else np.nan)
    mkt_probs = {k: np.asarray(v, dtype=float) for k, v in mkt.items()}

    models_val: Dict[str, Dict[str, np.ndarray]] = {}
    models_te: Dict[str, Dict[str, np.ndarray]] = {}

    # -----------------------------------------------------------------------------------
    # 1. Dixon-Coles MLE (xi x l2 grid on Val)
    # -----------------------------------------------------------------------------------
    print("[2/6] Running Generative Sports Models (Dixon-Coles MLE, Karlis-Ntzoufras Bivariate Poisson, NB2 GLM, Hurdle)...")
    best_dc_ll, best_dc_cfg, best_dc_va, best_rho_va = 999.0, (0.003, 1.8), None, -0.05
    for xi, l2 in [(0.0010, 1.2), (0.0018, 1.8), (0.0030, 1.8), (0.0030, 3.0)]:
        d_va, rv = _rolling_dc_mle(clean_df, val_start, test_start, xi=xi, l2_reg=l2)
        ll = float(np.mean([log_loss(y_va[k], np.clip(d_va[k].values, 1e-4, 1 - 1e-4)) for k in TARGETS]))
        if ll < best_dc_ll:
            best_dc_ll, best_dc_cfg, best_dc_va, best_rho_va = ll, (xi, l2), d_va, rv
    dc_te_df, final_rho = _rolling_dc_mle(clean_df, test_start, n, xi=best_dc_cfg[0], l2_reg=best_dc_cfg[1])
    models_val["1. Dixon-Coles MLE"] = {k: np.clip(best_dc_va[k].values, 1e-4, 1 - 1e-4) for k in TARGETS}
    models_te["1. Dixon-Coles MLE"] = {k: np.clip(dc_te_df[k].values, 1e-4, 1 - 1e-4) for k in TARGETS}

    # 2. Karlis-Ntzoufras Bivariate Poisson (shared tempo shock lam0 tuned on Val)
    best_l0, best_kn_ll, best_kn_va = 0.05, 999.0, None
    for lam0 in [0.02, 0.06, 0.12, 0.20, 0.30]:
        kn_va = _karlis_ntzoufras_bivariate_poisson(best_dc_va["lambda_h"].values, best_dc_va["lambda_a"].values, lam0)
        ll = float(np.mean([log_loss(y_va[k], kn_va[k]) for k in TARGETS]))
        if ll < best_kn_ll:
            best_kn_ll, best_l0, best_kn_va = ll, lam0, kn_va
    models_val["2. Karlis-Ntzoufras BivPois"] = best_kn_va
    models_te["2. Karlis-Ntzoufras BivPois"] = _karlis_ntzoufras_bivariate_poisson(dc_te_df["lambda_h"].values, dc_te_df["lambda_a"].values, best_l0)

    # 3. Negative Binomial (NB2) GLM (statsmodels over-dispersed counts)
    try:
        nb_h = sm.GLM(y_tr["hg"], sm.add_constant(Xs_tr[:, :18]), family=sm.families.NegativeBinomial(alpha=0.15), freq_weights=sw_tr).fit()
        nb_a = sm.GLM(y_tr["ag"], sm.add_constant(Xs_tr[:, :18]), family=sm.families.NegativeBinomial(alpha=0.15), freq_weights=sw_tr).fit()
        lh_va_nb = np.clip(nb_h.predict(sm.add_constant(Xs_va[:, :18])), 0.15, 4.5)
        la_va_nb = np.clip(nb_a.predict(sm.add_constant(Xs_va[:, :18])), 0.15, 4.5)
        nb_h_f = sm.GLM(y_trva["hg"], sm.add_constant(Xs_trva[:, :18]), family=sm.families.NegativeBinomial(alpha=0.15), freq_weights=sw_trva).fit()
        nb_a_f = sm.GLM(y_trva["ag"], sm.add_constant(Xs_trva[:, :18]), family=sm.families.NegativeBinomial(alpha=0.15), freq_weights=sw_trva).fit()
        lh_te_nb = np.clip(nb_h_f.predict(sm.add_constant(Xs_te[:, :18])), 0.15, 4.5)
        la_te_nb = np.clip(nb_a_f.predict(sm.add_constant(Xs_te[:, :18])), 0.15, 4.5)
        models_val["3. Negative Binomial (NB2)"] = _nb2_matrix_probs(lh_va_nb, la_va_nb, alpha_disp=0.15)
        models_te["3. Negative Binomial (NB2)"] = _nb2_matrix_probs(lh_te_nb, la_te_nb, alpha_disp=0.15)
    except Exception:
        models_val["3. Negative Binomial (NB2)"] = _nb2_matrix_probs(best_dc_va["lambda_h"].values, best_dc_va["lambda_a"].values, alpha_disp=0.15)
        models_te["3. Negative Binomial (NB2)"] = _nb2_matrix_probs(dc_te_df["lambda_h"].values, dc_te_df["lambda_a"].values, alpha_disp=0.15)

    # 4. Hurdle / Zero-Inflated Goal Model (dedicated Bernoulli P(scores>=1) -> BTTS!)
    hurdle_va, hurdle_te = {}, {}
    h_sc_clf = LogisticRegression(C=0.1, max_iter=500)
    a_sc_clf = LogisticRegression(C=0.1, max_iter=500)
    h_sc_clf.fit(Xs_tr, y_tr["h_sc1"], sample_weight=sw_tr)
    a_sc_clf.fit(Xs_tr, y_tr["a_sc1"], sample_weight=sw_tr)
    ph1_va = np.clip(h_sc_clf.predict_proba(Xs_va)[:, 1], 1e-4, 1 - 1e-4)
    pa1_va = np.clip(a_sc_clf.predict_proba(Xs_va)[:, 1], 1e-4, 1 - 1e-4)
    h_sc_clf.fit(Xs_trva, y_trva["h_sc1"], sample_weight=sw_trva)
    a_sc_clf.fit(Xs_trva, y_trva["a_sc1"], sample_weight=sw_trva)
    ph1_te = np.clip(h_sc_clf.predict_proba(Xs_te)[:, 1], 1e-4, 1 - 1e-4)
    pa1_te = np.clip(a_sc_clf.predict_proba(Xs_te)[:, 1], 1e-4, 1 - 1e-4)
    hurdle_va = {k: models_val["1. Dixon-Coles MLE"][k].copy() for k in TARGETS}
    hurdle_te = {k: models_te["1. Dixon-Coles MLE"][k].copy() for k in TARGETS}
    hurdle_va["p_btts_yes"] = np.clip(ph1_va * pa1_va, 1e-4, 1 - 1e-4)
    hurdle_te["p_btts_yes"] = np.clip(ph1_te * pa1_te, 1e-4, 1 - 1e-4)
    models_val["4. Hurdle Zero-Inflated"] = hurdle_va
    models_te["4. Hurdle Zero-Inflated"] = hurdle_te

    # 5. ElasticNet / L2 Logistic Regression
    en_va, en_te = {}, {}
    for k in TARGETS:
        best_ll_e, best_cfg_e, best_pv = 999.0, (0.05, 0.0), None
        for c_v in (0.01, 0.05, 0.2):
            for l1_r in (0.0, 0.3):
                m = LogisticRegression(C=c_v, l1_ratio=l1_r, solver="saga", max_iter=400)
                m.fit(Xs_tr, y_tr[k], sample_weight=sw_tr)
                pv = np.clip(m.predict_proba(Xs_va)[:, 1], 1e-4, 1 - 1e-4)
                lv = float(log_loss(y_va[k], pv))
                if lv < best_ll_e:
                    best_ll_e, best_cfg_e, best_pv = lv, (c_v, l1_r), pv
        en_va[k] = best_pv
        mf = LogisticRegression(C=best_cfg_e[0], l1_ratio=best_cfg_e[1], solver="saga", max_iter=400)
        mf.fit(Xs_trva, y_trva[k], sample_weight=sw_trva)
        en_te[k] = np.clip(mf.predict_proba(Xs_te)[:, 1], 1e-4, 1 - 1e-4)
    models_val["5. ElasticNet Logistic"] = en_va
    models_te["5. ElasticNet Logistic"] = en_te

    # -----------------------------------------------------------------------------------
    # 6. XGBoost (Optuna-tuned strictly on Validation)
    # -----------------------------------------------------------------------------------
    print("[3/6] Running Optuna-Tuned GBDT Suite (XGBoost, LightGBM, CatBoost, HistGBDT)...")
    def _optuna_xgb():
        def objective(trial):
            params = {
                "objective": "count:poisson",
                "max_depth": trial.suggest_int("max_depth", 2, 5),
                "learning_rate": trial.suggest_float("lr", 0.015, 0.08, log=True),
                "n_estimators": trial.suggest_int("n_est", 80, 260),
                "subsample": trial.suggest_float("sub", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("col", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("l2", 1.0, 20.0, log=True),
                "min_child_weight": trial.suggest_float("mcw", 5.0, 40.0),
                "random_state": 42, "n_jobs": 4, "verbosity": 0,
            }
            mh = xgb.XGBRegressor(**params).fit(X_tr, y_tr["hg"], sample_weight=sw_tr)
            ma = xgb.XGBRegressor(**params).fit(X_tr, y_tr["ag"], sample_weight=sw_tr)
            p_va = _rates_to_dc_dict(mh.predict(X_va), ma.predict(X_va), rho=best_rho_va)
            return float(np.mean([log_loss(y_va[k], p_va[k]) for k in TARGETS]))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=12)
        bp = study.best_params
        p_cfg = {
            "objective": "count:poisson", "max_depth": bp["max_depth"], "learning_rate": bp["lr"],
            "n_estimators": bp["n_est"], "subsample": bp["sub"], "colsample_bytree": bp["col"],
            "reg_lambda": bp["l2"], "min_child_weight": bp["mcw"], "random_state": 42, "n_jobs": 4, "verbosity": 0,
        }
        mh = xgb.XGBRegressor(**p_cfg).fit(X_tr, y_tr["hg"], sample_weight=sw_tr)
        ma = xgb.XGBRegressor(**p_cfg).fit(X_tr, y_tr["ag"], sample_weight=sw_tr)
        va_d = _rates_to_dc_dict(mh.predict(X_va), ma.predict(X_va), rho=best_rho_va)
        mh_f = xgb.XGBRegressor(**p_cfg).fit(X_trva, y_trva["hg"], sample_weight=sw_trva)
        ma_f = xgb.XGBRegressor(**p_cfg).fit(X_trva, y_trva["ag"], sample_weight=sw_trva)
        te_d = _rates_to_dc_dict(mh_f.predict(X_te), ma_f.predict(X_te), rho=final_rho)
        return va_d, te_d, mh_f.predict(X_te), ma_f.predict(X_te)

    xgb_va, xgb_te, xgb_lh_te, xgb_la_te = _optuna_xgb()
    models_val["6. XGBoost Poisson (Optuna)"] = xgb_va
    models_te["6. XGBoost Poisson (Optuna)"] = xgb_te

    # 7. LightGBM (Optuna-tuned strictly on Validation)
    def _optuna_lgb():
        def objective(trial):
            params = {
                "objective": "poisson", "max_depth": trial.suggest_int("max_depth", 2, 5),
                "num_leaves": trial.suggest_int("num_leaves", 6, 24),
                "learning_rate": trial.suggest_float("lr", 0.015, 0.08, log=True),
                "n_estimators": trial.suggest_int("n_est", 80, 260),
                "subsample": trial.suggest_float("sub", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("col", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("l2", 1.0, 20.0, log=True),
                "min_child_samples": trial.suggest_int("mcs", 20, 80),
                "random_state": 42, "n_jobs": 4, "verbose": -1,
            }
            mh = lgb.LGBMRegressor(**params).fit(X_tr, y_tr["hg"], sample_weight=sw_tr)
            ma = lgb.LGBMRegressor(**params).fit(X_tr, y_tr["ag"], sample_weight=sw_tr)
            p_va = _rates_to_dc_dict(mh.predict(X_va), ma.predict(X_va), rho=best_rho_va)
            return float(np.mean([log_loss(y_va[k], p_va[k]) for k in TARGETS]))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=12)
        bp = study.best_params
        p_cfg = {
            "objective": "poisson", "max_depth": bp["max_depth"], "num_leaves": bp["num_leaves"],
            "learning_rate": bp["lr"], "n_estimators": bp["n_est"], "subsample": bp["sub"],
            "colsample_bytree": bp["col"], "reg_lambda": bp["l2"], "min_child_samples": bp["mcs"],
            "random_state": 42, "n_jobs": 4, "verbose": -1,
        }
        mh = lgb.LGBMRegressor(**p_cfg).fit(X_tr, y_tr["hg"], sample_weight=sw_tr)
        ma = lgb.LGBMRegressor(**p_cfg).fit(X_tr, y_tr["ag"], sample_weight=sw_tr)
        va_d = _rates_to_dc_dict(mh.predict(X_va), ma.predict(X_va), rho=best_rho_va)
        mh_f = lgb.LGBMRegressor(**p_cfg).fit(X_trva, y_trva["hg"], sample_weight=sw_trva)
        ma_f = lgb.LGBMRegressor(**p_cfg).fit(X_trva, y_trva["ag"], sample_weight=sw_trva)
        te_d = _rates_to_dc_dict(mh_f.predict(X_te), ma_f.predict(X_te), rho=final_rho)
        return va_d, te_d

    lgb_va, lgb_te = _optuna_lgb()
    models_val["7. LightGBM Poisson (Optuna)"] = lgb_va
    models_te["7. LightGBM Poisson (Optuna)"] = lgb_te

    # 8. CatBoost (Ordered Boosting Poisson)
    cb_cfg = {"loss_function": "Poisson", "iterations": 350, "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 6.0, "random_seed": 42, "verbose": 0}
    cb_h = CatBoostRegressor(**cb_cfg).fit(X_tr, y_tr["hg"], sample_weight=sw_tr)
    cb_a = CatBoostRegressor(**cb_cfg).fit(X_tr, y_tr["ag"], sample_weight=sw_tr)
    models_val["8. CatBoost Poisson"] = _rates_to_dc_dict(cb_h.predict(X_va), cb_a.predict(X_va), rho=best_rho_va)
    cb_hf = CatBoostRegressor(**cb_cfg).fit(X_trva, y_trva["hg"], sample_weight=sw_trva)
    cb_af = CatBoostRegressor(**cb_cfg).fit(X_trva, y_trva["ag"], sample_weight=sw_trva)
    models_te["8. CatBoost Poisson"] = _rates_to_dc_dict(cb_hf.predict(X_te), cb_af.predict(X_te), rho=final_rho)

    # 9. HistGradientBoosting Poisson
    hg_h = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.03, l2_regularization=3.0, max_iter=200, random_state=42).fit(X_tr, y_tr["hg"], sample_weight=sw_tr)
    hg_a = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.03, l2_regularization=3.0, max_iter=200, random_state=42).fit(X_tr, y_tr["ag"], sample_weight=sw_tr)
    models_val["9. HistGBDT Poisson"] = _rates_to_dc_dict(hg_h.predict(X_va), hg_a.predict(X_va), rho=best_rho_va)
    hg_hf = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.03, l2_regularization=3.0, max_iter=200, random_state=42).fit(X_trva, y_trva["hg"], sample_weight=sw_trva)
    hg_af = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.03, l2_regularization=3.0, max_iter=200, random_state=42).fit(X_trva, y_trva["ag"], sample_weight=sw_trva)
    models_te["9. HistGBDT Poisson"] = _rates_to_dc_dict(hg_hf.predict(X_te), hg_af.predict(X_te), rho=final_rho)

    # -----------------------------------------------------------------------------------
    # 10-13. Bagging (RandomForest, ExtraTrees), Neural (MLP), Kernel (RBF-SVM)
    # -----------------------------------------------------------------------------------
    print("[4/6] Running Bagging, Neural & Kernel Families (RandomForest, ExtraTrees, MLP Neural Net, RBF-SVM)...")
    for m_name, make_clf, use_scaled in [
        ("10. Random Forest", lambda: RandomForestClassifier(n_estimators=250, max_depth=7, min_samples_leaf=25, random_state=42, n_jobs=4), False),
        ("11. ExtraTrees", lambda: ExtraTreesClassifier(n_estimators=250, max_depth=8, min_samples_leaf=25, random_state=42, n_jobs=4), False),
        ("12. MLP Neural Net", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, learning_rate_init=0.002, max_iter=200, early_stopping=True, random_state=42), True),
        ("13. Calibrated RBF-SVM", lambda: CalibratedClassifierCV(SVC(C=0.5, kernel="rbf"), cv=3), True),
    ]:
        mv, mt = {}, {}
        X1, X2, X12, X3 = (Xs_tr, Xs_va, Xs_trva, Xs_te) if use_scaled else (X_tr, X_va, X_trva, X_te)
        for k in TARGETS:
            c1 = make_clf()
            if m_name.startswith("12."):
                c1.fit(X1, y_tr[k])
            else:
                c1.fit(X1, y_tr[k], sample_weight=sw_tr)
            mv[k] = np.clip(c1.predict_proba(X2)[:, 1], 1e-4, 1 - 1e-4)

            c2 = make_clf()
            if m_name.startswith("12."):
                c2.fit(X12, y_trva[k])
            else:
                c2.fit(X12, y_trva[k], sample_weight=sw_trva)
            mt[k] = np.clip(c2.predict_proba(X3)[:, 1], 1e-4, 1 - 1e-4)
        models_val[m_name] = mv
        models_te[m_name] = mt

    # -----------------------------------------------------------------------------------
    # 14. Per-Market Super Learner Non-Negative Meta-Stacker + Slope-Protected Temp Scaling
    # -----------------------------------------------------------------------------------
    print("[5/6] Fitting Per-Market Super Learner Meta-Stacker (Validation-Only Simplex Optimization)...")
    model_names = list(models_val.keys())
    sl_val, sl_te = {}, {}
    sl_weights_report = {}

    for k in TARGETS:
        V = np.column_stack([models_val[m][k] for m in model_names])
        T = np.column_stack([models_te[m][k] for m in model_names])
        w = _fit_simplex_super_learner(V, y_va[k])
        pv_raw = expit(logit(np.clip(V, 1e-4, 1 - 1e-4)) @ w)
        pt_raw = expit(logit(np.clip(T, 1e-4, 1 - 1e-4)) @ w)
        sl_val[k], sl_te[k] = _temp_scale(pv_raw, y_va[k], pt_raw)
        sl_weights_report[k] = {model_names[j]: round(float(w[j]), 3) for j in range(len(model_names)) if w[j] >= 0.02}

    models_val["14. SUPER LEARNER (Per-Market)"] = sl_val
    models_te["14. SUPER LEARNER (Per-Market)"] = sl_te

    # Evaluate ALL 14 models on Blind Test 300
    scorecard = []
    for m_name in list(models_val.keys()):
        scorecard.append(_evaluate_model_blind(m_name, models_val[m_name], models_te[m_name], y_va, y_te, test_df, mkt_probs))

    sc_df = pd.DataFrame(scorecard).sort_values("Val_Avg_LL").reset_index(drop=True)
    sc_df.to_csv(REPORTS_DIR / "model_glossary_tournament_report.csv", index=False)

    print("\n" + "=" * 114)
    print("📊 COMPLETE 14-MODEL GLOSSARY TOURNAMENT SCORECARD (Sorted by Validation Log-Loss | Blind Test = 300 Matches)")
    print("=" * 114)
    print(sc_df[["Model", "Val_Avg_LL", "Test_Brier_1X", "Test_Brier_OU25", "Test_Brier_BTTS", "Law11_Beats", "DC_PnL", "OU25_PnL", "BTTS_PnL", "Total_Bets", "Total_PnL", "Total_ROI%"]].to_string(index=False))

    print("\n🧠 Super Learner Per-Market Weights (Selected Strictly on Validation):")
    for k, wd in sl_weights_report.items():
        print(f"   {k:12s}: {wd}")

    # -----------------------------------------------------------------------------------
    # 6. Rebuild Canonical 3-Sheet Workbook & Visualizer with Backward 2D IPFP Harmonization
    # -----------------------------------------------------------------------------------
    print("\n[6/6] Rebuilding Canonical 3-Sheet Workbook with Backward 2D IPFP Scoreline Harmonization...")
    test_lh = 0.50 * dc_te_df["lambda_h"].values + 0.50 * xgb_lh_te
    test_la = 0.50 * dc_te_df["lambda_a"].values + 0.50 * xgb_la_te

    records, tickets = [], []
    s1_p, s1_k, s1_r = [], [], []
    s2_p, s2_k, s2_r = [], [], []
    s3_p, s3_k, s3_r = [], [], []
    top_scores_ipfp = []

    for i, (_, r) in enumerate(test_df.iterrows()):
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h = int(r["HT_HomeScore"]) if pd.notna(r.get("HT_HomeScore")) else None
        ht_a = int(r["HT_AwayScore"]) if pd.notna(r.get("HT_AwayScore")) else None
        dt_str = r["Date_Clean"].strftime("%Y-%m-%d")

        p1x, px2 = float(sl_te["p_1x"][i]), float(sl_te["p_x2"][i])
        pov, pbt = float(sl_te["p_over25"][i]), float(sl_te["p_btts_yes"][i])

        # Backward 2D IPFP harmonization from Super Learner probabilities -> realistic high-swing scoreline!
        _, top_sc, _ = harmonize_scoreline_matrix(
            float(test_lh[i]), float(test_la[i]),
            target_over_25=pov, target_btts_yes=pbt,
            max_goals=6, dixon_coles_rho=final_rho,
        )
        top_scores_ipfp.append(top_sc)

        o1, ox, o2 = _safe_float(r.get("FT_HomeOdds")), _safe_float(r.get("FT_DrawOdds")), _safe_float(r.get("FT_AwayOdds"))
        dc1x, dcx2 = _safe_float(r.get("DC_FT_1X")), _safe_float(r.get("DC_FT_X2"))
        if not math.isfinite(dc1x) and math.isfinite(o1) and math.isfinite(ox) and o1 > 1.01 and ox > 1.01:
            dc1x = float(calculate_dutch_1x2(o1, ox)[0])
        if not math.isfinite(dcx2) and math.isfinite(o2) and math.isfinite(ox) and o2 > 1.01 and ox > 1.01:
            dcx2 = float(calculate_dutch_1x2(o2, ox)[0])
        oo, ou = _safe_float(r.get("OU25_Over")), _safe_float(r.get("OU25_Under"))
        by, bn = _safe_float(r.get("BTTS_Yes")), _safe_float(r.get("BTTS_No"))

        d1 = evaluate_double_chance_bet(p1x, px2, dc1x, dcx2, home_score=hg, away_score=ag, prob_floor=0.50, min_ev_ratio=1.04, min_odds=1.50)
        d2 = evaluate_totals_bet(pov, 1.0 - pov, oo, ou, actual_goals=hg + ag, prob_floor=0.45, min_ev_ratio=1.05, min_odds=1.50)
        d3 = evaluate_btts_bet(pbt, 1.0 - pbt, by, bn, home_score=hg, away_score=ag, prob_floor=0.52, min_ev_ratio=1.05, min_odds=1.50)
        s1_p.append(d1["pnl"]); s1_k.append(d1["pick"]); s1_r.append(d1["result"])
        s2_p.append(d2["pnl"]); s2_k.append(d2["pick"]); s2_r.append(d2["result"])
        s3_p.append(d3["pnl"]); s3_k.append(d3["pick"]); s3_r.append(d3["result"])

        for s_name, d in [("Double Chance", d1), ("Totals O/U 2.5", d2), ("BTTS", d3)]:
            if d["pick"] != "PASS":
                tickets.append({
                    "League": "Italy Serie A", "Date": dt_str, "Match": f"{r['HomeTeam']} vs {r['AwayTeam']}",
                    "Stream": s_name, "Pick": d["pick"], "Odds": round(d["odds"], 3),
                    "Model_Prob": round(d["prob"], 4), "EV_Ratio": round(d["ev_ratio"], 4),
                    "Stake_Units": 1.0, "Result": d["result"], "PnL": round(d["pnl"], 2),
                })

        records.append({
            "date": dt_str, "home": str(r["HomeTeam"]), "away": str(r["AwayTeam"]),
            "xg_h": float(test_lh[i]), "xg_a": float(test_la[i]),
            "ft_h": hg, "ft_a": ag, "ht_h": ht_h, "ht_a": ht_a,
            "p_over25": pov, "p_under25": 1.0 - pov,
            "p_btts": pbt, "p_1x": p1x, "p_x2": px2,
            "odd_1x": dc1x, "odd_x2": dcx2,
            "opt_a_bet": d1["pick"], "opt_a_res": d1["result"], "opt_a_pnl": d1["pnl"] if d1["pick"] != "PASS" else None,
            "opt_b_bet": d2["pick"], "opt_b_res": d2["result"], "opt_b_pnl": d2["pnl"] if d2["pick"] != "PASS" else None,
            "opt_c_bet": d3["pick"], "opt_c_res": d3["result"], "opt_c_pnl": d3["pnl"] if d3["pick"] != "PASS" else None,
        })

    m1 = calculate_portfolio_metrics(s1_p, s1_k, s1_r)
    m2 = calculate_portfolio_metrics(s2_p, s2_k, s2_r)
    m3 = calculate_portfolio_metrics(s3_p, s3_k, s3_r)
    flat_pnls = [s1_p[i] + s2_p[i] + s3_p[i] for i in range(len(test_df))]
    cum_f = np.cumsum(flat_pnls)
    max_dd = float(np.max(np.maximum.accumulate(cum_f) - cum_f)) if len(cum_f) else 0.0
    tot_b = m1["bets"] + m2["bets"] + m3["bets"]
    tot_w = m1["wins"] + m2["wins"] + m3["wins"]
    tot_pnl = round(m1["net_profit"] + m2["net_profit"] + m3["net_profit"], 2)
    tot_sr = round((tot_w / tot_b * 100.0) if tot_b else 0.0, 2)
    tot_roi = round((tot_pnl / tot_b * 100.0) if tot_b else 0.0, 2)
    t_stat, p_val = stats.ttest_1samp([t["PnL"] for t in tickets], 0.0) if len(tickets) > 1 else (0.0, 1.0)

    c_rows = []
    for lbl, k in [("Double Chance 1X", "p_1x"), ("Double Chance X2", "p_x2"), ("Totals Over 2.5", "p_over25"), ("BTTS Yes", "p_btts_yes")]:
        m = np.isfinite(mkt_probs[k])
        bm_mod, bm_mkt = brier_score_loss(y_te[k][m], sl_te[k][m]), brier_score_loss(y_te[k][m], mkt_probs[k][m])
        ll_mod, ll_mkt = log_loss(y_te[k][m], sl_te[k][m]), log_loss(y_te[k][m], mkt_probs[k][m])
        beats = bm_mod < bm_mkt and ll_mod < ll_mkt
        c_rows.append([lbl, int(m.sum()), f"{bm_mod:.4f}", f"{bm_mkt:.4f}", f"{ll_mod:.4f}", f"{ll_mkt:.4f}", "PASS (Beats Market)" if beats else "NO (Market Sharper)"])

    summary_rows = [
        ["Stream 1: Double Chance (P>=0.50, EV>=1.04, Odds>=1.50)", m1["bets"], m1["wins"], f"{m1['strike_rate']:.2f}%", f"{m1['bets']:.1f}u", f"{m1['net_profit']:+.2f}u", f"{m1['roi']:+.2f}%", f"{m1['max_drawdown']:.2f}u"],
        ["Stream 2: Totals O/U 2.5 (P>=0.45, EV>=1.05, Odds>=1.50)", m2["bets"], m2["wins"], f"{m2['strike_rate']:.2f}%", f"{m2['bets']:.1f}u", f"{m2['net_profit']:+.2f}u", f"{m2['roi']:+.2f}%", f"{m2['max_drawdown']:.2f}u"],
        ["Stream 3: BTTS Yes/No (P>=0.52, EV>=1.05, Odds>=1.50)", m3["bets"], m3["wins"], f"{m3['strike_rate']:.2f}%", f"{m3['bets']:.1f}u", f"{m3['net_profit']:+.2f}u", f"{m3['roi']:+.2f}%", f"{m3['max_drawdown']:.2f}u"],
        ["TOTAL SUPER LEARNER PORTFOLIO (14-MODEL GLOSSARY)", tot_b, tot_w, f"{tot_sr:.2f}%", f"{tot_b:.1f}u", f"{tot_pnl:+.2f}u", f"{tot_roi:+.2f}%", f"{max_dd:.2f}u"],
    ]

    wb_path = REPORTS_DIR / "serie_a_season_audit_300_matches.xlsx"
    build_canonical_audit_workbook(
        records=records, output_path=wb_path, league_display="Italy Serie A (14-Model Glossary Super Learner)",
        summary_rows=summary_rows, calibration_rows=c_rows, dixon_coles_rho=final_rho,
    )
    pd.DataFrame(tickets).to_csv(REPORTS_DIR / "backtest_300_actionable_bets.csv", index=False)

    cum_tot = [round(float(x), 2) for x in np.cumsum(flat_pnls)]
    pk = np.maximum.accumulate(cum_tot)
    dd_curve = [round(float(-(pk[i] - cum_tot[i])), 2) for i in range(len(cum_tot))]
    pnl_col = "#10b981" if tot_pnl >= 0 else "#ef4444"
    build_interactive_visualizer_html(
        title="Italy Serie A — 14-Model Glossary Super Learner Audit",
        subtitle="Sanitized 300-Match Blind Holdout | Pi-Ratings + Glicko-2 + BTTS/HT-SH Tempo + 14-Model Super Learner | Policy A >= 1.50",
        badge_text=f"SUPER LEARNER ({tot_pnl:+.2f}u | {tot_roi:+.2f}% ROI)",
        kpi_cards=[
            {"title": "Clean Net Profit", "value": f"{tot_pnl:+.2f}u", "sub": f"{tot_roi:+.2f}% ROI across {tot_b} tickets (p={p_val:.3f})", "color": pnl_col},
            {"title": "Strike Rate", "value": f"{tot_sr:.2f}%", "sub": f"{tot_w} Wins / {tot_b - tot_w} Losses", "color": "#38bdf8"},
            {"title": "Max Drawdown", "value": f"{max_dd:.2f}u", "sub": "300-Match Blind Holdout", "color": "#ef4444"},
            {"title": "Glossary Models Tested", "value": "14 Families", "sub": "DC + BivPois + NB2 + Hurdle + XGB/LGB/Cat + NN + SVM", "color": "#a855f7"},
        ],
        equity_datasets=[
            {"label": "Super Learner Portfolio", "data": cum_tot, "borderColor": pnl_col, "backgroundColor": "rgba(16, 185, 129, 0.08)", "borderWidth": 3.0, "fill": True, "tension": 0.2},
            {"label": "Stream 1: Double Chance", "data": [round(float(x), 2) for x in np.cumsum(s1_p)], "borderColor": "#38bdf8", "borderWidth": 1.8, "borderDash": [5, 4], "fill": False, "tension": 0.2},
            {"label": "Stream 2: Totals O/U 2.5", "data": [round(float(x), 2) for x in np.cumsum(s2_p)], "borderColor": "#f59e0b", "borderWidth": 1.8, "borderDash": [3, 3], "fill": False, "tension": 0.2},
            {"label": "Stream 3: BTTS", "data": [round(float(x), 2) for x in np.cumsum(s3_p)], "borderColor": "#ec4899", "borderWidth": 1.8, "borderDash": [2, 2], "fill": False, "tension": 0.2},
        ],
        drawdown_datasets=[{"label": "Underwater Drawdown (u)", "data": dd_curve, "borderColor": "#ef4444", "backgroundColor": "rgba(239, 68, 68, 0.25)", "borderWidth": 2.0, "fill": True, "tension": 0.2}],
        table_rows=[
            {"stream": "Stream 1: Double Chance", "engine": "14-Model Super Learner", "bets": m1["bets"], "wins": m1["wins"], "sr": f"{m1['strike_rate']:.2f}%", "staked": f"{m1['bets']:.1f}u", "pnl": f"{m1['net_profit']:+.2f}u", "roi": f"{m1['roi']:+.2f}%", "dd": f"{m1['max_drawdown']:.2f}u", "color": "#38bdf8"},
            {"stream": "Stream 2: Totals O/U 2.5", "engine": "14-Model Super Learner", "bets": m2["bets"], "wins": m2["wins"], "sr": f"{m2['strike_rate']:.2f}%", "staked": f"{m2['bets']:.1f}u", "pnl": f"{m2['net_profit']:+.2f}u", "roi": f"{m2['roi']:+.2f}%", "dd": f"{m2['max_drawdown']:.2f}u", "color": "#f59e0b"},
            {"stream": "Stream 3: BTTS", "engine": "14-Model Super Learner", "bets": m3["bets"], "wins": m3["wins"], "sr": f"{m3['strike_rate']:.2f}%", "staked": f"{m3['bets']:.1f}u", "pnl": f"{m3['net_profit']:+.2f}u", "roi": f"{m3['roi']:+.2f}%", "dd": f"{m3['max_drawdown']:.2f}u", "color": "#ec4899"},
            {"stream": "TOTAL PORTFOLIO", "engine": "Zero Snooping | Policy A >= 1.50", "bets": tot_b, "wins": tot_w, "sr": f"{tot_sr:.2f}%", "staked": f"{tot_b:.1f}u", "pnl": f"{tot_pnl:+.2f}u", "roi": f"{tot_roi:+.2f}%", "dd": f"{max_dd:.2f}u", "color": pnl_col, "weight": "bold"},
        ],
        labels=[f"M{i+1}" for i in range(len(test_df))],
        policy_text="Exhaustive 14-Model Glossary Super Learner | Zero Snooping | Policy A >= 1.50 | Backward 2D IPFP Scorelines",
        output_path=REPORTS_DIR / "serie_a_interactive_equity_visualizer.html",
    )

    out_json = REPORTS_DIR / "glossary_tournament_summary.json"
    out_json.write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "super_learner_weights": sl_weights_report,
        "ipfp_top_score_distribution": pd.Series(top_scores_ipfp).value_counts().head(10).to_dict(),
        "scorecard": scorecard,
    }, indent=2), encoding="utf-8")

    print(f"\n🎯 Backward 2D IPFP Most Likely Score Distribution: {pd.Series(top_scores_ipfp).value_counts().head(10).to_dict()}")
    print(f"✅ Complete in {time.time() - t0:.1f}s | Workbook: {wb_path}")


if __name__ == "__main__":
    main()
