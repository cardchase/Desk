"""
sports/soccer/leagues/italy/run_italy_consensus_pipeline.py
========================================================================================
Italy Serie A & Serie B — Multi-Model Orthogonal Consensus Pipeline (4-Model vs 5-Model)
========================================================================================
Implements:
  1. Enriched ~69-feature chronological engine (ZERO leakage):
       - UniversalDomainTracker (21 features: Opponent-Adjusted Elo, EWMA, Law 4 Rest)
       - Glossary Ratings & Tempo (26 features: Pi-Ratings, Glicko-2, BTTS/CS, HT/SH)
       - football-data.co.uk Shot/SOT/Corner/Discipline/xG-Proxy Physics (22 features)
  2. Strict Multi-Fold Zero-Snooping Chronological Validation:
       - 3 expanding chronological folds x 300 matches = 900 OOS Validation matches
       - Latest 300 matches (`test_slate_300.csv`) locked & touched ONCE at the end
  3. 7 Orthogonal Model Families with Slope-Protected Temperature Scaling (on 900 Val):
       - Dixon-Coles MLE, XGBoost Poisson+Bin, LightGBM Poisson+Bin,
         ExtraTrees, ElasticNet, Calibrated RBF-SVM, MLP Neural Net
  4. Head-to-head benchmark of K=4 vs K=5 Orthogonal Consensus Panels across
     Option A (High-Conviction), Option B (Majority), Option C (Broad Ensemble),
     focusing on Totals O/U 2.5 & BTTS (Double Chance dropped when failing Law 11).
  5. Rebuilds Layout 1 Canonical 3-Sheet Excel Audit Workbooks & Interactive Visualizers
     for both Italy Serie A and Italy Serie B.
========================================================================================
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
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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
)
from sports.soccer.engine.visualizer_builder import build_interactive_visualizer_html
from sports.soccer.engine.workbook_standardizer import build_canonical_audit_workbook
from sports.soccer.scripts.ingest_football_data_uk import merge_fduk_with_historical

FDUK_PARQUET = WORKSPACE_ROOT / "sports/soccer/data/football_data_uk/football_data_uk_master.parquet"
ITALY_ROOT = WORKSPACE_ROOT / "sports/soccer/leagues/italy"

LEAGUE_CONFIGS = {
    "serie_a": {
        "display": "Italy Serie A",
        "div_code": "I1",
        "dir": ITALY_ROOT / "serie_a",
        "clean_csv": "serie_a_clean.csv",
        "wb_name": "serie_a_season_audit_300_matches.xlsx",
        "html_name": "serie_a_interactive_equity_visualizer.html",
        "league_size": 20,
    },
    "serie_b": {
        "display": "Italy Serie B",
        "div_code": "I2",
        "dir": ITALY_ROOT / "serie_b",
        "clean_csv": "serie_b_clean.csv",
        "wb_name": "serie_b_season_audit_300_matches.xlsx",
        "html_name": "serie_b_interactive_equity_visualizer.html",
        "league_size": 20,
    },
}

PANEL_DEFS = {
    "K4_Core": ["Dixon-Coles MLE", "XGBoost", "ExtraTrees", "ElasticNet"],
    "K5_SVM":  ["Dixon-Coles MLE", "XGBoost", "ExtraTrees", "ElasticNet", "RBF-SVM"],
    "K5_MLP":  ["Dixon-Coles MLE", "XGBoost", "ExtraTrees", "ElasticNet", "MLP"],
    "K5_LGBM": ["Dixon-Coles MLE", "XGBoost", "ExtraTrees", "ElasticNet", "LightGBM"],
}

LAYOUT1_HEADERS = [
    "Match #", "Date", "Home Team", "Away Team", "Exp xG H (λH)", "Exp xG A (λA)",
    "Attack Threat Balance Bar", "Most Likely Score", "Actual Score",
    "Over 2.5 Prob %", "Under 2.5 Prob %", "BTTS Yes Prob %",
    "P(DC 1X)", "P(DC X2)", "Odds 1X", "Odds X2",
    "Totals O/U 2.5 Bet", "BTTS Bet", "DC Bet (Gated)",
    "Totals Result", "BTTS Result", "DC Result",
    "Totals PnL", "BTTS PnL", "DC PnL", "Cumulative PnL",
]


def build_enriched_italy_features(merged_df: pd.DataFrame, league_size: int = 20) -> np.ndarray:
    """
    Constructs a 100% leak-free chronological ~69-feature matrix combining:
      1. UniversalDomainTracker (21 features)
      2. Pi-Ratings + Glicko-2 + BTTS/CS + HT/SH Tempo (26 features)
      3. football-data.co.uk Shots/SOT/Corners/Discipline/xG-Proxy Physics (22 features)
    """
    base_X = extract_tracker_features(merged_df, league_size=league_size)

    pi_state: Dict[str, List[float]] = {}
    pi_lam, pi_gam = 0.045, 0.70
    g2_state: Dict[str, List[float]] = {}
    st_state: Dict[str, Dict[str, float]] = {}
    fduk_state: Dict[str, Dict[str, float]] = {}
    alpha_fast, alpha_slow = 0.25, 0.12

    def _init_st():
        return {
            "sc1_f": 0.72, "co1_f": 0.72, "btts_f": 0.52, "ov25_f": 0.50,
            "sc1_s": 0.72, "co1_s": 0.72, "btts_s": 0.52, "ov25_s": 0.50,
            "g_var": 1.35, "gf_sq": 2.8, "gf_m": 1.30,
            "ht_f": 0.60, "ht_a": 0.60, "sh_f": 0.72, "sh_a": 0.72,
        }

    def _init_fduk():
        return {
            "sh_f": 12.2, "sh_a": 12.2,
            "sot_f": 4.2, "sot_a": 4.2,
            "cor_f": 5.0, "cor_a": 5.0,
            "xgp_f": 1.35, "xgp_a": 1.35,
            "xgp_s_f": 1.35, "xgp_s_a": 1.35,
            "fin_res": 0.0,
            "disc": 2.4, "fls": 13.0,
        }

    extra_rows = []
    for _, r in merged_df.iterrows():
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h = safe_float(r.get("HT_HomeScore"))
        ht_a = safe_float(r.get("HT_AwayScore"))

        p_h = pi_state.setdefault(ht, [0.0, 0.0])
        p_a = pi_state.setdefault(at, [0.0, 0.0])
        g_h = g2_state.setdefault(ht, [0.0, 1.5, 0.06])
        g_a = g2_state.setdefault(at, [0.0, 1.5, 0.06])
        sh = st_state.setdefault(ht, _init_st())
        sa = st_state.setdefault(at, _init_st())
        fh = fduk_state.setdefault(ht, _init_fduk())
        fa = fduk_state.setdefault(at, _init_fduk())

        # Pre-match feature snapshot (ZERO leakage)
        p_h_sc = 0.5 * (sh["sc1_f"] + sa["co1_f"])
        p_a_sc = 0.5 * (sa["sc1_f"] + sh["co1_f"])

        # FDUK shot/SOT/corner/xG-proxy pre-match expectations
        exp_h_sh = 0.5 * (fh["sh_f"] + fa["sh_a"])
        exp_a_sh = 0.5 * (fa["sh_f"] + fh["sh_a"])
        exp_h_sot = 0.5 * (fh["sot_f"] + fa["sot_a"])
        exp_a_sot = 0.5 * (fa["sot_f"] + fh["sot_a"])
        exp_h_xgp = 0.5 * (fh["xgp_f"] + fa["xgp_a"])
        exp_a_xgp = 0.5 * (fa["xgp_f"] + fh["xgp_a"])
        exp_h_xgp_s = 0.5 * (fh["xgp_s_f"] + fa["xgp_s_a"])
        exp_a_xgp_s = 0.5 * (fa["xgp_s_f"] + fh["xgp_s_a"])
        exp_cor_tot = 0.5 * (fh["cor_f"] + fa["cor_a"] + fa["cor_f"] + fh["cor_a"])
        h_acc = fh["sot_f"] / max(1.0, fh["sh_f"])
        a_acc = fa["sot_f"] / max(1.0, fa["sh_f"])

        extra_rows.append([
            # Pi-Ratings (4)
            p_h[0], p_a[1], p_h[0] - p_a[1], abs(p_h[0] - p_a[1]),
            # Glicko-2 (5)
            g_h[0], g_a[0], g_h[0] - g_a[0], g_h[1] + g_a[1], g_h[2] + g_a[2],
            # BTTS & Clean-Sheet Asymmetry (10)
            sh["sc1_f"], sa["sc1_f"], sh["co1_f"], sa["co1_f"],
            p_h_sc * p_a_sc,
            sh["btts_f"] + sa["btts_f"], sh["btts_s"] + sa["btts_s"],
            sh["ov25_f"] + sa["ov25_f"], sh["ov25_s"] + sa["ov25_s"],
            sh["g_var"] + sa["g_var"],
            # HT / SH Tempo (7)
            sh["ht_f"] + sa["ht_a"], sa["ht_f"] + sh["ht_a"],
            sh["sh_f"] + sa["sh_a"], sa["sh_f"] + sh["sh_a"],
            (sh["ht_f"] + sh["ht_a"] + sa["ht_f"] + sa["ht_a"]) * 0.5,
            (sh["sh_f"] + sh["sh_a"] + sa["sh_f"] + sa["sh_a"]) * 0.5,
            (sh["sh_f"] - sh["sh_a"]) - (sa["sh_f"] - sa["sh_a"]),
            # FDUK Shot / SOT / Corner / xG-Proxy / Discipline Physics (22)
            exp_h_sh, exp_a_sh, exp_h_sh + exp_a_sh, exp_h_sh - exp_a_sh,
            exp_h_sot, exp_a_sot, exp_h_sot + exp_a_sot, exp_h_sot - exp_a_sot,
            h_acc, a_acc,
            exp_h_xgp, exp_a_xgp, exp_h_xgp + exp_a_xgp, min(exp_h_xgp, exp_a_xgp),
            exp_h_xgp_s + exp_a_xgp_s, min(exp_h_xgp_s, exp_a_xgp_s),
            fh["fin_res"], fa["fin_res"], fh["fin_res"] + fa["fin_res"],
            exp_cor_tot, fh["disc"] + fa["disc"], fh["fls"] + fa["fls"],
        ])

        # ---- POST-MATCH UPDATES ----
        # 1. Pi-Ratings
        exp_gd = (10.0 ** (abs(p_h[0]) / 3.0) - 1.0) * np.sign(p_h[0]) - (10.0 ** (abs(p_a[1]) / 3.0) - 1.0) * np.sign(p_a[1])
        err = float(hg - ag) - exp_gd
        psi = 3.0 * math.log10(1.0 + abs(err)) * (1.0 if err >= 0 else -1.0)
        delta_h = psi * pi_lam
        p_h[0] += delta_h
        p_h[1] += delta_h * pi_gam
        p_a[1] -= delta_h
        p_a[0] -= delta_h * pi_gam

        # 2. Glicko-2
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

        # 3. BTTS / Clean-sheet / Variance / Tempo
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

        # 4. FDUK Shot / SOT / Corner / xG-Proxy / Discipline post-match update
        f_hs, f_as = safe_float(r.get("FDUK_HS")), safe_float(r.get("FDUK_AS"))
        f_hst, f_ast = safe_float(r.get("FDUK_HST")), safe_float(r.get("FDUK_AST"))
        f_hc, f_ac = safe_float(r.get("FDUK_HC")), safe_float(r.get("FDUK_AC"))
        f_hxg, f_axg = safe_float(r.get("FDUK_HxG")), safe_float(r.get("FDUK_AxG"))
        f_hf, f_af = safe_float(r.get("FDUK_HF")), safe_float(r.get("FDUK_AF"))
        f_hy, f_ay = safe_float(r.get("FDUK_HY")), safe_float(r.get("FDUK_AY"))
        f_hr, f_ar = safe_float(r.get("FDUK_HR")), safe_float(r.get("FDUK_AR"))

        if math.isfinite(f_hs) and math.isfinite(f_as) and math.isfinite(f_hst) and math.isfinite(f_ast):
            hc_v = f_hc if math.isfinite(f_hc) else 5.0
            ac_v = f_ac if math.isfinite(f_ac) else 5.0
            # Use true HxG/AxG when available (2026-27), otherwise shot-based xG proxy
            h_xg_obs = f_hxg if math.isfinite(f_hxg) else (0.30 * f_hst + 0.04 * max(0.0, f_hs - f_hst) + 0.025 * hc_v)
            a_xg_obs = f_axg if math.isfinite(f_axg) else (0.30 * f_ast + 0.04 * max(0.0, f_as - f_ast) + 0.025 * ac_v)

            for fs, sh_f, sh_a, sot_f, sot_a, cor_f, cor_a, xg_f, xg_a, gf in [
                (fh, f_hs, f_as, f_hst, f_ast, hc_v, ac_v, h_xg_obs, a_xg_obs, hg),
                (fa, f_as, f_hs, f_ast, f_hst, ac_v, hc_v, a_xg_obs, h_xg_obs, ag),
            ]:
                fs["sh_f"] = (1 - alpha_fast) * fs["sh_f"] + alpha_fast * sh_f
                fs["sh_a"] = (1 - alpha_fast) * fs["sh_a"] + alpha_fast * sh_a
                fs["sot_f"] = (1 - alpha_fast) * fs["sot_f"] + alpha_fast * sot_f
                fs["sot_a"] = (1 - alpha_fast) * fs["sot_a"] + alpha_fast * sot_a
                fs["cor_f"] = (1 - alpha_fast) * fs["cor_f"] + alpha_fast * cor_f
                fs["cor_a"] = (1 - alpha_fast) * fs["cor_a"] + alpha_fast * cor_a
                fs["xgp_f"] = (1 - alpha_fast) * fs["xgp_f"] + alpha_fast * xg_f
                fs["xgp_a"] = (1 - alpha_fast) * fs["xgp_a"] + alpha_fast * xg_a
                fs["xgp_s_f"] = (1 - alpha_slow) * fs["xgp_s_f"] + alpha_slow * xg_f
                fs["xgp_s_a"] = (1 - alpha_slow) * fs["xgp_s_a"] + alpha_slow * xg_a
                fs["fin_res"] = (1 - alpha_slow) * fs["fin_res"] + alpha_slow * (gf - xg_f)

        if math.isfinite(f_hy) and math.isfinite(f_ay):
            hr_v = f_hr if math.isfinite(f_hr) else 0.0
            ar_v = f_ar if math.isfinite(f_ar) else 0.0
            fh["disc"] = (1 - alpha_fast) * fh["disc"] + alpha_fast * (f_hy + 2.5 * hr_v)
            fa["disc"] = (1 - alpha_fast) * fa["disc"] + alpha_fast * (f_ay + 2.5 * ar_v)
        if math.isfinite(f_hf) and math.isfinite(f_af):
            fh["fls"] = (1 - alpha_fast) * fh["fls"] + alpha_fast * f_hf
            fa["fls"] = (1 - alpha_fast) * fa["fls"] + alpha_fast * f_af

    return np.hstack([base_X, np.asarray(extra_rows, dtype=np.float32)])


def _rates_to_probs(lh_arr: np.ndarray, la_arr: np.ndarray, rho: float) -> Dict[str, np.ndarray]:
    p1x, px2, pov, pbt = [], [], [], []
    for lh, la in zip(lh_arr, la_arr):
        m = build_dixon_coles_matrix(float(lh), float(la), rho=rho, max_goals=9)
        _, _, _, v1x, vx2 = extract_1x2_from_matrix(m)
        xi, yi = np.indices(m.shape)
        p1x.append(v1x)
        px2.append(vx2)
        pov.append(float(m[(xi + yi) > 2.5].sum()))
        pbt.append(float(m[(xi >= 1) & (yi >= 1)].sum()))
    return {
        "p_1x": np.asarray(p1x, dtype=float),
        "p_x2": np.asarray(px2, dtype=float),
        "p_over25": np.asarray(pov, dtype=float),
        "p_btts_yes": np.asarray(pbt, dtype=float),
    }


def _fit_and_predict_fold(
    df_all: pd.DataFrame,
    X_all: np.ndarray,
    train_end: int,
    eval_end: int,
    refit_step: int = 50,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], np.ndarray, np.ndarray, float]:
    """
    Fits all 7 orthogonal models strictly on [0, train_end) and predicts [train_end, eval_end).
    ZERO lookahead or leakage.
    """
    tr_df = df_all.iloc[:train_end]
    ev_df = df_all.iloc[train_end:eval_end]

    X_tr_raw = X_all[:train_end]
    X_ev_raw = X_all[train_end:eval_end]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_ev = scaler.transform(X_ev_raw)

    y_h = tr_df["FT_HomeScore"].values.astype(float)
    y_a = tr_df["FT_AwayScore"].values.astype(float)
    y_1x = (y_h >= y_a).astype(int)
    y_x2 = (y_a >= y_h).astype(int)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)

    # Exponential recency weighting anchored strictly at train_end
    tr_dates = pd.to_datetime(tr_df["Date_Clean"])
    decay = np.log(2.0) / (2.5 * 365.25)
    sw = np.exp(-decay * (tr_dates.max() - tr_dates).dt.days.clip(lower=0)).values

    preds: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Expanding-Window Time-Decayed Dixon-Coles MLE
    dc_rows = []
    last_rho = -0.08
    for b_start in range(train_end, eval_end, refit_step):
        b_end = min(b_start + refit_step, eval_end)
        hist = df_all.iloc[max(0, b_start - 2600) : b_start]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8)
        dc.fit(
            hist["HomeTeam"].values,
            hist["AwayTeam"].values,
            hist["FT_HomeScore"].values.astype(int),
            hist["FT_AwayScore"].values.astype(int),
            hist["Date_Clean"],
            ref_date=pd.to_datetime(hist["Date_Clean"]).max(),
        )
        last_rho = float(dc.rho_)
        dc_rows.append(dc.predict_dataframe(df_all.iloc[b_start:b_end]))
    dc_df = pd.concat(dc_rows, ignore_index=True)
    dc_lh = np.clip(dc_df["lambda_h"].values, 0.20, 4.50)
    dc_la = np.clip(dc_df["lambda_a"].values, 0.20, 4.50)
    preds["Dixon-Coles MLE"] = _rates_to_probs(dc_lh, dc_la, last_rho)

    # 2. XGBoost (Poisson goal rates -> DC matrix blended 50/50 with direct binary classifiers)
    xgb_rh = xgb.XGBRegressor(
        objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=3.0, min_child_weight=15,
        random_state=42, n_jobs=-1, verbosity=0,
    ).fit(X_tr, y_h, sample_weight=sw)
    xgb_ra = xgb.XGBRegressor(
        objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=3.0, min_child_weight=15,
        random_state=42, n_jobs=-1, verbosity=0,
    ).fit(X_tr, y_a, sample_weight=sw)
    xgb_lh = np.clip(xgb_rh.predict(X_ev), 0.20, 4.50)
    xgb_la = np.clip(xgb_ra.predict(X_ev), 0.20, 4.50)
    xgb_pois = _rates_to_probs(xgb_lh, xgb_la, last_rho)

    xgb_bin = {}
    for key, y_bin in [("p_1x", y_1x), ("p_x2", y_x2), ("p_over25", y_ov), ("p_btts_yes", y_bt)]:
        clf = xgb.XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.80,
            colsample_bytree=0.75, reg_lambda=4.0, min_child_weight=20,
            random_state=42, n_jobs=-1, verbosity=0, eval_metric="logloss",
        ).fit(X_tr, y_bin, sample_weight=sw)
        xgb_bin[key] = 0.55 * xgb_pois[key] + 0.45 * clf.predict_proba(X_ev)[:, 1]
    preds["XGBoost"] = xgb_bin

    # 3. LightGBM (Poisson + Direct Binary blend)
    lgb_rh = lgb.LGBMRegressor(
        objective="poisson", n_estimators=220, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=3.0, min_child_samples=35,
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X_tr, y_h, sample_weight=sw)
    lgb_ra = lgb.LGBMRegressor(
        objective="poisson", n_estimators=220, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.75, reg_lambda=3.0, min_child_samples=35,
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X_tr, y_a, sample_weight=sw)
    lgb_lh = np.clip(lgb_rh.predict(X_ev), 0.20, 4.50)
    lgb_la = np.clip(lgb_ra.predict(X_ev), 0.20, 4.50)
    lgb_pois = _rates_to_probs(lgb_lh, lgb_la, last_rho)

    lgb_bin = {}
    for key, y_bin in [("p_1x", y_1x), ("p_x2", y_x2), ("p_over25", y_ov), ("p_btts_yes", y_bt)]:
        clf = lgb.LGBMClassifier(
            n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.03,
            subsample=0.80, colsample_bytree=0.75, reg_lambda=4.0, min_child_samples=35,
            random_state=42, n_jobs=-1, verbose=-1,
        ).fit(X_tr, y_bin, sample_weight=sw)
        lgb_bin[key] = 0.55 * lgb_pois[key] + 0.45 * clf.predict_proba(X_ev)[:, 1]
    preds["LightGBM"] = lgb_bin

    # 4. ExtraTrees (Randomized Bagging — strong orthogonal Totals performer)
    et_out = {}
    for key, y_bin in [("p_1x", y_1x), ("p_x2", y_x2), ("p_over25", y_ov), ("p_btts_yes", y_bt)]:
        clf = ExtraTreesClassifier(
            n_estimators=350, max_depth=8, min_samples_leaf=22, max_features="sqrt",
            random_state=42, n_jobs=-1,
        ).fit(X_tr, y_bin, sample_weight=sw)
        et_out[key] = clf.predict_proba(X_ev)[:, 1]
    preds["ExtraTrees"] = et_out

    # 5. ElasticNet Logistic Regression (Regularized Linear Boundary)
    en_out = {}
    for key, y_bin in [("p_1x", y_1x), ("p_x2", y_x2), ("p_over25", y_ov), ("p_btts_yes", y_bt)]:
        clf = LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.30, C=0.08, max_iter=400, random_state=42
        ).fit(X_tr, y_bin, sample_weight=sw)
        en_out[key] = clf.predict_proba(X_ev)[:, 1]
    preds["ElasticNet"] = en_out

    # 6. Calibrated RBF-SVM (Kernel Hilbert Space on recent 2,600 matches for speed & relevance)
    svm_start = max(0, train_end - 2600)
    X_svm = X_tr[svm_start:]
    svm_out = {}
    for key, y_bin in [("p_1x", y_1x), ("p_x2", y_x2), ("p_over25", y_ov), ("p_btts_yes", y_bt)]:
        base_svc = SVC(C=0.6, kernel="rbf", gamma="scale", random_state=42)
        clf = CalibratedClassifierCV(base_svc, method="sigmoid", cv=3).fit(X_svm, y_bin[svm_start:])
        svm_out[key] = clf.predict_proba(X_ev)[:, 1]
    preds["RBF-SVM"] = svm_out

    # 7. MLP Neural Network (2-layer NN + L2 + Early Stopping)
    mlp_out = {}
    for key, y_bin in [("p_1x", y_1x), ("p_x2", y_x2), ("p_over25", y_ov), ("p_btts_yes", y_bt)]:
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=0.5, learning_rate_init=0.001,
            early_stopping=True, validation_fraction=0.12, n_iter_no_change=12,
            max_iter=200, random_state=42,
        ).fit(X_tr, y_bin)
        mlp_out[key] = clf.predict_proba(X_ev)[:, 1]
    preds["MLP"] = mlp_out

    # Blend expected goals from Dixon-Coles + XGBoost for Sheet 1 & 2 display
    ens_lh = 0.55 * dc_lh + 0.45 * xgb_lh
    ens_la = 0.55 * dc_la + 0.45 * xgb_la
    return preds, ens_lh, ens_la, last_rho


def _compute_calibration_rows(df: pd.DataFrame, ens_probs: Dict[str, np.ndarray]) -> Tuple[List[List], Dict]:
    hg = df["FT_HomeScore"].values.astype(int)
    ag = df["FT_AwayScore"].values.astype(int)
    y_map = {
        "Double Chance 1X": ((hg >= ag).astype(int), ens_probs["p_1x"]),
        "Double Chance X2": ((ag >= hg).astype(int), ens_probs["p_x2"]),
        "Totals Over 2.5":  (((hg + ag) >= 3).astype(int), ens_probs["p_over25"]),
        "BTTS Yes":         (((hg >= 1) & (ag >= 1)).astype(int), ens_probs["p_btts_yes"]),
    }

    n = len(df)
    mkt = {k: np.full(n, np.nan) for k in y_map}
    for i, (_, r) in enumerate(df.iterrows()):
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p = devig_power_odds([o1, ox, o2])
            mkt["Double Chance 1X"][i] = p[0] + p[1]
            mkt["Double Chance X2"][i] = p[1] + p[2]
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01:
            mkt["Totals Over 2.5"][i] = devig_power_odds([oo, ou])[0]
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01:
            mkt["BTTS Yes"][i] = devig_power_odds([by, bn])[0]

    rows = []
    cal_dict = {}
    for label, (y, pm) in y_map.items():
        pk = mkt[label]
        mask = np.isfinite(pk) & np.isfinite(pm)
        cnt = int(mask.sum())
        if cnt < 20:
            continue
        pm_c = np.clip(pm[mask], 1e-4, 1 - 1e-4)
        pk_c = np.clip(pk[mask], 1e-4, 1 - 1e-4)
        bm_mod = float(brier_score_loss(y[mask], pm_c))
        bm_mkt = float(brier_score_loss(y[mask], pk_c))
        ll_mod = float(log_loss(y[mask], pm_c))
        ll_mkt = float(log_loss(y[mask], pk_c))
        diff_bps = (bm_mod - bm_mkt) * 10000.0
        beats = (bm_mod < bm_mkt) and (ll_mod < ll_mkt)
        cal_dict[label] = {
            "n": cnt,
            "brier_mod": round(bm_mod, 4),
            "brier_mkt": round(bm_mkt, 4),
            "brier_diff_bps": round(diff_bps, 1),
            "ll_mod": round(ll_mod, 4),
            "ll_mkt": round(ll_mkt, 4),
            "beats": bool(beats),
        }
        rows.append([
            label, cnt, f"{bm_mod:.4f}", f"{bm_mkt:.4f}", f"{diff_bps:+.0f}",
            f"{ll_mod:.4f}", f"{ll_mkt:.4f}",
            "PASS (Beats Market)" if beats else "NO (Market Sharper)",
        ])
    return rows, cal_dict


def run_italy_consensus(league_key: str, fduk_df: pd.DataFrame) -> dict:
    t0 = time.time()
    cfg = LEAGUE_CONFIGS[league_key]
    ldir = cfg["dir"]
    data_dir = ldir / "data"
    reports_dir = ldir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 105)
    print(f"🏛️  ITALY MULTI-MODEL CONSENSUS ENGINE: {cfg['display'].upper()} (K=4 vs K=5 | 900-Match Val -> Blind 300 Test)")
    print("=" * 105)

    raw_df = pd.read_csv(data_dir / cfg["clean_csv"], low_memory=False)
    raw_df["Date_Clean"] = pd.to_datetime(raw_df["Date_Clean"])
    raw_df = raw_df.sort_values("Date_Clean").reset_index(drop=True)

    # Merge FDUK shot/SOT/corner/xG physics (strictly chronological)
    merged_df, m_stats = merge_fduk_with_historical(raw_df, fduk_df[fduk_df["Div"] == cfg["div_code"]])
    hs_cov = merged_df["FDUK_HS"].notna().mean() * 100.0 if "FDUK_HS" in merged_df.columns else 0.0
    print(f"  [1/5] Loaded {len(merged_df):,} matches | FDUK Shots/SOT merge coverage: {hs_cov:.1f}% (matched={m_stats['matched_exact'] + m_stats['matched_tol_1d']:,})")

    # Build ~69 enriched zero-leakage features
    X_all = build_enriched_italy_features(merged_df, league_size=cfg["league_size"])
    print(f"  [2/5] Built enriched chronological feature matrix: {X_all.shape}")

    # Strict Multi-Fold Expanding Validation (3 folds x 300 = 900 OOS Val) + Blind 300 Test
    n = len(merged_df)
    test_start = n - 300
    val_folds = [
        (n - 1200, n - 900),
        (n - 900,  n - 600),
        (n - 600,  n - 300),
    ]
    print(f"  [3/5] Running 3-Fold Expanding Validation (900 OOS matches: idx {n-1200}..{n-300}) — Blind Test LOCKED...")

    model_names_all = ["Dixon-Coles MLE", "XGBoost", "LightGBM", "ExtraTrees", "ElasticNet", "RBF-SVM", "MLP"]
    val_raw_preds: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {k: [] for k in ["p_1x", "p_x2", "p_over25", "p_btts_yes"]} for m in model_names_all
    }
    for f_idx, (f_start, f_end) in enumerate(val_folds, 1):
        fp, _, _, _ = _fit_and_predict_fold(merged_df, X_all, f_start, f_end, refit_step=60)
        for m in model_names_all:
            for k in ["p_1x", "p_x2", "p_over25", "p_btts_yes"]:
                val_raw_preds[m][k].append(fp[m][k])
        print(f"        Fold {f_idx}/3 complete ({f_start}..{f_end})")

    val_df = merged_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    test_df = merged_df.iloc[test_start:].copy().reset_index(drop=True)

    # Concatenate 900-match Val predictions & fit Slope-Protected Temperature Scalers on 900 Val matches!
    val_preds_cal: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in model_names_all}
    temps: Dict[str, Dict[str, float]] = {m: {} for m in model_names_all}

    y_val_map = {
        "p_1x": (val_df["FT_HomeScore"].values >= val_df["FT_AwayScore"].values).astype(int),
        "p_x2": (val_df["FT_AwayScore"].values >= val_df["FT_HomeScore"].values).astype(int),
        "p_over25": ((val_df["FT_HomeScore"].values + val_df["FT_AwayScore"].values) >= 3).astype(int),
        "p_btts_yes": ((val_df["FT_HomeScore"].values >= 1) & (val_df["FT_AwayScore"].values >= 1)).astype(int),
    }

    for m in model_names_all:
        for k in ["p_1x", "p_x2", "p_over25", "p_btts_yes"]:
            p_raw = np.concatenate(val_raw_preds[m][k])
            t_opt = fit_temperature_scaler(p_raw, y_val_map[k])
            temps[m][k] = t_opt
            val_preds_cal[m][k] = apply_temperature_scaler(p_raw, t_opt)

    # Refit all 7 models ONCE on [0, test_start) and predict blind test_slate_300
    print(f"  [4/5] Fitting final models on Train+Val (0..{test_start}) -> predicting Blind Test 300 ONCE...")
    test_raw_preds, test_lh, test_la, final_rho = _fit_and_predict_fold(merged_df, X_all, test_start, n, refit_step=30)
    test_preds_cal: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in model_names_all}
    for m in model_names_all:
        for k in ["p_1x", "p_x2", "p_over25", "p_btts_yes"]:
            test_preds_cal[m][k] = apply_temperature_scaler(test_raw_preds[m][k], temps[m][k])

    # Benchmark ALL 4 Panels (K=4 vs K=5) x 3 Tiers (Opt A/B/C) x Market Scopes on 900-match Val AND Blind Test
    benchmark_rows = []
    best_val_score = -999.0
    val_champion = None

    print("\n  [5/5] 900-MATCH VALIDATION BENCHMARK (K=4 vs K=5 | Totals + BTTS, DC Dropped):")
    print(f"  {'Panel':<10} {'Tier':<7} {'Scope':<14} | {'Val Bets':>8} {'Val SR%':>7} {'Val PnL':>8} {'Val ROI%':>8} {'Val DD':>7} | {'Test Bets':>9} {'Test SR%':>8} {'Test PnL':>8} {'Test ROI%':>9} {'Test DD':>7}")
    print("  " + "-" * 124)

    panel_test_results = {}
    for p_name, m_list in PANEL_DEFS.items():
        panel_cfg = make_panel_config(p_name, m_list, agg_method="mean")
        val_res_tb = evaluate_panel_across_slate(val_df, panel_cfg, val_preds_cal, active_markets=("totals", "btts"))
        test_res_tb = evaluate_panel_across_slate(test_df, panel_cfg, test_preds_cal, active_markets=("totals", "btts"))
        # Also run DC diagnostic separately to confirm DC drag
        val_res_dc = evaluate_panel_across_slate(val_df, panel_cfg, val_preds_cal, active_markets=("dc",))
        test_res_dc = evaluate_panel_across_slate(test_df, panel_cfg, test_preds_cal, active_markets=("dc",))

        panel_test_results[p_name] = (panel_cfg, val_res_tb, test_res_tb, val_res_dc, test_res_dc)

        for tier_key, tier_lbl in [("opt_a", "Opt A"), ("opt_b", "Opt B"), ("opt_c", "Opt C")]:
            for scope_lbl, v_m, t_m in [
                ("Totals+BTTS", val_res_tb["scorecards"][tier_key]["combined"], test_res_tb["scorecards"][tier_key]["combined"]),
                ("Totals Only", val_res_tb["scorecards"][tier_key]["by_market"]["totals"], test_res_tb["scorecards"][tier_key]["by_market"]["totals"]),
                ("BTTS Only",   val_res_tb["scorecards"][tier_key]["by_market"]["btts"], test_res_tb["scorecards"][tier_key]["by_market"]["btts"]),
                ("DC (Dropped)", val_res_dc["scorecards"][tier_key]["combined"], test_res_dc["scorecards"][tier_key]["combined"]),
            ]:
                benchmark_rows.append({
                    "League": cfg["display"],
                    "Panel": p_name,
                    "K": panel_cfg.k,
                    "Tier": tier_lbl,
                    "Scope": scope_lbl,
                    "Val_Bets": v_m["bets"], "Val_SR%": v_m["strike_rate"], "Val_PnL": v_m["net_profit"],
                    "Val_ROI%": v_m["roi"], "Val_MaxDD": v_m["max_drawdown"],
                    "Test_Bets": t_m["bets"], "Test_SR%": t_m["strike_rate"], "Test_PnL": t_m["net_profit"],
                    "Test_ROI%": t_m["roi"], "Test_MaxDD": t_m["max_drawdown"],
                })
                if scope_lbl in ("Totals+BTTS", "Totals Only"):
                    print(
                        f"  {p_name:<10} {tier_lbl:<7} {scope_lbl:<14} | "
                        f"{v_m['bets']:>8} {v_m['strike_rate']:>6.1f}% {v_m['net_profit']:>+7.2f}u {v_m['roi']:>+7.2f}% {v_m['max_drawdown']:>6.2f}u | "
                        f"{t_m['bets']:>9} {t_m['strike_rate']:>7.1f}% {t_m['net_profit']:>+7.2f}u {t_m['roi']:>+8.2f}% {t_m['max_drawdown']:>6.2f}u"
                    )
                # Strict Validation-Only Champion Selection (min 45 bets across 900 Val matches, Totals+BTTS or Totals Only)
                if scope_lbl in ("Totals+BTTS", "Totals Only") and v_m["bets"] >= 45:
                    # Optimize Validation ROI with slight preference for higher PnL / lower DD
                    val_obj = v_m["roi"] + 0.15 * v_m["net_profit"] - 0.10 * v_m["max_drawdown"]
                    if val_obj > best_val_score:
                        best_val_score = val_obj
                        val_champion = (p_name, tier_key, tier_lbl, scope_lbl)

    if val_champion is None:
        val_champion = ("K5_SVM", "opt_b", "Opt B", "Totals+BTTS")

    champ_panel_name, champ_tier_key, champ_tier_lbl, champ_scope = val_champion
    champ_panel_cfg, champ_val_res, champ_test_res, _, champ_test_dc = panel_test_results[champ_panel_name]
    print(f"\n  🏆 VALIDATION-SELECTED CHAMPION (ZERO TEST SNOOPING): {champ_panel_name} | {champ_tier_lbl} | {champ_scope}")

    # Save full benchmark CSV
    bm_df = pd.DataFrame(benchmark_rows)
    bm_df.to_csv(reports_dir / "consensus_benchmark_report.csv", index=False)

    # Build Layout 1 Canonical 3-Sheet Excel Audit Workbook for the Validation Champion
    active_markets_champ = ("totals",) if champ_scope == "Totals Only" else ("totals", "btts")
    tier_flag_map = {"opt_a": "in_opt_a", "opt_b": "in_opt_b", "opt_c": "in_opt_c"}
    active_flag = tier_flag_map[champ_tier_key]

    tot_evals = champ_test_res["per_market_evals"]["totals"]
    btts_evals = champ_test_res["per_market_evals"]["btts"]
    ens_p = champ_test_res["ens_probs"]

    records = []
    active_tickets = []
    flat_match_pnls = []
    for i in range(len(test_df)):
        r = test_df.iloc[i]
        dt_str = pd.to_datetime(r["Date_Clean"]).strftime("%Y-%m-%d")
        home, away = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h = r.get("HT_HomeScore", np.nan)
        ht_a = r.get("HT_AwayScore", np.nan)

        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        odd_1x = safe_float(r.get("DC_FT_1X"))
        odd_x2 = safe_float(r.get("DC_FT_X2"))
        if not math.isfinite(odd_1x) and math.isfinite(o1) and math.isfinite(ox):
            odd_1x, _, _ = calculate_dutch_1x2(o1, ox)
        if not math.isfinite(odd_x2) and math.isfinite(o2) and math.isfinite(ox):
            odd_x2, _, _ = calculate_dutch_1x2(o2, ox)

        te = tot_evals[i]
        be = btts_evals[i]

        # Only execute bets clearing the Validation-selected consensus tier & active markets
        tot_exec = te[active_flag] and ("totals" in active_markets_champ)
        btts_exec = be[active_flag] and ("btts" in active_markets_champ)

        tot_bet_str = te["pick_tagged"] if tot_exec else "PASS"
        tot_res_str = te["result"] if tot_exec else "PASS"
        tot_pnl_val = round(float(te["pnl"]), 2) if tot_exec else None

        btts_bet_str = be["pick_tagged"] if btts_exec else "PASS"
        btts_res_str = be["result"] if btts_exec else "PASS"
        btts_pnl_val = round(float(be["pnl"]), 2) if btts_exec else None

        m_pnl = (tot_pnl_val or 0.0) + (btts_pnl_val or 0.0)
        flat_match_pnls.append(m_pnl)

        for exec_ok, ev_obj in [(tot_exec, te), (btts_exec, be)]:
            if exec_ok:
                active_tickets.append({
                    "League": cfg["display"], "Date": dt_str, "Match": f"{home} vs {away}",
                    "Market": ev_obj["market"], "Pick": ev_obj["pick_tagged"],
                    "Tier": ev_obj["tier"], "Votes": f"{ev_obj['votes']}/{ev_obj['panel_k']}",
                    "Odds": ev_obj["odds"], "Model_Prob": ev_obj["prob"], "EV_Ratio": ev_obj["ev_ratio"],
                    "Stake_Units": 1.0, "Result": ev_obj["result"], "PnL": round(float(ev_obj["pnl"]), 2),
                })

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
            "opt_a_bet": tot_bet_str, "opt_a_res": tot_res_str, "opt_a_pnl": tot_pnl_val,
            "opt_b_bet": btts_bet_str, "opt_b_res": btts_res_str, "opt_b_pnl": btts_pnl_val,
            "opt_c_bet": "PASS (DC Gated)", "opt_c_res": "PASS", "opt_c_pnl": None,
            "active_match_pnl": m_pnl,
        })

    # Calibration scorecard on BOTH 900-match Val and Blind Test 300 (8 columns properly aligned!)
    val_cal_rows, val_cal_dict = _compute_calibration_rows(val_df, champ_val_res["ens_probs"])
    cal_rows, cal_dict = _compute_calibration_rows(test_df, ens_p)

    # Sheet 3 Summary Rows (Active Production Portfolio)
    sc_tot = champ_test_res["scorecards"][champ_tier_key]["by_market"]["totals"]
    sc_bt = champ_test_res["scorecards"][champ_tier_key]["by_market"]["btts"]
    sc_dc = champ_test_dc["scorecards"][champ_tier_key]["combined"]
    sc_active = sc_tot if champ_scope == "Totals Only" else champ_test_res["scorecards"][champ_tier_key]["combined"]

    summary_rows = [
        [f"Stream 1: Totals O/U 2.5 ({champ_panel_name} {champ_tier_lbl})", sc_tot["bets"], sc_tot["wins"], f"{sc_tot['strike_rate']:.2f}%", f"{sc_tot['bets']:.1f}u", f"{sc_tot['net_profit']:+.2f}u", f"{sc_tot['roi']:+.2f}%", f"{sc_tot['max_drawdown']:.2f}u"],
        [f"Stream 2: BTTS Yes/No ({'ACTIVE' if 'btts' in active_markets_champ else 'GATED OUT'})", sc_bt["bets"] if 'btts' in active_markets_champ else 0, sc_bt["wins"] if 'btts' in active_markets_champ else 0, f"{sc_bt['strike_rate']:.2f}%" if 'btts' in active_markets_champ else "0.00%", f"{sc_bt['bets'] if 'btts' in active_markets_champ else 0.0:.1f}u", f"{sc_bt['net_profit'] if 'btts' in active_markets_champ else 0.0:+.2f}u", f"{sc_bt['roi'] if 'btts' in active_markets_champ else 0.0:+.2f}%", f"{sc_bt['max_drawdown'] if 'btts' in active_markets_champ else 0.0:.2f}u"],
        [f"Stream 3: Double Chance (DROPPED — Failed Law 11; would be {sc_dc['net_profit']:+.2f}u)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        [f"TOTAL ACTIVE CONSENSUS PORTFOLIO ({champ_panel_name} {champ_tier_lbl} | {champ_scope})", sc_active["bets"], sc_active["wins"], f"{sc_active['strike_rate']:.2f}%", f"{sc_active['bets']:.1f}u", f"{sc_active['net_profit']:+.2f}u", f"{sc_active['roi']:+.2f}%", f"{sc_active['max_drawdown']:.2f}u"],
    ]

    # Sheet 3 Dedicated Multi-Model Consensus Tier Table (Option A vs Option B vs Option C — ZERO overlap)
    consensus_rows = []
    for t_key, t_lbl in [("opt_a", "Option A (High-Conviction)"), ("opt_b", "Option B (Majority)"), ("opt_c", "Option C (Broad Ensemble)")]:
        for m_lbl, m_dict in [
            ("Totals + BTTS", champ_test_res["scorecards"][t_key]["combined"]),
            ("Totals O/U 2.5 Only", champ_test_res["scorecards"][t_key]["by_market"]["totals"]),
            ("BTTS Only", champ_test_res["scorecards"][t_key]["by_market"]["btts"]),
        ]:
            tag = " [SELECTED]" if (t_key == champ_tier_key and ((m_lbl == "Totals O/U 2.5 Only" and champ_scope == "Totals Only") or (m_lbl == "Totals + BTTS" and champ_scope == "Totals+BTTS"))) else ""
            consensus_rows.append([
                f"{t_lbl} — {m_lbl}{tag}",
                m_dict["bets"], m_dict["wins"], f"{m_dict['strike_rate']:.2f}%",
                f"{m_dict['bets']:.1f}u", f"{m_dict['net_profit']:+.2f}u",
                f"{m_dict['roi']:+.2f}%", f"{m_dict['max_drawdown']:.2f}u",
            ])

    wb_path = reports_dir / cfg["wb_name"]
    subtitle = (
        f"Strict 3-Fold Val (900) -> Blind Test (300) | Champion: {champ_panel_name} ({', '.join(champ_panel_cfg.model_names)}) | "
        f"{champ_tier_lbl} ({champ_scope}) | FDUK Shot/SOT/Corner Physics | Flat 1.0u, Odds >= 1.50"
    )
    build_canonical_audit_workbook(
        records=records,
        output_path=wb_path,
        league_display=f"{cfg['display']} ({champ_panel_name} {champ_tier_lbl})",
        summary_rows=summary_rows,
        calibration_rows=cal_rows,
        dixon_coles_rho=final_rho,
        sheet1_headers=LAYOUT1_HEADERS,
        subtitle=subtitle,
        consensus_rows=consensus_rows,
    )

    # Rebuild Interactive Dual-Chart Equity Visualizer (Option A vs Option B vs Option C curves!)
    def _tier_curves(t_flag: str):
        mp = []
        for idx_m in range(len(test_df)):
            val_m = 0.0
            if "totals" in active_markets_champ and tot_evals[idx_m][t_flag]:
                val_m += float(tot_evals[idx_m]["pnl"])
            if "btts" in active_markets_champ and btts_evals[idx_m][t_flag]:
                val_m += float(btts_evals[idx_m]["pnl"])
            mp.append(val_m)
        cc = np.cumsum(mp)
        pk = np.maximum.accumulate(np.insert(cc, 0, 0.0))[1:]
        dd = cc - pk
        return [round(float(x), 2) for x in cc], [round(float(x), 2) for x in dd]

    eq_a, dd_a = _tier_curves("in_opt_a")
    eq_b, dd_b = _tier_curves("in_opt_b")
    eq_c, dd_c = _tier_curves("in_opt_c")
    labels_vis = [f"M{i+1}: {records[i]['date']} {records[i]['home']} v {records[i]['away']}" for i in range(len(records))]

    sc_a = champ_test_res["scorecards"]["opt_a"]["by_market"]["totals"] if champ_scope == "Totals Only" else champ_test_res["scorecards"]["opt_a"]["combined"]
    sc_b = champ_test_res["scorecards"]["opt_b"]["by_market"]["totals"] if champ_scope == "Totals Only" else champ_test_res["scorecards"]["opt_b"]["combined"]
    sc_c = champ_test_res["scorecards"]["opt_c"]["by_market"]["totals"] if champ_scope == "Totals Only" else champ_test_res["scorecards"]["opt_c"]["combined"]

    build_interactive_visualizer_html(
        title=f"{cfg['display']} — {champ_panel_name} Multi-Model Consensus Audit (300 Blind Matches)",
        subtitle=subtitle,
        badge_text=f"VAL CHAMPION: {champ_panel_name} {champ_tier_lbl} ({champ_scope})",
        kpi_cards=[
            {"title": f"Selected ({champ_tier_lbl}) Net PnL", "value": f"{sc_active['net_profit']:+.2f}u", "sub": f"{sc_active['bets']} bets | {sc_active['strike_rate']:.1f}% SR", "color": "#10b981" if sc_active["net_profit"] >= 0 else "#ef4444"},
            {"title": f"Selected ({champ_tier_lbl}) ROI", "value": f"{sc_active['roi']:+.2f}%", "sub": f"Max DD: {sc_active['max_drawdown']:.2f}u", "color": "#38bdf8"},
            {"title": "Option A (High Consensus)", "value": f"{sc_a['net_profit']:+.2f}u ({sc_a['roi']:+.1f}%)", "sub": f"{sc_a['bets']} bets | DD {sc_a['max_drawdown']:.2f}u", "color": "#f59e0b"},
            {"title": "Option B (Majority)", "value": f"{sc_b['net_profit']:+.2f}u ({sc_b['roi']:+.1f}%)", "sub": f"{sc_b['bets']} bets | DD {sc_b['max_drawdown']:.2f}u", "color": "#a855f7"},
        ],
        equity_datasets=[
            {"label": f"Option A (High Consensus: {sc_a['net_profit']:+.2f}u)", "data": eq_a, "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.08)", "borderWidth": 2.5, "tension": 0.15, "fill": False},
            {"label": f"Option B (Majority: {sc_b['net_profit']:+.2f}u)", "data": eq_b, "borderColor": "#a855f7", "backgroundColor": "rgba(168,85,247,0.08)", "borderWidth": 2.0, "tension": 0.15, "fill": False},
            {"label": f"Option C (Broad Ensemble: {sc_c['net_profit']:+.2f}u)", "data": eq_c, "borderColor": "#10b981", "backgroundColor": "rgba(16,185,129,0.10)", "borderWidth": 2.5, "tension": 0.15, "fill": True},
        ],
        drawdown_datasets=[
            {"label": "Option A DD", "data": dd_a, "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.12)", "borderWidth": 1.8, "fill": True},
            {"label": "Option B DD", "data": dd_b, "borderColor": "#a855f7", "backgroundColor": "rgba(168,85,247,0.10)", "borderWidth": 1.5, "fill": False},
            {"label": "Option C DD", "data": dd_c, "borderColor": "#ef4444", "backgroundColor": "rgba(239,68,68,0.12)", "borderWidth": 1.8, "fill": True},
        ],
        table_rows=[
            {"stream": "Option A (High Consensus)", "engine": f"{champ_panel_name} ({champ_scope})", "bets": sc_a["bets"], "wins": sc_a["wins"], "sr": f"{sc_a['strike_rate']:.2f}%", "staked": f"{sc_a['bets']:.1f}u", "pnl": f"{sc_a['net_profit']:+.2f}u", "roi": f"{sc_a['roi']:+.2f}%", "dd": f"{sc_a['max_drawdown']:.2f}u", "color": "#f59e0b", "pnl_color": "#10b981" if sc_a["net_profit"] >= 0 else "#ef4444"},
            {"stream": "Option B (Majority)", "engine": f"{champ_panel_name} ({champ_scope})", "bets": sc_b["bets"], "wins": sc_b["wins"], "sr": f"{sc_b['strike_rate']:.2f}%", "staked": f"{sc_b['bets']:.1f}u", "pnl": f"{sc_b['net_profit']:+.2f}u", "roi": f"{sc_b['roi']:+.2f}%", "dd": f"{sc_b['max_drawdown']:.2f}u", "color": "#a855f7", "pnl_color": "#10b981" if sc_b["net_profit"] >= 0 else "#ef4444"},
            {"stream": "Option C (Broad Ensemble)", "engine": f"{champ_panel_name} ({champ_scope})", "bets": sc_c["bets"], "wins": sc_c["wins"], "sr": f"{sc_c['strike_rate']:.2f}%", "staked": f"{sc_c['bets']:.1f}u", "pnl": f"{sc_c['net_profit']:+.2f}u", "roi": f"{sc_c['roi']:+.2f}%", "dd": f"{sc_c['max_drawdown']:.2f}u", "color": "#10b981", "pnl_color": "#10b981" if sc_c["net_profit"] >= 0 else "#ef4444"},
        ],
        labels=labels_vis,
        policy_text="Strict Flat 1.0u per unique market ticket | Option A/B/C scored as independent non-overlapping tiers | Hard Odds >= 1.50 | Double Chance Gated Out",
        output_path=reports_dir / cfg["html_name"],
    )

    # Save actionable ledger & JSON summary
    pd.DataFrame(active_tickets).to_csv(reports_dir / "consensus_actionable_bets.csv", index=False)
    elapsed = round(time.time() - t0, 1)
    summary_out = {
        "league": cfg["display"],
        "champion": {
            "panel": champ_panel_name,
            "models": champ_panel_cfg.model_names,
            "tier": champ_tier_lbl,
            "scope": champ_scope,
            "val_900_metrics": champ_val_res["scorecards"][champ_tier_key]["by_market"]["totals"] if champ_scope == "Totals Only" else champ_val_res["scorecards"][champ_tier_key]["combined"],
            "test_300_metrics": sc_active,
        },
        "calibration_val_900": val_cal_dict,
        "calibration_test_300": cal_dict,
        "elapsed_sec": elapsed,
    }
    with open(reports_dir / "consensus_pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

    print(f"  ✅ Saved workbook -> {wb_path.name} | Elapsed: {elapsed}s")
    print("  📊 900-MATCH VAL CALIBRATION VS DEVIGGED CLOSING MARKET:")
    for lbl, cd in val_cal_dict.items():
        print(f"     {lbl:<18}: Brier Mod={cd['brier_mod']:.4f} vs Mkt={cd['brier_mkt']:.4f} ({cd['brier_diff_bps']:+.0f} bps) | LL Mod={cd['ll_mod']:.4f} vs Mkt={cd['ll_mkt']:.4f} | {'✅ PASS' if cd['beats'] else '❌ NO'}")
    print("  📊 300-MATCH BLIND TEST CALIBRATION VS DEVIGGED CLOSING MARKET:")
    for lbl, cd in cal_dict.items():
        print(f"     {lbl:<18}: Brier Mod={cd['brier_mod']:.4f} vs Mkt={cd['brier_mkt']:.4f} ({cd['brier_diff_bps']:+.0f} bps) | LL Mod={cd['ll_mod']:.4f} vs Mkt={cd['ll_mkt']:.4f} | {'✅ PASS' if cd['beats'] else '❌ NO'}")
    return summary_out


if __name__ == "__main__":
    fduk_master = pd.read_parquet(FDUK_PARQUET)
    all_summaries = {}
    for lg_key in ("serie_a", "serie_b"):
        all_summaries[lg_key] = run_italy_consensus(lg_key, fduk_master)
    with open(ITALY_ROOT / "italy_consensus_master_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print("\n🏁 ITALY CONSENSUS PIPELINE COMPLETE (Serie A & Serie B).")
