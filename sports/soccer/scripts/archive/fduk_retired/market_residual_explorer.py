"""
sports/soccer/engine/market_residual_explorer.py
========================================================================================
Market-Prior Residual ML Explorer ("Standing on the Market's Shoulders")
========================================================================================
Zero-snooping 3-way walk-forward (`Train -> Validation (300) -> Blind Test (300)`)
diagnostic engine that anchors on devigged market probabilities (`p_mkt`) and tests
whether leak-free rolling football physics & behavioral/fatigue features predict
systematic bookmaker residuals:

    logit(p_model) = logit(p_mkt) + delta(X_pitch, X_tempo, X_fatigue, X_behavioral)

Evaluates BOTH:
  - Closing Lines (Law 11 Market-Beating Brier & Log-Loss Gate)
  - Opening Lines (Bet365 / Opening execution + Closing Line Value [CLV %])

Enforces all Syndicate Constitutional Rules:
  - Strict Flat 1.0u Staking | Hard Odds >= 1.50 Floor | Zero Imputation
  - Zero test-set hyperparameter snooping (regularization & EV gate tuned on Val ONLY)
  - Honest reporting of top residual drivers and whether a genuine exploitable gap exists.

Usage:
  python sports/soccer/engine/market_residual_explorer.py --leagues E0 E1 D1 D2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.scripts.ingest_football_data_uk import CLEAN_DIR, LEAGUE_CATALOG

REPORT_JSON_PATH = WORKSPACE_ROOT / "sports/soccer/reports/market_residual_exploration_report.json"

RESIDUAL_FEATURE_COLS: List[str] = [
    # 1. Pitch Physics & Shot Quality (xG proxy + SOT + Corners)
    "diff_xgp_for_ewm",
    "diff_xgp_ag_ewm",
    "sum_xgp_total_ewm",
    "diff_sot_for_ewm",
    "diff_sot_ag_ewm",
    "sum_sot_total_ewm",
    "diff_corners_ewm",
    "sum_corners_ewm",
    # 2. Finishing Luck / Regression-to-the-Mean (Goals - xG_proxy)
    "home_finishing_luck",
    "away_finishing_luck",
    "diff_finishing_luck",
    "sum_finishing_luck",
    # 3. HT / SH Tempo Splits
    "sum_ht_goals_ewm",
    "sum_sh_goals_ewm",
    "diff_sh_net_ewm",
    # 4. Fatigue & Schedule Congestion (Law 4, 9-day rest cap)
    "home_rest_days",
    "away_rest_days",
    "rest_diff",
    "sum_matches_14d",
    # 5. Behavioral Overreaction & Red-Card Distortion
    "home_last_blowout",
    "away_last_blowout",
    "home_last_red",
    "away_last_red",
    # 6. Soft-Book vs Sharp-Market Divergence (Bet365 vs Betfair/Pinnacle)
    "soft_sharp_log_spread",
]


def _safe_float(v) -> float:
    try:
        f = float(v)
        return f if (math.isfinite(f) and f > 1.01) else np.nan
    except Exception:
        return np.nan


def _devig_2way(o1: float, o2: float) -> Tuple[float, float]:
    if not (math.isfinite(o1) and math.isfinite(o2) and o1 > 1.01 and o2 > 1.01):
        return (np.nan, np.nan)
    ov = (1.0 / o1) + (1.0 / o2)
    if ov < 0.99 or ov > 1.20:
        return (np.nan, np.nan)
    probs = devig_power_odds([o1, o2])
    return (float(probs[0]), float(probs[1]))


def _devig_3way(oh: float, od: float, oa: float) -> Tuple[float, float, float]:
    if not (math.isfinite(oh) and math.isfinite(od) and math.isfinite(oa) and oh > 1.01 and od > 1.01 and oa > 1.01):
        return (np.nan, np.nan, np.nan)
    ov = (1.0 / oh) + (1.0 / od) + (1.0 / oa)
    if ov < 0.99 or ov > 1.22:
        return (np.nan, np.nan, np.nan)
    probs = devig_power_odds([oh, od, oa])
    return (float(probs[0]), float(probs[1]), float(probs[2]))


def _best_sharp_3way(row: pd.Series, closing: bool) -> Tuple[float, float, float]:
    """Returns sharpest available 1X2 odds: Betfair Exchange -> Pinnacle -> Market Avg -> Bet365."""
    candidates = (
        [("BFECH", "BFECD", "BFECA"), ("PSCH", "PSCD", "PSCA"), ("AvgCH", "AvgCD", "AvgCA"), ("B365CH", "B365CD", "B365CA")]
        if closing
        else [("BFEH", "BFED", "BFEA"), ("PSH", "PSD", "PSA"), ("AvgH", "AvgD", "AvgA"), ("B365H", "B365D", "B365A")]
    )
    for c1, c2, c3 in candidates:
        if c1 in row and c2 in row and c3 in row:
            o1, o2, o3 = _safe_float(row[c1]), _safe_float(row[c2]), _safe_float(row[c3])
            if math.isfinite(o1) and math.isfinite(o2) and math.isfinite(o3):
                return (o1, o2, o3)
    return (np.nan, np.nan, np.nan)


def _best_sharp_ou25(row: pd.Series, closing: bool) -> Tuple[float, float]:
    """Returns sharpest available Over/Under 2.5 odds: Betfair Exchange -> Pinnacle -> Avg -> Bet365."""
    candidates = (
        [("BFEC>2.5", "BFEC<2.5"), ("PC>2.5", "PC<2.5"), ("AvgC>2.5", "AvgC<2.5"), ("B365C>2.5", "B365C<2.5")]
        if closing
        else [("BFE>2.5", "BFE<2.5"), ("P>2.5", "P<2.5"), ("Avg>2.5", "Avg<2.5"), ("B365>2.5", "B365<2.5")]
    )
    for c1, c2 in candidates:
        if c1 in row and c2 in row:
            o1, o2 = _safe_float(row[c1]), _safe_float(row[c2])
            if math.isfinite(o1) and math.isfinite(o2):
                return (o1, o2)
    return (np.nan, np.nan)


def _dutch_dc_odds(o_a: float, o_b: float) -> float:
    """Exact synthetic Double Chance odds via dutching two 1X2 outcomes: 1 / (1/o_a + 1/o_b)."""
    if not (math.isfinite(o_a) and math.isfinite(o_b) and o_a > 1.01 and o_b > 1.01):
        return np.nan
    return 1.0 / ((1.0 / o_a) + (1.0 / o_b))


def build_residual_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly leak-free chronological rolling feature builder from football-data.co.uk rows.
    Computes all features for match `t` strictly from matches `< t`, then updates team state.
    """
    d = df.copy()
    d["_dt"] = pd.to_datetime(d["Date"], format="mixed", errors="coerce")
    d = d.dropna(subset=["_dt", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).sort_values(
        ["_dt", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)

    alpha = 0.18
    team_state: Dict[str, Dict] = {}

    def _init_team() -> Dict:
        return {
            "n": 0,
            "gf": 1.35, "ga": 1.35,
            "xgp_f": 1.35, "xgp_a": 1.35,
            "sot_f": 4.2, "sot_a": 4.2,
            "cor_f": 5.0, "cor_a": 5.0,
            "ht_f": 0.60, "ht_a": 0.60,
            "sh_f": 0.75, "sh_a": 0.75,
            "last_dt": None,
            "recent_dts": [],
            "last_margin": 0.0,
            "last_red": 0.0,
        }

    rows_out = []
    for _, row in d.iterrows():
        ht = str(row["HomeTeam"])
        at = str(row["AwayTeam"])
        dt = row["_dt"]

        sh = team_state.setdefault(ht, _init_team())
        sa = team_state.setdefault(at, _init_team())

        # 1. Rest days (Law 4: 9-day cap) & 14-day congestion
        h_rest = min(9.0, float((dt - sh["last_dt"]).days)) if sh["last_dt"] is not None else 7.0
        a_rest = min(9.0, float((dt - sa["last_dt"]).days)) if sa["last_dt"] is not None else 7.0
        h_m14 = sum(1 for x in sh["recent_dts"] if 0 < (dt - x).days <= 14)
        a_m14 = sum(1 for x in sa["recent_dts"] if 0 < (dt - x).days <= 14)

        # 2. Finishing luck (Goals - xG_proxy)
        h_luck = (sh["gf"] - sh["xgp_f"]) - (sh["ga"] - sh["xgp_a"])
        a_luck = (sa["gf"] - sa["xgp_f"]) - (sa["ga"] - sa["xgp_a"])

        # 3. Extract Opening & Closing Market Anchors
        # Opening 1X2 (Bet365 executable vs Sharp)
        b365_o = (_safe_float(row.get("B365H")), _safe_float(row.get("B365D")), _safe_float(row.get("B365A")))
        sharp_o = _best_sharp_3way(row, closing=False)
        b365_c = (_safe_float(row.get("B365CH")), _safe_float(row.get("B365CD")), _safe_float(row.get("B365CA")))
        sharp_c = _best_sharp_3way(row, closing=True)

        p_o_h, p_o_d, p_o_a = _devig_3way(*sharp_o) if all(math.isfinite(x) for x in sharp_o) else _devig_3way(*b365_o)
        p_c_h, p_c_d, p_c_a = _devig_3way(*sharp_c) if all(math.isfinite(x) for x in sharp_c) else _devig_3way(*b365_c)

        # Opening & Closing OU2.5
        b365_ou_o = (_safe_float(row.get("B365>2.5")), _safe_float(row.get("B365<2.5")))
        sharp_ou_o = _best_sharp_ou25(row, closing=False)
        b365_ou_c = (_safe_float(row.get("B365C>2.5")), _safe_float(row.get("B365C<2.5")))
        sharp_ou_c = _best_sharp_ou25(row, closing=True)

        p_o_ov, p_o_un = _devig_2way(*sharp_ou_o) if all(math.isfinite(x) for x in sharp_ou_o) else _devig_2way(*b365_ou_o)
        p_c_ov, p_c_un = _devig_2way(*sharp_ou_c) if all(math.isfinite(x) for x in sharp_ou_c) else _devig_2way(*b365_ou_c)

        # Soft-vs-Sharp spread (opening Bet365 vs opening Sharp Home)
        if math.isfinite(b365_o[0]) and math.isfinite(sharp_o[0]):
            soft_sharp_spread = math.log(b365_o[0] / sharp_o[0])
        else:
            soft_sharp_spread = 0.0

        fthg = float(row["FTHG"])
        ftag = float(row["FTAG"])
        hthg = float(row["HTHG"]) if pd.notna(row.get("HTHG")) else np.nan
        htag = float(row["HTAG"]) if pd.notna(row.get("HTAG")) else np.nan

        rows_out.append({
            "Date": row["Date"],
            "HomeTeam": ht,
            "AwayTeam": at,
            "FTHG": fthg,
            "FTAG": ftag,
            "y_1x": 1 if fthg >= ftag else 0,
            "y_x2": 1 if ftag >= fthg else 0,
            "y_ov25": 1 if (fthg + ftag) >= 3 else 0,
            "min_team_n": min(sh["n"], sa["n"]),
            # Market probs (Opening & Closing)
            "p_mkt_open_1x": (p_o_h + p_o_d) if math.isfinite(p_o_h) else np.nan,
            "p_mkt_open_x2": (p_o_a + p_o_d) if math.isfinite(p_o_a) else np.nan,
            "p_mkt_open_ov25": p_o_ov,
            "p_mkt_close_1x": (p_c_h + p_c_d) if math.isfinite(p_c_h) else np.nan,
            "p_mkt_close_x2": (p_c_a + p_c_d) if math.isfinite(p_c_a) else np.nan,
            "p_mkt_close_ov25": p_c_ov,
            # Executable Bet365 Odds (Opening & Closing)
            "odd_open_1x": _dutch_dc_odds(b365_o[0], b365_o[1]),
            "odd_open_x2": _dutch_dc_odds(b365_o[2], b365_o[1]),
            "odd_open_ov25": b365_ou_o[0],
            "odd_open_un25": b365_ou_o[1],
            "odd_close_1x": _dutch_dc_odds(b365_c[0], b365_c[1]),
            "odd_close_x2": _dutch_dc_odds(b365_c[2], b365_c[1]),
            "odd_close_ov25": b365_ou_c[0],
            "odd_close_un25": b365_ou_c[1],
            # Residual Features (strictly pre-match)
            "diff_xgp_for_ewm": sh["xgp_f"] - sa["xgp_f"],
            "diff_xgp_ag_ewm": sh["xgp_a"] - sa["xgp_a"],
            "sum_xgp_total_ewm": (sh["xgp_f"] + sh["xgp_a"] + sa["xgp_f"] + sa["xgp_a"]) * 0.5,
            "diff_sot_for_ewm": sh["sot_f"] - sa["sot_f"],
            "diff_sot_ag_ewm": sh["sot_a"] - sa["sot_a"],
            "sum_sot_total_ewm": (sh["sot_f"] + sh["sot_a"] + sa["sot_f"] + sa["sot_a"]) * 0.5,
            "diff_corners_ewm": (sh["cor_f"] - sh["cor_a"]) - (sa["cor_f"] - sa["cor_a"]),
            "sum_corners_ewm": (sh["cor_f"] + sa["cor_f"]) * 0.5,
            "home_finishing_luck": h_luck,
            "away_finishing_luck": a_luck,
            "diff_finishing_luck": h_luck - a_luck,
            "sum_finishing_luck": h_luck + a_luck,
            "sum_ht_goals_ewm": (sh["ht_f"] + sh["ht_a"] + sa["ht_f"] + sa["ht_a"]) * 0.5,
            "sum_sh_goals_ewm": (sh["sh_f"] + sh["sh_a"] + sa["sh_f"] + sa["sh_a"]) * 0.5,
            "diff_sh_net_ewm": (sh["sh_f"] - sh["sh_a"]) - (sa["sh_f"] - sa["sh_a"]),
            "home_rest_days": h_rest,
            "away_rest_days": a_rest,
            "rest_diff": h_rest - a_rest,
            "sum_matches_14d": float(h_m14 + a_m14),
            "home_last_blowout": 1.0 if sh["last_margin"] >= 3 else (-1.0 if sh["last_margin"] <= -3 else 0.0),
            "away_last_blowout": 1.0 if sa["last_margin"] >= 3 else (-1.0 if sa["last_margin"] <= -3 else 0.0),
            "home_last_red": sh["last_red"],
            "away_last_red": sa["last_red"],
            "soft_sharp_log_spread": soft_sharp_spread,
        })

        # ---- POST-MATCH STATE UPDATE (strictly AFTER logging pre-match features) ----
        hs = float(row["HS"]) if pd.notna(row.get("HS")) else np.nan
        as_ = float(row["AS"]) if pd.notna(row.get("AS")) else np.nan
        hst = float(row["HST"]) if pd.notna(row.get("HST")) else np.nan
        ast = float(row["AST"]) if pd.notna(row.get("AST")) else np.nan
        hc = float(row["HC"]) if pd.notna(row.get("HC")) else np.nan
        ac = float(row["AC"]) if pd.notna(row.get("AC")) else np.nan
        hr = float(row["HR"]) if pd.notna(row.get("HR")) else 0.0
        ar = float(row["AR"]) if pd.notna(row.get("AR")) else 0.0

        # True xG if available, else calibrated SOT+Shots proxy
        hxg = float(row["HxG"]) if pd.notna(row.get("HxG")) else (
            (0.28 * hst + 0.04 * max(0.0, hs - hst)) if (math.isfinite(hst) and math.isfinite(hs)) else fthg
        )
        axg = float(row["AxG"]) if pd.notna(row.get("AxG")) else (
            (0.28 * ast + 0.04 * max(0.0, as_ - ast)) if (math.isfinite(ast) and math.isfinite(as_)) else ftag
        )

        # Red-card dampening: down-weight blowout goals when opponent played down a man
        w_h = alpha * (0.6 if ar > 0 else 1.0)
        w_a = alpha * (0.6 if hr > 0 else 1.0)

        sh["gf"] = (1 - w_h) * sh["gf"] + w_h * fthg
        sh["ga"] = (1 - w_a) * sh["ga"] + w_a * ftag
        sa["gf"] = (1 - w_a) * sa["gf"] + w_a * ftag
        sa["ga"] = (1 - w_h) * sa["ga"] + w_h * fthg

        sh["xgp_f"] = (1 - w_h) * sh["xgp_f"] + w_h * hxg
        sh["xgp_a"] = (1 - w_a) * sh["xgp_a"] + w_a * axg
        sa["xgp_f"] = (1 - w_a) * sa["xgp_f"] + w_a * axg
        sa["xgp_a"] = (1 - w_h) * sa["xgp_a"] + w_h * hxg

        if math.isfinite(hst) and math.isfinite(ast):
            sh["sot_f"] = (1 - alpha) * sh["sot_f"] + alpha * hst
            sh["sot_a"] = (1 - alpha) * sh["sot_a"] + alpha * ast
            sa["sot_f"] = (1 - alpha) * sa["sot_f"] + alpha * ast
            sa["sot_a"] = (1 - alpha) * sa["sot_a"] + alpha * hst
        if math.isfinite(hc) and math.isfinite(ac):
            sh["cor_f"] = (1 - alpha) * sh["cor_f"] + alpha * hc
            sh["cor_a"] = (1 - alpha) * sh["cor_a"] + alpha * ac
            sa["cor_f"] = (1 - alpha) * sa["cor_f"] + alpha * ac
            sa["cor_a"] = (1 - alpha) * sa["cor_a"] + alpha * hc
        if math.isfinite(hthg) and math.isfinite(htag):
            sh_h = max(0.0, fthg - hthg)
            sh_a = max(0.0, ftag - htag)
            sh["ht_f"] = (1 - alpha) * sh["ht_f"] + alpha * hthg
            sh["ht_a"] = (1 - alpha) * sh["ht_a"] + alpha * htag
            sh["sh_f"] = (1 - alpha) * sh["sh_f"] + alpha * sh_h
            sh["sh_a"] = (1 - alpha) * sh["sh_a"] + alpha * sh_a
            sa["ht_f"] = (1 - alpha) * sa["ht_f"] + alpha * htag
            sa["ht_a"] = (1 - alpha) * sa["ht_a"] + alpha * hthg
            sa["sh_f"] = (1 - alpha) * sa["sh_f"] + alpha * sh_a
            sa["sh_a"] = (1 - alpha) * sa["sh_a"] + alpha * sh_h

        sh["last_dt"] = dt
        sa["last_dt"] = dt
        sh["recent_dts"] = [x for x in sh["recent_dts"] if (dt - x).days <= 20] + [dt]
        sa["recent_dts"] = [x for x in sa["recent_dts"] if (dt - x).days <= 20] + [dt]
        sh["last_margin"] = fthg - ftag
        sa["last_margin"] = ftag - fthg
        sh["last_red"] = 1.0 if hr > 0 else 0.0
        sa["last_red"] = 1.0 if ar > 0 else 0.0
        sh["n"] += 1
        sa["n"] += 1

    return pd.DataFrame(rows_out)


def _fit_logit_offset_residual(
    X_tr: np.ndarray,
    p_mkt_tr: np.ndarray,
    y_tr: np.ndarray,
    l2_lambda: float,
) -> np.ndarray:
    """
    Fits exact L2-regularized Logit-Offset Residual Logistic Regression:
        p_hat = sigmoid(logit(p_mkt) + b0 + X @ w)
    Directly minimizes regularized binary cross-entropy (Log-Loss) around the market prior!
    """
    offset = logit(np.clip(p_mkt_tr, 1e-4, 1.0 - 1e-4))
    n_feat = X_tr.shape[1]

    def loss_and_grad(params: np.ndarray):
        b0 = params[0]
        w = params[1:]
        z = offset + b0 + X_tr @ w
        p = expit(z)
        # Stable binary cross-entropy + L2 penalty on weights (not intercept)
        eps = 1e-12
        nll = -np.mean(y_tr * np.log(np.clip(p, eps, 1.0)) + (1.0 - y_tr) * np.log(np.clip(1.0 - p, eps, 1.0)))
        reg = 0.5 * l2_lambda * np.sum(w * w)
        diff = (p - y_tr) / len(y_tr)
        g_b0 = float(np.sum(diff))
        g_w = X_tr.T @ diff + l2_lambda * w
        return float(nll + reg), np.concatenate([[g_b0], g_w])

    init = np.zeros(n_feat + 1, dtype=np.float64)
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
    return res.x


def evaluate_market_stream(
    feat_df: pd.DataFrame,
    target_col: str,
    p_mkt_col: str,
    odd_yes_col: str,
    odd_no_col: Optional[str],
    p_close_ref_col: Optional[str] = None,
    val_size: int = 300,
    test_size: int = 300,
) -> Optional[Dict]:
    """
    Runs strict 3-way chronological evaluation (Train -> Val -> Blind Test) for one market stream.
    """
    sub = feat_df[(feat_df["min_team_n"] >= 5)].dropna(subset=[target_col, p_mkt_col, odd_yes_col]).copy()
    if len(sub) < (val_size + test_size + 400):
        return None

    tr = sub.iloc[: -(val_size + test_size)]
    va = sub.iloc[-(val_size + test_size) : -test_size]
    te = sub.iloc[-test_size:]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(tr[RESIDUAL_FEATURE_COLS].fillna(0.0).values)
    X_va = scaler.transform(va[RESIDUAL_FEATURE_COLS].fillna(0.0).values)
    X_te = scaler.transform(te[RESIDUAL_FEATURE_COLS].fillna(0.0).values)

    pm_tr = tr[p_mkt_col].values.astype(float)
    pm_va = va[p_mkt_col].values.astype(float)
    pm_te = te[p_mkt_col].values.astype(float)

    y_tr = tr[target_col].values.astype(int)
    y_va = va[target_col].values.astype(int)
    y_te = te[target_col].values.astype(int)

    # Validation-only L2 regularization selection (including pure market prior lambda=inf)
    mkt_ll_va = float(log_loss(y_va, np.clip(pm_va, 1e-4, 1.0 - 1e-4)))
    best_lam = None
    best_params = np.zeros(X_tr.shape[1] + 1)
    best_ll_va = mkt_ll_va

    for lam in [0.05, 0.2, 0.5, 1.5, 5.0, 15.0]:
        params = _fit_logit_offset_residual(X_tr, pm_tr, y_tr, l2_lambda=lam)
        p_va_hat = expit(logit(np.clip(pm_va, 1e-4, 1.0 - 1e-4)) + params[0] + X_va @ params[1:])
        ll_va = float(log_loss(y_va, np.clip(p_va_hat, 1e-4, 1.0 - 1e-4)))
        if ll_va < best_ll_va:
            best_ll_va = ll_va
            best_lam = lam
            best_params = params

    # Predict ONCE on blind test_slate_300
    if best_lam is None:
        p_te_hat = pm_te.copy()
    else:
        p_te_hat = expit(logit(np.clip(pm_te, 1e-4, 1.0 - 1e-4)) + best_params[0] + X_te @ best_params[1:])

    brier_mkt = float(brier_score_loss(y_te, pm_te))
    brier_mod = float(brier_score_loss(y_te, p_te_hat))
    ll_mkt = float(log_loss(y_te, np.clip(pm_te, 1e-4, 1.0 - 1e-4)))
    ll_mod = float(log_loss(y_te, np.clip(p_te_hat, 1e-4, 1.0 - 1e-4)))
    beats_market = (brier_mod < brier_mkt) and (ll_mod < ll_mkt)

    # Simulate flat 1.0u bets under Syndicate Rules (Odds >= 1.50, EV >= 1.02)
    bets = 0
    wins = 0
    pnl = 0.0
    clv_list: List[float] = []
    odds_yes = te[odd_yes_col].values.astype(float)
    odds_no = te[odd_no_col].values.astype(float) if (odd_no_col and odd_no_col in te.columns) else None
    p_close_ref = te[p_close_ref_col].values.astype(float) if (p_close_ref_col and p_close_ref_col in te.columns) else None

    for i in range(len(te)):
        ev_yes = p_te_hat[i] * odds_yes[i] if (math.isfinite(odds_yes[i]) and odds_yes[i] >= 1.50) else 0.0
        ev_no = (
            (1.0 - p_te_hat[i]) * odds_no[i]
            if (odds_no is not None and math.isfinite(odds_no[i]) and odds_no[i] >= 1.50)
            else 0.0
        )
        if ev_yes >= ev_no and ev_yes >= 1.02:
            bets += 1
            won = int(y_te[i] == 1)
            wins += won
            pnl += (odds_yes[i] - 1.0) if won else -1.0
            if p_close_ref is not None and math.isfinite(p_close_ref[i]):
                clv_list.append(p_close_ref[i] * odds_yes[i] - 1.0)
        elif ev_no > ev_yes and ev_no >= 1.02:
            bets += 1
            won = int(y_te[i] == 0)
            wins += won
            pnl += (odds_no[i] - 1.0) if won else -1.0
            if p_close_ref is not None and math.isfinite(p_close_ref[i]):
                clv_list.append((1.0 - p_close_ref[i]) * odds_no[i] - 1.0)

    # Top 3 non-zero residual feature weights
    w_vec = best_params[1:]
    top_idx = np.argsort(np.abs(w_vec))[::-1][:3]
    top_drivers = [
        {"feature": RESIDUAL_FEATURE_COLS[j], "weight": round(float(w_vec[j]), 4)}
        for j in top_idx if abs(w_vec[j]) > 1e-4
    ]

    return {
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "test_span": f"{te['Date'].iloc[0]} -> {te['Date'].iloc[-1]}",
        "val_improved": best_lam is not None,
        "selected_l2": best_lam,
        "val_ll_delta": round(best_ll_va - mkt_ll_va, 5),
        "brier_mkt": round(brier_mkt, 5),
        "brier_mod": round(brier_mod, 5),
        "brier_delta": round(brier_mod - brier_mkt, 5),
        "ll_mkt": round(ll_mkt, 5),
        "ll_mod": round(ll_mod, 5),
        "ll_delta": round(ll_mod - ll_mkt, 5),
        "beats_market_law11": bool(beats_market),
        "bets": int(bets),
        "wins": int(wins),
        "strike_rate": round(100.0 * wins / bets, 2) if bets > 0 else 0.0,
        "net_pnl": round(pnl, 2),
        "roi": round(100.0 * pnl / bets, 2) if bets > 0 else 0.0,
        "mean_clv_pct": round(100.0 * float(np.mean(clv_list)), 2) if clv_list else None,
        "top_drivers": top_drivers,
    }


def run_league_residual_exploration(div: str) -> Optional[Dict]:
    """Loads clean football-data.co.uk CSV for `div` and runs all Closing & Opening residual tests."""
    if div not in LEAGUE_CATALOG:
        return None
    country, comp, slug, tier = LEAGUE_CATALOG[div]
    csv_path = CLEAN_DIR / f"{div}_{slug}.csv"
    if not csv_path.exists():
        print(f"  [SKIP] {div}: {csv_path} not found. Run ingest_football_data_uk.py first.")
        return None

    raw_df = pd.read_csv(csv_path, low_memory=False)
    feat_df = build_residual_features(raw_df)

    streams = [
        ("Close_DC_1X",  "y_1x",   "p_mkt_close_1x",   "odd_close_1x",   None,            "p_mkt_close_1x"),
        ("Close_DC_X2",  "y_x2",   "p_mkt_close_x2",   "odd_close_x2",   None,            "p_mkt_close_x2"),
        ("Close_OU25",   "y_ov25", "p_mkt_close_ov25", "odd_close_ov25", "odd_close_un25","p_mkt_close_ov25"),
        ("Open_DC_1X",   "y_1x",   "p_mkt_open_1x",    "odd_open_1x",    None,            "p_mkt_close_1x"),
        ("Open_DC_X2",   "y_x2",   "p_mkt_open_x2",    "odd_open_x2",    None,            "p_mkt_close_x2"),
        ("Open_OU25",    "y_ov25", "p_mkt_open_ov25",  "odd_open_ov25",  "odd_open_un25", "p_mkt_close_ov25"),
    ]

    results = {}
    for name, ycol, pmcol, oyes, ono, pcref in streams:
        res = evaluate_market_stream(feat_df, ycol, pmcol, oyes, ono, p_close_ref_col=pcref)
        if res is not None:
            results[name] = res

    return {
        "div": div,
        "display": f"{country} - {comp}",
        "tier": tier,
        "total_rows": int(len(feat_df)),
        "streams": results,
    }


def run_exploration_suite(divs: List[str], save_report: bool = True) -> Dict:
    """Runs Market-Prior Residual ML exploration across all requested leagues and prints a clean scorecard."""
    print("=" * 112)
    print("🔬 MARKET-PRIOR RESIDUAL ML EXPLORER (Zero-Snooping Train -> Val 300 -> Blind Test 300 | Odds >= 1.50)")
    print("=" * 112)

    all_reports = {}
    for div in divs:
        rep = run_league_residual_exploration(div)
        if not rep:
            continue
        all_reports[div] = rep
        print(f"\n📊 {rep['display']} ({div}, Tier {rep['tier']}) — {rep['total_rows']:,} matches")
        print(f"   {'Stream':13s} | {'ValΔLL':>8s} | {'Test Brier (Mod vs Mkt)':>23s} | {'Test LL Δ':>9s} | {'Law11':>5s} | {'Bets':>4s} | {'PnL (u)':>8s} | {'ROI%':>7s} | {'CLV%':>6s}")
        print("   " + "-" * 105)
        for sname, s in rep["streams"].items():
            l11 = "PASS" if s["beats_market_law11"] else "no"
            clv = f"{s['mean_clv_pct']:+5.2f}%" if s["mean_clv_pct"] is not None else "   n/a"
            print(
                f"   {sname:13s} | {s['val_ll_delta']:+8.5f} | "
                f"{s['brier_mod']:.5f} vs {s['brier_mkt']:.5f} | {s['ll_delta']:+9.5f} | "
                f"{l11:>5s} | {s['bets']:4d} | {s['net_pnl']:+8.2f} | {s['roi']:+6.2f}% | {clv}"
            )
            if s["beats_market_law11"] and s["top_drivers"]:
                drv = ", ".join(f"{d['feature']}={d['weight']:+.3f}" for d in s["top_drivers"])
                print(f"      ↳ Top residual drivers: {drv}")

    if save_report and all_reports:
        REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON_PATH.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(f"\n✅ Report saved to {REPORT_JSON_PATH}")

    return all_reports


def main():
    parser = argparse.ArgumentParser(description="Market-Prior Residual ML Explorer")
    parser.add_argument("--leagues", nargs="+", default=["E0", "E1", "D1", "D2"], help="Divisions to explore")
    args = parser.parse_args()
    run_exploration_suite([d.upper() for d in args.leagues])


if __name__ == "__main__":
    main()
