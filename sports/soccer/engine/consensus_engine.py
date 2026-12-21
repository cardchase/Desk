"""
sports/soccer/engine/consensus_engine.py
========================================================================================
Institutional Multi-Model Orthogonal Consensus Engine (Option A / Option B / Option C)
========================================================================================
Replaces single-model / single-blend betting triggers with true multi-paradigm consensus
voting across K orthogonal model families (e.g., K=4 or K=5):
  - Parametric Count Physics: Time-Decayed Dixon-Coles MLE
  - Gradient Boosted Trees:   XGBoost Poisson
  - Randomized Bagging:       ExtraTrees
  - Regularized Linear:       ElasticNet Logistic
  - Optional 5th Paradigm:    Calibrated RBF-SVM or MLP Neural Net

Consensus Tiers (strictly nested: Option A ⊆ Option B ⊆ Option C):
  - Option A (High-Conviction Consensus): Unanimous (4/4) or Supermajority (4/5+) + Ensemble EV
  - Option B (Majority Consensus):        Strong Majority (3/4 or 3/5+) + Ensemble EV
  - Option C (Broad Ensemble Consensus):  Ensemble EV + at least 2 confirming models

Strict Law 3 & Law 10 Compliance:
  - Hard institutional odds floor: Odds >= 1.50 (zero sub-1.50 heavy chalk)
  - Zero imputation: missing closing odds always log PASS (0 stake, 0 PnL)
  - Strict flat 1.0u staking: Option A, Option B, and Option C are ALWAYS scored as
    separate independent portfolios (NEVER summed together, zero triple-counting!)
  - Distinct independent markets (Totals O/U 2.5, BTTS, Double Chance if Law 11 PASS)
    each stake 1.0u flat independently when qualified.
========================================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss


def safe_float(v) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else np.nan
    except Exception:
        return np.nan


def fit_temperature_scaler(p_val: np.ndarray, y_val: np.ndarray) -> float:
    """
    Slope-Protected 1-Parameter Temperature Scaling (ZERO Platt slope collapse!).
    Fits single temperature T in [0.65, 1.45] minimizing Validation Log-Loss:
        p_cal = sigmoid(logit(p) / T)
    Preserves exact probability ranking and full dynamic spread.
    """
    pv = np.clip(np.asarray(p_val, dtype=float), 1e-4, 1.0 - 1e-4)
    yv = np.asarray(y_val, dtype=int)
    if len(np.unique(yv)) < 2:
        return 1.0
    zv = logit(pv)
    best_t = 1.0
    best_ll = float(log_loss(yv, pv))
    for t in np.linspace(0.65, 1.45, 33):
        cand = np.clip(expit(zv / t), 1e-4, 1.0 - 1e-4)
        ll = float(log_loss(yv, cand))
        if ll < best_ll - 1e-4:
            best_ll = ll
            best_t = float(t)
    return best_t


def apply_temperature_scaler(p: np.ndarray, temperature: float) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4)
    return np.clip(expit(logit(arr) / float(temperature)), 1e-4, 1.0 - 1e-4)


@dataclass
class MarketGate:
    market_key: str          # "totals", "btts", "dc"
    display_name: str        # "Totals O/U 2.5", "BTTS", "Double Chance"
    side1_label: str         # "Over 2.5", "BTTS Yes", "DC 1X"
    side2_label: str         # "Under 2.5", "BTTS No", "DC X2"
    prob_floor: float        # Law 9 floor
    min_ev_ratio: float      # Minimum EV multiplier (e.g. 1.05)
    min_odds: float = 1.50   # Law 10 Policy A hard floor


DEFAULT_MARKET_GATES: Dict[str, MarketGate] = {
    "totals": MarketGate("totals", "Totals O/U 2.5", "Over 2.5", "Under 2.5", prob_floor=0.45, min_ev_ratio=1.05, min_odds=1.50),
    "btts":   MarketGate("btts", "BTTS", "BTTS Yes", "BTTS No", prob_floor=0.52, min_ev_ratio=1.05, min_odds=1.50),
    "dc":     MarketGate("dc", "Double Chance", "DC 1X", "DC X2", prob_floor=0.50, min_ev_ratio=1.04, min_odds=1.50),
}


@dataclass
class ConsensusPanelConfig:
    panel_name: str
    model_names: List[str]
    opt_a_min_votes: int
    opt_b_min_votes: int
    opt_c_min_votes: int
    agg_method: str = "mean"        # "mean" or "median"
    max_std_opt_a: Optional[float] = None  # optional dispersion cap for Option A

    @property
    def k(self) -> int:
        return len(self.model_names)


def make_panel_config(
    panel_name: str,
    model_names: List[str],
    agg_method: str = "mean",
    max_std_opt_a: Optional[float] = None,
) -> ConsensusPanelConfig:
    k = len(model_names)
    if k == 4:
        return ConsensusPanelConfig(
            panel_name=panel_name,
            model_names=list(model_names),
            opt_a_min_votes=4,
            opt_b_min_votes=3,
            opt_c_min_votes=2,
            agg_method=agg_method,
            max_std_opt_a=max_std_opt_a,
        )
    elif k == 5:
        return ConsensusPanelConfig(
            panel_name=panel_name,
            model_names=list(model_names),
            opt_a_min_votes=4,
            opt_b_min_votes=3,
            opt_c_min_votes=2,
            agg_method=agg_method,
            max_std_opt_a=max_std_opt_a,
        )
    else:
        return ConsensusPanelConfig(
            panel_name=panel_name,
            model_names=list(model_names),
            opt_a_min_votes=max(2, int(math.ceil(0.80 * k))),
            opt_b_min_votes=max(2, int(math.ceil(0.60 * k))),
            opt_c_min_votes=max(1, int(math.ceil(0.40 * k))),
            agg_method=agg_method,
            max_std_opt_a=max_std_opt_a,
        )


def _aggregate_probs(vals: np.ndarray, method: str = "mean") -> float:
    if method == "median":
        return float(np.median(vals))
    return float(np.mean(vals))


def evaluate_consensus_binary_market(
    model_probs_side1: Dict[str, float],
    odds_side1: float,
    odds_side2: float,
    gate: MarketGate,
    panel: ConsensusPanelConfig,
    actual_side1_won: Optional[bool] = None,
    model_probs_side2: Optional[Dict[str, float]] = None,
) -> dict:
    """
    Evaluates a single match for a 2-way market (Totals O/U 2.5, BTTS, or DC 1X/X2)
    across K orthogonal models.

    Returns a rich dict containing:
      - ensemble probability (p_ens_s1, p_ens_s2, p_std)
      - individual model vote counts (votes_s1, votes_s2)
      - winning side selection, odds, EV, result, pnl
      - nested consensus tier membership: in_opt_a, in_opt_b, in_opt_c
      - highest achieved tier badge: "Opt A", "Opt B", "Opt C", or "PASS"
    """
    o1 = safe_float(odds_side1)
    o2 = safe_float(odds_side2)

    p1_list = [safe_float(model_probs_side1[m]) for m in panel.model_names]
    if any(not math.isfinite(x) for x in p1_list):
        return _pass_consensus_dict(gate, panel)

    p1_arr = np.asarray(p1_list, dtype=float)
    if model_probs_side2 is not None:
        p2_list = [safe_float(model_probs_side2[m]) for m in panel.model_names]
        if any(not math.isfinite(x) for x in p2_list):
            return _pass_consensus_dict(gate, panel)
        p2_arr = np.asarray(p2_list, dtype=float)
    else:
        p2_arr = 1.0 - p1_arr

    p_ens_1 = _aggregate_probs(p1_arr, panel.agg_method)
    p_ens_2 = _aggregate_probs(p2_arr, panel.agg_method)
    p_std_1 = float(np.std(p1_arr))
    p_std_2 = float(np.std(p2_arr))

    # Zero imputation: missing closing odds => PASS
    if not (math.isfinite(o1) and math.isfinite(o2) and o1 > 1.0 and o2 > 1.0):
        res = _pass_consensus_dict(gate, panel)
        res["p_ens_s1"] = round(p_ens_1, 4)
        res["p_ens_s2"] = round(p_ens_2, 4)
        res["p_std"] = round(p_std_1, 4)
        return res

    # Ensemble EV eligibility (Law 9 & Law 10)
    ev_1 = p_ens_1 * o1
    ev_2 = p_ens_2 * o2
    ens_can_1 = (p_ens_1 >= gate.prob_floor) and (ev_1 >= gate.min_ev_ratio) and (o1 >= gate.min_odds)
    ens_can_2 = (p_ens_2 >= gate.prob_floor) and (ev_2 >= gate.min_ev_ratio) and (o2 >= gate.min_odds)

    # Individual model votes on each side
    votes_1 = int(np.sum((p1_arr >= gate.prob_floor) & (p1_arr * o1 >= gate.min_ev_ratio) & (o1 >= gate.min_odds)))
    votes_2 = int(np.sum((p2_arr >= gate.prob_floor) & (p2_arr * o2 >= gate.min_ev_ratio) & (o2 >= gate.min_odds)))

    # Select side strictly by highest EV among ensemble-eligible sides
    chosen_side = None
    if ens_can_1 and (not ens_can_2 or ev_1 >= ev_2):
        chosen_side = 1
    elif ens_can_2:
        chosen_side = 2

    if chosen_side is None:
        res = _pass_consensus_dict(gate, panel)
        res["p_ens_s1"] = round(p_ens_1, 4)
        res["p_ens_s2"] = round(p_ens_2, 4)
        res["p_std"] = round(p_std_1, 4)
        res["votes_s1"] = votes_1
        res["votes_s2"] = votes_2
        return res

    if chosen_side == 1:
        side_label = gate.side1_label
        odd = o1
        prob = p_ens_1
        ev = ev_1
        votes = votes_1
        p_std = p_std_1
    else:
        side_label = gate.side2_label
        odd = o2
        prob = p_ens_2
        ev = ev_2
        votes = votes_2
        p_std = p_std_2

    # Consensus Tier Membership (strictly nested)
    std_ok_a = (panel.max_std_opt_a is None) or (p_std <= panel.max_std_opt_a)
    in_opt_a = (votes >= panel.opt_a_min_votes) and std_ok_a
    in_opt_b = (votes >= panel.opt_b_min_votes)
    in_opt_c = (votes >= panel.opt_c_min_votes)

    if in_opt_a:
        highest_tier = "Opt A"
    elif in_opt_b:
        highest_tier = "Opt B"
    elif in_opt_c:
        highest_tier = "Opt C"
    else:
        # Ensemble cleared, but fewer than opt_c_min_votes individual models agreed -> PASS
        res = _pass_consensus_dict(gate, panel)
        res["p_ens_s1"] = round(p_ens_1, 4)
        res["p_ens_s2"] = round(p_ens_2, 4)
        res["p_std"] = round(p_std, 4)
        res["votes_s1"] = votes_1
        res["votes_s2"] = votes_2
        return res

    if actual_side1_won is not None:
        won = bool(actual_side1_won) if chosen_side == 1 else (not bool(actual_side1_won))
        result_str = "WON" if won else "LOST"
        pnl = (odd - 1.0) if won else -1.0
    else:
        result_str = "PENDING"
        pnl = 0.0

    mkt_imp_pct = (1.0 / odd) * 100.0
    ev_pct = (ev - 1.0) * 100.0
    pick_base = f"{side_label} @ {odd:.2f}"
    pick_tagged = f"{pick_base} [{votes}/{panel.k} | Mod {prob * 100.0:.0f}% vs Mkt {mkt_imp_pct:.0f}% | {ev_pct:+.0f}% EV]"

    return {
        "market": gate.display_name,
        "market_key": gate.market_key,
        "pick": pick_base,
        "pick_tagged": pick_tagged,
        "side": side_label,
        "result": result_str,
        "stake": 1.0,
        "pnl": round(pnl, 4),
        "ev_ratio": round(ev, 4),
        "odds": round(odd, 2),
        "prob": round(prob, 4),
        "p_ens_s1": round(p_ens_1, 4),
        "p_ens_s2": round(p_ens_2, 4),
        "p_std": round(p_std, 4),
        "votes": votes,
        "panel_k": panel.k,
        "votes_s1": votes_1,
        "votes_s2": votes_2,
        "tier": highest_tier,
        "in_opt_a": bool(in_opt_a),
        "in_opt_b": bool(in_opt_b),
        "in_opt_c": bool(in_opt_c),
    }


def _pass_consensus_dict(gate: MarketGate, panel: ConsensusPanelConfig) -> dict:
    return {
        "market": gate.display_name,
        "market_key": gate.market_key,
        "pick": "PASS",
        "pick_tagged": "PASS",
        "side": "PASS",
        "result": "PASS",
        "stake": 0.0,
        "pnl": 0.0,
        "ev_ratio": 0.0,
        "odds": np.nan,
        "prob": 0.0,
        "p_ens_s1": np.nan,
        "p_ens_s2": np.nan,
        "p_std": np.nan,
        "votes": 0,
        "panel_k": panel.k,
        "votes_s1": 0,
        "votes_s2": 0,
        "tier": "PASS",
        "in_opt_a": False,
        "in_opt_b": False,
        "in_opt_c": False,
    }


def score_tier_portfolio(evals: List[dict], tier_flag: str) -> dict:
    """
    Computes strict flat 1.0u portfolio metrics for a single consensus tier
    ('in_opt_a', 'in_opt_b', or 'in_opt_c'). Never sums tiers together.
    """
    active = [e for e in evals if e.get(tier_flag, False) and e.get("pick") != "PASS"]
    bets = len(active)
    if bets == 0:
        return {
            "bets": 0, "wins": 0, "strike_rate": 0.0, "staked": 0.0,
            "net_profit": 0.0, "roi": 0.0, "max_drawdown": 0.0, "avg_odds": 0.0,
        }
    wins = sum(1 for e in active if e["result"] == "WON")
    pnls = np.array([float(e["pnl"]) for e in active], dtype=float)
    odds_arr = np.array([float(e["odds"]) for e in active], dtype=float)
    net_pnl = float(pnls.sum())
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cum)
    max_dd = float(np.max(peak - cum)) if len(cum) else 0.0
    return {
        "bets": bets,
        "wins": wins,
        "strike_rate": round(wins / bets * 100.0, 2),
        "staked": float(bets),
        "net_profit": round(net_pnl, 2),
        "roi": round(net_pnl / bets * 100.0, 2),
        "max_drawdown": round(max_dd, 2),
        "avg_odds": round(float(np.mean(odds_arr)), 2),
    }


def evaluate_panel_across_slate(
    df: pd.DataFrame,
    panel: ConsensusPanelConfig,
    model_preds: Dict[str, Dict[str, np.ndarray]],
    active_markets: List[str] = ("totals", "btts"),
    gates: Optional[Dict[str, MarketGate]] = None,
) -> dict:
    """
    Runs consensus evaluation across an entire match slate for the specified active markets.
    `model_preds[model_name]` must contain arrays for:
      - 'p_over25' (if 'totals' active)
      - 'p_btts_yes' (if 'btts' active)
      - 'p_1x', 'p_x2' (if 'dc' active)
    Returns per-match evaluations AND strict flat 1.0u tier scorecards (Opt A, Opt B, Opt C).
    """
    gates_map = gates or DEFAULT_MARKET_GATES
    n = len(df)
    hg = df["FT_HomeScore"].values.astype(int)
    ag = df["FT_AwayScore"].values.astype(int)

    oo = pd.to_numeric(df.get("OU25_Over"), errors="coerce").values
    ou = pd.to_numeric(df.get("OU25_Under"), errors="coerce").values
    by = pd.to_numeric(df.get("BTTS_Yes"), errors="coerce").values
    bn = pd.to_numeric(df.get("BTTS_No"), errors="coerce").values
    o1x = pd.to_numeric(df.get("DC_FT_1X"), errors="coerce").values if "DC_FT_1X" in df.columns else np.full(n, np.nan)
    ox2 = pd.to_numeric(df.get("DC_FT_X2"), errors="coerce").values if "DC_FT_X2" in df.columns else np.full(n, np.nan)

    per_market_evals: Dict[str, List[dict]] = {m: [] for m in active_markets}
    combined_evals: List[dict] = []

    for i in range(n):
        if "totals" in active_markets:
            m_probs = {m: float(model_preds[m]["p_over25"][i]) for m in panel.model_names}
            ev = evaluate_consensus_binary_market(
                model_probs_side1=m_probs,
                odds_side1=oo[i],
                odds_side2=ou[i],
                gate=gates_map["totals"],
                panel=panel,
                actual_side1_won=bool((hg[i] + ag[i]) >= 3),
            )
            per_market_evals["totals"].append(ev)
            combined_evals.append(ev)

        if "btts" in active_markets:
            m_probs = {m: float(model_preds[m]["p_btts_yes"][i]) for m in panel.model_names}
            ev = evaluate_consensus_binary_market(
                model_probs_side1=m_probs,
                odds_side1=by[i],
                odds_side2=bn[i],
                gate=gates_map["btts"],
                panel=panel,
                actual_side1_won=bool((hg[i] >= 1) and (ag[i] >= 1)),
            )
            per_market_evals["btts"].append(ev)
            combined_evals.append(ev)

        if "dc" in active_markets:
            m_p1x = {m: float(model_preds[m]["p_1x"][i]) for m in panel.model_names}
            m_px2 = {m: float(model_preds[m]["p_x2"][i]) for m in panel.model_names}
            # For DC, side1=1X (home>=away), side2=X2 (away>=home) — note draws win BOTH
            ev = evaluate_consensus_binary_market(
                model_probs_side1=m_p1x,
                odds_side1=o1x[i],
                odds_side2=ox2[i],
                gate=gates_map["dc"],
                panel=panel,
                actual_side1_won=None,  # settle explicitly below since draws win both 1X and X2
                model_probs_side2=m_px2,
            )
            if ev["pick"] != "PASS":
                won = (hg[i] >= ag[i]) if ev["side"] == "DC 1X" else (ag[i] >= hg[i])
                ev["result"] = "WON" if won else "LOST"
                ev["pnl"] = round((ev["odds"] - 1.0) if won else -1.0, 4)
            per_market_evals["dc"].append(ev)
            combined_evals.append(ev)

    scorecards = {}
    for tier_name, tier_flag in [("opt_a", "in_opt_a"), ("opt_b", "in_opt_b"), ("opt_c", "in_opt_c")]:
        scorecards[tier_name] = {
            "combined": score_tier_portfolio(combined_evals, tier_flag),
            "by_market": {m: score_tier_portfolio(per_market_evals[m], tier_flag) for m in active_markets},
        }

    # Ensemble probability arrays for calibration & workbook harmonization
    ens_probs = {}
    for key in ["p_over25", "p_btts_yes", "p_1x", "p_x2"]:
        if all(key in model_preds[m] for m in panel.model_names):
            mat = np.vstack([np.asarray(model_preds[m][key], dtype=float) for m in panel.model_names])
            ens_probs[key] = np.median(mat, axis=0) if panel.agg_method == "median" else np.mean(mat, axis=0)

    return {
        "panel": panel.panel_name,
        "k": panel.k,
        "models": list(panel.model_names),
        "active_markets": list(active_markets),
        "per_market_evals": per_market_evals,
        "scorecards": scorecards,
        "ens_probs": ens_probs,
    }
