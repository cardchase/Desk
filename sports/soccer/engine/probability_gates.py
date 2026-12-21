"""
sports/soccer/engine/probability_gates.py
========================================================================================
Institutional High-Conviction Probability Floor & Odds Gating Engine:
Filters out low-probability, high-variance derivative bets that carry nominal EV on paper
but induce long-tail loss clustering. Enforces Policy A: Institutional Minimum Odds Floor
(Odds >= 1.50) across all markets and eliminates hidden same-match correlated leverage.
========================================================================================
"""

import math
import numpy as np
import pandas as pd

def evaluate_totals_bet(
    prob_over: float,
    prob_under: float,
    odds_over: float,
    odds_under: float,
    actual_goals: float | None = None,
    prob_floor: float = 0.45,
    min_ev_ratio: float = 1.05,
    min_odds: float = 1.50
) -> dict:
    """
    Applies the probability floor gate, EV threshold, and institutional minimum odds floor
    (Odds >= 1.50) for Over/Under 2.5. Rejects any heavy-chalk or micro-odds bet.
    Returns bet pick string, result (WON/LOST/PASS), and PnL.
    """
    if (
        pd.isnull(odds_over) or pd.isnull(odds_under) or
        odds_over <= 1.0 or odds_under <= 1.0 or
        pd.isnull(prob_over) or pd.isnull(prob_under)
    ):
        return {"market": "Totals", "pick": "PASS", "result": "PASS", "stake": 0.0, "pnl": 0.0, "ev_ratio": 0.0, "odds": np.nan, "prob": 0.0}

    po = float(prob_over)
    pu = float(prob_under)
    oo = float(odds_over)
    ou = float(odds_under)

    ev_o = po * oo
    ev_u = pu * ou
    can_o = (po >= prob_floor) and (ev_o >= min_ev_ratio) and (oo >= min_odds)
    can_u = (pu >= prob_floor) and (ev_u >= min_ev_ratio) and (ou >= min_odds)

    if can_o and (not can_u or ev_o >= ev_u):
        pick = f"Over 2.5 @ {oo:.2f}"
        if actual_goals is not None and not pd.isnull(actual_goals):
            won = actual_goals > 2.5
            res = "WON" if won else "LOST"
            pnl = (oo - 1.0) if won else -1.0
        else:
            res, pnl = "PENDING", 0.0
        return {"market": "Totals", "pick": pick, "result": res, "stake": 1.0, "pnl": pnl, "ev_ratio": round(ev_o, 3), "odds": oo, "prob": round(po, 4)}

    if can_u:
        pick = f"Under 2.5 @ {ou:.2f}"
        if actual_goals is not None and not pd.isnull(actual_goals):
            won = actual_goals < 2.5
            res = "WON" if won else "LOST"
            pnl = (ou - 1.0) if won else -1.0
        else:
            res, pnl = "PENDING", 0.0
        return {"market": "Totals", "pick": pick, "result": res, "stake": 1.0, "pnl": pnl, "ev_ratio": round(ev_u, 3), "odds": ou, "prob": round(pu, 4)}

    return {"market": "Totals", "pick": "PASS", "result": "PASS", "stake": 0.0, "pnl": 0.0, "ev_ratio": 0.0, "odds": np.nan, "prob": 0.0}


def evaluate_btts_bet(
    prob_btts_yes: float,
    prob_btts_no: float,
    odds_yes: float,
    odds_no: float,
    home_score: float | None = None,
    away_score: float | None = None,
    prob_floor: float = 0.52,
    min_ev_ratio: float = 1.05,
    min_odds: float = 1.50
) -> dict:
    """
    Applies the probability floor gate, EV threshold, and institutional minimum odds floor
    (Odds >= 1.50) for Both Teams To Score. Rejects any heavy-chalk or micro-odds bet.
    Returns bet pick string, result (WON/LOST/PASS), and PnL.
    """
    if (
        pd.isnull(odds_yes) or pd.isnull(odds_no) or
        odds_yes <= 1.0 or odds_no <= 1.0 or
        pd.isnull(prob_btts_yes) or pd.isnull(prob_btts_no)
    ):
        return {"market": "BTTS", "pick": "PASS", "result": "PASS", "stake": 0.0, "pnl": 0.0, "ev_ratio": 0.0, "odds": np.nan, "prob": 0.0}

    py = float(prob_btts_yes)
    pn = float(prob_btts_no)
    oy = float(odds_yes)
    on = float(odds_no)

    ev_y = py * oy
    ev_n = pn * on
    can_y = (py >= prob_floor) and (ev_y >= min_ev_ratio) and (oy >= min_odds)
    can_n = (pn >= prob_floor) and (ev_n >= min_ev_ratio) and (on >= min_odds)

    if can_y and (not can_n or ev_y >= ev_n):
        pick = f"BTTS Yes @ {oy:.2f}"
        if home_score is not None and away_score is not None and not pd.isnull(home_score) and not pd.isnull(away_score):
            won = (home_score > 0) and (away_score > 0)
            res = "WON" if won else "LOST"
            pnl = (oy - 1.0) if won else -1.0
        else:
            res, pnl = "PENDING", 0.0
        return {"market": "BTTS", "pick": pick, "result": res, "stake": 1.0, "pnl": pnl, "ev_ratio": round(ev_y, 3), "odds": oy, "prob": round(py, 4)}

    if can_n:
        pick = f"BTTS No @ {on:.2f}"
        if home_score is not None and away_score is not None and not pd.isnull(home_score) and not pd.isnull(away_score):
            won = not ((home_score > 0) and (away_score > 0))
            res = "WON" if won else "LOST"
            pnl = (on - 1.0) if won else -1.0
        else:
            res, pnl = "PENDING", 0.0
        return {"market": "BTTS", "pick": pick, "result": res, "stake": 1.0, "pnl": pnl, "ev_ratio": round(ev_n, 3), "odds": on, "prob": round(pn, 4)}

    return {"market": "BTTS", "pick": "PASS", "result": "PASS", "stake": 0.0, "pnl": 0.0, "ev_ratio": 0.0, "odds": np.nan, "prob": 0.0}


def evaluate_double_chance_bet(
    prob_1x: float,
    prob_x2: float,
    odds_1x: float,
    odds_x2: float,
    home_score: float | None = None,
    away_score: float | None = None,
    prob_floor: float = 0.50,
    min_ev_ratio: float = 1.04,
    min_odds: float = 1.50
) -> dict:
    """
    Evaluates Double Chance ticket under Policy A (Odds >= 1.50 hard institutional floor).
    Strictly forbids sub-1.50 micro-odds chalk.
    """
    if (
        pd.isnull(odds_1x) or pd.isnull(odds_x2) or
        odds_1x <= 1.0 or odds_x2 <= 1.0 or
        pd.isnull(prob_1x) or pd.isnull(prob_x2)
    ):
        return {"market": "Double Chance", "pick": "PASS", "result": "PASS", "stake": 0.0, "pnl": 0.0, "ev_ratio": 0.0, "odds": np.nan, "prob": 0.0}

    p1x = float(prob_1x)
    px2 = float(prob_x2)
    o1x = float(odds_1x)
    ox2 = float(odds_x2)

    ev_1x = p1x * o1x
    ev_x2 = px2 * ox2

    can_1x = (p1x >= prob_floor) and (ev_1x >= min_ev_ratio) and (o1x >= min_odds)
    can_x2 = (px2 >= prob_floor) and (ev_x2 >= min_ev_ratio) and (ox2 >= min_odds)

    if can_1x and can_x2:
        # Pick the higher EV option
        if ev_1x >= ev_x2:
            pick, odd, p_val, ev_val, sel = f"DC 1X @ {o1x:.2f}", o1x, p1x, ev_1x, "1X"
        else:
            pick, odd, p_val, ev_val, sel = f"DC X2 @ {ox2:.2f}", ox2, px2, ev_x2, "X2"
    elif can_1x:
        pick, odd, p_val, ev_val, sel = f"DC 1X @ {o1x:.2f}", o1x, p1x, ev_1x, "1X"
    elif can_x2:
        pick, odd, p_val, ev_val, sel = f"DC X2 @ {ox2:.2f}", ox2, px2, ev_x2, "X2"
    else:
        return {"market": "Double Chance", "pick": "PASS", "result": "PASS", "stake": 0.0, "pnl": 0.0, "ev_ratio": 0.0, "odds": np.nan, "prob": 0.0}

    if home_score is not None and away_score is not None and not pd.isnull(home_score) and not pd.isnull(away_score):
        if sel == "1X":
            won = (home_score >= away_score)
        else:
            won = (away_score >= home_score)
        res = "WON" if won else "LOST"
        pnl = (odd - 1.0) if won else -1.0
    else:
        res, pnl = "PENDING", 0.0

    return {
        "market": "Double Chance",
        "pick": pick,
        "result": res,
        "stake": 1.0,
        "pnl": pnl,
        "ev_ratio": round(ev_val, 3),
        "odds": odd,
        "prob": round(p_val, 4)
    }


def apply_match_exposure_cap(tickets: list[dict], max_match_stake: float = 2.0) -> list[dict]:
    """
    Limits total deployed capital on any single match to max_match_stake (e.g. <= 2.0 units).
    When 3 markets qualify on the same fixture (DC + Totals + BTTS = 3.0u), sorts by
    highest expected value ratio (EV) and preserves only the top opportunities up to the cap,
    logging excess bets as 'PASS (Exposure Cap)'.
    """
    # Group by match identifier
    by_match = {}
    for idx, t in enumerate(tickets):
        stk = t.get('stake', t.get('Stake_Units', 0.0))
        if t.get('pick') == 'PASS' or stk <= 0.0:
            continue
        m = t.get('match_id', t.get('Match', f"match_{idx}"))
        by_match.setdefault(m, []).append((idx, t))

    capped_tickets = [dict(t) for t in tickets]
    for m, m_tickets in by_match.items():
        if len(m_tickets) <= max_match_stake:
            continue
        # Sort by EV ratio descending
        sorted_m = sorted(m_tickets, key=lambda x: x[1].get('ev_ratio', 1.0), reverse=True)
        # Keep top max_match_stake items, cancel the rest
        for rank, (orig_idx, bet_data) in enumerate(sorted_m):
            if rank >= max_match_stake:
                capped_tickets[orig_idx]['pick'] = f"PASS (Exposure Cap: {bet_data.get('pick', bet_data.get('Pick', ''))})"
                capped_tickets[orig_idx]['result'] = "PASS"
                capped_tickets[orig_idx]['stake'] = 0.0
                capped_tickets[orig_idx]['Stake_Units'] = 0.0
                capped_tickets[orig_idx]['pnl'] = 0.0

    return capped_tickets


def calculate_portfolio_metrics(pnl_series: list[float], picks_series: list[str], results_series: list[str]) -> dict:
    """Computes exact syndicate statistics under strict flat 1.0u staking."""
    bets = sum(1 for p in picks_series if p != "PASS" and not str(p).startswith("PASS"))
    wins = sum(1 for r in results_series if str(r).upper() in ("WON", "WIN"))
    pnl = float(sum(pnl_series))
    sr = (wins / bets * 100.0) if bets > 0 else 0.0
    roi = (pnl / bets * 100.0) if bets > 0 else 0.0
    
    # Calculate drawdown curve across the placed bets only
    active_pnl = [pnl_series[i] for i, p in enumerate(picks_series) if p != "PASS" and not str(p).startswith("PASS")]
    if active_pnl:
        cum = np.cumsum(active_pnl)
        peak = np.maximum.accumulate(cum)
        dd = peak - cum
        max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0
    else:
        max_dd = 0.0
    
    return {
        "bets": bets,
        "wins": wins,
        "strike_rate": round(sr, 2),
        "staked": float(bets),
        "net_profit": round(pnl, 2),
        "roi": round(roi, 2),
        "max_drawdown": round(max_dd, 2)
    }


def calculate_interleaved_portfolio_metrics(all_tickets_df: pd.DataFrame) -> dict:
    """
    Computes global multi-league syndicate portfolio metrics by interleaving all bets
    by exact chronological date/time. Eliminates the artificial 'sequential league concatenation'
    illusion and reveals true portfolio-wide maximum drawdown and Value-at-Risk (VaR).
    """
    if all_tickets_df.empty:
        return {"bets": 0, "wins": 0, "strike_rate": 0.0, "staked": 0.0, "net_profit": 0.0, "roi": 0.0, "max_drawdown": 0.0}

    df = all_tickets_df.copy()
    # Filter active bets
    df = df[df['Pick'].notnull() & ~df['Pick'].str.startswith('PASS') & (df['Stake_Units'] > 0)].copy()
    if df.empty:
        return {"bets": 0, "wins": 0, "strike_rate": 0.0, "staked": 0.0, "net_profit": 0.0, "roi": 0.0, "max_drawdown": 0.0}

    # Ensure Date sorting
    date_col = 'Date_Clean' if 'Date_Clean' in df.columns else ('Date' if 'Date' in df.columns else None)
    if date_col:
        df['dt_sort'] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.sort_values(by='dt_sort').reset_index(drop=True)

    bets = len(df)
    wins = int(df['Result'].astype(str).str.upper().isin(['WON', 'WIN']).sum())
    pnl = float(df['PnL'].sum())
    staked = float(df['Stake_Units'].sum())
    sr = (wins / bets * 100.0) if bets > 0 else 0.0
    roi = (pnl / staked * 100.0) if staked > 0 else 0.0

    cum = df['PnL'].cumsum().values
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0

    return {
        "bets": bets,
        "wins": wins,
        "strike_rate": round(sr, 2),
        "staked": round(staked, 2),
        "net_profit": round(pnl, 2),
        "roi": round(roi, 2),
        "max_drawdown": round(max_dd, 2)
    }
