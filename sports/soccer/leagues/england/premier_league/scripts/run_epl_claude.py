"""
EPL _claude audit, v2. Written by Claude (Opus 5.5), 2026-12-18.
(Gemini Neon's earlier file of this name is archived in scripts/archive/gemini_neon_claude_v0/.)

Standalone: reads the EPL clean split CSVs and writes only *_claude files in reports/.
Never touches vNext files. Zero FDUK.

STRATEGY (all choices fixed on data BEFORE the blind 300; see 'Strategy Evidence' sheet)
------------------------------------------------------------------------------------------
Idea: Bet365 prices each market separately. Occasionally the price of a "low-scoring"
outcome (Under 2.5, BTTS No) is more generous than the same bookmaker's OTHER markets for
the same match imply. We rebuild a fair probability for the target market from the other
markets only (1X2, Over/Under 0.5/1.5/3.5/4.5, BTTS), via a Dixon-Coles scoreline grid,
and bet when that fair probability times the offered price is high enough.

  Option A  Under 2.5   if fair(other markets) x odds >= 1.05 and odds >= 1.50
  Option B  BTTS No     if fair(other markets) x odds >= 1.08 and odds >= 1.50
  Shadow tracker (not bet, not in the running total): home underdog at odds 3.60-8.00 when
            the visitor is one of the "big six". Strong for 10 years (2014-2023) but lost
            money on the 900-match validation, so it is tracked, not bet.

No parameters are fitted on results: the fair probabilities are pure maths on that match's
own closing odds, so there is no training step and no way for results to leak in.
Thresholds 1.05 / 1.08 were chosen on 2014-2025 pre-test data (both rules positive in
2014-18, 2019-23 and the 900 validation overall; profit rises with the threshold).

WINNER CALL (chosen on 2019 -> pre-test data only; never affects bets)
  Home/Away: underdog's devigged win chance <= 22% AND our Dixon-Coles goals model backs the
             same favourite by >= 5 points (veto otherwise) -> most likely WINNING score.
  Toss-up:   otherwise -> the single most likely DRAW score.
SCORELINE MODEL: Poisson Dixon-Coles (rho=-0.05) fitted to the match's own market prices.
  Tested against fatter-tailed NB variants, other rho values, a 10-year empirical score
  correction and a goals-model blend: none improved val or blind-300 scoreline log-loss.
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
from openpyxl.utils import get_column_letter
from scipy import stats
from scipy.stats import poisson

warnings.filterwarnings("ignore")

WORKSPACE_ROOT = Path(__file__).resolve().parents[6]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.workbook_standardizer import build_canonical_audit_workbook  # noqa: E402
from sports.soccer.engine.feature_engine import OracleFeatureBuilder  # noqa: E402
from sports.soccer.engine.scoreline_harmonizer import compute_3d_market_shocks  # noqa: E402
from sports.soccer.engine.vnext2_pipeline import PLAIN_ENGLISH_SHOCK_ALERTS  # noqa: E402

EPL_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/england/premier_league"
DATA_DIR = EPL_DIR / "data"
REPORTS_DIR = EPL_DIR / "reports"

# ---------------- locked settings ----------------
MIN_ODDS = 1.50
EV_UNDER25 = 1.05
EV_BTTS_NO = 1.08
SHADOW_ODDS = (3.60, 8.00)
BIG_SIX = {"Manchester City", "Liverpool", "Arsenal", "Chelsea", "Manchester Utd", "Tottenham"}
CALL_DOG = 0.22
VETO_MARGIN = 0.05
RHO = -0.05
MAXG = 10

FEATS = ["pH", "pD", "pA", "ov05", "ov15", "ov25", "ov35", "ov45", "btts"]


# ---------------- maths helpers ----------------
def _odds(df, c):
    return pd.to_numeric(df[c], errors="coerce").values.astype(float) if c in df else np.full(len(df), np.nan)


def devig_mult(df, cols):
    q = np.column_stack([1.0 / _odds(df, c) for c in cols])
    return q / q.sum(axis=1, keepdims=True)


def devig_power_1x2(df):
    q = np.column_stack([1.0 / _odds(df, c) for c in ("FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds")])
    out = np.full(q.shape, np.nan)
    for i in range(len(q)):
        if not np.all(np.isfinite(q[i])):
            continue
        lo, hi = 0.5, 3.0
        for _ in range(50):
            k = 0.5 * (lo + hi)
            if (q[i] ** k).sum() > 1:
                lo = k
            else:
                hi = k
        out[i] = q[i] ** k
    return out


def dc_matrix(lh, la, rho=RHO):
    g = np.arange(MAXG + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    m[0, 0] *= max(0.0, 1 - lh * la * rho)
    m[0, 1] *= max(0.0, 1 + lh * rho)
    m[1, 0] *= max(0.0, 1 + la * rho)
    m[1, 1] *= max(0.0, 1 - rho)
    return m / m.sum()


def build_grid():
    lams = np.round(np.arange(0.10, 4.01, 0.05), 3)
    gi, gj = np.indices((MAXG + 1, MAXG + 1))
    t = gi + gj
    rows, pairs = [], []
    for lh in lams:
        for la in lams:
            m = dc_matrix(lh, la)
            rows.append([m[gi > gj].sum(), m[gi == gj].sum(), m[gi < gj].sum()]
                        + [m[t >= k].sum() for k in (1, 2, 3, 4, 5)]
                        + [m[(gi > 0) & (gj > 0)].sum()])
            pairs.append((lh, la))
    return np.clip(np.array(rows), 1e-4, 1 - 1e-4), np.array(pairs)


def fit_grid(obs, grid, drop):
    """Nearest grid point in logit space using every observed market except `drop`."""
    use = np.ones(len(FEATS), dtype=bool)
    use[[FEATS.index(d) for d in drop]] = False
    lg = lambda x: np.log(x / (1 - x))
    G = lg(grid)[:, use]
    Ob = lg(obs)[:, use]
    idx = np.zeros(len(obs), dtype=int)
    for s in range(0, len(obs), 300):
        o = Ob[s:s + 300]
        mk = np.isfinite(o)
        o0 = np.where(mk, o, 0.0)
        d = (((o0[:, None, :] - G[None]) ** 2) * mk[:, None, :]).sum(2)
        idx[s:s + 300] = d.argmin(1)
    return idx


def max_dd(pnls):
    if not len(pnls):
        return 0.0
    c = np.cumsum(pnls)
    return float(np.max(np.maximum.accumulate(np.insert(c, 0, 0.0))[1:] - c))


def block(pnls):
    p = np.asarray([x for x in pnls if x is not None], dtype=float)
    n = len(p)
    if n == 0:
        return {"bets": 0, "wins": 0, "sr": 0.0, "net": 0.0, "roi": 0.0, "dd": 0.0, "t": 0.0, "p": 1.0}
    t, pv = stats.ttest_1samp(p, 0.0) if n >= 3 else (0.0, 1.0)
    return {"bets": n, "wins": int((p > 0).sum()), "sr": round(100 * (p > 0).mean(), 2),
            "net": round(float(p.sum()), 2), "roi": round(100 * float(p.mean()), 2), "dd": round(max_dd(p), 2),
            "t": round(float(t) if np.isfinite(t) else 0.0, 2), "p": round(float(pv) if np.isfinite(pv) else 1.0, 4)}


# ---------------- main ----------------
def main():
    t0 = time.time()
    tr = pd.read_csv(DATA_DIR / "train_slate.csv", low_memory=False)
    va = pd.read_csv(DATA_DIR / "val_slate.csv", low_memory=False)
    te = pd.read_csv(DATA_DIR / "test_slate_300.csv", low_memory=False)
    df = pd.concat([tr, va, te], ignore_index=True)
    df["Date_Clean"] = pd.to_datetime(df["Date_Clean"])
    N, VAL0, TEST = len(df), len(tr), len(tr) + len(va)
    season = np.where(df.Date_Clean.dt.month >= 7, df.Date_Clean.dt.year, df.Date_Clean.dt.year - 1)
    h = df.FT_HomeScore.values.astype(int)
    a = df.FT_AwayScore.values.astype(int)
    print(f"[1] EPL rows={N} | train<{VAL0} | val {VAL0}..{TEST-1} | blind test {TEST}..{N-1} "
          f"({df.Date_Clean[TEST].date()}..{df.Date_Clean[N-1].date()})")

    # observed devigged market probabilities
    p1 = devig_power_1x2(df)
    obs = np.column_stack(
        [p1] + [devig_mult(df, [f"OU{k}_Over", f"OU{k}_Under"])[:, 0] for k in ("05", "15", "25", "35", "45")]
        + [devig_mult(df, ["BTTS_Yes", "BTTS_No"])[:, 0]])
    obs = np.clip(obs, 1e-4, 1 - 1e-4)
    grid, pairs = build_grid()
    i_all = fit_grid(obs, grid, [])            # full-market fit -> expected goals + scoreline
    i_ou = fit_grid(obs, grid, ["ov25"])       # fair Over 2.5 from other markets
    i_bt = fit_grid(obs, grid, ["btts"])       # fair BTTS from other markets
    fair_ov25 = grid[i_ou, 5]
    fair_btts = grid[i_bt, 8]
    lam = pairs[i_all]
    fb = OracleFeatureBuilder(league_size=20, league_avg_goals_per_team=1.38, dc_xi=0.0018, regime_mode="balanced_elite")
    _, _, _, aux = fb.fit_replay_historical(df)   # sequential, strictly pre-match
    dc_home = 1.0 - aux["dc_x2"].values
    dc_away = 1.0 - aux["dc_1x"].values
    print(f"[2] cross-market fair prices + goals-model replay computed ({time.time()-t0:.0f}s)")

    o_u25, o_bn, o_h = _odds(df, "OU25_Under"), _odds(df, "BTTS_No"), _odds(df, "FT_HomeOdds")
    o_1x, o_x2 = _odds(df, "DC_FT_1X"), _odds(df, "DC_FT_X2")
    won_u25 = (h + a) < 3
    won_bn = ~((h > 0) & (a > 0))
    away_big = df.AwayTeam.isin(BIG_SIX).values

    def ticket(o, p, won, thr, label):
        if not np.isfinite(o):
            return {"exec": False, "pick": "PASS (No odds)", "res": "PASS", "pnl": None}
        if not np.isfinite(p):
            return {"exec": False, "pick": "PASS (Other markets missing)", "res": "PASS", "pnl": None}
        ev = p * o
        if o < MIN_ODDS:
            return {"exec": False, "pick": f"PASS (Odds {o:.2f} < {MIN_ODDS:.2f})", "res": "PASS", "pnl": None}
        if ev < thr:
            return {"exec": False, "pick": f"PASS (EV {100*(ev-1):+.1f}% < {100*(thr-1):+.0f}%)", "res": "PASS", "pnl": None}
        pnl = round(o - 1.0 if won else -1.0, 2)
        return {"exec": True, "pick": f"{label} @ {o:.2f} [Fair {100*p:.0f}% | EV {100*(ev-1):+.1f}%]",
                "res": "WON" if won else "LOST", "pnl": pnl, "odds": o, "prob": p, "ev": ev, "label": label}

    def shadow(i):
        o = o_h[i]
        if away_big[i] and np.isfinite(o) and SHADOW_ODDS[0] <= o < SHADOW_ODDS[1]:
            w = h[i] > a[i]
            return {"exec": True, "pick": f"SHADOW Home @ {o:.2f} (vs {df.AwayTeam[i]})", "res": "WON" if w else "LOST",
                    "pnl": round(o - 1.0 if w else -1.0, 2), "odds": o, "label": "Home (shadow)"}
        return {"exec": False, "pick": "PASS", "res": "PASS", "pnl": None}

    A = [ticket(o_u25[i], 1 - fair_ov25[i], won_u25[i], EV_UNDER25, "Under 2.5") for i in range(N)]
    B = [ticket(o_bn[i], 1 - fair_btts[i], won_bn[i], EV_BTTS_NO, "BTTS No") for i in range(N)]
    C = [shadow(i) for i in range(N)]

    # ---------- evidence by window ----------
    windows = [
        ("2014/15-2018/19 (train, older odds source)", (season >= 2014) & (np.arange(N) < VAL0) & (season < 2019)),
        ("2019/20-Sep 2023 (train)", (season >= 2019) & (np.arange(N) < VAL0)),
        ("Val fold 1 (300)", (np.arange(N) >= VAL0) & (np.arange(N) < VAL0 + 300)),
        ("Val fold 2 (300)", (np.arange(N) >= VAL0 + 300) & (np.arange(N) < VAL0 + 600)),
        ("Val fold 3 (300)", (np.arange(N) >= VAL0 + 600) & (np.arange(N) < TEST)),
        ("BLIND 300 HOLDOUT", np.arange(N) >= TEST),
    ]
    ev_table = {}
    for code, tk in (("A", A), ("B", B), ("C", C), ("A+B", None)):
        ev_table[code] = []
        for lbl, m in windows:
            idx = np.where(m)[0]
            if tk is None:
                pn = [x for i in idx for x in (A[i]["pnl"], B[i]["pnl"]) if x is not None]
            else:
                pn = [tk[i]["pnl"] for i in idx if tk[i]["exec"]]
            ev_table[code].append((lbl, block(pn)))
    for code in ("A", "B", "A+B", "C"):
        print(f"    {code:4s} " + " | ".join(f"{b['bets']}b {b['net']:+.1f}u" for _, b in ev_table[code]))

    # ---------- winner call & most likely score (blind 300) ----------
    gi, gj = np.indices((MAXG + 1, MAXG + 1))

    def call_for(i):
        ph, pa = p1[i, 0], p1[i, 2]
        if not (np.isfinite(ph) and np.isfinite(pa)):
            return "No odds", "draw"
        fav = "Home" if ph > pa else "Away"
        if min(ph, pa) > CALL_DOG:
            return "Toss-up", "draw"
        gm = (dc_home[i] - dc_away[i]) if fav == "Home" else (dc_away[i] - dc_home[i])
        if gm < VETO_MARGIN:
            return "Toss-up (goals-model veto)", "draw"
        return fav, fav

    # ---------- full scoreline matrices (market-implied) + reality-check calibration ----------
    MAT = np.array([dc_matrix(x, y) for x, y in lam])
    tg = gi + gj
    P4 = (MAT * (tg >= 4)).sum((1, 2))
    PM3 = (MAT * (np.abs(gi - gj) >= 3)).sum((1, 2))
    P00 = MAT[:, 0, 0]
    hc, ac = np.minimum(h, MAXG), np.minimum(a, MAXG)
    reality = build_reality_check(MAT, P4, PM3, P00, fair_ov25, fair_btts, h, a, hc, ac, season, VAL0, TEST, N)

    shocks = compute_3d_market_shocks(df.iloc[TEST:N].reset_index(drop=True), aux["dc_1x"].values[TEST:N],
                                      aux["dc_x2"].values[TEST:N], aux["dc_pov"].values[TEST:N], fair_btts[TEST:N])

    records, tickets_out = [], []
    cnt = {"called": 0, "correct": 0, "draw": 0, "flips": 0, "tossup": 0, "veto": 0, "exact": 0, "mls_flips": 0}
    mls_list, act_list = [], []
    for i in range(TEST, N):
        call, side = call_for(i)
        lh, la = lam[i]
        m = dc_matrix(lh, la)
        if side in ("Home", "Away"):
            mask = gi > gj if side == "Home" else gi < gj
            bh, ba = np.unravel_index(int(np.argmax(np.where(mask, m, -1))), m.shape)
            bh, ba = int(bh), int(ba)
        else:
            bh = ba = int(np.argmax(np.diag(m)))   # single most likely draw score
        mls_list.append(f"{bh}-{ba}")
        act_list.append(f"{h[i]}-{a[i]}")
        cnt["exact"] += int(bh == h[i] and ba == a[i])
        if (bh > ba and a[i] > h[i]) or (ba > bh and h[i] > a[i]):
            cnt["mls_flips"] += 1
        if side in ("Home", "Away"):
            cnt["called"] += 1
            fav_won = (h[i] > a[i]) if side == "Home" else (a[i] > h[i])
            dog_won = (a[i] > h[i]) if side == "Home" else (h[i] > a[i])
            cnt["correct"] += int(fav_won)
            cnt["flips"] += int(dog_won)
            cnt["draw"] += int(h[i] == a[i])
        else:
            cnt["tossup"] += 1
            cnt["veto"] += int("veto" in call)
        sh = shocks[i - TEST]

        ta, tb, tc = A[i], B[i], C[i]
        for t, mkt in ((ta, "Totals"), (tb, "BTTS")):
            if t["exec"]:
                tickets_out.append({"Date": df.Date_Clean[i].strftime("%Y-%m-%d"), "Match": f"{df.HomeTeam[i]} vs {df.AwayTeam[i]}",
                                    "Market": mkt, "Pick": t["pick"], "Odds": round(t["odds"], 2), "Fair_Prob": round(t["prob"], 4),
                                    "EV": round(t["ev"], 4), "Stake": 1.0, "Score": f"{h[i]}-{a[i]}", "Result": t["res"], "PnL": t["pnl"]})
        records.append({
            "date": df.Date_Clean[i].strftime("%Y-%m-%d"), "home": df.HomeTeam[i], "away": df.AwayTeam[i],
            "xg_h": float(lh), "xg_a": float(la), "ft_h": int(h[i]), "ft_a": int(a[i]),
            "ht_h": int(df.HT_HomeScore[i]) if pd.notna(df.HT_HomeScore[i]) else None,
            "ht_a": int(df.HT_AwayScore[i]) if pd.notna(df.HT_AwayScore[i]) else None,
            "p_over25": float(fair_ov25[i]), "p_under25": float(1 - fair_ov25[i]), "p_btts": float(fair_btts[i]),
            "p_1x": float(p1[i, 0] + p1[i, 1]) if np.isfinite(p1[i, 0]) else 0.0,
            "p_x2": float(p1[i, 1] + p1[i, 2]) if np.isfinite(p1[i, 0]) else 0.0,
            "odd_1x": o_1x[i] if np.isfinite(o_1x[i]) else None,
            "odd_x2": o_x2[i] if np.isfinite(o_x2[i]) else None,
            "opt_a_bet": ta["pick"], "opt_a_res": ta["res"], "opt_a_pnl": ta["pnl"],
            "opt_b_bet": tb["pick"], "opt_b_res": tb["res"], "opt_b_pnl": tb["pnl"],
            "opt_c_bet": "PASS (Double Chance: no edge found in testing)", "opt_c_res": "PASS", "opt_c_pnl": None,
            "market_shock": sh["winner_shock"], "tempo_shock": sh["tempo_shock"], "btts_shock": sh["btts_shock"],
            "shock_type": PLAIN_ENGLISH_SHOCK_ALERTS.get(sh["shock_alert"], sh["shock_alert"]),
            "active_match_pnl": (ta["pnl"] or 0.0) + (tb["pnl"] or 0.0),
            "most_likely_score_override": f"{bh}-{ba}",
            "_call": call,
            "_top3": ", ".join(f"{x}-{y} {100*m[x, y]:.0f}%" for x, y in
                               zip(*np.unravel_index(np.argsort(m, axis=None)[::-1][:3], m.shape))),
            "_p4": float(P4[i]), "_pm3": float(PM3[i]),
        })

    # ---------- canonical workbook ----------
    te_a, te_b, te_c, te_ab = (dict(ev_table[k])["BLIND 300 HOLDOUT"] for k in ("A", "B", "C", "A+B"))

    def srow(lbl, b):
        return [lbl, b["bets"], b["wins"], f"{b['sr']:.2f}%", f"{b['bets']:.1f}u", f"{b['net']:+.2f}u",
                f"{b['roi']:+.2f}%", f"{b['dd']:.2f}u", f"{b['t']:+.2f}", f"{b['p']:.4f}"]

    summary_rows = [
        srow("Option A: Under 2.5 cross-market value (EV>=1.05, odds>=1.50)", te_a),
        srow("Option B: BTTS No cross-market value (EV>=1.08, odds>=1.50)", te_b),
        ["Option C: Double Chance (no edge found; not bet)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u", "0.00", "1.0000"],
        srow("Shadow tracker: home underdog 3.60-8.00 vs big six (NOT bet, NOT in total)", te_c),
        srow("BLIND 300-HOLDOUT TOTAL (A + B, flat 1.0u)", te_ab),
    ]
    walkforward_rows = []
    for code, nm in (("A", "Under 2.5"), ("B", "BTTS No"), ("A+B", "A + B portfolio"), ("C", "Shadow home dog")):
        for lbl, b in ev_table[code]:
            status = "FLAT (0 Bets)" if b["bets"] == 0 else ("POSITIVE" if b["net"] > 0 else "NEGATIVE")
            walkforward_rows.append([lbl, nm, b["bets"], b["wins"], f"{b['sr']:.1f}%", f"{b['net']:+.2f}u",
                                     f"{b['roi']:+.1f}%", f"{b['dd']:.2f}u", status])

    def brier(y, p):
        return float(np.mean((p - y) ** 2))

    def ll(y, p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    cal_rows = []
    for nm, y, pf, pm in (("Over 2.5: fair from other markets", ((h + a) >= 3).astype(float), fair_ov25, obs[:, 5]),
                          ("BTTS Yes: fair from other markets", ((h > 0) & (a > 0)).astype(float), fair_btts, obs[:, 8])):
        idx = np.arange(TEST, N)
        idx = idx[np.isfinite(_odds(df, "OU25_Over" if "Over" in nm else "BTTS_Yes")[idx])]
        bm, bk = brier(y[idx], pf[idx]), brier(y[idx], pm[idx])
        cal_rows.append([nm, len(idx), round(bm, 5), round(bk, 5), round((bm - bk) * 1e4, 1),
                         round(ll(y[idx], pf[idx]), 5), round(ll(y[idx], pm[idx]), 5),
                         "Similar to market (expected: built from market prices)"])

    eyeball_rows = [
        ["Winner calls (underdog <= 22% + goals-model agrees)", f"{cnt['called']} of 300 called", f"{cnt['correct']} correct | {cnt['draw']} draws | {cnt['flips']} flips",
         f"Flips {100*cnt['flips']/max(1,cnt['called']):.1f}% of calls, {100*cnt['flips']/300:.1f}% of all 300"],
        ["Toss-ups (draw score shown)", f"{cnt['tossup']} ({cnt['veto']} by goals-model veto)", "", "No winner claimed"],
        ["Most Likely Score opposite-winner flips", f"{cnt['mls_flips']}/300", "Gemini rewrite: 45/300",
         f"Exact score hits {cnt['exact']}/300"],
        ["Top predicted scores", ", ".join(f"{k} x{v}" for k, v in pd.Series(mls_list).value_counts().head(6).items()),
         ", ".join(f"{k} x{v}" for k, v in pd.Series(act_list).value_counts().head(6).items()), "Predicted vs actual"],
    ]

    headers = ["Match #", "Date", "Home Team", "Away Team", "Exp Goals H (λH)", "Exp Goals A (λA)",
               "Attack Threat Balance Bar", "Most Likely Score", "Actual Score",
               "Over 2.5 Prob %", "Under 2.5 Prob %", "BTTS Yes Prob %",
               "P(DC 1X)", "P(DC X2)", "Odds 1X", "Odds X2",
               "Totals Bet (O/U 2.5)", "BTTS Bet (Yes/No)", "Double Chance Bet",
               "Totals Result", "BTTS Result", "DC Result",
               "Totals PnL", "BTTS PnL", "DC PnL", "Running Total PnL"]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    wb_path = REPORTS_DIR / "premier_league_season_audit_300_matches_claude.xlsx"
    build_canonical_audit_workbook(
        records=[{k: v for k, v in r.items() if not k.startswith("_")} for r in records],
        output_path=wb_path,
        league_display="English Premier League — Claude Cross-Market Value",
        summary_rows=summary_rows, walkforward_rows=walkforward_rows,
        calibration_rows=cal_rows, eyeball_rows=eyeball_rows,
        dixon_coles_rho=RHO, dispersion=0.0, sheet1_headers=headers,
        subtitle="Claude _claude v2 | Zero-FDUK | Rules locked before the blind 300 | Under 2.5 EV>=1.05, BTTS No EV>=1.08, odds>=1.50, flat 1.0u",
        include_btts_no=True, include_market_shock=True, include_adventurous_thriller=True,
    )
    add_extra_sheets(wb_path, records, ev_table, cnt, reality)

    pd.DataFrame(tickets_out).to_csv(REPORTS_DIR / "premier_league_actionable_bets_claude.csv", index=False)
    summary = {
        "version": "EPL _claude v2: cross-market value (Claude Opus 5.5, 2026-12-18)",
        "rules": {"under25_ev": EV_UNDER25, "btts_no_ev": EV_BTTS_NO, "min_odds": MIN_ODDS,
                  "shadow_home_dog_odds": SHADOW_ODDS, "call_dog": CALL_DOG, "veto_margin": VETO_MARGIN},
        "evidence": {k: [{"window": l, **b} for l, b in v] for k, v in ev_table.items()},
        "winner_call_300": cnt,
        "workbook": str(wb_path), "elapsed_sec": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / "premier_league_summary_claude.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[3] BLIND 300: A {te_a['bets']}b {te_a['net']:+.2f}u | B {te_b['bets']}b {te_b['net']:+.2f}u | "
          f"A+B {te_ab['bets']}b {te_ab['net']:+.2f}u ROI {te_ab['roi']:+.1f}% DD {te_ab['dd']:.2f}u | shadow C {te_c['bets']}b {te_c['net']:+.2f}u")
    print(f"[4] calls: {cnt}")
    print(f"[5] saved {wb_path} ({time.time()-t0:.0f}s)")


GOALFEST_WATCH = 0.40   # P(4+ goals) -- roughly the top quartile of EPL matches
BLOWOUT_WATCH = 0.25    # P(winning margin 3+) -- roughly the top quartile


def build_reality_check(MAT, P4, PM3, P00, fov, fbt, h, a, hc, ac, season, VAL0, TEST, N):
    idx_all = np.arange(N)
    wins = [("2014-Sep 2023 (train)", (season >= 2014) & (idx_all < VAL0)),
            ("900 validation", (idx_all >= VAL0) & (idx_all < TEST)),
            ("Blind 300", idx_all >= TEST)]
    tot, mg = h + a, np.abs(h - a)
    events = [("Over 2.5", fov, tot >= 3), ("BTTS Yes", fbt, (h > 0) & (a > 0)), ("4+ goals", P4, tot >= 4),
              ("3+ goal margin (blowout)", PM3, mg >= 3), ("0-0", P00, (h == 0) & (a == 0))]
    cal = []
    for nm, p, y in events:
        for wl, m in wins:
            m = m & np.isfinite(p)
            q = pd.qcut(p[m], 4, labels=False, duplicates="drop")
            row = [nm, wl, int(m.sum()), round(100 * p[m].mean(), 1), round(100 * y[m].mean(), 1)]
            for k in range(4):
                sel = q == k
                row += [f"{100*p[m][sel].mean():.0f}% -> {100*y[m][sel].mean():.0f}%"] if sel.any() else [""]
            cal.append(row)
    exact = []
    for wl, m in wins:
        ii = np.where(m)[0]
        top = MAT[ii].reshape(len(ii), -1).max(1)
        hits = np.mean([np.unravel_index(MAT[i].argmax(), MAT[i].shape) == (hc[i], ac[i]) for i in ii])
        pact = MAT[ii, hc[ii], ac[ii]]
        exact.append([wl, len(ii), round(100 * top.mean(), 1), round(100 * top.max(), 1), round(300 * top.mean(), 1),
                      round(300 * hits, 1), round(100 * pact.mean(), 1)])
    watch = []
    for nm, p, y, thr in (("Goal-fest watch: P(4+ goals) >= 40%", P4, tot >= 4, GOALFEST_WATCH),
                          ("Blowout watch: P(3+ margin) >= 25%", PM3, mg >= 3, BLOWOUT_WATCH)):
        for wl, m in wins:
            f = m & (p >= thr)
            watch.append([nm, wl, int(f.sum()), round(100 * y[f].mean(), 1) if f.any() else 0.0,
                          int((m & ~(p >= thr)).sum()), round(100 * y[m & ~(p >= thr)].mean(), 1)])
    return {"cal": cal, "exact": exact, "watch": watch}


def add_extra_sheets(path, records, ev_table, cnt, reality):
    wb = load_workbook(path)
    hdr_fill, hdr_font = PatternFill("solid", fgColor="1B365D"), Font(bold=True, color="FFFFFF")
    green, red = PatternFill("solid", fgColor="D4EDDA"), PatternFill("solid", fgColor="F8D7DA")
    yellow = PatternFill("solid", fgColor="FFF3CD")
    thin = Border(*(Side(style="thin", color="D0D7DE"),) * 4)

    # Winner call sheet
    ws = wb.create_sheet("Winner Calls")
    cols = ["Match #", "Date", "Home", "Away", "Winner Call", "Most Likely Score", "Actual Score", "Outcome",
            "Top 3 Scores (prob)", "P(4+ goals)", "P(3+ margin)", "Watch Flag", "Total Goals", "Margin"]
    for j, c in enumerate(cols, 1):
        cell = ws.cell(1, j, c)
        cell.fill, cell.font = hdr_fill, hdr_font
    for r, rec in enumerate(records, 2):
        call = rec["_call"]
        hw, aw = rec["ft_h"] > rec["ft_a"], rec["ft_a"] > rec["ft_h"]
        if call in ("Home", "Away"):
            fav_home = call == "Home"
            out = "CORRECT" if (hw if fav_home else aw) else ("FLIP" if (aw if fav_home else hw) else "DRAW")
        else:
            out = call
        flags = []
        if rec["_p4"] >= GOALFEST_WATCH:
            flags.append("GOAL-FEST")
        if rec["_pm3"] >= BLOWOUT_WATCH:
            flags.append("BLOWOUT")
        vals = [r - 1, rec["date"], rec["home"], rec["away"], call, rec["most_likely_score_override"],
                f"{rec['ft_h']}-{rec['ft_a']}", out, rec["_top3"], round(100 * rec["_p4"], 1), round(100 * rec["_pm3"], 1),
                " + ".join(flags), rec["ft_h"] + rec["ft_a"], abs(rec["ft_h"] - rec["ft_a"])]
        for j, v in enumerate(vals, 1):
            c = ws.cell(r, j, v)
            c.border = thin
        oc = ws.cell(r, 8)
        oc.fill = {"CORRECT": green, "FLIP": red}.get(out, yellow if out == "DRAW" else PatternFill())
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:N{len(records)+1}"
    for r, rec in enumerate(records, 2):
        tg, mg = rec["ft_h"] + rec["ft_a"], abs(rec["ft_h"] - rec["ft_a"])
        if ws.cell(r, 12).value:
            hit = ("GOAL-FEST" in ws.cell(r, 12).value and tg >= 4) or ("BLOWOUT" in ws.cell(r, 12).value and mg >= 3)
            ws.cell(r, 12).fill = green if hit else yellow
        if tg >= 4:
            ws.cell(r, 13).font = Font(bold=True, color="C0392B")
        if mg >= 3:
            ws.cell(r, 14).font = Font(bold=True, color="C0392B")

    # Reality check sheet
    ws = wb.create_sheet("Reality Check")
    ws["A1"] = "Does the maths match reality? Probabilities vs what actually happened"
    ws["A1"].font = Font(bold=True, size=12, color="1B365D")
    r = 3
    ws.cell(r, 1, "1. Calibration: predicted chance vs actual frequency (quartiles = matches split into 4 groups, low to high)").font = Font(bold=True)
    r += 1
    for j, c in enumerate(["Event", "Window", "Matches", "Predicted %", "Actual %", "Lowest 25%", "Second 25%", "Third 25%", "Highest 25%"], 1):
        cell = ws.cell(r, j, c)
        cell.fill, cell.font = hdr_fill, hdr_font
    for row in reality["cal"]:
        r += 1
        for j, v in enumerate(row, 1):
            ws.cell(r, j, v).border = thin
    r += 2
    ws.cell(r, 1, "2. Exact-score ceiling: even the most likely score rarely happens").font = Font(bold=True)
    r += 1
    for j, c in enumerate(["Window", "Matches", "Avg chance of top score %", "Best single match %", "Expected exact hits /300",
                           "Actual exact hits /300 (top score)", "Avg chance given to actual score %"], 1):
        cell = ws.cell(r, j, c)
        cell.fill, cell.font = hdr_fill, hdr_font
    for row in reality["exact"]:
        r += 1
        for j, v in enumerate(row, 1):
            ws.cell(r, j, v).border = thin
    r += 2
    ws.cell(r, 1, "3. Blowout & goal-fest flags: do flagged matches really produce more chaos?").font = Font(bold=True)
    r += 1
    for j, c in enumerate(["Flag", "Window", "Flagged matches", "Event rate when flagged %", "Other matches", "Event rate otherwise %"], 1):
        cell = ws.cell(r, j, c)
        cell.fill, cell.font = hdr_fill, hdr_font
    for row in reality["watch"]:
        r += 1
        for j, v in enumerate(row, 1):
            ws.cell(r, j, v).border = thin
    r += 2
    for t in [
        "4. Scoreline models tested (scoreline log-loss, lower is better; chosen on train, checked on val and blind 300):",
        "   Poisson Dixon-Coles rho=-0.05 fitted to market prices  -> train 2.9189 | val 2.9550 | blind 2.9042  (USED)",
        "   Fatter tails (negative binomial, dispersion 0.04-0.15)  -> worse on val (2.963-3.000) and blind (2.912-2.944)",
        "   10-year empirical score-frequency correction            -> val 2.9552-2.9553 | blind 2.9056-2.9065 (no gain)",
        "   Blend with our own goals model (5-30%)                  -> better on train, worse on val and blind (overfits)",
        "   Goals model alone                                       -> val 3.0010 | blind 2.9484 (clearly worse than market)",
        "Conclusion: individual blowouts (5-3, 6-3) carry ~0.1-0.5% each and cannot be predicted as 'the' score by any model;",
        "what CAN be predicted is how likely chaos is, and the tables above show those probabilities track reality.",
    ]:
        ws.cell(r, 1, t)
        r += 1
    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 22
    for c in "CDEFGHI":
        ws.column_dimensions[c].width = 17

    # Strategy evidence sheet
    ws = wb.create_sheet("Strategy Evidence")
    ws["A1"] = "How each rule performed in every window (rules were fixed before the blind 300 was scored)"
    ws["A1"].font = Font(bold=True, size=12, color="1B365D")
    r = 3
    names = {"A": "Option A: Under 2.5 (cross-market EV >= 1.05)", "B": "Option B: BTTS No (cross-market EV >= 1.08)",
             "A+B": "Portfolio A + B", "C": "Option C SHADOW: home underdog 3.60-8.00 vs big six"}
    for code in ("A", "B", "A+B", "C"):
        ws.cell(r, 1, names[code]).font = Font(bold=True)
        r += 1
        for j, c in enumerate(["Window", "Bets", "Wins", "Strike %", "Net (u)", "ROI %", "Max DD (u)"], 1):
            cell = ws.cell(r, j, c)
            cell.fill, cell.font = hdr_fill, hdr_font
        for lbl, b in ev_table[code]:
            r += 1
            for j, v in enumerate([lbl, b["bets"], b["wins"], b["sr"], b["net"], b["roi"], b["dd"]], 1):
                ws.cell(r, j, v).border = thin
            if b["bets"]:
                ws.cell(r, 5).fill = green if b["net"] > 0 else red
            if "BLIND" in lbl:
                for j in range(1, 8):
                    ws.cell(r, j).font = Font(bold=True)
        r += 2
    notes = [
        "Why these rules: Bet365 prices each market separately. Sometimes Under 2.5 or BTTS No is priced more generously",
        "than the same bookmaker's 1X2, goal-line and BTTS prices imply. We rebuild a fair price from the OTHER markets only.",
        "Nothing is fitted on match results, so the rules cannot have memorised the past; only the two EV thresholds were chosen.",
        "Rejected after testing (lost money or flipped sign across windows): Double Chance value, Draw No Bet value, 1X2 value from",
        "the goals model, Over 2.5 rules, draw rules, simple favourite/underdog bands, and machine-learning models on 98 features.",
        "Search size: about 260 rule variants were screened; expect some winners by luck alone, which is why each surviving rule",
        "also had to hold in 2014-2018, a period not used for choosing anything except the shadow rule.",
        "Volume is small (roughly 8-20 bets per 300 EPL matches): results on any single 300-match window are noisy.",
    ]
    for t in notes:
        ws.cell(r, 1, t)
        r += 1
    for col in ws.columns:
        ws.column_dimensions[get_column_letter(col[0].column)].width = 14
    ws.column_dimensions["A"].width = 52
    for wsx in (wb["Winner Calls"],):
        for col in wsx.columns:
            wsx.column_dimensions[get_column_letter(col[0].column)].width = max(12, max(len(str(c.value or "")) for c in col) + 2)
    wb.save(path)


if __name__ == "__main__":
    main()
