"""
sports/soccer/leagues/england/premier_league/scripts/epl_vnext_data_and_features.py
========================================================================================
English Premier League (vNext) — Bleed-Free Single-SSOT Data Loader & Universal Football
Alpha Stack Feature Engine
========================================================================================
Data Hygiene (Forensic Audit Verified):
  1. Extracts England / Premier League strictly from `soccer_historical.csv` (Single SSOT,
     freshly hydrated with 41,596 verified OptiPlex patches via monotonic market-group
     preservation).
  2. Strips 1,655 foreign Championship / FA Cup / EFL Cup / UCL bleed rows and collapses
     140 +-1-day timezone duplicates by 1-to-1 fixture calendar verification against
     official E0 Premier League fixtures (ZERO FDUK odds or features merged).
  3. Starts at 2013/14 (4,936 / 4,940 = 99.92% fixture completeness across 13 full
     unbroken 380-match seasons + 89 matches of 2026/27 = 5,025 clean modern matches).
  4. Runs canonical `sanitize_league_dataset` (Zero-Imputation Policy: any remaining
     corrupt cell nulled to PASS).
  5. Locks strict Law 1 3-Way Chronological Split inside `data/vnext/`:
       - `train_slate_vnext.csv`    (all prior matches: 3,825 matches)
       - `val_slate_900_vnext.csv`  (3 expanding folds x 300 = 900 OOS validation)
       - `test_slate_300_vnext.csv` (latest 300 chronological matches — UNTOUCHED)

Universal Football Alpha Stack Feature Matrices (100% leak-free, strictly pre-match):
  - `X47`  : 21 UniversalDomainTracker (20-team EPL) + 26 Pi/Glicko-2/BTTS/Tempo/HT-SH
  - `X57`  : X47 + 10 Pre-Match 1X2 Market-Implied Physics (Power-devigged)
  - `X85`  : X57 + 18 Venue/Momentum/Streak/Regime/Shock + 10 Universal Alpha Stack
             (Cyclical Seasonality sin/cos + past-only EB-shrunk monthly prior dLam_month
              + Coiled Spring / Fallen Giant signed market-vs-form & market-vs-Elo div)
  - `X109` : X85 + 10 Rolling Expanding Time-Decayed Dixon-Coles MLE + 14 Venue/CS/Rest
========================================================================================
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.clean_walkforward_auditor import extract_tracker_features
from sports.soccer.engine.consensus_engine import safe_float
from sports.soccer.engine.data_sanitizer import sanitize_league_dataset
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    devig_power_odds,
    extract_1x2_from_matrix,
)

MASTER_CSV = WORKSPACE_ROOT / "sports/soccer/data/soccer_historical.csv"
FDUK_CALENDAR_CSV = WORKSPACE_ROOT / "sports/soccer/data/football_data_uk/football_data_uk_master.csv"
EPL_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/england/premier_league"
VNEXT_DATA_DIR = EPL_DIR / "data/vnext"
REPORTS_DIR = EPL_DIR / "reports"

TEAM_ALIAS = {
    "man city": "manchester city", "manchester city": "manchester city",
    "man united": "manchester utd", "manchester united": "manchester utd", "man utd": "manchester utd", "manchester utd": "manchester utd",
    "newcastle": "newcastle", "newcastle utd": "newcastle", "newcastle united": "newcastle",
    "nott'm forest": "nottingham", "nottingham forest": "nottingham", "nottingham": "nottingham",
    "sheffield united": "sheffield utd", "sheffield utd": "sheffield utd",
    "tottenham": "tottenham", "tottenham hotspur": "tottenham", "spurs": "tottenham",
    "west ham": "west ham", "west ham united": "west ham", "west ham utd": "west ham",
    "west brom": "west brom", "west bromwich": "west brom", "west bromwich albion": "west brom",
    "wolves": "wolves", "wolverhampton": "wolves", "wolverhampton wanderers": "wolves",
    "brighton": "brighton", "brighton & hove albion": "brighton", "brighton and hove albion": "brighton",
    "leicester": "leicester", "leicester city": "leicester",
    "leeds": "leeds", "leeds united": "leeds", "leeds utd": "leeds",
    "norwich": "norwich", "norwich city": "norwich",
    "ipswich": "ipswich", "ipswich town": "ipswich",
    "luton": "luton", "luton town": "luton",
    "cardiff": "cardiff", "cardiff city": "cardiff",
    "swansea": "swansea", "swansea city": "swansea",
    "stoke": "stoke", "stoke city": "stoke",
    "hull": "hull", "hull city": "hull",
    "qpr": "qpr", "queens park rangers": "qpr",
    "blackburn": "blackburn", "blackburn rovers": "blackburn",
    "bolton": "bolton", "bolton wanderers": "bolton",
    "wigan": "wigan", "wigan athletic": "wigan",
    "birmingham": "birmingham", "birmingham city": "birmingham",
    "huddersfield": "huddersfield", "huddersfield town": "huddersfield",
    "charlton": "charlton", "charlton athletic": "charlton",
    "portsmouth": "portsmouth", "reading": "reading", "derby": "derby", "derby county": "derby",
    "middlesbrough": "middlesbrough", "sunderland": "sunderland", "burnley": "burnley",
    "blackpool": "blackpool", "bournemouth": "bournemouth", "afc bournemouth": "bournemouth",
    "brentford": "brentford", "crystal palace": "crystal palace", "aston villa": "aston villa",
    "arsenal": "arsenal", "chelsea": "chelsea", "everton": "everton", "fulham": "fulham",
    "liverpool": "liverpool", "southampton": "southampton", "watford": "watford",
}


def _norm_team(t: str) -> str:
    s = str(t).strip().lower()
    return TEAM_ALIAS.get(s, s)


def load_or_build_epl_vnext_clean(force_rebuild: bool = False) -> pd.DataFrame:
    VNEXT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = VNEXT_DATA_DIR / "epl_vnext_clean.csv"

    if clean_path.exists() and not force_rebuild:
        df = pd.read_csv(clean_path, low_memory=False)
        df["Date_Clean"] = pd.to_datetime(df["Date_Clean"], errors="coerce")
        return df

    # 1. Extract England / Premier League from hydrated Central SSOT
    chunks = []
    for chunk in pd.read_csv(MASTER_CSV, chunksize=200000, low_memory=False):
        m = (
            chunk["Country"].astype(str).str.strip().str.lower().eq("england")
            & chunk["Competition"].astype(str).str.strip().str.lower().isin(["premier league", "premier league 2023/2024"])
        )
        if m.any():
            chunks.append(chunk[m])

    raw_df = pd.concat(chunks, ignore_index=True)
    raw_df["_dt"] = pd.to_datetime(raw_df["Date"], format="mixed", errors="coerce")
    raw_df["_h"] = raw_df["HomeTeam"].apply(_norm_team)
    raw_df["_a"] = raw_df["AwayTeam"].apply(_norm_team)

    # 2. Pure fixture-calendar gate against official E0 (strips 1,655 Cup/Championship bleed + collapses 140 +-1d dups)
    fduk = pd.read_csv(FDUK_CALENDAR_CSV, usecols=["Div", "Date", "HomeTeam", "AwayTeam"], low_memory=False)
    e0 = fduk[fduk["Div"] == "E0"].copy()
    e0["_dt"] = pd.to_datetime(e0["Date"], format="mixed", errors="coerce")
    e0["_h"] = e0["HomeTeam"].apply(_norm_team)
    e0["_a"] = e0["AwayTeam"].apply(_norm_team)
    e0_map: Dict[Tuple[str, str, str], int] = {}
    for idx, r in e0.iterrows():
        if pd.notna(r["_dt"]):
            for d in (-1, 0, 1):
                e0_map[((r["_dt"] + pd.Timedelta(days=d)).strftime("%Y-%m-%d"), r["_h"], r["_a"])] = int(idx)

    raw_df["_e0_id"] = [
        e0_map.get((r["_dt"].strftime("%Y-%m-%d"), r["_h"], r["_a"]), -1) if pd.notna(r["_dt"]) else -1
        for _, r in raw_df.iterrows()
    ]
    n_bleed = int((raw_df["_e0_id"] < 0).sum())
    gen_df = raw_df[raw_df["_e0_id"] >= 0].copy()

    # Prefer rows with valid OU2.5 & BTTS when collapsing +-1d duplicates
    ou_ok = (pd.to_numeric(gen_df["OU25_Over"], errors="coerce") > 1.0) & (pd.to_numeric(gen_df["OU25_Under"], errors="coerce") > 1.0)
    bt_ok = (pd.to_numeric(gen_df["BTTS_Yes"], errors="coerce") > 1.0) & (pd.to_numeric(gen_df["BTTS_No"], errors="coerce") > 1.0)
    gen_df["_qual"] = ou_ok.astype(int) * 2 + bt_ok.astype(int)
    gen_df = gen_df.sort_values(["_e0_id", "_qual", "_dt"]).drop_duplicates(subset=["_e0_id"], keep="last")
    n_dups_1d = len(raw_df[raw_df["_e0_id"] >= 0]) - len(gen_df)

    # Keep 2013/14+ modern unbroken 380-match era (99.92% complete)
    gen_df = gen_df[gen_df["_dt"] >= "2013-08-01"].copy()
    gen_df["Competition"] = "Premier League"
    gen_df = gen_df.drop(columns=["_dt", "_h", "_a", "_e0_id", "_qual"]).reset_index(drop=True)

    # 3. Canonical sanitization & chronological sort
    clean_df, report = sanitize_league_dataset(gen_df, league_key="premier_league")
    clean_df.to_csv(clean_path, index=False)

    # 4. Save locked Law 1 splits
    n = len(clean_df)
    clean_df.iloc[: n - 1200].to_csv(VNEXT_DATA_DIR / "train_slate_vnext.csv", index=False)
    clean_df.iloc[n - 1200 : n - 300].to_csv(VNEXT_DATA_DIR / "val_slate_900_vnext.csv", index=False)
    clean_df.iloc[n - 300 :].to_csv(VNEXT_DATA_DIR / "test_slate_300_vnext.csv", index=False)

    print(
        f"[EPL vNext Data] Built epl_vnext_clean.csv: {n} matches | "
        f"Bleed dropped={n_bleed} | +-1d Dups collapsed={n_dups_1d} | Sanitizer={report}"
    )
    for name, sl in [
        ("Train", clean_df.iloc[: n - 1200]),
        ("Val-900", clean_df.iloc[n - 1200 : n - 300]),
        ("Test-300", clean_df.iloc[n - 300 :]),
    ]:
        o1 = pd.to_numeric(sl["FT_HomeOdds"], errors="coerce").notna().sum()
        ou = pd.to_numeric(sl["OU25_Over"], errors="coerce").notna().sum()
        bt = pd.to_numeric(sl["BTTS_Yes"], errors="coerce").notna().sum()
        d0 = pd.to_datetime(sl["Date_Clean"]).min().strftime("%Y-%m-%d")
        d1 = pd.to_datetime(sl["Date_Clean"]).max().strftime("%Y-%m-%d")
        ov_rate = ((sl["FT_HomeScore"] + sl["FT_AwayScore"]) >= 3).mean() * 100
        bt_rate = ((sl["FT_HomeScore"] >= 1) & (sl["FT_AwayScore"] >= 1)).mean() * 100
        dr_rate = (sl["FT_HomeScore"] == sl["FT_AwayScore"]).mean() * 100
        avg_g = (sl["FT_HomeScore"] + sl["FT_AwayScore"]).mean()
        ou_chalk = (pd.to_numeric(sl["OU25_Over"], errors="coerce") < 1.50).mean() * 100
        print(
            f"  {name:9s}: N={len(sl):4d} | {d0} -> {d1} | 1X2={o1:4d} OU25={ou:4d} BTTS={bt:4d} | "
            f"Goals={avg_g:.2f} Draw={dr_rate:4.1f}% O2.5={ov_rate:4.1f}% BTTS={bt_rate:4.1f}% O2.5<1.50={ou_chalk:4.1f}%"
        )
    return clean_df


def compute_time_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life_years: float = 2.0) -> np.ndarray:
    dt = pd.to_datetime(dates, errors="coerce")
    age_days = np.maximum(0.0, (pd.to_datetime(ref_date) - dt).dt.days.fillna(0.0).values.astype(float))
    hl_days = max(30.0, half_life_years * 365.25)
    return np.exp(-math.log(2.0) * age_days / hl_days)


def lambdas_to_probs(lh: np.ndarray, la: np.ndarray, rho: float = -0.08) -> Dict[str, np.ndarray]:
    n = len(lh)
    p_ov = np.zeros(n, dtype=float)
    p_bt = np.zeros(n, dtype=float)
    p_1x = np.zeros(n, dtype=float)
    p_x2 = np.zeros(n, dtype=float)
    for i in range(n):
        mat = build_dixon_coles_matrix(
            float(np.clip(lh[i], 0.15, 4.8)),
            float(np.clip(la[i], 0.15, 4.8)),
            rho=rho,
            max_goals=9,
        )
        _, _, _, v1x, vx2 = extract_1x2_from_matrix(mat)
        xi, yi = np.indices(mat.shape)
        p_ov[i] = float(np.sum(mat[(xi + yi) >= 3]))
        p_bt[i] = float(np.sum(mat[(xi >= 1) & (yi >= 1)]))
        p_1x[i] = float(v1x)
        p_x2[i] = float(vx2)
    return {"p_over25": p_ov, "p_btts_yes": p_bt, "p_1x": p_1x, "p_x2": p_x2}


def compute_early_season_mask(clean_df: pd.DataFrame, min_games: int = 4) -> np.ndarray:
    dates = pd.to_datetime(clean_df["Date_Clean"]).values
    mask = np.zeros(len(clean_df), dtype=bool)
    games: Dict[str, int] = {}
    prev_dt = None
    for i, r in clean_df.iterrows():
        cur_dt = pd.Timestamp(dates[i])
        if prev_dt is not None and (cur_dt - prev_dt).days > 40:
            games.clear()
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        if games.get(ht, 0) < min_games or games.get(at, 0) < min_games:
            mask[i] = True
        games[ht] = games.get(ht, 0) + 1
        games[at] = games.get(at, 0) + 1
        prev_dt = cur_dt
    return mask


def compute_min_prior_games(clean_df: pd.DataFrame) -> np.ndarray:
    prior_cnt: Dict[str, int] = {}
    out = np.zeros(len(clean_df), dtype=int)
    for i, r in clean_df.iterrows():
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        out[i] = min(prior_cnt.get(ht, 0), prior_cnt.get(at, 0))
        prior_cnt[ht] = prior_cnt.get(ht, 0) + 1
        prior_cnt[at] = prior_cnt.get(at, 0) + 1
    return out


def build_1x2_prematch_features(df: pd.DataFrame) -> np.ndarray:
    feats = []
    for _, r in df.iterrows():
        o1 = safe_float(r.get("FT_HomeOdds"))
        ox = safe_float(r.get("FT_DrawOdds"))
        o2 = safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            p1 = float(np.clip(p1, 0.02, 0.96))
            px = float(np.clip(px, 0.02, 0.60))
            p2 = float(np.clip(p2, 0.02, 0.96))
        else:
            p1, px, p2 = 0.45, 0.25, 0.30

        fav_p = max(p1, p2)
        dog_p = min(p1, p2)
        mkt_bal = 4.0 * p1 * p2 / max(0.05, (p1 + p2) ** 2)
        supremacy = math.log(p1 / p2)
        abs_sup = abs(supremacy)
        entropy = -(p1 * math.log(p1) + px * math.log(px) + p2 * math.log(p2))
        draw_inv = 1.0 / max(0.10, px)
        feats.append([p1, px, p2, fav_p, dog_p, mkt_bal, supremacy, abs_sup, entropy, draw_inv])
    return np.asarray(feats, dtype=np.float32)


def build_or_load_epl_vnext_features(
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    clean_df = load_or_build_epl_vnext_clean(force_rebuild=force_rebuild)
    cache_path = VNEXT_DATA_DIR / "epl_vnext_features_cache.npz"
    if cache_path.exists() and not force_rebuild:
        d = np.load(cache_path)
        return clean_df, d["X47"], d["X57"], d["X85"], d["X109"]

    t0 = time.time()
    n = len(clean_df)
    base_X = extract_tracker_features(clean_df, league_size=20)  # 21 features
    X10_1x2 = build_1x2_prematch_features(clean_df)              # 10 features

    pi_state: Dict[str, List[float]] = {}
    pi_lam, pi_gam = 0.045, 0.70
    g2_state: Dict[str, List[float]] = {}
    st_state: Dict[str, Dict[str, float]] = {}
    venue_state: Dict[str, Dict[str, float]] = {}
    hist_pts: Dict[str, List[float]] = {}
    hist_gd: Dict[str, List[float]] = {}
    streaks: Dict[str, Dict[str, int]] = {}
    elo_simple: Dict[str, float] = {}

    alpha_fast, alpha_slow, alpha_venue = 0.25, 0.12, 0.20

    def _init_st():
        return {
            "sc1_f": 0.75, "co1_f": 0.75, "btts_f": 0.53, "ov25_f": 0.54,
            "sc1_s": 0.75, "co1_s": 0.75, "btts_s": 0.53, "ov25_s": 0.54,
            "g_var": 1.60, "gf_sq": 3.5, "gf_m": 1.40,
            "ht_f": 0.62, "ht_a": 0.62, "sh_f": 0.78, "sh_a": 0.78,
        }

    def _init_venue():
        return {"h_gf": 1.54, "h_ga": 1.24, "a_gf": 1.24, "a_ga": 1.54}

    def _init_streaks():
        return {"sc": 0, "co": 0}

    extra_26 = []
    alpha_28 = []
    lg_tot_hist: List[float] = []
    lg_bt_hist: List[float] = []
    month_goals_hist: Dict[int, List[float]] = {m: [] for m in range(1, 13)}
    prev_dt = None
    season_start_dt = pd.Timestamp(clean_df.iloc[0]["Date_Clean"])

    for idx, r in clean_df.iterrows():
        dt = pd.Timestamp(r["Date_Clean"])
        if prev_dt is not None and (dt - prev_dt).days > 40:
            season_start_dt = dt
            for t in list(elo_simple.keys()):
                elo_simple[t] = 0.75 * elo_simple[t] + 0.25 * 1500.0
            for t in list(streaks.keys()):
                streaks[t] = {"sc": 0, "co": 0}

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
        vh = venue_state.setdefault(ht, _init_venue())
        va = venue_state.setdefault(at, _init_venue())
        sk_h = streaks.setdefault(ht, _init_streaks())
        sk_a = streaks.setdefault(at, _init_streaks())
        eh = elo_simple.setdefault(ht, 1445.0)
        ea = elo_simple.setdefault(at, 1445.0)

        p_h_sc = 0.5 * (sh["sc1_f"] + sa["co1_f"])
        p_a_sc = 0.5 * (sa["sc1_f"] + sh["co1_f"])

        extra_26.append([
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

        hp5 = float(np.mean(hist_pts.get(ht, [1.35])[-5:]))
        ap5 = float(np.mean(hist_pts.get(at, [1.35])[-5:]))
        hgd5 = float(np.mean(hist_gd.get(ht, [0.0])[-5:]))
        hgd15 = float(np.mean(hist_gd.get(ht, [0.0])[-15:]))
        agd5 = float(np.mean(hist_gd.get(at, [0.0])[-5:]))
        agd15 = float(np.mean(hist_gd.get(at, [0.0])[-15:]))

        p1_m, px_m, p2_m = float(X10_1x2[idx, 0]), float(X10_1x2[idx, 1]), float(X10_1x2[idx, 2])
        p_elo_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 55.0)) / 400.0))
        p_mkt_share = p1_m / max(0.05, p1_m + p2_m)
        p_form_share = (hp5 + 0.35) / max(0.20, hp5 + ap5 + 0.70)

        # Universal Alpha Stack A: Cyclical Seasonality + Past-Only EB-Shrunk Monthly Prior
        doy = int(dt.dayofyear)
        sin_doy = math.sin(2.0 * math.pi * doy / 365.25)
        cos_doy = math.cos(2.0 * math.pi * doy / 365.25)
        season_prog = float(np.clip((dt - season_start_dt).days / 285.0, 0.0, 1.15))
        is_winter_cong = 1.0 if dt.month in (12, 1) else 0.0
        is_spring_runin = 1.0 if dt.month in (4, 5) else 0.0
        is_early_aug_sep = 1.0 if dt.month in (8, 9) else 0.0

        glob_g = float(np.mean(lg_tot_hist)) if len(lg_tot_hist) >= 30 else 2.78
        m_hist = month_goals_hist[dt.month]
        if len(m_hist) >= 10:
            shrink = len(m_hist) / (len(m_hist) + 60.0)
            dlam_month = shrink * (float(np.mean(m_hist)) - glob_g)
        else:
            dlam_month = 0.0

        # Universal Alpha Stack B: Coiled Spring vs. Popped Balloon / Fallen Giant Divergence
        div_mkt_vs_form = p_mkt_share - p_form_share
        div_mkt_vs_elo = p_mkt_share - p_elo_h
        fallen_giant = 1.0 if ((eh >= 1580.0 and div_mkt_vs_elo <= -0.10) or (ea >= 1580.0 and div_mkt_vs_elo >= 0.10)) else 0.0
        coiled_spring = 1.0 if ((hp5 <= 1.0 and div_mkt_vs_form >= 0.15) or (ap5 <= 1.0 and div_mkt_vs_form <= -0.15)) else 0.0

        lg_tot_20 = float(np.mean(lg_tot_hist[-20:])) if len(lg_tot_hist) >= 10 else 2.78
        lg_bt_20 = float(np.mean(lg_bt_hist[-20:])) if len(lg_bt_hist) >= 10 else 0.53

        alpha_28.append([
            # 18 venue / momentum / streak / regime features
            vh["h_gf"] + va["a_ga"],
            va["a_gf"] + vh["h_ga"],
            vh["h_gf"] + va["a_gf"],
            vh["h_ga"] + va["a_ga"],
            hp5 - ap5,
            hp5 + ap5,
            hgd5 - hgd15,
            agd5 - agd15,
            float(sk_h["sc"] + sk_a["sc"]),
            float(sk_h["co"] + sk_a["co"]),
            lg_tot_20,
            lg_bt_20,
            abs(p_mkt_share - p_elo_h),
            (p1_m - p2_m) * (vh["h_gf"] + va["a_gf"]),
            (1.0 - px_m) * (sh["ov25_f"] + sa["ov25_f"]),
            min(vh["h_gf"], va["a_gf"]),
            max(vh["h_ga"], va["a_ga"]),
            abs(eh - ea) / 400.0,
            # 10 Universal Alpha Stack features (Seasonality + Coiled Spring / Fallen Giant)
            sin_doy,
            cos_doy,
            season_prog,
            is_winter_cong,
            is_spring_runin,
            is_early_aug_sep,
            dlam_month,
            div_mkt_vs_form,
            div_mkt_vs_elo,
            fallen_giant - coiled_spring,
        ])

        # --- POST-MATCH STATE UPDATES (STRICTLY AFTER FEATURE EXTRACTION) ---
        tot_g = float(hg + ag)
        lg_tot_hist.append(tot_g)
        lg_bt_hist.append(1.0 if (hg >= 1 and ag >= 1) else 0.0)
        month_goals_hist[dt.month].append(tot_g)

        # Pi ratings
        exp_gd = (10.0 ** (abs(p_h[0]) / 3.0) - 1.0) * (1.0 if p_h[0] >= 0 else -1.0) - (10.0 ** (abs(p_a[1]) / 3.0) - 1.0) * (1.0 if p_a[1] >= 0 else -1.0)
        err_gd = (hg - ag) - exp_gd
        upd = 3.0 * math.log10(1.0 + abs(err_gd)) * (1.0 if err_gd >= 0 else -1.0)
        p_h[0] += pi_lam * upd
        p_h[1] += pi_lam * pi_gam * upd
        p_a[1] -= pi_lam * upd
        p_a[0] -= pi_lam * pi_gam * upd

        # Glicko-2 simplified
        res_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        e_g = 1.0 / (1.0 + math.exp(-(g_h[0] - g_a[0]) / math.sqrt(1.0 + 0.3 * (g_h[1] ** 2 + g_a[1] ** 2))))
        g_h[0] += 0.25 * (res_h - e_g)
        g_a[0] -= 0.25 * (res_h - e_g)
        g_h[1] = max(0.35, g_h[1] * 0.99)
        g_a[1] = max(0.35, g_a[1] * 0.99)

        # Simple Elo
        k_e = 24.0
        elo_simple[ht] = eh + k_e * (res_h - p_elo_h)
        elo_simple[at] = ea - k_e * (res_h - p_elo_h)

        # Stats EWMA
        h_sc, a_sc = float(hg >= 1), float(ag >= 1)
        btts_v, ov25_v = float(hg >= 1 and ag >= 1), float(tot_g >= 3)
        h_ht = float(ht_h) if math.isfinite(ht_h) else hg * 0.44
        a_ht = float(ht_a) if math.isfinite(ht_a) else ag * 0.44
        h_sh, a_sh = max(0.0, hg - h_ht), max(0.0, ag - a_ht)

        for st_obj, sc, co, gf, ht_f, ht_a_v, sh_f, sh_a_v in [
            (sh, h_sc, a_sc, float(hg), h_ht, a_ht, h_sh, a_sh),
            (sa, a_sc, h_sc, float(ag), a_ht, h_ht, a_sh, h_sh),
        ]:
            st_obj["sc1_f"] = (1 - alpha_fast) * st_obj["sc1_f"] + alpha_fast * sc
            st_obj["co1_f"] = (1 - alpha_fast) * st_obj["co1_f"] + alpha_fast * co
            st_obj["btts_f"] = (1 - alpha_fast) * st_obj["btts_f"] + alpha_fast * btts_v
            st_obj["ov25_f"] = (1 - alpha_fast) * st_obj["ov25_f"] + alpha_fast * ov25_v
            st_obj["sc1_s"] = (1 - alpha_slow) * st_obj["sc1_s"] + alpha_slow * sc
            st_obj["co1_s"] = (1 - alpha_slow) * st_obj["co1_s"] + alpha_slow * co
            st_obj["btts_s"] = (1 - alpha_slow) * st_obj["btts_s"] + alpha_slow * btts_v
            st_obj["ov25_s"] = (1 - alpha_slow) * st_obj["ov25_s"] + alpha_slow * ov25_v
            st_obj["gf_m"] = (1 - alpha_slow) * st_obj["gf_m"] + alpha_slow * gf
            st_obj["gf_sq"] = (1 - alpha_slow) * st_obj["gf_sq"] + alpha_slow * (gf ** 2)
            st_obj["g_var"] = max(0.25, st_obj["gf_sq"] - st_obj["gf_m"] ** 2)
            st_obj["ht_f"] = (1 - alpha_slow) * st_obj["ht_f"] + alpha_slow * ht_f
            st_obj["ht_a"] = (1 - alpha_slow) * st_obj["ht_a"] + alpha_slow * ht_a_v
            st_obj["sh_f"] = (1 - alpha_slow) * st_obj["sh_f"] + alpha_slow * sh_f
            st_obj["sh_a"] = (1 - alpha_slow) * st_obj["sh_a"] + alpha_slow * sh_a_v

        vh["h_gf"] = (1 - alpha_venue) * vh["h_gf"] + alpha_venue * float(hg)
        vh["h_ga"] = (1 - alpha_venue) * vh["h_ga"] + alpha_venue * float(ag)
        va["a_gf"] = (1 - alpha_venue) * va["a_gf"] + alpha_venue * float(ag)
        va["a_ga"] = (1 - alpha_venue) * va["a_ga"] + alpha_venue * float(hg)

        hist_pts.setdefault(ht, []).append(3.0 if hg > ag else (1.0 if hg == ag else 0.0))
        hist_pts.setdefault(at, []).append(3.0 if ag > hg else (1.0 if hg == ag else 0.0))
        hist_gd.setdefault(ht, []).append(float(hg - ag))
        hist_gd.setdefault(at, []).append(float(ag - hg))

        sk_h["sc"] = sk_h["sc"] + 1 if hg >= 1 else 0
        sk_h["co"] = sk_h["co"] + 1 if ag >= 1 else 0
        sk_a["sc"] = sk_a["sc"] + 1 if ag >= 1 else 0
        sk_a["co"] = sk_a["co"] + 1 if hg >= 1 else 0
        prev_dt = dt

    X47 = np.hstack([base_X.astype(np.float32), np.asarray(extra_26, dtype=np.float32)])
    X57 = np.hstack([X47, X10_1x2])
    X85 = np.hstack([X57, np.asarray(alpha_28, dtype=np.float32)])

    # Rolling Expanding Time-Decayed Dixon-Coles MLE (10 features) + 14 Venue/CS/Rest interactions
    dc_feats = np.zeros((n, 10), dtype=np.float32)
    extra_14 = np.zeros((n, 14), dtype=np.float32)
    dc_model = None
    refit_step = 60
    last_fit = -999

    cs_hist: Dict[str, List[float]] = {}
    fts_hist: Dict[str, List[float]] = {}
    last_dt_team: Dict[str, pd.Timestamp] = {}

    for i in range(n):
        r = clean_df.iloc[i]
        dt = pd.Timestamp(r["Date_Clean"])
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])

        if i >= 200 and (i - last_fit) >= refit_step:
            sub_dc = clean_df.iloc[:i]
            dc_model = TimeDecayedDixonColesMLE(xi=0.0018)
            dc_model.fit(
                sub_dc["HomeTeam"].values,
                sub_dc["AwayTeam"].values,
                sub_dc["FT_HomeScore"].values,
                sub_dc["FT_AwayScore"].values,
                sub_dc["Date_Clean"],
            )
            last_fit = i

        if dc_model is not None:
            lh, la = dc_model.predict_rates(ht, at)
            mat = build_dixon_coles_matrix(lh, la, rho=dc_model.rho_, max_goals=9)
            p1, px, p2, p1x, px2 = extract_1x2_from_matrix(mat)
            xi_g, yi_g = np.indices(mat.shape)
            pov = float(np.sum(mat[(xi_g + yi_g) >= 3]))
            pbt = float(np.sum(mat[(xi_g >= 1) & (yi_g >= 1)]))
            dc_feats[i] = [lh, la, lh + la, lh - la, p1, px, p2, pov, pbt, dc_model.rho_]
        else:
            dc_feats[i] = [1.50, 1.25, 2.75, 0.25, 0.45, 0.25, 0.30, 0.53, 0.53, -0.07]

        h_cs = float(np.mean(cs_hist.get(ht, [0.28])[-10:]))
        a_cs = float(np.mean(cs_hist.get(at, [0.24])[-10:]))
        h_fts = float(np.mean(fts_hist.get(ht, [0.22])[-10:]))
        a_fts = float(np.mean(fts_hist.get(at, [0.28])[-10:]))
        rh = min(9.0, float((dt - last_dt_team[ht]).days)) if ht in last_dt_team else 7.0
        ra = min(9.0, float((dt - last_dt_team[at]).days)) if at in last_dt_team else 7.0

        p1_m, px_m, p2_m = float(X10_1x2[i, 0]), float(X10_1x2[i, 1]), float(X10_1x2[i, 2])
        extra_14[i] = [
            h_cs, a_cs, h_cs + a_cs, h_fts, a_fts, h_fts + a_fts,
            (1.0 - h_fts) * (1.0 - a_fts),
            (1.0 - h_cs) * (1.0 - a_cs),
            rh, ra, rh - ra,
            dc_feats[i, 4] - p1_m,
            dc_feats[i, 6] - p2_m,
            abs(dc_feats[i, 4] - p1_m) + abs(dc_feats[i, 5] - px_m) + abs(dc_feats[i, 6] - p2_m),
        ]

        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        cs_hist.setdefault(ht, []).append(1.0 if ag == 0 else 0.0)
        cs_hist.setdefault(at, []).append(1.0 if hg == 0 else 0.0)
        fts_hist.setdefault(ht, []).append(1.0 if hg == 0 else 0.0)
        fts_hist.setdefault(at, []).append(1.0 if ag == 0 else 0.0)
        last_dt_team[ht] = dt
        last_dt_team[at] = dt

    X109 = np.hstack([X85, dc_feats, extra_14])
    X47 = np.nan_to_num(X47, nan=0.0, posinf=0.0, neginf=0.0)
    X57 = np.nan_to_num(X57, nan=0.0, posinf=0.0, neginf=0.0)
    X85 = np.nan_to_num(X85, nan=0.0, posinf=0.0, neginf=0.0)
    X109 = np.nan_to_num(X109, nan=0.0, posinf=0.0, neginf=0.0)

    np.savez_compressed(cache_path, X47=X47, X57=X57, X85=X85, X109=X109)
    print(f"[EPL vNext Features] Built & cached X47/X57/X85/X109 for {n} matches in {time.time()-t0:.1f}s.")
    return clean_df, X47, X57, X85, X109


if __name__ == "__main__":
    build_or_load_epl_vnext_features(force_rebuild=False)
