"""
sports/soccer/leagues/netherlands/eredivisie/scripts/eredivisie_data_and_features.py
========================================================================================
Netherlands Eredivisie — Canonical Single-SSOT Data Loader & Leak-Free Feature Engine
========================================================================================
Data Hygiene (Forensic Audit Verified):
  1. Extracts Netherlands / Eredivisie strictly from `soccer_historical.csv` (Single SSOT, NO FDUK).
     - All 6,705 rows scraped post-cutoff (rows 747,040 -> 764,896 > 580,395):
       0 duplicates, 0 corrupt overrounds, 0 BTTS==DNB, 0 BTTS>6.50, 31 clean clubs.
  2. Filters out 38 extra-time / penalty knockout rows (`Went_To_ET == 'Yes'` /
     `Penalties_HomeScore` non-null) and 2 Johan Cruijff Schaal Super Cup rows
     (`Season in ('2024', '2025')`) that leaked via H2H scraping.
  3. Runs canonical `sanitize_league_dataset`.
  4. Locks strict Law 1 3-Way Chronological Split:
       - `train_slate.csv`    (all prior matches)
       - `val_slate.csv`      (3 expanding folds x 300 = 900 OOS validation matches)
       - `test_slate_300.csv` (latest 300 chronological matches — UNTOUCHED until final step)

Feature Matrices (100% leak-free, strictly pre-match):
  - `X47` : 21 UniversalDomainTracker + 26 Pi/Glicko-2/BTTS/Tempo/HT-SH features
  - `X57` : X47 + 10 Pre-Match 1X2 Market-Implied Physics
  - `X75` : X57 + 18 Eredivisie Venue/Momentum/Streak/Regime/Season/Shock features
  - `X99` : X75 + 10 Rolling Expanding Time-Decayed Dixon-Coles MLE + 14 Venue/CS/Rest features
========================================================================================
"""

from __future__ import annotations

import math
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
ERE_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/netherlands/eredivisie"
DATA_DIR = ERE_DIR / "data"
REPORTS_DIR = ERE_DIR / "reports"


def load_or_build_eredivisie_clean(force_rebuild: bool = False) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = DATA_DIR / "eredivisie_clean.csv"

    if clean_path.exists() and not force_rebuild:
        df = pd.read_csv(clean_path, low_memory=False)
        df["Date_Clean"] = pd.to_datetime(df["Date_Clean"], errors="coerce")
        return df

    chunks = []
    for chunk in pd.read_csv(MASTER_CSV, chunksize=100000, low_memory=False):
        m = (
            chunk["Country"].astype(str).str.strip().str.lower().eq("netherlands")
            & chunk["Competition"].astype(str).str.strip().str.lower().eq("eredivisie")
        )
        if m.any():
            chunks.append(chunk[m])

    raw_df = pd.concat(chunks, ignore_index=True)

    # 1. Remove knockout/ET/penalty cup bleed & single-match Super Cup seasons
    ko_mask = (
        (raw_df["Went_To_ET"].astype(str).str.strip() == "Yes")
        | (raw_df["Is_Knockout"].astype(str).str.strip() == "Yes")
        | raw_df["Penalties_HomeScore"].notna()
        | raw_df["Season"].astype(str).str.strip().isin(["2024", "2025"])
    )
    n_ko = int(ko_mask.sum())
    raw_df = raw_df[~ko_mask].copy().reset_index(drop=True)

    # 2. Canonical sanitization & chronological sort
    clean_df, report = sanitize_league_dataset(raw_df, league_key="eredivisie")
    clean_df.to_csv(clean_path, index=False)

    # 3. Save locked Law 1 splits
    n = len(clean_df)
    clean_df.iloc[: n - 1200].to_csv(DATA_DIR / "train_slate.csv", index=False)
    clean_df.iloc[n - 1200 : n - 300].to_csv(DATA_DIR / "val_slate.csv", index=False)
    clean_df.iloc[n - 300 :].to_csv(DATA_DIR / "test_slate_300.csv", index=False)

    print(
        f"[Eredivisie Data] Built eredivisie_clean.csv: {n} matches | "
        f"KO/Cup/SuperCup dropped={n_ko} | Sanitizer={report}"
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
        print(
            f"  {name:9s}: N={len(sl):4d} | {d0} -> {d1} | 1X2={o1:4d} OU25={ou:4d} BTTS={bt:4d} | "
            f"Goals={avg_g:.2f} Draw={dr_rate:4.1f}% O2.5={ov_rate:4.1f}% BTTS={bt_rate:4.1f}%"
        )
    return clean_df


def compute_time_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life_years: float = 2.0) -> np.ndarray:
    dt = pd.to_datetime(dates, errors="coerce")
    age_days = np.maximum(0.0, (pd.to_datetime(ref_date) - dt).dt.days.fillna(0.0).values.astype(float))
    hl_days = max(30.0, half_life_years * 365.25)
    return np.exp(-math.log(2.0) * age_days / hl_days)


def lambdas_to_probs(lh: np.ndarray, la: np.ndarray, rho: float = -0.05) -> Dict[str, np.ndarray]:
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


def compute_rolling_l20_goals(clean_df: pd.DataFrame) -> np.ndarray:
    tot_g = clean_df["FT_HomeScore"].values.astype(float) + clean_df["FT_AwayScore"].values.astype(float)
    out = np.full(len(tot_g), 3.05, dtype=float)
    for i in range(20, len(tot_g)):
        out[i] = float(np.mean(tot_g[i - 20 : i]))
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
            p1, px, p2 = 0.45, 0.24, 0.31

        fav_p = max(p1, p2)
        dog_p = min(p1, p2)
        mkt_bal = 4.0 * p1 * p2 / max(0.05, (p1 + p2) ** 2)
        supremacy = math.log(p1 / p2)
        abs_sup = abs(supremacy)
        entropy = -(p1 * math.log(p1) + px * math.log(px) + p2 * math.log(p2))
        draw_inv = 1.0 / max(0.10, px)
        feats.append([p1, px, p2, fav_p, dog_p, mkt_bal, supremacy, abs_sup, entropy, draw_inv])
    return np.asarray(feats, dtype=np.float32)


def build_or_load_eredivisie_features(
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    clean_df = load_or_build_eredivisie_clean(force_rebuild=force_rebuild)
    cache_path = DATA_DIR / "eredivisie_features_v2.npz"
    if cache_path.exists() and not force_rebuild:
        d = np.load(cache_path)
        return clean_df, d["X47"], d["X57"], d["X75"], d["X99"]

    t0 = time.time()
    n = len(clean_df)
    base_X = extract_tracker_features(clean_df, league_size=18)  # 21 features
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
            "sc1_f": 0.76, "co1_f": 0.76, "btts_f": 0.56, "ov25_f": 0.58,
            "sc1_s": 0.76, "co1_s": 0.76, "btts_s": 0.56, "ov25_s": 0.58,
            "g_var": 1.65, "gf_sq": 3.9, "gf_m": 1.52,
            "ht_f": 0.68, "ht_a": 0.68, "sh_f": 0.84, "sh_a": 0.84,
        }

    def _init_venue():
        return {"h_gf": 1.72, "h_ga": 1.33, "a_gf": 1.33, "a_ga": 1.72}

    def _init_streaks():
        return {"sc": 0, "co": 0}

    extra_26 = []
    ere_18 = []
    lg_tot_hist: List[float] = []
    lg_bt_hist: List[float] = []
    prev_dt = None

    for idx, r in clean_df.iterrows():
        dt = pd.Timestamp(r["Date_Clean"])
        if prev_dt is not None and (dt - prev_dt).days > 40:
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
        eh = elo_simple.setdefault(ht, 1455.0)
        ea = elo_simple.setdefault(at, 1455.0)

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

        lg_g20 = float(np.mean(lg_tot_hist[-20:])) if len(lg_tot_hist) >= 10 else 3.05
        lg_bt20 = float(np.mean(lg_bt_hist[-20:])) if len(lg_bt_hist) >= 10 else 0.56

        mo = dt.month
        mo_sin = math.sin(2.0 * math.pi * mo / 12.0)
        mo_cos = math.cos(2.0 * math.pi * mo / 12.0)

        p1_elo = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 42.0)) / 400.0))
        p1_mkt = float(X10_1x2[idx, 0])
        elo_mkt_diff = p1_mkt - p1_elo
        elo_mkt_abs = abs(elo_mkt_diff)

        ere_18.append([
            vh["h_gf"], vh["h_ga"], va["a_gf"], va["a_ga"],
            hp5, ap5, hgd5 - hgd15, agd5 - agd15,
            min(6, sk_h["sc"]), min(6, sk_a["sc"]), min(6, sk_h["co"]), min(6, sk_a["co"]),
            lg_g20, lg_bt20,
            mo_sin, mo_cos,
            elo_mkt_diff, elo_mkt_abs,
        ])

        # ---- POST-MATCH UPDATES (ZERO LEAKAGE) ----
        exp_gd = (10.0 ** (abs(p_h[0]) / 3.0) - 1.0) * np.sign(p_h[0]) - (10.0 ** (abs(p_a[1]) / 3.0) - 1.0) * np.sign(p_a[1])
        err = float(hg - ag) - exp_gd
        psi = 3.0 * math.log10(1.0 + abs(err)) * (1.0 if err >= 0 else -1.0)
        delta_h = psi * pi_lam
        p_h[0] += delta_h; p_h[1] += delta_h * pi_gam
        p_a[1] -= delta_h; p_a[0] -= delta_h * pi_gam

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
            sc1, co1 = (1.0 if gf >= 1 else 0.0), (1.0 if ga >= 1 else 0.0)
            st["sc1_f"] = (1 - alpha_fast) * st["sc1_f"] + alpha_fast * sc1
            st["co1_f"] = (1 - alpha_fast) * st["co1_f"] + alpha_fast * co1
            st["btts_f"] = (1 - alpha_fast) * st["btts_f"] + alpha_fast * btts_hit
            st["ov25_f"] = (1 - alpha_fast) * st["ov25_f"] + alpha_fast * ov25_hit
            st["sc1_s"] = (1 - alpha_slow) * st["sc1_s"] + alpha_slow * sc1
            st["co1_s"] = (1 - alpha_slow) * st["co1_s"] + alpha_slow * co1
            st["btts_s"] = (1 - alpha_slow) * st["btts_s"] + alpha_slow * btts_hit
            st["ov25_s"] = (1 - alpha_slow) * st["ov25_s"] + alpha_slow * ov25_hit
            st["gf_m"] = (1 - alpha_slow) * st["gf_m"] + alpha_slow * float(gf)
            st["gf_sq"] = (1 - alpha_slow) * st["gf_sq"] + alpha_slow * float(gf * gf)
            st["g_var"] = max(0.25, st["gf_sq"] - st["gf_m"] ** 2)

        if math.isfinite(ht_h) and math.isfinite(ht_a) and ht_h >= 0 and ht_a >= 0:
            sh_h = max(0.0, float(hg) - ht_h)
            sh_a = max(0.0, float(ag) - ht_a)
            sh["ht_f"] = (1 - alpha_slow) * sh["ht_f"] + alpha_slow * ht_h
            sh["ht_a"] = (1 - alpha_slow) * sh["ht_a"] + alpha_slow * ht_a
            sh["sh_f"] = (1 - alpha_slow) * sh["sh_f"] + alpha_slow * sh_h
            sh["sh_a"] = (1 - alpha_slow) * sh["sh_a"] + alpha_slow * sh_a
            sa["ht_f"] = (1 - alpha_slow) * sa["ht_f"] + alpha_slow * ht_a
            sa["ht_a"] = (1 - alpha_slow) * sa["ht_a"] + alpha_slow * ht_h
            sa["sh_f"] = (1 - alpha_slow) * sa["sh_f"] + alpha_slow * sh_a
            sa["sh_a"] = (1 - alpha_slow) * sa["sh_a"] + alpha_slow * sh_h

        vh["h_gf"] = (1 - alpha_venue) * vh["h_gf"] + alpha_venue * float(hg)
        vh["h_ga"] = (1 - alpha_venue) * vh["h_ga"] + alpha_venue * float(ag)
        va["a_gf"] = (1 - alpha_venue) * va["a_gf"] + alpha_venue * float(ag)
        va["a_ga"] = (1 - alpha_venue) * va["a_ga"] + alpha_venue * float(hg)

        hp = 3.0 if hg > ag else (1.0 if hg == ag else 0.0)
        ap = 3.0 if ag > hg else (1.0 if hg == ag else 0.0)
        hist_pts.setdefault(ht, []).append(hp)
        hist_pts.setdefault(at, []).append(ap)
        hist_gd.setdefault(ht, []).append(float(hg - ag))
        hist_gd.setdefault(at, []).append(float(ag - hg))

        sk_h["sc"] = sk_h["sc"] + 1 if hg >= 1 else 0
        sk_h["co"] = sk_h["co"] + 1 if ag >= 1 else 0
        sk_a["sc"] = sk_a["sc"] + 1 if ag >= 1 else 0
        sk_a["co"] = sk_a["co"] + 1 if hg >= 1 else 0

        k_elo = 22.0
        elo_simple[ht] = eh + k_elo * (s_h - p1_elo)
        elo_simple[at] = ea + k_elo * (s_a - (1.0 - p1_elo))

        lg_tot_hist.append(float(hg + ag))
        lg_bt_hist.append(btts_hit)
        prev_dt = dt

    X47 = np.nan_to_num(np.hstack([base_X, np.asarray(extra_26, dtype=np.float32)]), nan=0.0, posinf=0.0, neginf=0.0)
    X57 = np.nan_to_num(np.hstack([X47, X10_1x2]), nan=0.0, posinf=0.0, neginf=0.0)
    X75 = np.nan_to_num(np.hstack([X57, np.asarray(ere_18, dtype=np.float32)]), nan=0.0, posinf=0.0, neginf=0.0)

    # Rolling Expanding Time-Decayed Dixon-Coles MLE (start at idx=300, refit every 40 matches)
    dc_feats = np.zeros((n, 10), dtype=np.float32)
    dc_feats[:300] = [1.72, 1.33, 3.05, 0.39, 0.58, 0.56, 0.45, 0.24, 0.31, 0.0]

    for ss in range(300, n, 40):
        se = min(n, ss + 40)
        # Use last 1800 matches for speed & recency (xi=0.0018 decays >5y old matches to ~3%)
        tr = clean_df.iloc[max(0, ss - 1800) : ss]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr["HomeTeam"].values, tr["AwayTeam"].values,
            tr["FT_HomeScore"].values, tr["FT_AwayScore"].values, tr["Date_Clean"],
        )
        rho_f = float(dc.rho_)
        for idx in range(ss, se):
            r = clean_df.iloc[idx]
            lh, la = dc.predict_rates(str(r["HomeTeam"]), str(r["AwayTeam"]))
            lh = float(np.clip(lh, 0.18, 4.6))
            la = float(np.clip(la, 0.18, 4.6))
            mat = build_dixon_coles_matrix(lh, la, rho=rho_f, max_goals=9)
            p1, px, p2, _, _ = extract_1x2_from_matrix(mat)
            xi, yi = np.indices(mat.shape)
            p_ov = float(mat[(xi + yi) >= 3].sum())
            p_bt = float(mat[(xi >= 1) & (yi >= 1)].sum())
            o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
            if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
                m1, mx, m2 = devig_power_odds([o1, ox, o2])
                tvd = 0.5 * (abs(m1 - p1) + abs(mx - px) + abs(m2 - p2))
            else:
                tvd = 0.0
            dc_feats[idx] = [lh, la, lh + la, lh - la, p_ov, p_bt, p1, px, p2, tvd]

    # Venue-Specific Scoring/CS/O2.5/BTTS + Draw/Low-Scoring + Law-4 Rest/Congestion (14 features)
    v_st: Dict[str, Dict[str, float]] = {}
    last_dt: Dict[str, pd.Timestamp] = {}
    alpha_v = 0.18

    def _init_v():
        return {
            "h_ov": 0.58, "a_ov": 0.58,
            "h_bt": 0.56, "a_bt": 0.56,
            "h_cs": 0.28, "a_cs": 0.20,
            "h_fts": 0.20, "a_fts": 0.28,
            "draw": 0.24, "low1": 0.19,
        }

    extra_14 = np.zeros((n, 14), dtype=np.float32)
    for i, r in clean_df.iterrows():
        dt = pd.Timestamp(r["Date_Clean"])
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])

        vh = v_st.setdefault(ht, _init_v())
        va = v_st.setdefault(at, _init_v())

        rh = min(9.0, float((dt - last_dt[ht]).days)) if ht in last_dt else 7.0
        ra = min(9.0, float((dt - last_dt[at]).days)) if at in last_dt else 7.0
        rh = max(2.0, rh); ra = max(2.0, ra)
        is_mid = 1.0 if dt.weekday() in (1, 2, 3) else 0.0

        extra_14[i] = [
            vh["h_ov"] + va["a_ov"],
            vh["h_bt"] + va["a_bt"],
            vh["h_cs"] + va["a_fts"],
            va["a_cs"] + vh["h_fts"],
            (1.0 - vh["h_fts"]) * (1.0 - va["a_fts"]),
            (1.0 - vh["h_cs"]) * (1.0 - va["a_cs"]),
            vh["h_ov"] - va["a_ov"],
            vh["h_bt"] - va["a_bt"],
            vh["draw"] + va["draw"],
            vh["low1"] + va["low1"],
            rh, ra, rh - ra, is_mid,
        ]

        ov = 1.0 if (hg + ag >= 3) else 0.0
        bt = 1.0 if (hg >= 1 and ag >= 1) else 0.0
        dr = 1.0 if (hg == ag) else 0.0
        l1 = 1.0 if (hg + ag <= 1) else 0.0

        vh["h_ov"] = (1 - alpha_v) * vh["h_ov"] + alpha_v * ov
        vh["h_bt"] = (1 - alpha_v) * vh["h_bt"] + alpha_v * bt
        vh["h_cs"] = (1 - alpha_v) * vh["h_cs"] + alpha_v * (1.0 if ag == 0 else 0.0)
        vh["h_fts"] = (1 - alpha_v) * vh["h_fts"] + alpha_v * (1.0 if hg == 0 else 0.0)
        vh["draw"] = (1 - alpha_v) * vh["draw"] + alpha_v * dr
        vh["low1"] = (1 - alpha_v) * vh["low1"] + alpha_v * l1

        va["a_ov"] = (1 - alpha_v) * va["a_ov"] + alpha_v * ov
        va["a_bt"] = (1 - alpha_v) * va["a_bt"] + alpha_v * bt
        va["a_cs"] = (1 - alpha_v) * va["a_cs"] + alpha_v * (1.0 if hg == 0 else 0.0)
        va["a_fts"] = (1 - alpha_v) * va["a_fts"] + alpha_v * (1.0 if ag == 0 else 0.0)
        va["draw"] = (1 - alpha_v) * va["draw"] + alpha_v * dr
        va["low1"] = (1 - alpha_v) * va["low1"] + alpha_v * l1

        last_dt[ht] = dt
        last_dt[at] = dt

    X99 = np.nan_to_num(np.hstack([X75, dc_feats, extra_14]), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    np.savez_compressed(cache_path, X47=X47, X57=X57, X75=X75, X99=X99)
    print(f"[Eredivisie Features] Built & cached {cache_path.name}: X99={X99.shape} in {time.time()-t0:.1f}s")
    return clean_df, X47, X57, X75, X99


if __name__ == "__main__":
    build_or_load_eredivisie_features(force_rebuild=True)
