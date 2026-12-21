"""
sports/soccer/leagues/japan/j2_league/scripts/j2_features_v2.py
========================================================================================
Japan J2 League v2 — Enhanced Leak-Free Pre-Match Physics Feature Engine (`X99_J2_V2`)
========================================================================================
Adds 24 new strictly pre-match, zero-leakage J2 physics features on top of `X75_J2_Physics`:
  1. Rolling Expanding Time-Decayed Dixon-Coles MLE (refit strictly before each 30-match block):
     - dc_lh, dc_la, dc_tot, dc_diff, dc_p_ov25, dc_p_btts, dc_p1, dc_px, dc_p2, dc_1x2_tvd (10)
  2. Venue-Specific Scoring / Conceding / Clean-Sheet / Failed-to-Score / O2.5 / BTTS splits (8)
  3. J2 Defensive & Draw-Tendency Profile (home/away draw rate + <=1 goal rate) (2)
  4. Schedule Fatigue & Law-4 9-Day Rest Cap (home_rest, away_rest, rest_diff, is_midweek) (4)
All 100% strictly pre-match (ZERO target leakage, ZERO OU2.5/BTTS odds in X99).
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

from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    devig_power_odds,
    extract_1x2_from_matrix,
)
from sports.soccer.engine.consensus_engine import safe_float
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    DATA_DIR,
    build_j2_feature_matrices,
    load_or_build_j2_clean,
)


def build_or_load_j2_v2_features(force_rebuild: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_path = DATA_DIR / "j2_features_v2.npz"
    if cache_path.exists() and not force_rebuild:
        d = np.load(cache_path)
        return d["X47"], d["X57"], d["X75"], d["X99"]

    t0 = time.time()
    clean_df = load_or_build_j2_clean(force_rebuild=False)
    X47, X57, X75 = build_j2_feature_matrices(clean_df)
    n = len(clean_df)

    # 1. Rolling Expanding Time-Decayed Dixon-Coles MLE (start at idx=300, refit every 30 matches)
    dc_feats = np.zeros((n, 10), dtype=np.float32)
    # Defaults for initial burn-in (<300)
    dc_feats[:300] = [1.33, 1.15, 2.48, 0.18, 0.465, 0.505, 0.41, 0.27, 0.32, 0.0]

    for ss in range(300, n, 30):
        se = min(n, ss + 30)
        tr = clean_df.iloc[:ss]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr["HomeTeam"].values, tr["AwayTeam"].values,
            tr["FT_HomeScore"].values, tr["FT_AwayScore"].values, tr["Date_Clean"],
        )
        rho_f = float(dc.rho_)
        for idx in range(ss, se):
            r = clean_df.iloc[idx]
            lh, la = dc.predict_rates(str(r["HomeTeam"]), str(r["AwayTeam"]))
            lh = float(np.clip(lh, 0.18, 4.2))
            la = float(np.clip(la, 0.18, 4.2))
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

    # 2. Venue-Specific Scoring/CS/O2.5/BTTS + Draw/Low-Scoring + Law-4 Rest/Congestion (14 features)
    v_st: Dict[str, Dict[str, float]] = {}
    last_dt: Dict[str, pd.Timestamp] = {}
    alpha_v = 0.18

    def _init_v():
        return {
            "h_ov": 0.465, "a_ov": 0.465,
            "h_bt": 0.505, "a_bt": 0.505,
            "h_cs": 0.30, "a_cs": 0.25,
            "h_fts": 0.25, "a_fts": 0.30,
            "draw": 0.26, "low1": 0.28,
        }

    extra_14 = np.zeros((n, 14), dtype=np.float32)
    for i, r in clean_df.iterrows():
        dt = pd.Timestamp(r["Date_Clean"])
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])

        vh = v_st.setdefault(ht, _init_v())
        va = v_st.setdefault(at, _init_v())

        # Rest days capped at 9 (Law 4)
        rh = min(9.0, float((dt - last_dt[ht]).days)) if ht in last_dt else 7.0
        ra = min(9.0, float((dt - last_dt[at]).days)) if at in last_dt else 7.0
        rh = max(2.0, rh); ra = max(2.0, ra)
        is_mid = 1.0 if dt.weekday() in (1, 2, 3) else 0.0

        extra_14[i] = [
            vh["h_ov"] + va["a_ov"],
            vh["h_bt"] + va["a_bt"],
            vh["h_cs"] + va["a_fts"],   # Home keeps CS + Away fails to score -> BTTS No signal!
            va["a_cs"] + vh["h_fts"],   # Away keeps CS + Home fails to score -> BTTS No signal!
            (1.0 - vh["h_fts"]) * (1.0 - va["a_fts"]),  # Venue-specific P(H scores at home) * P(A scores away)
            (1.0 - vh["h_cs"]) * (1.0 - va["a_cs"]),    # Venue-specific P(H concedes at home) * P(A concedes away)
            vh["h_ov"] - va["a_ov"],
            vh["h_bt"] - va["a_bt"],
            vh["draw"] + va["draw"],
            vh["low1"] + va["low1"],
            rh, ra, rh - ra, is_mid,
        ]

        # Post-match updates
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
    print(f"[J2 v2 Features] Built & cached {cache_path.name}: X99={X99.shape} in {time.time()-t0:.1f}s")
    return X47, X57, X75, X99


if __name__ == "__main__":
    build_or_load_j2_v2_features(force_rebuild=True)
