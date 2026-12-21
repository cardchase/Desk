"""
sports/soccer/leagues/england/premier_league/scripts/epl_vnext2_shot_physics.py
========================================================================================
English Premier League (vNext.2) — Orthogonal Match-Stats Physics Engine
(100% Coverage: Shots, Shots on Target, Corners, Fouls/Cards, Synthetic xG & Finishing
Regression, BTTS Two-Team Threat Floor, and Pinnacle 1X2 Opening-to-Closing Steam)
========================================================================================
100% Leak-Free: Every match stat is strictly updated AFTER pre-match feature extraction.
ZERO target-market (OU2.5 / BTTS) odds are used in any feature.
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.england.premier_league.scripts.epl_vnext_data_and_features import (
    FDUK_CALENDAR_CSV,
    VNEXT_DATA_DIR,
    _norm_team,
    build_or_load_epl_vnext_features,
)


def _sf(v, default=np.nan) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def build_or_load_epl_vnext2_features(
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    clean_df, X47, X57, X85, X109 = build_or_load_epl_vnext_features(force_rebuild=False)
    cache_path = VNEXT_DATA_DIR / "epl_vnext2_shot_features_cache.npz"
    if cache_path.exists() and not force_rebuild:
        d = np.load(cache_path)
        return clean_df, X47, X57, X85, X109, d["X121"], d["X145"]

    t0 = time.time()
    fduk = pd.read_csv(FDUK_CALENDAR_CSV, low_memory=False)
    e0 = fduk[fduk["Div"] == "E0"].copy()
    e0["_dt"] = pd.to_datetime(e0["Date"], format="mixed", errors="coerce")
    e0["_h"] = e0["HomeTeam"].apply(_norm_team)
    e0["_a"] = e0["AwayTeam"].apply(_norm_team)

    e0_lookup: Dict[Tuple[str, str, str], pd.Series] = {}
    for _, r in e0.iterrows():
        if pd.notna(r["_dt"]):
            for d in (-1, 0, 1):
                e0_lookup[((r["_dt"] + pd.Timedelta(days=d)).strftime("%Y-%m-%d"), r["_h"], r["_a"])] = r

    # Fast (alpha=0.28, ~2.1-match HL) and Slow (alpha=0.10, ~6.6-match HL) match-stat EWMAs
    af, as_ = 0.28, 0.10

    def _init():
        return {
            # Fast attack/defense
            "sh_f": 12.8, "sh_a": 12.8,
            "sot_f": 4.4, "sot_a": 4.4,
            "cor_f": 5.3, "cor_a": 5.3,
            "xgp_f": 1.38, "xgp_a": 1.38,
            "fin_f": 0.0, "fin_a": 0.0,  # Goals - xG_proxy (finishing luck / regression)
            "crd_f": 1.8, "fls_f": 10.8,
            # Slow attack/defense
            "sot_f_s": 4.4, "sot_a_s": 4.4,
            "xgp_f_s": 1.38, "xgp_a_s": 1.38,
            "sh_f_s": 12.8, "sh_a_s": 12.8,
        }

    state: Dict[str, Dict[str, float]] = {}
    feats_36 = []
    matched = 0
    prev_dt = None

    for _, r in clean_df.iterrows():
        dt = pd.Timestamp(r["Date_Clean"])
        if prev_dt is not None and (dt - prev_dt).days > 40:
            # 30% mean-reversion toward league average across summer break
            base = _init()
            for t, st in state.items():
                for k in st:
                    st[k] = 0.70 * st[k] + 0.30 * base[k]

        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        sh_t = state.setdefault(ht, _init())
        sa_t = state.setdefault(at, _init())

        # Match to FDUK E0 strictly for pre-match 1X2 steam & post-match stat updates
        er = e0_lookup.get((dt.strftime("%Y-%m-%d"), _norm_team(ht), _norm_team(at)))

        # Pre-match 1X2 Pinnacle opening -> closing steam & Pinnacle-vs-Bet365 sharp spread (ZERO OU2.5/BTTS odds!)
        steam_h = steam_d = steam_a = sharp_h = sharp_d = 0.0
        if er is not None:
            matched += 1
            po1, pod, po2 = _sf(er.get("PSH")), _sf(er.get("PSD")), _sf(er.get("PSA"))
            pc1, pcd, pc2 = _sf(er.get("PSCH")), _sf(er.get("PSCD")), _sf(er.get("PSCA"))
            b1, bd, b2 = _sf(er.get("B365H")), _sf(er.get("B365D")), _sf(er.get("B365A"))
            if all(math.isfinite(x) and x > 1.01 for x in (po1, pod, po2, pc1, pcd, pc2)):
                p1_o, pd_o, p2_o = devig_power_odds([po1, pod, po2])
                p1_c, pd_c, p2_c = devig_power_odds([pc1, pcd, pc2])
                steam_h, steam_d, steam_a = p1_c - p1_o, pd_c - pd_o, p2_c - p2_o
            if all(math.isfinite(x) and x > 1.01 for x in (pc1, pcd, pc2, b1, bd, b2)):
                p1_c, pd_c, _ = devig_power_odds([pc1, pcd, pc2])
                p1_b, pd_b, _ = devig_power_odds([b1, bd, b2])
                sharp_h, sharp_d = p1_c - p1_b, pd_c - pd_b

        # Pre-match expected match-stat physics (fast + slow + BTTS threat floor + finishing regression)
        exp_h_sot_f = 0.5 * (sh_t["sot_f"] + sa_t["sot_a"])
        exp_a_sot_f = 0.5 * (sa_t["sot_f"] + sh_t["sot_a"])
        exp_h_sot_s = 0.5 * (sh_t["sot_f_s"] + sa_t["sot_a_s"])
        exp_a_sot_s = 0.5 * (sa_t["sot_f_s"] + sh_t["sot_a_s"])

        exp_h_xgp_f = 0.5 * (sh_t["xgp_f"] + sa_t["xgp_a"])
        exp_a_xgp_f = 0.5 * (sa_t["xgp_f"] + sh_t["xgp_a"])
        exp_h_xgp_s = 0.5 * (sh_t["xgp_f_s"] + sa_t["xgp_a_s"])
        exp_a_xgp_s = 0.5 * (sa_t["xgp_f_s"] + sh_t["xgp_a_s"])

        exp_tot_sh_f = 0.5 * (sh_t["sh_f"] + sa_t["sh_a"] + sa_t["sh_f"] + sh_t["sh_a"])
        exp_tot_sh_s = 0.5 * (sh_t["sh_f_s"] + sa_t["sh_a_s"] + sa_t["sh_f_s"] + sh_t["sh_a_s"])
        exp_tot_cor = 0.5 * (sh_t["cor_f"] + sa_t["cor_a"] + sa_t["cor_f"] + sh_t["cor_a"])

        # BTTS physical threat floor: min(Home SOT threat, Away SOT threat) & product!
        min_sot_f = min(exp_h_sot_f, exp_a_sot_f)
        min_xgp_f = min(exp_h_xgp_f, exp_a_xgp_f)
        prod_xgp_f = (1.0 - math.exp(-max(0.1, exp_h_xgp_f))) * (1.0 - math.exp(-max(0.1, exp_a_xgp_f)))
        prod_xgp_s = (1.0 - math.exp(-max(0.1, exp_h_xgp_s))) * (1.0 - math.exp(-max(0.1, exp_a_xgp_s)))

        # Fast-vs-Slow tactical shift (detects sudden 2025/26 defensive/attacking regime shifts in 3 weeks!)
        shift_tot_xgp = (exp_h_xgp_f + exp_a_xgp_f) - (exp_h_xgp_s + exp_a_xgp_s)
        shift_tot_sot = (exp_h_sot_f + exp_a_sot_f) - (exp_h_sot_s + exp_a_sot_s)

        # Shot accuracy & defensive openness
        h_acc = sh_t["sot_f"] / max(3.0, sh_t["sh_f"])
        a_acc = sa_t["sot_f"] / max(3.0, sa_t["sh_f"])

        feats_36.append([
            exp_h_sot_f, exp_a_sot_f, exp_h_sot_f + exp_a_sot_f, exp_h_sot_f - exp_a_sot_f,
            exp_h_sot_s, exp_a_sot_s, exp_h_sot_s + exp_a_sot_s,
            exp_h_xgp_f, exp_a_xgp_f, exp_h_xgp_f + exp_a_xgp_f, exp_h_xgp_f - exp_a_xgp_f,
            exp_h_xgp_s, exp_a_xgp_s, exp_h_xgp_s + exp_a_xgp_s,
            exp_tot_sh_f, exp_tot_sh_s, exp_tot_cor,
            min_sot_f, min_xgp_f, prod_xgp_f, prod_xgp_s,
            shift_tot_xgp, shift_tot_sot,
            h_acc, a_acc, h_acc + a_acc,
            sh_t["fin_f"], sa_t["fin_f"], sh_t["fin_f"] + sa_t["fin_f"],  # Finishing over/under-performance (regression!)
            sh_t["crd_f"] + sa_t["crd_f"], sh_t["fls_f"] + sa_t["fls_f"],
            steam_h, steam_d, steam_a, sharp_h, sharp_d,
        ])

        # --- POST-MATCH STAT UPDATES (STRICTLY AFTER FEATURE EXTRACTION) ---
        if er is not None:
            hs, as_v = _sf(er.get("HS"), 12.5), _sf(er.get("AS"), 11.5)
            hst, ast = _sf(er.get("HST"), 4.3), _sf(er.get("AST"), 3.9)
            hc, ac = _sf(er.get("HC"), 5.5), _sf(er.get("AC"), 4.8)
            hf, af_v = _sf(er.get("HF"), 10.5), _sf(er.get("AF"), 11.0)
            hy, ay = _sf(er.get("HY"), 1.7), _sf(er.get("AY"), 1.9)
            hr, ar = _sf(er.get("HR"), 0.0), _sf(er.get("AR"), 0.0)
            hg, ag = float(r["FT_HomeScore"]), float(r["FT_AwayScore"])

            # Use real HxG/AxG when available (2026/27), else calibrated synthetic xG_proxy
            hxg_real, axg_real = _sf(er.get("HxG")), _sf(er.get("AxG"))
            h_xgp = hxg_real if math.isfinite(hxg_real) else (0.26 * hst + 0.035 * max(0.0, hs - hst) + 0.025 * hc)
            a_xgp = axg_real if math.isfinite(axg_real) else (0.26 * ast + 0.035 * max(0.0, as_v - ast) + 0.025 * ac)

            for st_obj, sh_f, sh_a, sot_f, sot_a, cor_f, cor_a, xgf, xga, gf, ga, crd, fls in [
                (sh_t, hs, as_v, hst, ast, hc, ac, h_xgp, a_xgp, hg, ag, hy + 2.0 * hr, hf),
                (sa_t, as_v, hs, ast, hst, ac, hc, a_xgp, h_xgp, ag, hg, ay + 2.0 * ar, af_v),
            ]:
                st_obj["sh_f"] = (1 - af) * st_obj["sh_f"] + af * sh_f
                st_obj["sh_a"] = (1 - af) * st_obj["sh_a"] + af * sh_a
                st_obj["sot_f"] = (1 - af) * st_obj["sot_f"] + af * sot_f
                st_obj["sot_a"] = (1 - af) * st_obj["sot_a"] + af * sot_a
                st_obj["cor_f"] = (1 - af) * st_obj["cor_f"] + af * cor_f
                st_obj["cor_a"] = (1 - af) * st_obj["cor_a"] + af * cor_a
                st_obj["xgp_f"] = (1 - af) * st_obj["xgp_f"] + af * xgf
                st_obj["xgp_a"] = (1 - af) * st_obj["xgp_a"] + af * xga
                st_obj["fin_f"] = (1 - af) * st_obj["fin_f"] + af * (gf - xgf)
                st_obj["fin_a"] = (1 - af) * st_obj["fin_a"] + af * (ga - xga)
                st_obj["crd_f"] = (1 - af) * st_obj["crd_f"] + af * crd
                st_obj["fls_f"] = (1 - af) * st_obj["fls_f"] + af * fls

                st_obj["sot_f_s"] = (1 - as_) * st_obj["sot_f_s"] + as_ * sot_f
                st_obj["sot_a_s"] = (1 - as_) * st_obj["sot_a_s"] + as_ * sot_a
                st_obj["xgp_f_s"] = (1 - as_) * st_obj["xgp_f_s"] + as_ * xgf
                st_obj["xgp_a_s"] = (1 - as_) * st_obj["xgp_a_s"] + as_ * xga
                st_obj["sh_f_s"] = (1 - as_) * st_obj["sh_f_s"] + as_ * sh_f
                st_obj["sh_a_s"] = (1 - as_) * st_obj["sh_a_s"] + as_ * sh_a

        prev_dt = dt

    X_Shot36 = np.nan_to_num(np.asarray(feats_36, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X121 = np.hstack([X85, X_Shot36])
    X145 = np.hstack([X109, X_Shot36])
    np.savez_compressed(cache_path, X121=X121, X145=X145)
    print(f"[EPL vNext.2 Shot Physics] Matched {matched}/{len(clean_df)} ({matched/len(clean_df)*100:.1f}%) FDUK E0 stats | Built X121 & X145 in {time.time()-t0:.1f}s.")
    return clean_df, X47, X57, X85, X109, X121, X145


if __name__ == "__main__":
    build_or_load_epl_vnext2_features(force_rebuild=True)
