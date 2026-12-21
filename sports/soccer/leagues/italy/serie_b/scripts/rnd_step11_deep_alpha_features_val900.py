"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step11_deep_alpha_features_val900.py
========================================================================================
Step 11 (STRICTLY 900-VAL) — Deep Mathematical Feature Engineering for High Strike Rate
========================================================================================
ZERO TEST SNOOPING (Law 1): test_slate_300.csv is NEVER touched!
Engineers and A/B tests 4 brand-new zero-leakage orthogonal feature families:
  - Family 1 (`F_Venue`, 18 cols): Strict Home-at-Home & Away-at-Away venue splits
      (goals, SOT, shots, Over 2.5, BTTS, clean-sheet, scoring rates, venue deltas).
  - Family 2 (`F_Table`, 12 cols): Live chronological Serie B league table & motivation
      physics (PPG, GD/g, rank 1..20, distance to auto-promo #2 / playoffs #8 / relegation #16,
      promotion & relegation 6-pointer indicators, matches played).
  - Family 3 (`F_Steam`, 14 cols): Pre-match 1X2 & Asian Handicap Opening-vs-Closing
      Sharp Steam + Draw-Steam + Bookmaker Dispersion (Max vs Avg 1X2) — ZERO O/U or BTTS odds!
  - Family 4 (`F_BayesPois`, 10 cols): Online Opponent-Adjusted Bayesian Poisson-Gamma
      attack/defense ratings -> expected lambda_H, lambda_A, P_Pois(Over2.5), P_Pois(BTTS),
      and finishing over/under-performance regression residuals.
Tests each family individually and combined on BOTH Totals (`K5_Tot`) & BTTS (`K4_BTTS`)
strictly on 900-Val, targeting higher Strike Rate at full ~300-bet volume (~80-100/300m).
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import (
    apply_temperature_scaler,
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
    safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    compute_3d_market_shocks,
    devig_power_odds,
)
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import load_serie_b_merged
from sports.soccer.leagues.italy.serie_b.scripts.run_serie_b_dual_specialist import (
    BT_MODELS,
    TOT_MODELS,
    UNDER_TEMPO_GUARD_THR,
    compute_rolling_l20_goals,
    fit_dc_anchor_fold,
    fit_predict_btts_fold,
    fit_predict_totals_fold,
)


def build_venue_split_features(merged_df: pd.DataFrame) -> np.ndarray:
    """Family 1 (18 cols): Home-at-Home & Away-at-Away strict venue-specific rolling physics."""
    n = len(merged_df)
    out = np.zeros((n, 18), dtype=float)
    h_st: Dict[str, dict] = {}
    a_st: Dict[str, dict] = {}
    alpha = 0.22

    def _init_h():
        return {"gf": 1.38, "ga": 1.05, "sot_f": 4.4, "sot_a": 3.7, "ov25": 0.48, "btts": 0.52, "sc1": 0.76, "co1": 0.68}

    def _init_a():
        return {"gf": 1.05, "ga": 1.38, "sot_f": 3.7, "sot_a": 4.4, "ov25": 0.48, "btts": 0.52, "sc1": 0.68, "co1": 0.76}

    for i, r in merged_df.iterrows():
        ht, at = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        hst, ast = safe_float(r.get("FDUK_HST")), safe_float(r.get("FDUK_AST"))

        sh = h_st.setdefault(ht, _init_h())
        sa = a_st.setdefault(at, _init_a())

        exp_h_g = 0.5 * (sh["gf"] + sa["ga"])
        exp_a_g = 0.5 * (sa["gf"] + sh["ga"])
        exp_h_sot = 0.5 * (sh["sot_f"] + sa["sot_a"])
        exp_a_sot = 0.5 * (sa["sot_f"] + sh["sot_a"])
        p_h_sc = 0.5 * (sh["sc1"] + sa["co1"])
        p_a_sc = 0.5 * (sa["sc1"] + sh["co1"])

        out[i] = [
            sh["gf"], sh["ga"], sa["gf"], sa["ga"],
            exp_h_g, exp_a_g, exp_h_g + exp_a_g, min(exp_h_g, exp_a_g),
            exp_h_sot, exp_a_sot, exp_h_sot + exp_a_sot, min(exp_h_sot, exp_a_sot),
            sh["ov25"] + sa["ov25"], sh["btts"] + sa["btts"],
            p_h_sc, p_a_sc, p_h_sc * p_a_sc, abs(exp_h_g - exp_a_g),
        ]

        # Post-match venue-specific updates
        ov = 1.0 if (hg + ag) >= 3 else 0.0
        bt = 1.0 if (hg >= 1 and ag >= 1) else 0.0
        sh["gf"] = (1 - alpha) * sh["gf"] + alpha * hg
        sh["ga"] = (1 - alpha) * sh["ga"] + alpha * ag
        sh["ov25"] = (1 - alpha) * sh["ov25"] + alpha * ov
        sh["btts"] = (1 - alpha) * sh["btts"] + alpha * bt
        sh["sc1"] = (1 - alpha) * sh["sc1"] + alpha * (1.0 if hg >= 1 else 0.0)
        sh["co1"] = (1 - alpha) * sh["co1"] + alpha * (1.0 if ag >= 1 else 0.0)

        sa["gf"] = (1 - alpha) * sa["gf"] + alpha * ag
        sa["ga"] = (1 - alpha) * sa["ga"] + alpha * hg
        sa["ov25"] = (1 - alpha) * sa["ov25"] + alpha * ov
        sa["btts"] = (1 - alpha) * sa["btts"] + alpha * bt
        sa["sc1"] = (1 - alpha) * sa["sc1"] + alpha * (1.0 if ag >= 1 else 0.0)
        sa["co1"] = (1 - alpha) * sa["co1"] + alpha * (1.0 if hg >= 1 else 0.0)

        if math.isfinite(hst) and math.isfinite(ast):
            sh["sot_f"] = (1 - alpha) * sh["sot_f"] + alpha * hst
            sh["sot_a"] = (1 - alpha) * sh["sot_a"] + alpha * ast
            sa["sot_f"] = (1 - alpha) * sa["sot_f"] + alpha * ast
            sa["sot_a"] = (1 - alpha) * sa["sot_a"] + alpha * hst

    return out


def build_table_motivation_features(clean_df: pd.DataFrame) -> np.ndarray:
    """Family 2 (12 cols): Live chronological Serie B league table & promotion/relegation stakes."""
    n = len(clean_df)
    out = np.zeros((n, 12), dtype=float)
    dates = pd.to_datetime(clean_df["Date_Clean"])
    homes = clean_df["HomeTeam"].astype(str).values
    aways = clean_df["AwayTeam"].astype(str).values
    hg = clean_df["FT_HomeScore"].values.astype(int)
    ag = clean_df["FT_AwayScore"].values.astype(int)

    table: Dict[str, list] = {}  # team -> [pts, gd, gf, gp]
    prev_dt = dates.iloc[0]

    for i in range(n):
        dt = dates.iloc[i]
        if (dt - prev_dt).days > 45:
            table.clear()
        prev_dt = dt

        ht, at = homes[i], aways[i]
        sh = table.setdefault(ht, [0, 0, 0, 0])
        sa = table.setdefault(at, [0, 0, 0, 0])

        # Compute live ranks
        ranked = sorted(table.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2]), reverse=True)
        rank_map = {t: idx + 1 for idx, (t, _) in enumerate(ranked)}
        rh = rank_map.get(ht, 10)
        ra = rank_map.get(at, 10)
        pts_list = [v[0] for _, v in ranked]
        p_promo = pts_list[1] if len(pts_list) >= 2 else 0
        p_playoff = pts_list[7] if len(pts_list) >= 8 else 0
        p_releg = pts_list[15] if len(pts_list) >= 16 else 0

        ppg_h = sh[0] / max(1, sh[3])
        ppg_a = sa[0] / max(1, sa[3])
        gdg_h = sh[1] / max(1, sh[3])
        gdg_a = sa[1] / max(1, sa[3])
        late_season = 1.0 if min(sh[3], sa[3]) >= 25 else 0.0
        releg_6pt = 1.0 if (late_season and rh >= 14 and ra >= 14) else 0.0
        promo_6pt = 1.0 if (late_season and rh <= 8 and ra <= 8) else 0.0

        out[i] = [
            ppg_h, ppg_a, ppg_h - ppg_a,
            gdg_h, gdg_a, (rh - ra) / 20.0,
            (sh[0] - p_promo) / 30.0, (sa[0] - p_promo) / 30.0,
            (sh[0] - p_releg) / 30.0, (sa[0] - p_releg) / 30.0,
            releg_6pt, promo_6pt,
        ]

        # Post-match update
        ph = 3 if hg[i] > ag[i] else (1 if hg[i] == ag[i] else 0)
        pa = 3 if ag[i] > hg[i] else (1 if hg[i] == ag[i] else 0)
        sh[0] += ph; sh[1] += (hg[i] - ag[i]); sh[2] += hg[i]; sh[3] += 1
        sa[0] += pa; sa[1] += (ag[i] - hg[i]); sa[2] += ag[i]; sa[3] += 1

    return out


def build_1x2_steam_ah_features(merged_df: pd.DataFrame) -> np.ndarray:
    """Family 3 (14 cols): Pre-match 1X2 Opening-vs-Closing Steam, Draw Steam & Asian Handicap (ZERO O/U or BTTS odds!)."""
    n = len(merged_df)
    out = np.zeros((n, 14), dtype=float)

    def _dv(a, b, c):
        if math.isfinite(a) and math.isfinite(b) and math.isfinite(c) and a > 1.01 and b > 1.01 and c > 1.01:
            return devig_power_odds([a, b, c])
        return None

    for i, r in merged_df.iterrows():
        op = _dv(safe_float(r.get("FDUK_AvgH")), safe_float(r.get("FDUK_AvgD")), safe_float(r.get("FDUK_AvgA")))
        if op is None:
            op = _dv(safe_float(r.get("FDUK_B365H")), safe_float(r.get("FDUK_B365D")), safe_float(r.get("FDUK_B365A")))
        cl = _dv(safe_float(r.get("FDUK_AvgCH")), safe_float(r.get("FDUK_AvgCD")), safe_float(r.get("FDUK_AvgCA")))
        if cl is None:
            cl = _dv(safe_float(r.get("FDUK_B365CH")), safe_float(r.get("FDUK_B365CD")), safe_float(r.get("FDUK_B365CA")))

        if op is not None and cl is not None:
            dh, dd, da = cl[0] - op[0], cl[1] - op[1], cl[2] - op[2]
            abs_steam = abs(dh) + abs(dd) + abs(da)
            fav_steam = dh if cl[0] >= cl[2] else da
        else:
            dh, dd, da, abs_steam, fav_steam = 0.0, 0.0, 0.0, 0.0, 0.0

        # Bookmaker dispersion (Max vs Avg on 1X2)
        mh, ah = safe_float(r.get("FDUK_MaxCH")), safe_float(r.get("FDUK_AvgCH"))
        md, ad = safe_float(r.get("FDUK_MaxCD")), safe_float(r.get("FDUK_AvgCD"))
        ma, aa = safe_float(r.get("FDUK_MaxCA")), safe_float(r.get("FDUK_AvgCA"))
        disp_h = (mh / ah - 1.0) if (math.isfinite(mh) and math.isfinite(ah) and ah > 1.0) else 0.0
        disp_d = (md / ad - 1.0) if (math.isfinite(md) and math.isfinite(ad) and ad > 1.0) else 0.0
        disp_a = (ma / aa - 1.0) if (math.isfinite(ma) and math.isfinite(aa) and aa > 1.0) else 0.0

        # Asian Handicap line & movement (pure 1X2 spread physics!)
        ah_open = safe_float(r.get("FDUK_AHh"))
        ah_close = safe_float(r.get("FDUK_AHCh"))
        if not math.isfinite(ah_open):
            ah_open = 0.0
        if not math.isfinite(ah_close):
            ah_close = ah_open
        ah_move = ah_close - ah_open

        # B365 vs Pinnacle/Exchange sharp-soft divergence on Draw
        b3_d = safe_float(r.get("FDUK_B365CD"))
        sh_d = safe_float(r.get("FDUK_BFECD"))
        if not math.isfinite(sh_d):
            sh_d = safe_float(r.get("FDUK_PSCD"))
        draw_sharp_gap = (1.0 / sh_d - 1.0 / b3_d) if (math.isfinite(b3_d) and math.isfinite(sh_d) and b3_d > 1.01 and sh_d > 1.01) else 0.0

        out[i] = [
            dh, dd, da, abs_steam, fav_steam,
            disp_h, disp_d, disp_a, disp_h + disp_d + disp_a,
            ah_close, abs(ah_close), ah_move, abs(ah_move), draw_sharp_gap,
        ]
    return out


def build_online_bayesian_poisson_features(clean_df: pd.DataFrame) -> np.ndarray:
    """Family 4 (10 cols): Fast online opponent-adjusted Bayesian Poisson-Gamma attack/defense ratings."""
    n = len(clean_df)
    out = np.zeros((n, 10), dtype=float)
    homes = clean_df["HomeTeam"].astype(str).values
    aways = clean_df["AwayTeam"].astype(str).values
    hg = clean_df["FT_HomeScore"].values.astype(float)
    ag = clean_df["FT_AwayScore"].values.astype(float)
    dates = pd.to_datetime(clean_df["Date_Clean"])

    att: Dict[str, float] = {}
    defn: Dict[str, float] = {}
    res_ewma: Dict[str, float] = {}
    mu_h, mu_a = 1.38, 1.05
    lr = 0.09
    prev_dt = dates.iloc[0]

    for i in range(n):
        dt = dates.iloc[i]
        if (dt - prev_dt).days > 45:
            # 25% summer mean-reversion
            for k in list(att.keys()):
                att[k] *= 0.75
                defn[k] *= 0.75
                res_ewma[k] *= 0.50
        prev_dt = dt

        ht, at = homes[i], aways[i]
        ah = att.setdefault(ht, 0.0)
        dh = defn.setdefault(ht, 0.0)
        aa = att.setdefault(at, 0.0)
        da = defn.setdefault(at, 0.0)
        rh = res_ewma.setdefault(ht, 0.0)
        ra = res_ewma.setdefault(at, 0.0)

        lh = float(np.clip(mu_h * math.exp(ah + da), 0.25, 3.8))
        la = float(np.clip(mu_a * math.exp(aa + dh), 0.20, 3.4))
        mat = build_dixon_coles_matrix(lh, la, rho=-0.08, max_goals=7)
        xi, yi = np.indices(mat.shape)
        p_ov = float(mat[(xi + yi) >= 3].sum())
        p_bt = float(mat[(xi >= 1) & (yi >= 1)].sum())
        p_00 = float(mat[0, 0])

        out[i] = [lh, la, lh + la, min(lh, la), lh - la, p_ov, p_bt, p_00, rh + ra, abs(rh - ra)]

        # Opponent-adjusted gradient step (Poisson log-likelihood gradient = y - lambda)
        eh = hg[i] - lh
        ea = ag[i] - la
        att[ht] = float(np.clip(ah + lr * eh, -0.85, 0.85))
        defn[at] = float(np.clip(da + lr * eh, -0.85, 0.85))
        att[at] = float(np.clip(aa + lr * ea, -0.85, 0.85))
        defn[ht] = float(np.clip(dh + lr * ea, -0.85, 0.85))
        res_ewma[ht] = 0.80 * rh + 0.20 * (eh + ea)
        res_ewma[at] = 0.80 * ra + 0.20 * (eh + ea)

    return out


def eval_feature_bundle(label, clean_df, val_df, X_tot, X_bt, val_folds, vs, ts, y_h, y_a, y_ov, y_bt, alerts, lg_g20, mkt_ov, mkt_bt):
    y_val_ov, y_val_bt = y_ov[vs:ts], y_bt[vs:ts]
    mk_ov, mk_bt = np.isfinite(mkt_ov), np.isfinite(mkt_bt)
    bk_ov = brier_score_loss(y_val_ov[mk_ov], mkt_ov[mk_ov])
    bk_bt = brier_score_loss(y_val_bt[mk_bt], mkt_bt[mk_bt])

    vt_r, vb_r = {m: [] for m in TOT_MODELS}, {m: [] for m in BT_MODELS}
    for fs, fe in val_folds:
        vt, _, _ = fit_predict_totals_fold(clean_df, X_tot, fs, fe, y_h, y_a, y_ov, hl=3.5)
        vb = fit_predict_btts_fold(clean_df, X_bt, fs, fe, y_bt, hl=2.0)
        for m in TOT_MODELS:
            vt_r[m].append(vt[m])
        for m in BT_MODELS:
            vb_r[m].append(vb[m])

    tot_cal = {m: {"p_over25": apply_temperature_scaler(np.concatenate(vt_r[m]), float(np.clip(fit_temperature_scaler(np.concatenate(vt_r[m]), y_val_ov), 0.70, 1.45)))} for m in TOT_MODELS}
    bt_cal = {m: {"p_btts_yes": apply_temperature_scaler(np.concatenate(vb_r[m]), float(np.clip(fit_temperature_scaler(np.concatenate(vb_r[m]), y_val_bt), 0.70, 1.45)))} for m in BT_MODELS}

    p_ov = np.mean([tot_cal[m]["p_over25"] for m in TOT_MODELS], axis=0)
    p_bt = np.mean([bt_cal[m]["p_btts_yes"] for m in BT_MODELS], axis=0)
    bps_ov = (brier_score_loss(y_val_ov[mk_ov], p_ov[mk_ov]) - bk_ov) * 10000.0
    bps_bt = (brier_score_loss(y_val_bt[mk_bt], p_bt[mk_bt]) - bk_bt) * 10000.0

    tevs = evaluate_panel_across_slate(val_df, make_panel_config("T", TOT_MODELS), tot_cal, active_markets=("totals",))["per_market_evals"]["totals"]
    bevs = evaluate_panel_across_slate(val_df, make_panel_config("B", BT_MODELS), bt_cal, active_markets=("btts",))["per_market_evals"]["btts"]

    pnls, wins, bets, fp = [], 0, 0, [0.0, 0.0, 0.0]
    tb, tw, tp, bb, bw, bp = 0, 0, 0.0, 0, 0, 0.0
    for i in range(900):
        mp = 0.0
        if tevs[i]["in_opt_b"] and alerts[i] != "Favorite Flipped":
            if not ("Under 2.5" in tevs[i]["pick_tagged"] and lg_g20[vs + i] >= UNDER_TEMPO_GUARD_THR):
                bets += 1; wins += int(tevs[i]["result"] == "WON"); mp += float(tevs[i]["pnl"])
                tb += 1; tw += int(tevs[i]["result"] == "WON"); tp += float(tevs[i]["pnl"])
        if bevs[i]["in_opt_b"]:
            bets += 1; wins += int(bevs[i]["result"] == "WON"); mp += float(bevs[i]["pnl"])
            bb += 1; bw += int(bevs[i]["result"] == "WON"); bp += float(bevs[i]["pnl"])
        pnls.append(mp); fp[i // 300] += mp
    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
    net = float(cum[-1])
    print(
        f"  {label:<32} | TOT {bps_ov:+5.1f}bps {tb:3d}b {tw/max(1,tb)*100:5.1f}% {tp:+6.2f}u | "
        f"BTTS {bps_bt:+5.1f}bps {bb:3d}b {bw/max(1,bb)*100:5.1f}% {bp:+6.2f}u | "
        f"ALL {bets:3d}b SR {wins/max(1,bets)*100:5.1f}% {net:+7.2f}u ({net/max(1,bets)*100:+5.1f}%) DD {dd:5.2f}u Calmar {net/max(1,dd):4.2f} Folds {[round(x,1) for x in fp]}"
    )


def main():
    t0 = time.time()
    print("=" * 148)
    print("🧪 STEP 11 (900-VAL ONLY): DEEP MATHEMATICAL FEATURE ENGINEERING — VENUE SPLITS, LEAGUE TABLE, 1X2 STEAM/AH, BAYESIAN POISSON")
    print("=" * 148)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)])
    F_Venue = np.nan_to_num(build_venue_split_features(merged_df), nan=0.0, posinf=0.0, neginf=0.0)
    F_Table = np.nan_to_num(build_table_motivation_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    F_Steam = np.nan_to_num(build_1x2_steam_ah_features(merged_df), nan=0.0, posinf=0.0, neginf=0.0)
    F_Pois = np.nan_to_num(build_online_bayesian_poisson_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)
    lg_g20 = compute_rolling_l20_goals(clean_df)

    n = len(clean_df); vs, ts = n - 1200, n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[vs:ts].copy().reset_index(drop=True)
    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)

    mkt_ov = np.array([devig_power_odds([safe_float(r["OU25_Over"]), safe_float(r["OU25_Under"])])[0] if math.isfinite(safe_float(r["OU25_Over"])) and math.isfinite(safe_float(r["OU25_Under"])) and safe_float(r["OU25_Over"]) > 1.01 and safe_float(r["OU25_Under"]) > 1.01 else np.nan for _, r in val_df.iterrows()])
    mkt_bt = np.array([devig_power_odds([safe_float(r["BTTS_Yes"]), safe_float(r["BTTS_No"])])[0] if math.isfinite(safe_float(r["BTTS_Yes"])) and math.isfinite(safe_float(r["BTTS_No"])) and safe_float(r["BTTS_Yes"]) > 1.01 and safe_float(r["BTTS_No"]) > 1.01 else np.nan for _, r in val_df.iterrows()])

    d1x_l, dx2_l, dov_l = [], [], []
    for fs, fe in val_folds:
        _, _, d1x, dx2, dov, _ = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
        d1x_l.append(d1x); dx2_l.append(dx2); dov_l.append(dov)
    alerts = [s["shock_alert"] for s in compute_3d_market_shocks(val_df, np.concatenate(d1x_l), np.concatenate(dx2_l), np.concatenate(dov_l), np.full(900, 0.52))]

    bundles = [
        ("0. Champion v3 Baseline",          X79,                                          X69),
        ("1. + Venue Splits (18)",         np.hstack([X79, F_Venue]),                    np.hstack([X69, F_Venue])),
        ("2. + League Table/Stakes (12)",  np.hstack([X79, F_Table]),                    np.hstack([X69, F_Table])),
        ("3. + 1X2 Steam & AH (14)",       np.hstack([X79, F_Steam]),                    np.hstack([X69, F_Steam])),
        ("4. + Bayes Poisson-Gamma (10)",  np.hstack([X79, F_Pois]),                     np.hstack([X69, F_Pois])),
        ("5. ALL 4 NEW FAMILIES (+54)",    np.hstack([X79, F_Venue, F_Table, F_Steam, F_Pois]), np.hstack([X69, F_Venue, F_Table, F_Steam, F_Pois])),
    ]
    for lbl, xt, xb in bundles:
        eval_feature_bundle(lbl, clean_df, val_df, xt, xb, val_folds, vs, ts, y_h, y_a, y_ov, y_bt, alerts, lg_g20, mkt_ov, mkt_bt)

    print(f"\n  ✅ Step 11 Deep Alpha Feature Lab complete in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
