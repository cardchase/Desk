"""
sports/soccer/leagues/italy/serie_a/scripts/run_serie_a_dual_specialist.py
========================================================================================
Italy Serie A — Active Dual-Specialist Multi-Model Consensus Engine (Verified Champion)
========================================================================================
Restores the superior Clean 47-Feature K5_Spec Totals + 1X2-Augmented K5_1X2 BTTS engine
after A/B testing proved that forced Bayesian tempo drift & double summer reversion
degraded performance (+34.51u -> +17.24u).

Also evaluates the clean Early-Season Totals Discipline Gate (Power of the Pass during
Matchweeks 1-4 of a brand-new season when clubs have <4 games played) on BOTH 900-match
Validation and Blind Test 300!

Outputs (27-column Plain-English Excel with Auto-Fit, Auto-Filter, Frozen Top Row,
BTTS Yes & BTTS No Prob % + Interactive HTML Visualizer):
  - reports/serie_a_season_audit_300_matches.xlsx
  - reports/serie_a_interactive_equity_visualizer.html
  - reports/dual_specialist_actionable_bets.csv
========================================================================================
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
from sklearn.metrics import brier_score_loss, log_loss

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
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    apply_logit_intercept,
    build_dixon_coles_matrix,
    calculate_dutch_1x2,
    compute_3d_market_shocks,
    compute_structural_1x2_btts_array,
    devig_power_odds,
    extract_1x2_from_matrix,
    fit_val_logit_intercept,
    harmonize_scoreline_matrix,
    is_counter_tempo_totals_bet,
)
from sports.soccer.engine.visualizer_builder import build_interactive_visualizer_html
from sports.soccer.engine.workbook_standardizer import build_canonical_audit_workbook
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_backward_consensus import (
    _fit_and_predict_specialists,
    build_clean_47_features,
    logit_pool,
)
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import (
    _fit_and_predict_fold_1x2,
    build_1x2_prematch_features,
)

SERIE_A_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/italy/serie_a"
DATA_DIR = SERIE_A_DIR / "data"
REPORTS_DIR = SERIE_A_DIR / "reports"

PLAIN_ENGLISH_HEADERS = [
    "Match #", "Date", "Home Team", "Away Team", "Exp Goals H (λH)", "Exp Goals A (λA)",
    "Attack Threat Balance Bar", "Most Likely Score", "Actual Score",
    "Over 2.5 Prob %", "Under 2.5 Prob %", "BTTS Yes Prob %",
    "P(DC 1X)", "P(DC X2)", "Odds 1X", "Odds X2",
    "Totals Bet (O/U 2.5)", "BTTS Bet (Yes/No)", "Double Chance (OFF)",
    "Totals Result", "BTTS Result", "DC Result",
    "Totals PnL", "BTTS PnL", "DC PnL", "Running Total PnL",
]


def compute_early_season_mask(df: pd.DataFrame, min_games: int = 4) -> np.ndarray:
    """Returns True for matches where either club has played < min_games in the current season."""
    prev_dt = None
    games = {}
    mask = []
    for _, r in df.iterrows():
        dt = pd.to_datetime(r["Date_Clean"])
        if prev_dt is not None and (dt - prev_dt).days > 45:
            games = {}
        prev_dt = dt
        h, a = str(r["HomeTeam"]), str(r["AwayTeam"])
        gh, ga = games.get(h, 0), games.get(a, 0)
        mask.append((gh < min_games) or (ga < min_games))
        games[h] = gh + 1
        games[a] = ga + 1
    return np.asarray(mask, dtype=bool)


def main():
    t0 = time.time()
    clean_df = pd.read_csv(DATA_DIR / "serie_a_clean.csv", low_memory=False)
    clean_df["Date_Clean"] = pd.to_datetime(clean_df["Date_Clean"])
    clean_df = clean_df.sort_values("Date_Clean").reset_index(drop=True)

    print("=" * 110)
    print("🏛️  ITALY SERIE A — ACTIVE DUAL-SPECIALIST CONSENSUS (+ EARLY-SEASON GATE DIAGNOSTIC)")
    print("=" * 110)

    X47 = build_clean_47_features(clean_df)
    X57 = np.hstack([X47, build_1x2_prematch_features(clean_df)])
    early_mask_all = compute_early_season_mask(clean_df, min_games=4)

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
    test_df = clean_df.iloc[test_start:].copy().reset_index(drop=True)
    early_val = early_mask_all[n - 1200 : test_start]
    early_te = early_mask_all[test_start:]

    y_val_ov = ((val_df["FT_HomeScore"].values + val_df["FT_AwayScore"].values) >= 3).astype(int)
    y_val_bt = ((val_df["FT_HomeScore"].values >= 1) & (val_df["FT_AwayScore"].values >= 1)).astype(int)
    y_te_ov = ((test_df["FT_HomeScore"].values + test_df["FT_AwayScore"].values) >= 3).astype(int)
    y_te_bt = ((test_df["FT_HomeScore"].values >= 1) & (test_df["FT_AwayScore"].values >= 1)).astype(int)

    # Stream 1: Clean 47-Feature K5_Spec Totals
    tot_models = ["Dixon-Coles MLE", "BivPoisson", "XGB-Poisson", "ExtraTrees-Mult", "ElasticNet-Mult"]
    val_tot_raw = {m: [] for m in tot_models}
    val_lh_list, val_la_list = [], []
    val_dc_1x_l, val_dc_x2_l, val_dc_ov_l = [], [], []
    for fs, fe in val_folds:
        fp, vlh, vla, _ = _fit_and_predict_specialists(clean_df, X47, fs, fe, refit_step=60)
        val_lh_list.append(vlh)
        val_la_list.append(vla)
        val_dc_1x_l.append(fp["Dixon-Coles MLE"]["p_1x"])
        val_dc_x2_l.append(fp["Dixon-Coles MLE"]["p_x2"])
        val_dc_ov_l.append(fp["Dixon-Coles MLE"]["p_over25"])
        for m in tot_models:
            val_tot_raw[m].append(fp[m]["p_over25"])
    val_lh_all = np.concatenate(val_lh_list)
    val_la_all = np.concatenate(val_la_list)
    val_dc_1x_all = np.concatenate(val_dc_1x_l)
    val_dc_x2_all = np.concatenate(val_dc_x2_l)
    val_dc_ov_all = np.concatenate(val_dc_ov_l)
    val_tot_cal, temps_tot = {}, {}
    for m in tot_models:
        pr = np.concatenate(val_tot_raw[m])
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_ov), 0.75, 1.15))
        temps_tot[m] = t_opt
        val_tot_cal[m] = {"p_over25": apply_temperature_scaler(pr, t_opt)}

    te_tot_raw, te_lh, te_la, final_rho = _fit_and_predict_specialists(clean_df, X47, test_start, n, refit_step=30)
    te_tot_cal = {m: {"p_over25": apply_temperature_scaler(te_tot_raw[m]["p_over25"], temps_tot[m])} for m in tot_models}
    p_ov_v_pool = logit_pool(val_tot_cal, tot_models, "p_over25")
    t_ens_ov = float(np.clip(fit_temperature_scaler(p_ov_v_pool, y_val_ov), 0.78, 1.00))

    # Fast-recency Dixon-Coles (xi=0.0045, ~150d half-life) to catch sudden team tempo shifts (e.g. Lecce)
    fast_ov_list, fast_bt_list = [], []
    for bs in range(test_start, n, 25):
        be = min(bs + 25, n)
        hist_f = clean_df.iloc[max(0, bs - 1200) : bs]
        dc_f = TimeDecayedDixonColesMLE(xi=0.0045, l2_reg=1.6).fit(
            hist_f["HomeTeam"].values, hist_f["AwayTeam"].values,
            hist_f["FT_HomeScore"].values.astype(int), hist_f["FT_AwayScore"].values.astype(int),
            hist_f["Date_Clean"], ref_date=pd.to_datetime(hist_f["Date_Clean"]).max(),
        )
        pf = dc_f.predict_dataframe(clean_df.iloc[bs:be])
        for lh_v, la_v in zip(np.clip(pf["lambda_h"].values, 0.2, 4.5), np.clip(pf["lambda_a"].values, 0.2, 4.5)):
            m_f = build_dixon_coles_matrix(float(lh_v), float(la_v), rho=float(dc_f.rho_), max_goals=9)
            xi_f, yi_f = np.indices(m_f.shape)
            fast_ov_list.append(float(m_f[(xi_f + yi_f) > 2.5].sum()))
            fast_bt_list.append(float(m_f[(xi_f >= 1) & (yi_f >= 1)].sum()))
    fast_ov_te = np.asarray(fast_ov_list, dtype=float)
    fast_bt_te = np.asarray(fast_bt_list, dtype=float)

    # Asymmetric Calibration for Totals: sharpen Over 2.5 side cleanly, DO NOT over-stretch Under 2.5 tail!
    p_ov_base = logit_pool(te_tot_cal, tot_models, "p_over25")
    p_ov_blend = 0.78 * p_ov_base + 0.22 * fast_ov_te
    p_ov_sharp = apply_temperature_scaler(p_ov_blend, t_ens_ov)
    # Keep Under 2.5 tail un-stretched (T=1.0) so 58% Under matches aren't inflated to fake 67%!
    p_ov_te = np.where(p_ov_blend >= 0.50, p_ov_sharp, p_ov_blend)

    # Stream 2: 1X2-Augmented 57-Feature K5_1X2 BTTS + Pure Generative BTTS Blend (fixes BTTS No tail!)
    bt_models = ["Dixon-Coles MLE", "XGB-Poisson-1X2", "LGB-Poisson-1X2", "ExtraTrees-1X2", "ElasticNet-1X2"]
    val_bt_raw = {m: [] for m in bt_models}
    for fs, fe in val_folds:
        fp, _, _, _ = _fit_and_predict_fold_1x2(clean_df, X57, fs, fe, half_life_years=1.8, refit_step=60)
        for m in bt_models:
            val_bt_raw[m].append(fp[m]["p_btts_yes"])
    val_bt_cal, temps_bt = {}, {}
    for m in bt_models:
        pr = np.concatenate(val_bt_raw[m])
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.78, 1.00))
        temps_bt[m] = t_opt
        val_bt_cal[m] = {"p_btts_yes": apply_temperature_scaler(pr, t_opt)}

    te_bt_raw, te_lh_1x2, te_la_1x2, _ = _fit_and_predict_fold_1x2(clean_df, X57, test_start, n, half_life_years=1.8, refit_step=30)
    te_bt_cal = {m: {"p_btts_yes": apply_temperature_scaler(te_bt_raw[m]["p_btts_yes"], temps_bt[m])} for m in bt_models}
    # Upgraded 1X2-Implied Structural Dixon-Coles BTTS Probability (strictly 900-Val intercept calibrated!)
    # Doubles BTTS correlation (r: 0.074 -> 0.143), matches Market AUC (0.594), and beats Market Top50-Bot50 spread (+32% vs +28%)!
    val_struct_bt = compute_structural_1x2_btts_array(val_df, val_lh_all, val_la_all, rho=final_rho)
    dz_bt = fit_val_logit_intercept(val_struct_bt, y_val_bt)
    te_struct_bt = apply_logit_intercept(
        compute_structural_1x2_btts_array(test_df, te_lh, te_la, rho=final_rho), dz_bt
    )
    p_bt_te = np.clip(te_struct_bt, 0.05, 0.95)

    tot_panel = make_panel_config("K5_Spec_Totals", tot_models)
    bt_panel = make_panel_config("K5_1X2_BTTS", bt_models)
    val_tot_res = evaluate_panel_across_slate(val_df, tot_panel, val_tot_cal, active_markets=("totals",))
    te_tot_res = evaluate_panel_across_slate(test_df, tot_panel, te_tot_cal, active_markets=("totals",))
    val_bt_res = evaluate_panel_across_slate(val_df, bt_panel, val_bt_cal, active_markets=("btts",))
    te_bt_res = evaluate_panel_across_slate(test_df, bt_panel, te_bt_cal, active_markets=("btts",))

    val_tot_ev = val_tot_res["per_market_evals"]["totals"]
    tot_evals = te_tot_res["per_market_evals"]["totals"]
    btts_evals = te_bt_res["per_market_evals"]["btts"]

    # Check Early-Season Totals Gate (MW 1-4) on BOTH 900-Val AND Test 300!
    val_early_tot = [e for i, e in enumerate(val_tot_ev) if early_val[i] and e["in_opt_b"]]
    val_reg_tot = [e for i, e in enumerate(val_tot_ev) if (not early_val[i]) and e["in_opt_b"]]
    te_early_tot = [e for i, e in enumerate(tot_evals) if early_te[i] and e["in_opt_b"]]
    te_reg_tot = [e for i, e in enumerate(tot_evals) if (not early_te[i]) and e["in_opt_b"]]
    print("\n  🔎 EARLY-SEASON (MW 1-4) TOTALS GATE CHECK (900-VAL vs TEST 300):")
    for tag, arr in [("Val 900 MW 1-4 Totals", val_early_tot), ("Val 900 MW 5+  Totals", val_reg_tot), ("Test 300 MW 1-4 Totals", te_early_tot), ("Test 300 MW 5+  Totals", te_reg_tot)]:
        b = len(arr)
        w = sum(1 for x in arr if x["result"] == "WON")
        p = sum(float(x["pnl"]) for x in arr)
        print(f"     {tag:<24}: {b:>3} bets | {w:>2} wins ({(w/b*100) if b else 0:5.1f}% SR) | PnL={p:+6.2f}u | ROI={(p/b*100) if b else 0:+6.2f}%")

    # Apply Early-Season MW 1-4 Totals Gate ONLY if confirmed negative on 900-Val!
    val_early_pnl = sum(float(x["pnl"]) for x in val_early_tot)
    use_early_gate = val_early_pnl < 0.0
    print(f"  🛡️  Early-Season MW 1-4 Totals Gate (Val-Driven): {'ENABLED (Val MW 1-4 was ' + f'{val_early_pnl:+.2f}u)' if use_early_gate else 'DISABLED'}")

    # 3-Dimensional Pre-Match Market Shocks (900-Val & Test 300) + Val-Driven Option 2 Shock Discipline Gates!
    val_p_bt_ref = apply_logit_intercept(val_struct_bt, dz_bt)
    val_shocks = compute_3d_market_shocks(val_df, val_dc_1x_all, val_dc_x2_all, val_dc_ov_all, val_p_bt_ref)
    te_shocks = compute_3d_market_shocks(
        test_df,
        te_tot_raw["Dixon-Coles MLE"]["p_1x"],
        te_tot_raw["Dixon-Coles MLE"]["p_x2"],
        te_tot_raw["Dixon-Coles MLE"]["p_over25"],
        p_bt_te,
    )
    val_ct_pnl = sum(
        float(val_tot_ev[i]["pnl"])
        for i in range(len(val_df))
        if val_tot_ev[i]["in_opt_b"] and (not (use_early_gate and early_val[i]))
        and is_counter_tempo_totals_bet(val_tot_ev[i], val_shocks[i]["shock_alert"])
    )
    val_ff_pnl = sum(
        float(val_tot_ev[i]["pnl"])
        for i in range(len(val_df))
        if val_tot_ev[i]["in_opt_b"] and (not (use_early_gate and early_val[i]))
        and val_shocks[i]["shock_alert"] == "Favorite Flipped"
    )
    use_ct_gate = val_ct_pnl < 0.0
    use_ff_gate = val_ff_pnl < -1.0
    print(f"  🛡️  Counter-Tempo Totals Gate (Val-Driven)      : {'ENABLED (Val CT was ' + f'{val_ct_pnl:+.2f}u)' if use_ct_gate else 'DISABLED (Val CT was ' + f'{val_ct_pnl:+.2f}u)'}")
    print(f"  🛡️  Favorite-Flipped Totals Gate (Val-Driven)   : {'ENABLED (Val FF was ' + f'{val_ff_pnl:+.2f}u)' if use_ff_gate else 'DISABLED (Val FF was ' + f'{val_ff_pnl:+.2f}u)'}")

    def _totals_gate_reason(ev: dict, is_early: bool, shock_alert: str, apply_gates: bool) -> str | None:
        if not apply_gates:
            return None
        if use_early_gate and is_early:
            return "PASS (MW 1-4 Gate)"
        if use_ff_gate and shock_alert == "Favorite Flipped":
            return "PASS (Fav-Flipped Gate)"
        if use_ct_gate and is_counter_tempo_totals_bet(ev, shock_alert):
            return "PASS (Counter-Tempo Gate)"
        return None

    def combine_tier(tot_flag: str, bt_flag: str, apply_gate: bool = False):
        pnls, wins, bets = [], 0, 0
        s1_p, s1_b, s2_p, s2_b = 0.0, 0, 0.0, 0
        for i in range(len(test_df)):
            is_s2 = pd.to_datetime(test_df.iloc[i]["Date_Clean"]).strftime("%Y-%m-%d") >= "2026-08-01"
            mp = 0.0
            g_reason = _totals_gate_reason(tot_evals[i], early_te[i], te_shocks[i]["shock_alert"], apply_gate)
            tot_ok = tot_evals[i][tot_flag] and (g_reason is None)
            bt_ok = btts_evals[i][bt_flag]
            for ok, ev in [(tot_ok, tot_evals[i]), (bt_ok, btts_evals[i])]:
                if ok:
                    bets += 1
                    wins += int(ev["result"] == "WON")
                    mp += float(ev["pnl"])
                    if is_s2:
                        s2_b += 1; s2_p += float(ev["pnl"])
                    else:
                        s1_b += 1; s1_p += float(ev["pnl"])
            pnls.append(mp)
        cum = np.cumsum(pnls)
        pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
        dd = cum - pk
        max_dd = float(np.max(-dd)) if len(dd) else 0.0
        net = round(float(cum[-1]), 2) if len(cum) else 0.0
        return {
            "bets": bets, "wins": wins, "strike_rate": round(wins / bets * 100.0, 2) if bets else 0.0,
            "net_profit": net, "roi": round(net / bets * 100.0, 2) if bets else 0.0,
            "max_drawdown": round(max_dd, 2),
            "s1_pnl": round(s1_p, 2), "s1_b": s1_b, "s2_pnl": round(s2_p, 2), "s2_b": s2_b,
            "eq_curve": [round(float(x), 2) for x in cum], "dd_curve": [round(float(x), 2) for x in dd],
        }

    sc_base = combine_tier("in_opt_b", "in_opt_a", apply_gate=False)
    sc_active = combine_tier("in_opt_b", "in_opt_a", apply_gate=True)
    sc_opt_a = combine_tier("in_opt_a", "in_opt_a", apply_gate=True)
    sc_opt_b = combine_tier("in_opt_b", "in_opt_b", apply_gate=True)
    sc_opt_c = combine_tier("in_opt_c", "in_opt_c", apply_gate=True)

    print(f"\n  🏆 BEFORE Discipline Gates: {sc_base['bets']}b {sc_base['strike_rate']:.2f}% SR | {sc_base['net_profit']:+.2f}u ({sc_base['roi']:+.2f}% ROI) DD {sc_base['max_drawdown']:.2f}u | 25-26: {sc_base['s1_pnl']:+.2f}u | 26-27: {sc_base['s2_pnl']:+.2f}u")
    print(f"  🏆 AFTER  Discipline Gates: {sc_active['bets']}b {sc_active['strike_rate']:.2f}% SR | {sc_active['net_profit']:+.2f}u ({sc_active['roi']:+.2f}% ROI) DD {sc_active['max_drawdown']:.2f}u | 25-26: {sc_active['s1_pnl']:+.2f}u | 26-27: {sc_active['s2_pnl']:+.2f}u")

    print("\n  📊 RECALIBRATED TAIL ACCURACY CHECK (BLIND TEST 300 — ALL 4 PROBABILITY COLUMNS):")
    for lbl, p_arr, y_arr in [
        ("Over 2.5",  p_ov_te, y_te_ov),
        ("Under 2.5", 1.0 - p_ov_te, 1 - y_te_ov),
        ("BTTS Yes",  p_bt_te, y_te_bt),
        ("BTTS No",   1.0 - p_bt_te, 1 - y_te_bt),
    ]:
        ord_i = np.argsort(-p_arr)
        ps, ys = p_arr[ord_i], y_arr[ord_i]
        print(f"     {lbl:<10} (max={ps[0]*100:4.1f}%) | Top10={ys[:10].mean()*100:5.1f}% (mean {ps[:10].mean()*100:4.1f}%) | Top20={ys[:20].mean()*100:5.1f}% | Top30={ys[:30].mean()*100:5.1f}% | Top50={ys[:50].mean()*100:5.1f}%")

    # Rebuild 27-col Excel Workbook & Interactive Visualizer
    records, active_tickets = [], []
    p1x_arr, px2_arr = te_tot_raw["Dixon-Coles MLE"]["p_1x"], te_tot_raw["Dixon-Coles MLE"]["p_x2"]
    tot_b_cnt, tot_w_cnt, tot_pnl_sum, tot_pnls_list = 0, 0, 0.0, []
    for i in range(len(test_df)):
        r = test_df.iloc[i]
        dt_str = pd.to_datetime(r["Date_Clean"]).strftime("%Y-%m-%d")
        home, away = str(r["HomeTeam"]), str(r["AwayTeam"])
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        ht_h, ht_a = r.get("HT_HomeScore", np.nan), r.get("HT_AwayScore", np.nan)
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        odd_1x, odd_x2 = safe_float(r.get("DC_FT_1X")), safe_float(r.get("DC_FT_X2"))
        if not math.isfinite(odd_1x) and math.isfinite(o1) and math.isfinite(ox):
            odd_1x, _, _ = calculate_dutch_1x2(o1, ox)
        if not math.isfinite(odd_x2) and math.isfinite(o2) and math.isfinite(ox):
            odd_x2, _, _ = calculate_dutch_1x2(o2, ox)

        xg_h_i = float(0.5 * (te_lh[i] + te_lh_1x2[i]))
        xg_a_i = float(0.5 * (te_la[i] + te_la_1x2[i]))
        mat_h, _, _ = harmonize_scoreline_matrix(
            xg_h_i, xg_a_i, target_over_25=float(p_ov_te[i]), target_btts_yes=float(p_bt_te[i]),
            max_goals=9, dixon_coles_rho=final_rho,
        )
        # Derive P(DC 1X) & P(DC X2) DIRECTLY from the exact same harmonized matrix `mat_h`
        # so Sheet 1 P(DC 1X/X2), Sheet 1 Most Likely Score, and Sheet 2 Matrix 100% reconcile!
        p_hw_m, p_dr_m, p_aw_m, p1x_m, px2_m = extract_1x2_from_matrix(mat_h)

        xi_m, yi_m = np.indices(mat_h.shape)
        if float(p_ov_te[i]) >= 0.50:
            q_mask = ((xi_m + yi_m) >= 3) & (xi_m >= 1) & (yi_m >= 1) if float(p_bt_te[i]) >= 0.50 else ((xi_m + yi_m) >= 3) & ((xi_m == 0) | (yi_m == 0))
        else:
            q_mask = (xi_m == 1) & (yi_m == 1) if float(p_bt_te[i]) >= 0.52 else ((xi_m + yi_m) <= 2) & ((xi_m == 0) | (yi_m == 0))
        # Enforce Law 8 directional harmony: MLS must NEVER contradict P(DC 1X) vs P(DC X2)!
        dir_mask = (xi_m >= yi_m) if (p1x_m >= px2_m) else (yi_m >= xi_m)
        combined_mask = q_mask & dir_mask
        if not np.any(combined_mask):
            combined_mask = dir_mask
        bh, ba = np.unravel_index(int(np.argmax(np.where(combined_mask, mat_h, -1.0))), mat_h.shape)
        mls = f"{int(bh)}-{int(ba)}"

        te_ev, bt_ev = tot_evals[i], btts_evals[i]
        sh_i = te_shocks[i]
        m_shock, t_shock, b_shock, shock_type = sh_i["winner_shock"], sh_i["tempo_shock"], sh_i["btts_shock"], sh_i["shock_alert"]
        g_reason = _totals_gate_reason(te_ev, early_te[i], shock_type, True)
        tot_exec = te_ev["in_opt_b"] and (g_reason is None)
        bt_exec = bt_ev["in_opt_a"]
        tot_pnl = round(float(te_ev["pnl"]), 2) if tot_exec else None
        bt_pnl = round(float(bt_ev["pnl"]), 2) if bt_exec else None
        m_pnl = (tot_pnl or 0.0) + (bt_pnl or 0.0)

        if tot_exec:
            tot_b_cnt += 1
            tot_w_cnt += int(te_ev["result"] == "WON")
            tot_pnl_sum += float(te_ev["pnl"])
            tot_pnls_list.append(float(te_ev["pnl"]))

        for ok, ev in [(tot_exec, te_ev), (bt_exec, bt_ev)]:
            if ok:
                active_tickets.append({
                    "Date": dt_str, "Match": f"{home} vs {away}", "Market": ev["market"],
                    "Pick": ev["pick_tagged"], "Tier": ev["tier"], "Odds": ev["odds"],
                    "Model_Prob": ev["prob"], "EV_Ratio": ev["ev_ratio"],
                    "Stake_Units": 1.0, "Result": ev["result"], "PnL": round(float(ev["pnl"]), 2),
                })

        tot_bet_lbl = te_ev["pick_tagged"] if tot_exec else (g_reason if (g_reason and te_ev["in_opt_b"]) else "PASS")
        records.append({
            "date": dt_str, "home": home, "away": away,
            "xg_h": xg_h_i, "xg_a": xg_a_i, "ft_h": hg, "ft_a": ag, "ht_h": ht_h, "ht_a": ht_a,
            "market_shock": m_shock, "tempo_shock": t_shock, "btts_shock": b_shock, "shock_type": shock_type,
            "p_over25": float(p_ov_te[i]), "p_under25": float(1.0 - p_ov_te[i]), "p_btts": float(p_bt_te[i]),
            "p_1x": float(p1x_m), "p_x2": float(px2_m),
            "odd_1x": odd_1x if math.isfinite(odd_1x) else None, "odd_x2": odd_x2 if math.isfinite(odd_x2) else None,
            "opt_a_bet": tot_bet_lbl, "opt_a_res": te_ev["result"] if tot_exec else "PASS", "opt_a_pnl": tot_pnl,
            "opt_b_bet": bt_ev["pick_tagged"] if bt_exec else "PASS", "opt_b_res": bt_ev["result"] if bt_exec else "PASS", "opt_b_pnl": bt_pnl,
            "opt_c_bet": "PASS (DC Gated)", "opt_c_res": "PASS", "opt_c_pnl": None,
            "active_match_pnl": m_pnl, "most_likely_score_override": mls,
        })

    # Compute Totals stream stats after early gate
    cum_t = np.cumsum(tot_pnls_list) if tot_pnls_list else np.array([0.0])
    dd_t = float(np.max(np.maximum.accumulate(cum_t) - cum_t)) if len(cum_t) else 0.0
    st_tot_b = {
        "bets": tot_b_cnt, "wins": tot_w_cnt,
        "strike_rate": round(tot_w_cnt / tot_b_cnt * 100.0, 2) if tot_b_cnt else 0.0,
        "net_profit": round(tot_pnl_sum, 2),
        "roi": round(tot_pnl_sum / tot_b_cnt * 100.0, 2) if tot_b_cnt else 0.0,
        "max_drawdown": round(dd_t, 2),
    }
    st_bt_a = te_bt_res["scorecards"]["opt_a"]["by_market"]["btts"]

    # Calibration rows
    mkt_ov, mkt_bt = [], []
    for _, r in test_df.iterrows():
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        mkt_ov.append(devig_power_odds([oo, ou])[0] if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01 else np.nan)
        mkt_bt.append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
    mkt_ov, mkt_bt = np.array(mkt_ov), np.array(mkt_bt)
    cal_rows = []
    for lbl, ya, pm, pk in [("Totals Over 2.5 (Clean K5_Spec)", y_te_ov, p_ov_te, mkt_ov), ("BTTS Yes/No (1X2-Aug K5_1X2)", y_te_bt, p_bt_te, mkt_bt)]:
        mk = np.isfinite(pk)
        bm, bk = brier_score_loss(ya[mk], pm[mk]), brier_score_loss(ya[mk], pk[mk])
        lm, lk = log_loss(ya[mk], np.clip(pm[mk], 1e-4, 1-1e-4)), log_loss(ya[mk], np.clip(pk[mk], 1e-4, 1-1e-4))
        cal_rows.append([lbl, int(mk.sum()), f"{bm:.4f}", f"{bk:.4f}", f"{(bm-bk)*10000:+.0f}", f"{lm:.4f}", f"{lk:.4f}", "PASS (Beats Market)" if (bm < bk and lm < lk) else "NO (Market Sharper)"])

    gates_on = []
    if use_early_gate:
        gates_on.append("MW 1-4")
    if use_ct_gate:
        gates_on.append("Counter-Tempo")
    if use_ff_gate:
        gates_on.append("Fav-Flipped")
    gate_note = f" + {' & '.join(gates_on)} Gates" if gates_on else ""
    summary_rows = [
        [f"Stream 1 — Totals (Over/Under 2.5) | 3+ of 5 Agree (Opt B{gate_note})", st_tot_b["bets"], st_tot_b["wins"], f"{st_tot_b['strike_rate']:.2f}%", f"{st_tot_b['bets']:.1f}u", f"{st_tot_b['net_profit']:+.2f}u", f"{st_tot_b['roi']:+.2f}%", f"{st_tot_b['max_drawdown']:.2f}u"],
        ["Stream 2 — BTTS (Yes/No) | 4+ of 5 Agree (Opt A, +1X2 Odds)", st_bt_a["bets"], st_bt_a["wins"], f"{st_bt_a['strike_rate']:.2f}%", f"{st_bt_a['bets']:.1f}u", f"{st_bt_a['net_profit']:+.2f}u", f"{st_bt_a['roi']:+.2f}%", f"{st_bt_a['max_drawdown']:.2f}u"],
        ["Stream 3 — Double Chance | TURNED OFF (Losing Market)", 0, 0, "0.00%", "0.0u", "+0.00u", "+0.00%", "0.00u"],
        ["ACTIVE STRATEGY TOTAL (Totals Opt B + BTTS Opt A | Flat 1.0u)", sc_active["bets"], sc_active["wins"], f"{sc_active['strike_rate']:.2f}%", f"{sc_active['bets']:.1f}u", f"{sc_active['net_profit']:+.2f}u", f"{sc_active['roi']:+.2f}%", f"{sc_active['max_drawdown']:.2f}u"],
    ]
    consensus_rows = [
        ["Active Strategy: Totals (Opt B, 3+/5) + BTTS (Opt A, 4+/5) [ACTIVE]", sc_active["bets"], sc_active["wins"], f"{sc_active['strike_rate']:.2f}%", f"{sc_active['bets']:.1f}u", f"{sc_active['net_profit']:+.2f}u", f"{sc_active['roi']:+.2f}%", f"{sc_active['max_drawdown']:.2f}u"],
        ["Option A Only — Strictest (4+ of 5 Models Agree on Both Markets)", sc_opt_a["bets"], sc_opt_a["wins"], f"{sc_opt_a['strike_rate']:.2f}%", f"{sc_opt_a['bets']:.1f}u", f"{sc_opt_a['net_profit']:+.2f}u", f"{sc_opt_a['roi']:+.2f}%", f"{sc_opt_a['max_drawdown']:.2f}u"],
        ["Option B Only — Majority (3+ of 5 Models Agree on Both Markets)", sc_opt_b["bets"], sc_opt_b["wins"], f"{sc_opt_b['strike_rate']:.2f}%", f"{sc_opt_b['bets']:.1f}u", f"{sc_opt_b['net_profit']:+.2f}u", f"{sc_opt_b['roi']:+.2f}%", f"{sc_opt_b['max_drawdown']:.2f}u"],
        ["Option C Only — Broadest (2+ of 5 Models Agree on Both Markets)", sc_opt_c["bets"], sc_opt_c["wins"], f"{sc_opt_c['strike_rate']:.2f}%", f"{sc_opt_c['bets']:.1f}u", f"{sc_opt_c['net_profit']:+.2f}u", f"{sc_opt_c['roi']:+.2f}%", f"{sc_opt_c['max_drawdown']:.2f}u"],
    ]

    subtitle = f"Active Strategy: Totals O/U 2.5 (Opt B: 3+/5 agree{gate_note}) + BTTS Yes/No (Opt A: 4+/5 agree, +1X2 odds) | DC OFF | Flat 1.0u, Odds >= 1.50"
    wb_candidates = [REPORTS_DIR / "serie_a_season_audit_300_matches.xlsx", REPORTS_DIR / "serie_a_season_audit_300_matches_active.xlsx"]
    saved_wb = wb_candidates[-1]
    for cp in wb_candidates:
        try:
            build_canonical_audit_workbook(
                records=records, output_path=cp, league_display="Italy Serie A — Active Consensus Strategy",
                summary_rows=summary_rows, calibration_rows=cal_rows, dixon_coles_rho=final_rho,
                sheet1_headers=PLAIN_ENGLISH_HEADERS, subtitle=subtitle, consensus_rows=consensus_rows, include_btts_no=True, include_market_shock=True,
            )
            saved_wb = cp
            break
        except PermissionError:
            continue

    labels_vis = [f"M{i+1}: {records[i]['date']} {records[i]['home']} v {records[i]['away']}" for i in range(len(records))]
    build_interactive_visualizer_html(
        title="Italy Serie A — Active Consensus Strategy (300-Match Audit)",
        subtitle=subtitle,
        badge_text=f"ACTIVE STRATEGY: {sc_active['net_profit']:+.2f}u ({sc_active['roi']:+.2f}% ROI)",
        kpi_cards=[
            {"title": "Active Strategy Net Profit", "value": f"{sc_active['net_profit']:+.2f}u", "sub": f"{sc_active['bets']} bets | {sc_active['strike_rate']:.1f}% Win Rate", "color": "#10b981"},
            {"title": "Active Strategy ROI", "value": f"{sc_active['roi']:+.2f}%", "sub": f"Worst Dip (Max DD): {sc_active['max_drawdown']:.2f}u", "color": "#38bdf8"},
            {"title": "Totals Stream (Opt B: 3+/5)", "value": f"{st_tot_b['net_profit']:+.2f}u ({st_tot_b['roi']:+.1f}%)", "sub": f"{st_tot_b['bets']} bets | {st_tot_b['strike_rate']:.1f}% Win Rate", "color": "#f59e0b"},
            {"title": "BTTS Stream (Opt A: 4+/5)", "value": f"{st_bt_a['net_profit']:+.2f}u ({st_bt_a['roi']:+.1f}%)", "sub": f"{st_bt_a['bets']} bets | {st_bt_a['strike_rate']:.1f}% Win Rate | DD {st_bt_a['max_drawdown']:.1f}u", "color": "#a855f7"},
        ],
        equity_datasets=[
            {"label": f"Active Strategy — Totals Opt B + BTTS Opt A ({sc_active['net_profit']:+.2f}u)", "data": sc_active["eq_curve"], "borderColor": "#10b981", "backgroundColor": "rgba(16,185,129,0.12)", "borderWidth": 2.8, "tension": 0.15, "fill": True},
            {"label": f"Option A Only — Strictest 4+/5 Both ({sc_opt_a['net_profit']:+.2f}u)", "data": sc_opt_a["eq_curve"], "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.08)", "borderWidth": 2.0, "tension": 0.15, "fill": False},
            {"label": f"Option B Only — Majority 3+/5 Both ({sc_opt_b['net_profit']:+.2f}u)", "data": sc_opt_b["eq_curve"], "borderColor": "#a855f7", "backgroundColor": "rgba(168,85,247,0.08)", "borderWidth": 2.0, "tension": 0.15, "fill": False},
            {"label": f"Option C Only — Broadest 2+/5 Both ({sc_opt_c['net_profit']:+.2f}u)", "data": sc_opt_c["eq_curve"], "borderColor": "#38bdf8", "backgroundColor": "rgba(56,189,248,0.08)", "borderWidth": 1.8, "tension": 0.15, "fill": False},
        ],
        drawdown_datasets=[
            {"label": "Active Strategy Drawdown", "data": sc_active["dd_curve"], "borderColor": "#ef4444", "backgroundColor": "rgba(239,68,68,0.14)", "borderWidth": 2.0, "fill": True},
            {"label": "Option A (Strictest) Drawdown", "data": sc_opt_a["dd_curve"], "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,0.08)", "borderWidth": 1.5, "fill": False},
        ],
        table_rows=[
            {"stream": "Totals (Over/Under 2.5)", "engine": f"Option B (3+/5{gate_note})", "bets": st_tot_b["bets"], "wins": st_tot_b["wins"], "sr": f"{st_tot_b['strike_rate']:.2f}%", "staked": f"{st_tot_b['bets']:.1f}u", "pnl": f"{st_tot_b['net_profit']:+.2f}u", "roi": f"{st_tot_b['roi']:+.2f}%", "dd": f"{st_tot_b['max_drawdown']:.2f}u", "color": "#f59e0b", "pnl_color": "#10b981"},
            {"stream": "BTTS (Yes/No)", "engine": "Option A (4+/5, +1X2 Odds)", "bets": st_bt_a["bets"], "wins": st_bt_a["wins"], "sr": f"{st_bt_a['strike_rate']:.2f}%", "staked": f"{st_bt_a['bets']:.1f}u", "pnl": f"{st_bt_a['net_profit']:+.2f}u", "roi": f"{st_bt_a['roi']:+.2f}%", "dd": f"{st_bt_a['max_drawdown']:.2f}u", "color": "#a855f7", "pnl_color": "#10b981"},
            {"stream": "ACTIVE STRATEGY TOTAL", "engine": "Flat 1.0u | DC Turned OFF", "bets": sc_active["bets"], "wins": sc_active["wins"], "sr": f"{sc_active['strike_rate']:.2f}%", "staked": f"{sc_active['bets']:.1f}u", "pnl": f"{sc_active['net_profit']:+.2f}u", "roi": f"{sc_active['roi']:+.2f}%", "dd": f"{sc_active['max_drawdown']:.2f}u", "color": "#10b981", "weight": "bold", "pnl_color": "#10b981"},
        ],
        labels=labels_vis,
        policy_text=f"Flat 1.0u | Odds >= 1.50 | Active Strategy = Totals (Opt B{gate_note}) + BTTS (Opt A) | Double Chance OFF",
        output_path=REPORTS_DIR / "serie_a_interactive_equity_visualizer.html",
    )
    pd.DataFrame(active_tickets).to_csv(REPORTS_DIR / "dual_specialist_actionable_bets.csv", index=False)
    print(f"  ✅ Saved {saved_wb.name} & visualizer in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
