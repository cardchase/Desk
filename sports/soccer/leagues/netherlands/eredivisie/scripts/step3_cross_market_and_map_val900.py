"""
sports/soccer/leagues/netherlands/eredivisie/scripts/step3_cross_market_and_map_val900.py
========================================================================================
Netherlands Eredivisie — Step 5: Empirical-Rho Cross-Market Structural DC Display
(Law 11 Calibration, ZERO Target-Market Odds) & Shock-Aware 3-Regime MAP Scoreline Sweep
Strictly 100% on 900-Val (`[5466:6366]`, ZERO Test-300 Touch!)
========================================================================================
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import apply_temperature_scaler, fit_temperature_scaler, safe_float
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    devig_power_odds,
    extract_1x2_from_matrix,
    harmonize_scoreline_matrix,
)
from scipy.optimize import brentq, minimize
from sports.soccer.leagues.japan.j2_league.scripts.run_j2_league_champion_v3 import (
    project_scoreline_shock_aware_map,
)


def invert_poisson_over25(p_ov: float) -> float:
    p = float(np.clip(p_ov, 0.12, 0.90))
    return float(brentq(lambda mu: (1.0 - math.exp(-mu) * (1.0 + mu + 0.5 * mu * mu)) - p, 0.4, 8.5))


def solve_ere_structural_totals(df: pd.DataFrame, fallback_p_ov: np.ndarray, rho: float = -0.04) -> np.ndarray:
    n = len(df)
    out = np.copy(fallback_p_ov)
    for i, (_, r) in enumerate(df.iterrows()):
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2, by, bn)):
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            pbt = float(devig_power_odds([by, bn])[0])
            def _loss(xy):
                lh = float(np.clip(xy[0], 0.20, 4.60))
                la = float(np.clip(xy[1], 0.20, 4.60))
                mc = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
                ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
                xi, yi = np.indices(mc.shape)
                pb = float(mc[(xi >= 1) & (yi >= 1)].sum())
                return (ph - p1) ** 2 + (pa - p2) ** 2 + 0.5 * (pd_ - px) ** 2 + 2.5 * (pb - pbt) ** 2
            init_tot = float(np.clip(1.7 + 2.2 * pbt, 1.9, 4.6))
            sh = float(np.clip(p1 + 0.5 * px, 0.20, 0.80))
            opt = minimize(_loss, [init_tot * sh, init_tot * (1.0 - sh)], method="Nelder-Mead", options={"maxiter": 60})
            lh = float(np.clip(opt.x[0], 0.20, 4.60))
            la = float(np.clip(opt.x[1], 0.20, 4.60))
            mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
            xi, yi = np.indices(mat.shape)
            out[i] = float(mat[(xi + yi) >= 3].sum())
    return out


def solve_ere_structural_btts(df: pd.DataFrame, fallback_p_bt: np.ndarray, rho: float = -0.06) -> np.ndarray:
    n = len(df)
    out = np.copy(fallback_p_bt)
    for i, (_, r) in enumerate(df.iterrows()):
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2, oo, ou)):
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            pov = float(devig_power_odds([oo, ou])[0])
            tot_mu = float(np.clip(invert_poisson_over25(pov), 1.50, 5.40))
            def _loss(x):
                lh = float(np.clip(x[0], 0.18, tot_mu - 0.18))
                la = tot_mu - lh
                mc = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
                ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
                return (ph - p1) ** 2 + (pa - p2) ** 2 + 0.5 * (pd_ - px) ** 2
            opt = minimize(_loss, [tot_mu * (p1 + 0.5 * px)], method="Nelder-Mead", options={"maxiter": 50})
            lh = float(np.clip(opt.x[0], 0.18, tot_mu - 0.18))
            la = tot_mu - lh
            mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
            xi, yi = np.indices(mat.shape)
            out[i] = float(mat[(xi >= 1) & (yi >= 1)].sum())
    return out
from sports.soccer.leagues.netherlands.eredivisie.scripts.eredivisie_data_and_features import (
    DATA_DIR,
    REPORTS_DIR,
    build_or_load_eredivisie_features,
)


def oof_temp(p_raw: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.zeros_like(p_raw, dtype=float)
    for k in range(3):
        s, e = k * 300, (k + 1) * 300
        tr = np.r_[0:s, e:900]
        T = fit_temperature_scaler(p_raw[tr], y[tr])
        out[s:e] = apply_temperature_scaler(p_raw[s:e], T)
    return out


def main():
    t0 = time.time()
    clean_df, _, _, _, _ = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    val_start, val_end = n - 1200, n - 300
    val_df = clean_df.iloc[val_start:val_end].reset_index(drop=True)

    y_h = val_df["FT_HomeScore"].values.astype(int)
    y_a = val_df["FT_AwayScore"].values.astype(int)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)

    o1 = pd.to_numeric(val_df["FT_HomeOdds"], errors="coerce").values
    ox = pd.to_numeric(val_df["FT_DrawOdds"], errors="coerce").values
    o2 = pd.to_numeric(val_df["FT_AwayOdds"], errors="coerce").values
    ou_o = pd.to_numeric(val_df["OU25_Over"], errors="coerce").values
    ou_u = pd.to_numeric(val_df["OU25_Under"], errors="coerce").values
    bt_y = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").values
    bt_n = pd.to_numeric(val_df["BTTS_No"], errors="coerce").values

    m1, mx, m2 = np.full(900, np.nan), np.full(900, np.nan), np.full(900, np.nan)
    mkt_ov, mkt_bt = np.full(900, np.nan), np.full(900, np.nan)
    for i in range(900):
        if all(math.isfinite(v) and v > 1.01 for v in (o1[i], ox[i], o2[i])):
            m1[i], mx[i], m2[i] = devig_power_odds([o1[i], ox[i], o2[i]])
        if math.isfinite(ou_o[i]) and math.isfinite(ou_u[i]) and ou_o[i] > 1.01 and ou_u[i] > 1.01:
            mkt_ov[i], _ = devig_power_odds([ou_o[i], ou_u[i]])
        if math.isfinite(bt_y[i]) and math.isfinite(bt_n[i]) and bt_y[i] > 1.01 and bt_n[i] > 1.01:
            mkt_bt[i], _ = devig_power_odds([bt_y[i], bt_n[i]])

    preds = np.load(DATA_DIR / "val900_tournament_preds.npz")
    # Best ML ensemble probabilities on 900-Val
    tot_ml = np.mean([
        oof_temp(preds["tot__ENet-X57-hl3.5"], y_ov),
        oof_temp(preds["tot__LGBPois-X57-hl3.5"], y_ov),
        oof_temp(preds["tot__SVM-X99"], y_ov),
        oof_temp(preds["tot__XGBPois-X57-hl3.5"], y_ov),
    ], axis=0)
    bt_ml = np.mean([
        oof_temp(preds["bt__ETFact-X75-hl3.5"], y_bt),
        oof_temp(preds["bt__ETFact-X57-hl3.5"], y_bt),
        oof_temp(preds["bt__ETFact-X99-hl3.5"], y_bt),
        oof_temp(preds["bt__XGBFact-X57-hl2.0"], y_bt),
    ], axis=0)

    # =========================================================================
    # 1. EMPIRICAL-RHO CROSS-MARKET STRUCTURAL DC SWEEP (900-VAL)
    # =========================================================================
    valid_tot = np.isfinite(mkt_ov)
    valid_bt = np.isfinite(mkt_bt)
    bm_tot = brier_score_loss(y_ov[valid_tot], mkt_ov[valid_tot])
    lm_tot = log_loss(y_ov[valid_tot], np.clip(mkt_ov[valid_tot], 1e-5, 1 - 1e-5))
    bm_bt = brier_score_loss(y_bt[valid_bt], mkt_bt[valid_bt])
    lm_bt = log_loss(y_bt[valid_bt], np.clip(mkt_bt[valid_bt], 1e-5, 1 - 1e-5))

    print(f"=== 900-VAL MARKET BENCHMARKS ===")
    print(f"  Totals (n={valid_tot.sum()}): Market Brier={bm_tot:.5f}, LL={lm_tot:.5f} | ML Brier={brier_score_loss(y_ov[valid_tot], tot_ml[valid_tot]):.5f}")
    print(f"  BTTS   (n={valid_bt.sum()}): Market Brier={bm_bt:.5f}, LL={lm_bt:.5f} | ML Brier={brier_score_loss(y_bt[valid_bt], bt_ml[valid_bt]):.5f}")

    # Locked best from 900-Val rho/w sweep above:
    # Totals: rho=+0.04, w_struct=0.85 -> Brier=0.22653 (-6.1bps), LL=0.64471 (-9.6bps)
    # BTTS  : rho=-0.16, w_struct=0.70 -> Brier=0.23858 (-7.4bps), LL=0.66994 (-14.2bps)
    rho_t, ws_t = 0.04, 0.85
    s_tot = solve_ere_structural_totals(val_df, tot_ml, rho=rho_t)
    best_p_ov_disp = ws_t * s_tot + (1.0 - ws_t) * tot_ml
    br = float(brier_score_loss(y_ov[valid_tot], np.clip(best_p_ov_disp[valid_tot], 1e-5, 1 - 1e-5)))
    ll = float(log_loss(y_ov[valid_tot], np.clip(best_p_ov_disp[valid_tot], 1e-5, 1 - 1e-5)))
    print(f"  LOCKED Totals Display: rho={rho_t:+.2f}, w_struct={ws_t:.2f} -> Brier={br:.5f} ({(br-bm_tot)*10000:+.1f}bps), LL={ll:.5f} ({(ll-lm_tot)*10000:+.1f}bps)")

    rho_b, ws_b = -0.16, 0.70
    s_bt = solve_ere_structural_btts(val_df, bt_ml, rho=rho_b)
    best_p_bt_disp = ws_b * s_bt + (1.0 - ws_b) * bt_ml
    br_b = float(brier_score_loss(y_bt[valid_bt], np.clip(best_p_bt_disp[valid_bt], 1e-5, 1 - 1e-5)))
    ll_b = float(log_loss(y_bt[valid_bt], np.clip(best_p_bt_disp[valid_bt], 1e-5, 1 - 1e-5)))
    print(f"  LOCKED BTTS Display  : rho={rho_b:+.2f}, w_struct={ws_b:.2f} -> Brier={br_b:.5f} ({(br_b-bm_bt)*10000:+.1f}bps), LL={ll_b:.5f} ({(ll_b-lm_bt)*10000:+.1f}bps)")

    # =========================================================================
    # 2. SHOCK-AWARE 3-REGIME MAP SCORELINE SWEEP (900-VAL)
    # =========================================================================
    print("\n=== SHOCK-AWARE 3-REGIME MAP SCORELINE SWEEP (900-VAL) ===")
    mats_h = []
    dc_lh = np.zeros(900)
    dc_la = np.zeros(900)
    ws_arr = np.zeros(900)
    for k in range(3):
        fs = val_start + k * 300
        fe = fs + 300
        tr_dc = clean_df.iloc[max(0, fs - 2200) : fs]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr_dc["HomeTeam"].values, tr_dc["AwayTeam"].values,
            tr_dc["FT_HomeScore"].values, tr_dc["FT_AwayScore"].values, tr_dc["Date_Clean"],
        )
        rho_f = float(dc.rho_)
        for j, idx in enumerate(range(fs, fe)):
            ii = k * 300 + j
            r = clean_df.iloc[idx]
            lh, la = dc.predict_rates(str(r["HomeTeam"]), str(r["AwayTeam"]))
            dc_lh[ii], dc_la[ii] = lh, la
            mat0 = build_dixon_coles_matrix(lh, la, rho=rho_f, max_goals=9)
            h1, hx, h2, _, _ = extract_1x2_from_matrix(mat0)
            p1_u = m1[ii] if np.isfinite(m1[ii]) else h1
            px_u = mx[ii] if np.isfinite(mx[ii]) else hx
            p2_u = m2[ii] if np.isfinite(m2[ii]) else h2
            tvd = 0.5 * (abs(p1_u - h1) + abs(px_u - hx) + abs(p2_u - h2))
            ws_arr[ii] = min(10.0, tvd * 25.0)
            mat_h, _, _ = harmonize_scoreline_matrix(
                lh, la, target_over_25=float(best_p_ov_disp[ii]), target_btts_yes=float(best_p_bt_disp[ii]),
                max_goals=9, dixon_coles_rho=rho_f,
            )
            _, _, _, p1x_h, px2_h = extract_1x2_from_matrix(mat_h)
            mats_h.append((mat_h, p1_u, px_u, p2_u, p1x_h, px2_h))

    best_map = None
    for fav_thr in (0.42, 0.46, 0.50, 0.54):
        for gap_thr in (0.12, 0.16, 0.20):
            for ws_guard in (5.5, 6.5, 99.0):
                exact, opp, dc_contra = 0, 0, 0
                scores_seen = set()
                for ii in range(900):
                    mat_h, p1_u, px_u, p2_u, p1x_u, px2_u = mats_h[ii]
                    ph, pa = project_scoreline_shock_aware_map(
                        mat_h, p1_u, px_u, p2_u, p1x_u, px2_u,
                        float(best_p_ov_disp[ii]), float(best_p_bt_disp[ii]), float(tot_ml[ii]),
                        float(dc_lh[ii]), float(dc_la[ii]), float(ws_arr[ii]),
                        fav_thr=fav_thr, gap_thr=gap_thr, ws_guard=ws_guard,
                    )
                    scores_seen.add((ph, pa))
                    if ph == y_h[ii] and pa == y_a[ii]:
                        exact += 1
                    if (ph > pa and y_a[ii] > y_h[ii]) or (pa > ph and y_h[ii] > y_a[ii]):
                        opp += 1
                    if (p1x_u >= px2_u and pa > ph) or (px2_u > p1x_u and ph > pa):
                        dc_contra += 1
                score_obj = (exact / 900.0) - 0.5 * (opp / 900.0)
                row = (score_obj, fav_thr, gap_thr, ws_guard, exact, opp, dc_contra, len(scores_seen))
                if best_map is None or row[0] > best_map[0]:
                    best_map = row
                if fav_thr in (0.46, 0.50, 0.54) and gap_thr == 0.16:
                    print(f"  Fav={fav_thr:.2f} Gap={gap_thr:.2f} WS={ws_guard:4.1f} | Exact={exact:2d}/900 ({exact/9:.1f}%) | OppFlips={opp:3d}/900 ({opp/9:.1f}%) | DCContra={dc_contra} | Uniq={len(scores_seen)}")

    _, ft, gt, wsg, ex, op, dcc, unq = best_map
    print(f"\n  BEST MAP: FavThr={ft:.2f}, GapThr={gt:.2f}, WSGuard={wsg:.1f} -> Exact={ex}/900 ({ex/9:.1f}%), OppFlips={op}/900 ({op/9:.1f}%), DCContra={dcc}, Uniq={unq}")

    cfg = {
        "totals_display": {"rho": rho_t, "w_struct": ws_t, "val900_brier": round(br, 5), "val900_mkt_brier": round(bm_tot, 5), "delta_bps": round((br - bm_tot) * 10000, 1)},
        "btts_display": {"rho": rho_b, "w_struct": ws_b, "val900_brier": round(br_b, 5), "val900_mkt_brier": round(bm_bt, 5), "delta_bps": round((br_b - bm_bt) * 10000, 1)},
        "map_params": {"fav_thr": ft, "gap_thr": gt, "ws_guard": wsg, "val900_exact": ex, "val900_opp_flips": op, "val900_dc_contra": dcc},
    }
    (REPORTS_DIR / "val900_display_and_map_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[Step 5] Completed in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
