"""
Strict 900-Val diagnostic:
  1. Sweep Draw/Parity threshold for 3-Regime Hierarchical MAP MLS to minimize
     Opposite-Winner Flips while keeping rich scoreline variety, realistic Draw %,
     and high Exact Score + 1X2 + Totals accuracy.
  2. Audit what pre-match signals actually predict Opposite-Winner flips on 900-Val.
"""
from __future__ import annotations
import collections, math, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq, minimize

warnings.filterwarnings("ignore")
WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import apply_temperature_scaler, fit_temperature_scaler, safe_float
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix, compute_3d_market_shocks, devig_power_odds,
    extract_1x2_from_matrix, harmonize_scoreline_matrix,
)
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import (
    build_j1_feature_matrices, load_or_build_j1_clean,
)
from sports.soccer.leagues.japan.j1_league.scripts.run_j1_league_champion import (
    BT_MODELS, TOT_MODELS, fit_dc_anchor_fold, fit_predict_btts_display_fold,
    fit_predict_totals_fold, invert_poisson_over25,
)

clean_df = load_or_build_j1_clean(force_rebuild=False)
_, X57, X75 = build_j1_feature_matrices(clean_df)
n = len(clean_df)
val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)

y_h = clean_df["FT_HomeScore"].values.astype(float)
y_a = clean_df["FT_AwayScore"].values.astype(float)
y_ov = ((y_h + y_a) >= 3).astype(int)
y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
y_val_ov, y_val_bt = y_ov[n - 1200 : n - 300], y_bt[n - 1200 : n - 300]

val_tot_raw = {m: [] for m in TOT_MODELS}
val_bt_raw = {m: [] for m in BT_MODELS}
dc_1x_l, dc_x2_l, dc_ov_l = [], [], []
rho_f = -0.06
for fs, fe in val_folds:
    _, _, d1x, dx2, dov, rho_f = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
    vt, _, _ = fit_predict_totals_fold(clean_df, X57, X75, fs, fe, y_h, y_a, y_ov, rho=rho_f)
    vb = fit_predict_btts_display_fold(clean_df, X57, X75, fs, fe, y_h, y_a, y_bt, rho=rho_f)
    for m in TOT_MODELS: val_tot_raw[m].append(vt[m])
    for m in BT_MODELS: val_bt_raw[m].append(vb[m])
    dc_1x_l.append(d1x); dc_x2_l.append(dx2); dc_ov_l.append(dov)

p_ov_val = np.mean([apply_temperature_scaler(np.concatenate(val_tot_raw[m]), float(np.clip(fit_temperature_scaler(np.concatenate(val_tot_raw[m]), y_val_ov), 0.70, 1.45))) for m in TOT_MODELS], axis=0)
p_bt_val = np.mean([apply_temperature_scaler(np.concatenate(val_bt_raw[m]), float(np.clip(fit_temperature_scaler(np.concatenate(val_bt_raw[m]), y_val_bt), 0.70, 1.45))) for m in BT_MODELS], axis=0)
shocks_val = compute_3d_market_shocks(val_df, np.concatenate(dc_1x_l), np.concatenate(dc_x2_l), np.concatenate(dc_ov_l), p_bt_val)

# Precompute matrices once on 900-Val
mats = []
for i in range(len(val_df)):
    r = val_df.iloc[i]
    o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
    oo, ou = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
    p_ov_mkt = float(devig_power_odds([oo, ou])[0]) if (math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01) else float(p_ov_val[i])
    p_ov_cons = 0.5 * (float(p_ov_val[i]) + p_ov_mkt)
    p1_m, px_m, p2_m = devig_power_odds([o1, ox, o2]) if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)) else (0.43, 0.25, 0.32)
    tot_mu = float(np.clip(invert_poisson_over25(p_ov_cons), 1.50, 4.60))
    def _loss(x):
        lh = float(np.clip(x[0], 0.20, tot_mu - 0.20)); la = tot_mu - lh
        mc = build_dixon_coles_matrix(lh, la, rho=rho_f, max_goals=9)
        ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
        return (ph - p1_m)**2 + (pa - p2_m)**2 + 0.5*(pd_ - px_m)**2
    opt = minimize(_loss, [tot_mu * (p1_m + 0.5 * px_m)], method="Nelder-Mead", options={"maxiter": 60})
    xgh = float(np.clip(opt.x[0], 0.20, tot_mu - 0.20)); xga = tot_mu - xgh
    mh, _, _ = harmonize_scoreline_matrix(xgh, xga, target_over_25=float(p_ov_val[i]), target_btts_yes=float(p_bt_val[i]), max_goals=9, dixon_coles_rho=rho_f)
    _, _, _, p1x_m, px2_m = extract_1x2_from_matrix(mh)
    mats.append((mh, p1_m, px_m, p2_m, p1x_m, px2_m, float(p_ov_val[i]), float(p_bt_val[i]), p_ov_cons, xgh, xga, int(r["FT_HomeScore"]), int(r["FT_AwayScore"])))

print("=== SWEEP FAV_THR & MARGIN_THR ON 900-VAL (Goal: Minimize Opposite-Winner Flips, Keep Variety & Accuracy) ===")
print(f"{'FavThr':>6} {'GapThr':>6} | {'Flips':>11} | {'Draw%':>6} | {'1X2%':>6} | {'Exact%':>6} | {'Uniq':>4} | {'O2.5%':>6} | {'4+G%':>6}")
for fav_thr, gap_thr in [(0.41, 0.08), (0.44, 0.14), (0.47, 0.18), (0.50, 0.22), (0.53, 0.26), (0.56, 0.30)]:
    flips = draws = dir_ok = exact = ov_cnt = g4_cnt = 0
    uniq = set()
    for mh, p1, px, p2, p1x, px2, pov, pbt, povc, xgh, xga, hg, ag in mats:
        xi, yi = np.indices(mh.shape)
        if p1 >= p2 and p1 >= fav_thr and (p1 - p2) >= gap_thr:
            wm = (xi > yi); is_d = False
        elif p2 > p1 and p2 >= fav_thr and (p2 - p1) >= gap_thr:
            wm = (yi > xi); is_d = False
        else:
            wm = (xi == yi); is_d = True
        dm = (xi >= yi) if (p1x >= px2) else (yi >= xi)
        wo = (pov >= 0.50); tm = ((xi + yi) >= 3) if wo else ((xi + yi) <= 2)
        wb = True if (is_d and wo) else (pbt >= 0.50)
        bm = ((xi >= 1) & (yi >= 1)) if wb else ((xi == 0) | (yi == 0))
        em = np.ones_like(mh, dtype=bool)
        if wo and povc >= 0.66: em &= ((xi + yi) >= 5)
        elif wo and povc >= 0.58: em &= ((xi + yi) >= 4)
        if (not is_d) and max(p1, p2) >= 0.52 and abs(xgh - xga) >= 0.70: em &= (np.abs(xi - yi) >= 2)
        for msk in [wm & dm & tm & bm & em, wm & dm & tm & bm, wm & dm & tm, wm & dm, dm]:
            if np.any(msk):
                bh, ba = np.unravel_index(int(np.argmax(np.where(msk, mh, -1.0))), mh.shape)
                bh, ba = int(bh), int(ba); break
        uniq.add(f"{bh}-{ba}")
        if bh == ba: draws += 1
        if (bh > ba and hg < ag) or (bh < ba and hg > ag): flips += 1
        if np.sign(bh - ba) == np.sign(hg - ag): dir_ok += 1
        if bh == hg and ba == ag: exact += 1
        if bh + ba >= 3: ov_cnt += 1
        if bh + ba >= 4: g4_cnt += 1
    print(f"{fav_thr:6.2f} {gap_thr:6.2f} | {flips:3d}/900 ({flips/9:4.1f}%) | {draws/9:5.1f}% | {dir_ok/9:5.1f}% | {exact/9:5.1f}% | {len(uniq):4d} | {ov_cnt/9:5.1f}% | {g4_cnt/9:5.1f}%")

# Check how Winner Shock correlates with Opposite-Winner Flips on 900-Val!
print("\n=== WINNER SHOCK vs OPPOSITE-WINNER FLIP RATE ON 900-VAL (at fav_thr=0.50, gap_thr=0.22) ===")
ws_vals = np.array([safe_float(s["winner_shock"]) for s in shocks_val])
flip_flags = []
for mh, p1, px, p2, p1x, px2, pov, pbt, povc, xgh, xga, hg, ag in mats:
    if p1 >= p2 and p1 >= 0.50 and (p1 - p2) >= 0.22:
        flip_flags.append(1 if hg < ag else 0)
    elif p2 > p1 and p2 >= 0.50 and (p2 - p1) >= 0.22:
        flip_flags.append(1 if hg > ag else 0)
    else:
        flip_flags.append(-1) # draw predicted
ff = np.array(flip_flags)
for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 10.1)]:
    m = (ff >= 0) & np.isfinite(ws_vals) & (ws_vals >= lo) & (ws_vals < hi)
    if m.sum() > 0:
        print(f"  WinnerShock [{lo:3.1f}, {hi:4.1f}): n={m.sum():3d} non-draw preds | Flip Rate = {100*ff[m].mean():.1f}%")
