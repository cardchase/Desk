"""
sports/soccer/leagues/japan/j2_league/scripts/step7_v3_deep_upgrade_val900.py
========================================================================================
Japan J2 League v3 — Deep Audit of:
  1. Totals & BTTS Probability Precision (empirical J2 rho + meta-stacker on 900-Val)
  2. Shock Anticipation Verification (Winner / Tempo / BTTS Shock predictive power on 900-Val)
  3. High-SR (65-70%+) Sniper Zone (Odds [1.50..2.00], p_floor>=0.54-0.60, EV[1.03..1.12])
  4. Shock-Aware 3-Regime MAP Scoreline Calibration (low flips + high exact + real spread)
100% STRICTLY ON 900-VAL (ZERO peeking at test_slate_300.csv!).
========================================================================================
"""

from __future__ import annotations
import itertools, json, math, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

warnings.filterwarnings("ignore")
if sys.platform == "win32":
    try: sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception: pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import apply_temperature_scaler, fit_temperature_scaler, safe_float
from sports.soccer.engine.scoreline_harmonizer import (
    compute_3d_market_shocks, devig_power_odds, extract_1x2_from_matrix, harmonize_scoreline_matrix,
)
from sports.soccer.leagues.japan.j2_league.scripts.j2_data_and_features import (
    DATA_DIR, REPORTS_DIR, compute_j2_early_season_mask, load_or_build_j2_clean,
)
from sports.soccer.leagues.japan.j2_league.scripts.j2_features_v2 import build_or_load_j2_v2_features
from sports.soccer.leagues.japan.j2_league.scripts.step5_cross_market_and_map_val900 import (
    invert_poisson_over25, solve_structural_btts_from_1x2_ou25, solve_structural_totals_from_1x2_btts,
)

t0 = time.time()
clean_df = load_or_build_j2_clean(force_rebuild=False)
_, X57, X75, X99 = build_or_load_j2_v2_features(force_rebuild=False)
early_all = compute_j2_early_season_mask(clean_df, min_games=4)

n = len(clean_df)
test_start = n - 300
val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)
early_val = early_all[n - 1200 : test_start]

y_h = clean_df["FT_HomeScore"].values.astype(float)
y_a = clean_df["FT_AwayScore"].values.astype(float)
y_ov = ((y_h + y_a) >= 3).astype(int)
y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
y_val_ov, y_val_bt = y_ov[n - 1200 : test_start], y_bt[n - 1200 : test_start]
hg_val, ag_val = val_df["FT_HomeScore"].values.astype(int), val_df["FT_AwayScore"].values.astype(int)

oo_val = pd.to_numeric(val_df["OU25_Over"], errors="coerce").to_numpy(dtype=float)
ou_val = pd.to_numeric(val_df["OU25_Under"], errors="coerce").to_numpy(dtype=float)
by_val = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").to_numpy(dtype=float)
bn_val = pd.to_numeric(val_df["BTTS_No"], errors="coerce").to_numpy(dtype=float)
mkt_ov_val = np.array([devig_power_odds([oo_val[i], ou_val[i]])[0] if (math.isfinite(oo_val[i]) and math.isfinite(ou_val[i]) and oo_val[i] > 1.01 and ou_val[i] > 1.01) else np.nan for i in range(900)])
mkt_bt_val = np.array([devig_power_odds([by_val[i], bn_val[i]])[0] if (math.isfinite(by_val[i]) and math.isfinite(bn_val[i]) and by_val[i] > 1.01 and bn_val[i] > 1.01) else np.nan for i in range(900)])
mk_ov, mk_bt = np.isfinite(mkt_ov_val), np.isfinite(mkt_bt_val)

# 1. Empirical J2 rho sweep for StructDC(1X2+BTTS) and StructDC(1X2+OU2.5) on 900-Val
print("=" * 120)
print("1. EMPIRICAL J2 RHO SWEEP FOR STRUCTURAL DC (900-VAL ONLY)")
print("=" * 120)
for rho in [-0.14, -0.10, -0.06, -0.02, 0.02]:
    p_ov_s, _, _, _ = solve_structural_totals_from_1x2_btts(val_df, rho=rho)
    p_bt_s, _, _, _ = solve_structural_btts_from_1x2_ou25(val_df, rho=rho)
    t_ov = float(np.clip(fit_temperature_scaler(p_ov_s, y_val_ov), 0.70, 1.45))
    t_bt = float(np.clip(fit_temperature_scaler(p_bt_s, y_val_bt), 0.70, 1.45))
    po = apply_temperature_scaler(p_ov_s, t_ov)
    pb = apply_temperature_scaler(p_bt_s, t_bt)
    bo, bko = brier_score_loss(y_val_ov[mk_ov], po[mk_ov]), brier_score_loss(y_val_ov[mk_ov], mkt_ov_val[mk_ov])
    bb, bkb = brier_score_loss(y_val_bt[mk_bt], pb[mk_bt]), brier_score_loss(y_val_bt[mk_bt], mkt_bt_val[mk_bt])
    t40_o = 100 * y_val_ov[mk_ov][np.argsort(po[mk_ov])[::-1][:40]].mean()
    t40_u = 100 * (1 - y_val_ov[mk_ov][np.argsort(po[mk_ov])[:40]]).mean()
    t40_by = 100 * y_val_bt[mk_bt][np.argsort(pb[mk_bt])[::-1][:40]].mean()
    t40_bn = 100 * (1 - y_val_bt[mk_bt][np.argsort(pb[mk_bt])[:40]]).mean()
    print(f"  rho={rho:+.2f} | TOT: {bo:.5f} ({(bo-bko)*10000:+5.1f}b) T40 O={t40_o:4.1f}% U={t40_u:4.1f}% | BTTS: {bb:.5f} ({(bb-bkb)*10000:+5.1f}b) T40 Y={t40_by:4.1f}% N={t40_bn:4.1f}%")

# 2. High-SR (65-70%+) Sniper Zone Search on 900-Val (Odds [1.50..2.00], Higher Prob Floors)
print("\n" + "=" * 120)
print("2. HIGH-SR (65-70%+) NEAR-EVEN-MONEY / FAVORITE SNIPER ZONE SEARCH ON 900-VAL")
print("=" * 120)
npz = np.load(DATA_DIR / "j2_val900_candidates_v2.npz")
tot_cands = {k.replace("TOT__", ""): npz[k] for k in npz.files if k.startswith("TOT__")}
bt_cands = {k.replace("BT__", ""): npz[k] for k in npz.files if k.startswith("BT__")}

def search_high_sr(cands_dict, y_true, oy, on, mkt_name):
    valid = (~early_val) & np.isfinite(oy) & np.isfinite(on) & (oy > 1.01) & (on > 1.01)
    pnl_y = np.where(y_true == 1, oy - 1.0, -1.0)
    pnl_n = np.where(y_true == 0, on - 1.0, -1.0)

    # Top 1 per family by high-prob PnL + top 1 per family by Brier
    scored = []
    for k, p in cands_dict.items():
        py, pn = p, 1.0 - p
        ey = np.where(valid & (oy >= 1.50) & (oy <= 2.15) & (py >= 0.52), py * oy, -1.0)
        en = np.where(valid & (on >= 1.50) & (on <= 2.15) & (pn >= 0.52), pn * on, -1.0)
        ty = (ey >= 1.03) & (ey <= 1.14) & (ey >= en)
        tn = (en >= 1.03) & (en <= 1.14) & (en > ey)
        mp = np.where(ty, pnl_y, np.where(tn, pnl_n, 0.0))
        b = brier_score_loss(y_true[valid], np.clip(p[valid], 1e-4, 1 - 1e-4))
        scored.append((float(mp.sum()), b, k))

    pool_set, sp, sb = set(), set(), set()
    for _, _, k in sorted(scored, key=lambda x: -x[0]):
        f = k.split("_")[0]
        if f not in sp: pool_set.add(k); sp.add(f)
    for _, _, k in sorted(scored, key=lambda x: x[1]):
        f = k.split("_")[0]
        if f not in sb: pool_set.add(k); sb.add(f)
    pool = sorted(pool_set)
    fams = [m.split("_")[0] for m in pool]
    P_mat = np.array([cands_dict[m] for m in pool])

    # Near-even-money / slight-favorite sniper grid
    rules = [
        (0.54, 1.03, 1.12, 2.00),
        (0.54, 1.04, 1.12, 2.05),
        (0.55, 1.03, 1.12, 2.00),
        (0.56, 1.03, 1.12, 1.95),
        (0.56, 1.04, 1.14, 2.00),
        (0.52, 1.04, 1.12, 2.10),
        (0.52, 1.05, 1.12, 2.15),
    ]
    res = []
    for p_fl, min_ev, max_ev, max_odd in rules:
        vy_m = np.zeros((len(pool), 900), dtype=np.int8)
        vn_m = np.zeros((len(pool), 900), dtype=np.int8)
        for mi in range(len(pool)):
            py = P_mat[mi]; pn = 1.0 - py
            ey = np.where(valid & (oy >= 1.50) & (oy <= max_odd) & (py >= p_fl), py * oy, -1.0)
            en = np.where(valid & (on >= 1.50) & (on <= max_odd) & (pn >= p_fl), pn * on, -1.0)
            vy_m[mi] = ((ey >= min_ev) & (ey <= max_ev) & (ey >= en)).astype(np.int8)
            vn_m[mi] = ((en >= min_ev) & (en <= max_ev) & (en > ey)).astype(np.int8)
        for idxs in itertools.combinations(range(len(pool)), 4):
            if len(set(fams[j] for j in idxs)) < 4:
                continue
            vy = vy_m[list(idxs)].sum(axis=0); vn = vn_m[list(idxs)].sum(axis=0)
            for tier, thr in [("Opt A (4/4)", 4), ("Opt B (3+/4)", 3)]:
                ty = (vy >= thr) & (vy > vn); tn = (vn >= thr) & (vn > vy)
                bets = int(ty.sum() + tn.sum())
                if bets < 18: continue
                mp = np.where(ty, pnl_y, np.where(tn, pnl_n, 0.0))
                f1, f2, f3 = float(mp[:300].sum()), float(mp[300:600].sum()), float(mp[600:].sum())
                if not (f1 > 0 and f2 > 0 and f3 > 0): continue
                wins = int((ty & (y_true == 1)).sum() + (tn & (y_true == 0)).sum())
                sr = 100.0 * wins / bets
                if sr < 65.0: continue
                net = f1 + f2 + f3
                roi = 100.0 * net / bets
                cum = np.cumsum(mp[ty | tn])
                dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
                res.append((net / max(1.0, dd), sr, roi, net, bets, dd, tier, p_fl, min_ev, max_ev, max_odd, [round(f1, 2), round(f2, 2), round(f3, 2)], [pool[j] for j in idxs]))
    res.sort(reverse=True)
    print(f"\n  TOP {mkt_name} >=65% SR, 3/3-FOLD-POSITIVE CONFIGS (Odds <= 2.15, 900-Val):")
    shown, seen = 0, set()
    for r in res:
        sig = (r[6], r[7], r[8], r[10])
        if sig in seen: continue
        seen.add(sig)
        print(f"    {r[6]:12s} p>={r[7]:.2f} EV[{r[8]:.2f},{r[9]:.2f}] Odd<={r[10]:.2f} | {r[4]:3d}b {r[1]:5.1f}% SR | {r[3]:+6.2f}u ({r[2]:+6.2f}% ROI) DD {r[5]:4.2f}u Calmar {r[0]:5.2f} | {r[11]}")
        print(f"      Models: {r[12]}")
        shown += 1
        if shown >= 8: break

search_high_sr(tot_cands, y_val_ov, oo_val, ou_val, "TOTALS")
search_high_sr(bt_cands, y_val_bt, by_val, bn_val, "BTTS")

# 3. Shock Anticipation Audit on 900-Val
print("\n" + "=" * 120)
print("3. SHOCK ANTICIPATION DIAGNOSTIC ON 900-VAL")
print("=" * 120)
dc_1x_v = X99[n - 1200 : test_start, 75 + 6] + X99[n - 1200 : test_start, 75 + 7]
dc_x2_v = X99[n - 1200 : test_start, 75 + 7] + X99[n - 1200 : test_start, 75 + 8]
dc_ov_v = X99[n - 1200 : test_start, 75 + 4]
p_bt_s0, _, _, _ = solve_structural_btts_from_1x2_ou25(val_df, rho=-0.06)
shocks = compute_3d_market_shocks(val_df, dc_1x_v, dc_x2_v, dc_ov_v, p_bt_s0)
alerts = pd.Series([s["shock_alert"] for s in shocks])
for al, idxs in alerts.groupby(alerts).groups.items():
    ii = np.array(list(idxs))
    o25 = y_val_ov[ii].mean() * 100
    bt = y_val_bt[ii].mean() * 100
    dr = (hg_val[ii] == ag_val[ii]).mean() * 100
    bl = (np.abs(hg_val[ii] - ag_val[ii]) >= 2).mean() * 100
    print(f"  {al:<22} | N={len(ii):3d} | O2.5={o25:5.1f}% | BTTS={bt:5.1f}% | Draw={dr:5.1f}% | Margin>=2={bl:5.1f}%")

# 4. Shock-Aware 3-Regime MAP Audit on 900-Val (Actual vs Predicted Scoreline Distribution)
print("\n" + "=" * 120)
print("4. SHOCK-AWARE 3-REGIME MAP: ACTUAL vs PREDICTED SCORELINE VARIABILITY & FLIPS (900-VAL)")
print("=" * 120)
p_ov_s0, _, _, _ = solve_structural_totals_from_1x2_btts(val_df, rho=-0.06)
t_ov0 = float(np.clip(fit_temperature_scaler(p_ov_s0, y_val_ov), 0.70, 1.45))
p_ov_disp = apply_temperature_scaler(p_ov_s0, t_ov0)
t_bt0 = float(np.clip(fit_temperature_scaler(p_bt_s0, y_val_bt), 0.70, 1.45))
p_bt_disp = apply_temperature_scaler(p_bt_s0, t_bt0)
w_shocks = np.array([float(s["winner_shock"]) if s["winner_shock"] is not None else 0.0 for s in shocks])

for fav_thr, gap_thr, ws_guard in [(0.48, 0.16, 99.0), (0.48, 0.16, 5.5), (0.50, 0.16, 99.0), (0.50, 0.16, 5.5), (0.52, 0.16, 99.0), (0.52, 0.16, 6.0)]:
    flips = exact = dir_h = contr = 0
    dist = {}
    for i in range(900):
        r = val_df.iloc[i]
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        p_ov_cons = 0.5 * (float(p_ov_disp[i]) + (float(mkt_ov_val[i]) if math.isfinite(mkt_ov_val[i]) else float(p_ov_disp[i])))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            tot_mu = float(np.clip(invert_poisson_over25(p_ov_cons), 1.50, 4.60))
            sh = float(np.clip(p1 + 0.5 * px, 0.22, 0.78))
            xg_h, xg_a = tot_mu * sh, tot_mu * (1.0 - sh)
        else:
            p1, px, p2 = 0.41, 0.27, 0.32; xg_h, xg_a = 1.33, 1.15
        mat_h, _, _ = harmonize_scoreline_matrix(xg_h, xg_a, target_over_25=float(p_ov_disp[i]), target_btts_yes=float(p_bt_disp[i]), max_goals=9, dixon_coles_rho=-0.06)
        _, _, _, p1x_m, px2_m = extract_1x2_from_matrix(mat_h)
        xi, yi = np.indices(mat_h.shape)
        eff_fav = fav_thr + (0.06 if w_shocks[i] >= ws_guard else 0.0)
        if p1 >= p2 and p1 >= eff_fav and (p1 - p2) >= gap_thr:
            win_mask = (xi > yi); is_draw = False
        elif p2 > p1 and p2 >= eff_fav and (p2 - p1) >= gap_thr:
            win_mask = (yi > xi); is_draw = False
        else:
            win_mask = (xi == yi); is_draw = True
        dir_mask = (xi >= yi) if (p1x_m >= px2_m) else (yi >= xi)
        want_ov = (p_ov_disp[i] >= 0.50)
        tot_mask = ((xi + yi) >= 3) if want_ov else ((xi + yi) <= 2)
        want_bt = True if (is_draw and want_ov) else (p_bt_disp[i] >= 0.50)
        bt_mask = ((xi >= 1) & (yi >= 1)) if want_bt else ((xi == 0) | (yi == 0))
        extra = np.ones_like(mat_h, dtype=bool)
        if want_ov and p_ov_cons >= 0.66: extra &= ((xi + yi) >= 5)
        elif want_ov and p_ov_cons >= 0.58: extra &= ((xi + yi) >= 4)
        if (not is_draw) and max(p1, p2) >= 0.50 and abs(xg_h - xg_a) >= 0.65: extra &= (np.abs(xi - yi) >= 2)
        bh, ba = 1, 1
        for msk in [win_mask & dir_mask & tot_mask & bt_mask & extra, win_mask & dir_mask & tot_mask & bt_mask, win_mask & dir_mask & tot_mask, win_mask & dir_mask, dir_mask]:
            if np.any(msk):
                bh, ba = np.unravel_index(int(np.argmax(np.where(msk, mat_h, -1.0))), mat_h.shape); break
        sc = f"{bh}-{ba}"; dist[sc] = dist.get(sc, 0) + 1
        if (p1x_m > px2_m and bh < ba) or (px2_m > p1x_m and ba < bh): contr += 1
        if (bh > ba and hg_val[i] < ag_val[i]) or (bh < ba and hg_val[i] > ag_val[i]): flips += 1
        if bh == hg_val[i] and ba == ag_val[i]: exact += 1
        if np.sign(bh - ba) == np.sign(hg_val[i] - ag_val[i]): dir_h += 1
    top5 = sorted(dist.items(), key=lambda x: -x[1])[:5]
    print(f"  Fav={fav_thr:.2f} Gap={gap_thr:.2f} WSGuard={ws_guard:4.1f} | Flips={flips:2d}/900 ({flips/9:4.1f}%) | Dir={dir_h:3d} ({dir_h/9:4.1f}%) | Exact={exact:2d} ({exact/9:4.1f}%) | Uniq={len(dist):2d} | Top5={top5}")

print(f"\n✅ v3 deep audit completed in {time.time()-t0:.1f}s")
