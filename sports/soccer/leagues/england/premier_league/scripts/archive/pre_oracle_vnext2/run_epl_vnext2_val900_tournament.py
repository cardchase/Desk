"""
sports/soccer/leagues/england/premier_league/scripts/run_epl_vnext2_val900_tournament.py
========================================================================================
English Premier League (vNext.2) — Strict 900-Val Tournament Testing:
  1. Orthogonal FDUK Shot-Physics (X121/X145) + Fast Recency (hl=0.75y, 1.2y, 2.0y, 3.5y)
  2. Top-20 Over 2.5 / Under 2.5 / BTTS Tail Discrimination vs. Closing Market
  3. Unified Brain (Zero Split-Brain: Strict Tempo-Alignment + Display-Alignment Gates)
  4. 900-Val Shock Alert Empirical Audit & FavThr/GapThr Draw-Precision Calibration
========================================================================================
ZERO TEST-300 CONTACT: indices [n-300:n] are NEVER accessed.
========================================================================================
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import safe_float
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    compute_3d_market_shocks,
    devig_power_odds,
    extract_1x2_from_matrix,
    harmonize_scoreline_matrix,
)
from sports.soccer.leagues.england.premier_league.scripts.epl_vnext_data_and_features import (
    VNEXT_DATA_DIR,
    compute_time_weights,
    lambdas_to_probs,
)
from sports.soccer.leagues.england.premier_league.scripts.epl_vnext2_shot_physics import (
    build_or_load_epl_vnext2_features,
)
from sports.soccer.leagues.england.premier_league.scripts.run_epl_vnext_val900_tournament import (
    solve_struct_dc_btts_from_1x2_ou25,
    solve_struct_dc_totals_from_1x2_btts,
)

EPL_BASE_OV25 = 0.545


def eval_tempo_aligned_panel(
    preds_list: List[np.ndarray],
    disp_ov: np.ndarray,
    tempo_shock: np.ndarray,
    y_arr: np.ndarray,
    o_yes: np.ndarray,
    o_no: np.ndarray,
    min_votes: int,
    min_ev: float,
    max_ev: float,
    max_odds: float,
    min_prob: float,
    require_tempo_align: bool = True,
    require_disp_align: bool = True,
) -> Dict:
    n = len(y_arr)
    pnls = []
    fold_pnls = [0.0, 0.0, 0.0]
    wins = 0
    for i in range(n):
        oy, on = float(o_yes[i]), float(o_no[i])
        if not (math.isfinite(oy) and math.isfinite(on) and oy > 1.01 and on > 1.01):
            continue
        ps = [float(pr[i]) for pr in preds_list]
        p_mean = float(np.mean(ps))
        vy = vn = 0
        for p in ps:
            ey, en = p * oy, (1.0 - p) * on
            if ey >= en:
                if 1.50 <= oy <= max_odds and p >= min_prob and min_ev <= ey <= max_ev:
                    vy += 1
            else:
                if 1.50 <= on <= max_odds and (1.0 - p) >= min_prob and min_ev <= en <= max_ev:
                    vn += 1
        side = -1
        if vy >= min_votes and vy > vn:
            ev_m = p_mean * oy
            if 1.50 <= oy <= max_odds and p_mean >= min_prob and min_ev <= ev_m <= max_ev:
                if require_tempo_align and tempo_shock[i] < 0.0:
                    continue
                if require_disp_align and disp_ov[i] < 0.50:
                    continue
                side, odds = 1, oy
        elif vn >= min_votes and vn > vy:
            ev_m = (1.0 - p_mean) * on
            if 1.50 <= on <= max_odds and (1.0 - p_mean) >= min_prob and min_ev <= ev_m <= max_ev:
                if require_tempo_align and tempo_shock[i] > 0.0:
                    continue
                if require_disp_align and (1.0 - disp_ov[i]) < 0.50:
                    continue
                side, odds = 0, on
        if side < 0:
            continue
        won = (y_arr[i] == side)
        pnl = (odds - 1.0) if won else -1.0
        pnls.append(pnl)
        if won:
            wins += 1
        fold_pnls[min(2, i // 300)] += pnl

    nb = len(pnls)
    if nb == 0:
        return {"bets": 0, "wins": 0, "sr": 0.0, "pnl": 0.0, "roi": 0.0, "dd": 0.0, "folds": [0.0, 0.0, 0.0], "pos_folds": 0}
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(peak - cum))
    net = float(cum[-1])
    return {
        "bets": nb, "wins": wins, "sr": round(wins / nb * 100.0, 1),
        "pnl": round(net, 2), "roi": round(net / nb * 100.0, 2), "dd": round(dd, 2),
        "folds": [round(x, 2) for x in fold_pnls], "pos_folds": sum(1 for x in fold_pnls if x > 0),
    }


def main():
    t0 = time.time()
    clean_df, X47, X57, X85, X109, X121, X145 = build_or_load_epl_vnext2_features(force_rebuild=False)
    n = len(clean_df)
    val_start, val_end = n - 1200, n - 300

    y_h = clean_df["FT_HomeScore"].values.astype(int)
    y_a = clean_df["FT_AwayScore"].values.astype(int)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)

    val_df = clean_df.iloc[val_start:val_end].reset_index(drop=True)
    y_ov_v = y_ov[val_start:val_end]
    y_bt_v = y_bt[val_start:val_end]
    y_h_v = y_h[val_start:val_end]
    y_a_v = y_a[val_start:val_end]
    o_ov_v = pd.to_numeric(val_df["OU25_Over"], errors="coerce").values
    o_un_v = pd.to_numeric(val_df["OU25_Under"], errors="coerce").values
    o_by_v = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").values
    o_bn_v = pd.to_numeric(val_df["BTTS_No"], errors="coerce").values

    p1_v = np.full(900, np.nan)
    px_v = np.full(900, np.nan)
    p2_v = np.full(900, np.nan)
    p_mkt_ov = np.full(900, np.nan)
    p_mkt_bt = np.full(900, np.nan)

    for i, r in val_df.iterrows():
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1_v[i], px_v[i], p2_v[i] = devig_power_odds([o1, ox, o2])
        if math.isfinite(o_ov_v[i]) and math.isfinite(o_un_v[i]) and o_ov_v[i] > 1.01 and o_un_v[i] > 1.01:
            p_mkt_ov[i] = devig_power_odds([o_ov_v[i], o_un_v[i]])[0]
        if math.isfinite(o_by_v[i]) and math.isfinite(o_bn_v[i]) and o_by_v[i] > 1.01 and o_bn_v[i] > 1.01:
            p_mkt_bt[i] = devig_power_odds([o_by_v[i], o_bn_v[i]])[0]

    m_ov = np.isfinite(p_mkt_ov)
    m_bt = np.isfinite(p_mkt_bt)
    mkt_ov_br = brier_score_loss(y_ov_v[m_ov], p_mkt_ov[m_ov])
    mkt_ov_ll = log_loss(y_ov_v[m_ov], p_mkt_ov[m_ov])
    mkt_bt_br = brier_score_loss(y_bt_v[m_bt], p_mkt_bt[m_bt])
    mkt_bt_ll = log_loss(y_bt_v[m_bt], p_mkt_bt[m_bt])

    # Market Top-30 tail hit rates on 900-Val
    mkt_top30_ov = y_ov_v[m_ov][np.argsort(-p_mkt_ov[m_ov])[:30]].mean() * 100
    mkt_top30_un = (1 - y_ov_v[m_ov][np.argsort(p_mkt_ov[m_ov])[:30]]).mean() * 100
    mkt_top30_bt = y_bt_v[m_bt][np.argsort(-p_mkt_bt[m_bt])[:30]].mean() * 100

    print("=" * 100)
    print("EPL vNEXT.2 — STRICT 900-VAL SHOT-PHYSICS + TWO-SPEED RECENCY + UNIFIED BRAIN AUDIT")
    print(f"  Market OU2.5 (n={m_ov.sum()}): Brier={mkt_ov_br:.5f} LL={mkt_ov_ll:.5f} | Top30 O2.5={mkt_top30_ov:.1f}% U2.5={mkt_top30_un:.1f}%")
    print(f"  Market BTTS  (n={m_bt.sum()}): Brier={mkt_bt_br:.5f} LL={mkt_bt_ll:.5f} | Top30 BTTS={mkt_top30_bt:.1f}%")
    print("=" * 100)

    # StructDC anchor on 900-Val
    sdc_ov = np.array([solve_struct_dc_totals_from_1x2_btts(p1_v[i], px_v[i], p2_v[i], p_mkt_bt[i], rho=0.04) for i in range(900)])
    sdc_bt = np.array([solve_struct_dc_btts_from_1x2_ou25(p1_v[i], px_v[i], p2_v[i], p_mkt_ov[i], rho=-0.14) for i in range(900)])

    X_MAP = {"X85": X85, "X109": X109, "X121": X121, "X145": X145}
    tot_specs = [
        # Baseline vNext champions
        ("LGBPois-X109-hl3.5", "lgbp", "X109", 3.5),
        ("LGBPois-X85-hl3.5", "lgbp", "X85", 3.5),
        ("CatBin-X109-hl3.5", "catb", "X109", 3.5),
        ("XGBPois-X85-hl3.5", "xgbp", "X85", 3.5),
        # NEW Shot-Physics + Fast/Medium/Slow Recency
        ("LGBPois-X121-hl0.75", "lgbp", "X121", 0.75),
        ("LGBPois-X121-hl1.2", "lgbp", "X121", 1.2),
        ("LGBPois-X121-hl2.0", "lgbp", "X121", 2.0),
        ("LGBPois-X121-hl3.5", "lgbp", "X121", 3.5),
        ("LGBPois-X145-hl1.2", "lgbp", "X145", 1.2),
        ("LGBPois-X145-hl2.0", "lgbp", "X145", 2.0),
        ("LGBPois-X145-hl3.5", "lgbp", "X145", 3.5),
        ("XGBPois-X121-hl1.2", "xgbp", "X121", 1.2),
        ("XGBPois-X121-hl3.5", "xgbp", "X121", 3.5),
        ("XGBPois-X145-hl2.0", "xgbp", "X145", 2.0),
        ("XGBPois-X145-hl3.5", "xgbp", "X145", 3.5),
        ("CatBin-X121-hl1.2", "catb", "X121", 1.2),
        ("CatBin-X145-hl2.0", "catb", "X145", 2.0),
        ("CatBin-X145-hl3.5", "catb", "X145", 3.5),
    ]

    bt_specs = [
        ("XGBFact-X109-hl3.5", "xgbf", "X109", 3.5),
        ("XGBFact-X121-hl1.2", "xgbf", "X121", 1.2),
        ("XGBFact-X121-hl2.0", "xgbf", "X121", 2.0),
        ("XGBFact-X121-hl3.5", "xgbf", "X121", 3.5),
        ("XGBFact-X145-hl2.0", "xgbf", "X145", 2.0),
        ("XGBFact-X145-hl3.5", "xgbf", "X145", 3.5),
        ("LGBFact-X121-hl1.2", "lgbf", "X121", 1.2),
        ("LGBFact-X121-hl2.0", "lgbf", "X121", 2.0),
        ("LGBFact-X121-hl3.5", "lgbf", "X121", 3.5),
        ("LGBFact-X145-hl2.0", "lgbf", "X145", 2.0),
        ("LGBFact-X145-hl3.5", "lgbf", "X145", 3.5),
        ("CatBin-X121-hl2.0", "catb", "X121", 2.0),
        ("CatBin-X145-hl3.5", "catb", "X145", 3.5),
    ]

    tot_models = {k: np.zeros(900) for k, _, _, _ in tot_specs}
    bt_models = {k: np.zeros(900) for k, _, _, _ in bt_specs}
    dc_1x_v = np.zeros(900)
    dc_x2_v = np.zeros(900)
    dc_ov_v = np.zeros(900)
    dc_lh_v = np.zeros(900)
    dc_la_v = np.zeros(900)

    folds = [(val_start, val_start + 300), (val_start + 300, val_start + 600), (val_start + 600, val_end)]
    for fi, (fs, fe) in enumerate(folds):
        ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
        w_map = {hl: compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=hl) for hl in (0.75, 1.2, 2.0, 3.5)}
        s0, s1 = fi * 300, (fi + 1) * 300

        for name, fam, xk, hl in tot_specs:
            X, w = X_MAP[xk], w_map[hl]
            if fam == "lgbp":
                mh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X[:fs], y_h[:fs], sample_weight=w)
                ma = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X[:fs], y_a[:fs], sample_weight=w)
                tot_models[name][s0:s1] = lambdas_to_probs(mh.predict(X[fs:fe]), ma.predict(X[fs:fe]), rho=-0.08)["p_over25"]
            elif fam == "xgbp":
                mh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X[:fs], y_h[:fs], sample_weight=w)
                ma = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X[:fs], y_a[:fs], sample_weight=w)
                tot_models[name][s0:s1] = lambdas_to_probs(mh.predict(X[fs:fe]), ma.predict(X[fs:fe]), rho=-0.08)["p_over25"]
            elif fam == "catb":
                m = CatBoostClassifier(iterations=240, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X[:fs], y_ov[:fs], sample_weight=w)
                tot_models[name][s0:s1] = m.predict_proba(X[fs:fe])[:, 1]

        for name, fam, xk, hl in bt_specs:
            X, w = X_MAP[xk], w_map[hl]
            if fam == "xgbf":
                mh = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X[:fs], y_h1[:fs], sample_weight=w)
                ma = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X[:fs], y_a1[:fs], sample_weight=w)
                bt_models[name][s0:s1] = mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1]
            elif fam == "lgbf":
                mh = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4, verbose=-1).fit(X[:fs], y_h1[:fs], sample_weight=w)
                ma = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4, verbose=-1).fit(X[:fs], y_a1[:fs], sample_weight=w)
                bt_models[name][s0:s1] = mh.predict_proba(X[fs:fe])[:, 1] * ma.predict_proba(X[fs:fe])[:, 1]
            elif fam == "catb":
                m = CatBoostClassifier(iterations=240, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X[:fs], y_bt[:fs], sample_weight=w)
                bt_models[name][s0:s1] = m.predict_proba(X[fs:fe])[:, 1]

        # DC anchor for 900-Val Shock Alert audit
        sub_dc = clean_df.iloc[:fs]
        dc = TimeDecayedDixonColesMLE(xi=0.0018).fit(sub_dc["HomeTeam"].values, sub_dc["AwayTeam"].values, sub_dc["FT_HomeScore"].values, sub_dc["FT_AwayScore"].values, sub_dc["Date_Clean"])
        for j, (_, r) in enumerate(clean_df.iloc[fs:fe].iterrows()):
            lh, la = dc.predict_rates(str(r["HomeTeam"]), str(r["AwayTeam"]))
            mat = build_dixon_coles_matrix(lh, la, rho=dc.rho_, max_goals=9)
            _, _, _, v1x, vx2 = extract_1x2_from_matrix(mat)
            xi_g, yi_g = np.indices(mat.shape)
            dc_lh_v[s0 + j], dc_la_v[s0 + j] = lh, la
            dc_1x_v[s0 + j], dc_x2_v[s0 + j] = v1x, vx2
            dc_ov_v[s0 + j] = float(np.sum(mat[(xi_g + yi_g) >= 3]))
        print(f"  Fold {fi+1}/3 complete ({time.time()-t0:.1f}s)")

    print("\n[1] TOTALS SHOT-PHYSICS MODELS ON 900-VAL (Brier + Top-30 O2.5 / U2.5 Tails)")
    tot_rank = []
    for name, pr in tot_models.items():
        br = brier_score_loss(y_ov_v[m_ov], pr[m_ov])
        ll = log_loss(y_ov_v[m_ov], np.clip(pr[m_ov], 1e-4, 1 - 1e-4))
        t30_o = y_ov_v[m_ov][np.argsort(-pr[m_ov])[:30]].mean() * 100
        t30_u = (1 - y_ov_v[m_ov][np.argsort(pr[m_ov])[:30]]).mean() * 100
        tot_rank.append((br, name, (br - mkt_ov_br) * 10000, ll, float(np.std(pr)), t30_o, t30_u))
    tot_rank.sort(key=lambda x: x[0])
    for br, name, bps, ll, std, t30_o, t30_u in tot_rank[:12]:
        print(f"  {name:<22s} | Brier={br:.5f} ({bps:+6.1f} bps) | LL={ll:.5f} | std={std:.4f} | Top30 O2.5={t30_o:5.1f}% U2.5={t30_u:5.1f}%")

    print("\n[2] BTTS SHOT-PHYSICS MODELS ON 900-VAL (Brier + Top-30 BTTS Tail)")
    bt_rank = []
    for name, pr in bt_models.items():
        br = brier_score_loss(y_bt_v[m_bt], pr[m_bt])
        ll = log_loss(y_bt_v[m_bt], np.clip(pr[m_bt], 1e-4, 1 - 1e-4))
        t30_b = y_bt_v[m_bt][np.argsort(-pr[m_bt])[:30]].mean() * 100
        bt_rank.append((br, name, (br - mkt_bt_br) * 10000, ll, float(np.std(pr)), t30_b))
    bt_rank.sort(key=lambda x: x[0])
    for br, name, bps, ll, std, t30_b in bt_rank[:10]:
        print(f"  {name:<22s} | Brier={br:.5f} ({bps:+6.1f} bps) | LL={ll:.5f} | std={std:.4f} | Top30 BTTS={t30_b:5.1f}%")

    # Display Blends with Top-4 Shot-Physics ML
    top4_tot = [x[1] for x in tot_rank if x[4] >= 0.035][:4]
    top4_bt = [x[1] for x in bt_rank if x[4] >= 0.035][:4]
    ml_tot_avg = np.mean([tot_models[k] for k in top4_tot], axis=0)
    ml_bt_avg = np.mean([bt_models[k] for k in top4_bt], axis=0)

    print(f"\n[3] SHOT-PHYSICS DISPLAY BLENDS ON 900-VAL")
    print(f"  Top-4 Totals ML: {top4_tot}")
    best_w_tot, best_disp_br = 0.70, 999.0
    for w_s in [0.85, 0.70, 0.60, 0.50, 0.40]:
        bl = w_s * sdc_ov + (1.0 - w_s) * ml_tot_avg
        br = brier_score_loss(y_ov_v[m_ov], bl[m_ov])
        ll = log_loss(y_ov_v[m_ov], np.clip(bl[m_ov], 1e-4, 1 - 1e-4))
        t30_o = y_ov_v[m_ov][np.argsort(-bl[m_ov])[:30]].mean() * 100
        t30_u = (1 - y_ov_v[m_ov][np.argsort(bl[m_ov])[:30]]).mean() * 100
        print(f"    Totals w_SDC={w_s:.2f}: Brier={br:.5f} ({(br-mkt_ov_br)*10000:+5.1f} bps) | LL={ll:.5f} ({(ll-mkt_ov_ll)*10000:+5.1f} bps) | Top30 O2.5={t30_o:5.1f}% U2.5={t30_u:5.1f}%")
        if br < best_disp_br:
            best_disp_br, best_w_tot = br, w_s

    print(f"  Top-4 BTTS ML  : {top4_bt}")
    for w_s in [0.85, 0.70, 0.60, 0.50]:
        bl = w_s * sdc_bt + (1.0 - w_s) * ml_bt_avg
        br = brier_score_loss(y_bt_v[m_bt], bl[m_bt])
        ll = log_loss(y_bt_v[m_bt], np.clip(bl[m_bt], 1e-4, 1 - 1e-4))
        t30_b = y_bt_v[m_bt][np.argsort(-bl[m_bt])[:30]].mean() * 100
        print(f"    BTTS   w_SDC={w_s:.2f}: Brier={br:.5f} ({(br-mkt_bt_br)*10000:+5.1f} bps) | LL={ll:.5f} ({(ll-mkt_bt_ll)*10000:+5.1f} bps) | Top30 BTTS={t30_b:5.1f}%")

    disp_ov_v = best_w_tot * sdc_ov + (1.0 - best_w_tot) * ml_tot_avg
    disp_bt_v = 0.70 * sdc_bt + 0.30 * ml_bt_avg

    # Compute Tempo Shock & 3D Shocks on 900-Val
    val_shocks = compute_3d_market_shocks(val_df, dc_1x_v, dc_x2_v, dc_ov_v, disp_bt_v)
    tempo_v = np.zeros(900)
    for i in range(900):
        if math.isfinite(p_mkt_ov[i]):
            cons_ov = 0.5 * (p_mkt_ov[i] + disp_ov_v[i])
            tempo_v[i] = round(float(np.clip((cons_ov - EPL_BASE_OV25) / 0.12 * 10.0, -10.0, 10.0)), 1)
            val_shocks[i]["tempo_shock"] = tempo_v[i]
            if val_shocks[i]["shock_alert"] in ("Normal", "High-Scoring Alert", "Low-Scoring Alert"):
                val_shocks[i]["shock_alert"] = "High-Scoring Alert" if tempo_v[i] >= 5.0 else ("Low-Scoring Alert" if tempo_v[i] <= -5.0 else "Normal")

    # 4. 900-Val Shock Alert Empirical Audit
    print("\n[4] 900-VAL SHOCK ALERT EMPIRICAL AUDIT (900 MATCHES)")
    sh_df = pd.DataFrame({
        "alert": [s["shock_alert"] for s in val_shocks],
        "ws": [s["winner_shock"] or 0.0 for s in val_shocks],
        "tot": y_h_v + y_a_v,
        "ov": y_ov_v,
        "bt": y_bt_v,
        "dr": (y_h_v == y_a_v).astype(int),
        "mkt_upset": [int((p1_v[i] > p2_v[i] and y_h_v[i] < y_a_v[i]) or (p2_v[i] > p1_v[i] and y_a_v[i] < y_h_v[i])) for i in range(900)],
    })
    for al, g in sh_df.groupby("alert"):
        print(f"  {al:<22s}: N={len(g):3d} | AvgG={g['tot'].mean():.2f} | O2.5={g['ov'].mean()*100:5.1f}% | BTTS={g['bt'].mean()*100:5.1f}% | Draw={g['dr'].mean()*100:5.1f}% | MktUpset={g['mkt_upset'].mean()*100:5.1f}%")

    # 5. UNIFIED TEMPO-ALIGNED BETTING OPTIMIZER ON 900-VAL (ZERO SPLIT-BRAIN!)
    print("\n[5] UNIFIED TEMPO-ALIGNED TOTALS BETTING ON 900-VAL (ZERO COUNTER-TEMPO CONTRADICTIONS)")
    elig_tot = [x[1] for x in tot_rank if x[4] >= 0.035][:8]
    cfgs = []
    # Also include hybrid panels that mix StructDC into the voting panel directly!
    panels = {"StructDC+Top3ShotML": [sdc_ov] + [tot_models[k] for k in top4_tot[:3]]}
    for comb in itertools.combinations(elig_tot[:6], 4):
        fams = {c.split("-")[0] for c in comb}
        if len(fams) >= 2:
            panels["+".join(comb)] = [tot_models[c] for c in comb]

    for pname, plist in panels.items():
        for mv in [3, 4]:
            for mev in [1.03, 1.04, 1.05]:
                for xev in [1.12, 1.15, 1.25]:
                    for xo in [2.15, 2.30, 2.50]:
                        for mp in [0.48, 0.50]:
                            res = eval_tempo_aligned_panel(plist, disp_ov_v, tempo_v, y_ov_v, o_ov_v, o_un_v, mv, mev, xev, xo, mp, True, True)
                            if res["bets"] >= 20 and res["pos_folds"] == 3 and res["pnl"] > 0:
                                score = res["pnl"] - 0.5 * res["dd"]
                                cfgs.append((score, pname, mv, mev, xev, xo, mp, res))
    cfgs.sort(key=lambda x: x[0], reverse=True)
    print(f"  Tempo-Aligned 3/3-fold qualifying configs: {len(cfgs)}")
    for sc, pname, mv, mev, xev, xo, mp, r in cfgs[:8]:
        print(f"    {pname[:52]:<52s} v={mv} EV[{mev:.2f},{xev:.2f}] O<={xo:.2f} p>={mp:.2f} -> {r['bets']:3d}b {r['sr']:5.1f}% {r['pnl']:+6.2f}u ({r['roi']:+6.2f}%) DD={r['dd']:4.2f} F={r['folds']}")

    # 6. FavThr / GapThr Draw-Precision Sweep on 900-Val
    print("\n[6] 900-VAL DRAW-PRECISION & 1X2 DIRECTION CALIBRATION (FavThr x GapThr)")
    for ft in [0.38, 0.40, 0.42, 0.44]:
        for gt in [0.05, 0.08, 0.10]:
            pred_dr = 0
            dr_hits = 0
            dir_hits = 0
            for i in range(900):
                p1, px, p2 = p1_v[i], px_v[i], p2_v[i]
                ws = val_shocks[i]["winner_shock"] or 0.0
                eff = ft + (0.08 if ws >= 6.0 else 0.0)
                if p1 >= p2 and p1 >= eff and (p1 - p2) >= gt:
                    pred = 1
                elif p2 > p1 and p2 >= eff and (p2 - p1) >= gt:
                    pred = -1
                else:
                    pred = 0
                    pred_dr += 1
                    if y_h_v[i] == y_a_v[i]:
                        dr_hits += 1
                actual = 1 if y_h_v[i] > y_a_v[i] else (-1 if y_h_v[i] < y_a_v[i] else 0)
                if pred == actual:
                    dir_hits += 1
            dr_prec = dr_hits / max(1, pred_dr) * 100
            print(f"  FavThr={ft:.2f} GapThr={gt:.2f} -> PredDraws={pred_dr:3d}/900 ({pred_dr/9:.1f}% vs Act {(y_h_v==y_a_v).mean()*100:.1f}%) | DrawPrec={dr_prec:4.1f}% | 1X2_Dir={dir_hits}/900 ({dir_hits/9:.1f}%)")

    out = {
        "top4_tot_ml": top4_tot,
        "top4_bt_ml": top4_bt,
        "best_w_tot_sdc": best_w_tot,
        "top_tempo_aligned_configs": [
            {"panel": x[1], "min_votes": x[2], "min_ev": x[3], "max_ev": x[4], "max_odds": x[5], "min_prob": x[6], "metrics": x[7]}
            for x in cfgs[:5]
        ],
    }
    (VNEXT_DATA_DIR / "val900_vnext2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved vNext.2 900-Val results ({time.time()-t0:.1f}s).")


if __name__ == "__main__":
    main()
