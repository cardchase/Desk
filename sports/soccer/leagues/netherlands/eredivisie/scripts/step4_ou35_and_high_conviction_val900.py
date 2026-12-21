"""
sports/soccer/leagues/netherlands/eredivisie/scripts/step4_ou35_and_high_conviction_val900.py
========================================================================================
Netherlands Eredivisie — Strictly 900-Val Research on:
  1. High-Conviction Totals O2.5 (testing Anti-Adverse-Selection EV Cap + min_p >= 0.55-0.60
     + max_odds <= 1.85-2.00 so we stop betting 53-56% low-tempo traps at 2.06!)
  2. Over/Under 3.5 Goals (`OU35_Over` / `OU35_Under`) using our Poisson GBDT & Dixon-Coles
     rate models — specifically capturing the explosive 74%-85% O2.5 matches where O2.5 is
     <1.50 chalk but O3.5 sits right in the 1.60-2.40 near-even-money zone!
  3. High-Conviction BTTS Sniper (`p >= 0.52-0.58`, `EV [1.03, 1.15]`, `Opt B 3/4` vs `Opt C 2/4`).
100% ZERO TOUCH OF `test_slate_300.csv`!
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import apply_temperature_scaler, fit_temperature_scaler
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import build_dixon_coles_matrix, devig_power_odds
from sports.soccer.leagues.netherlands.eredivisie.scripts.eredivisie_data_and_features import (
    DATA_DIR,
    build_or_load_eredivisie_features,
    compute_time_weights,
)


def oof_temp(p_raw: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.zeros_like(p_raw, dtype=float)
    for k in range(3):
        s, e = k * 300, (k + 1) * 300
        tr = np.r_[0:s, e:900]
        T = float(np.clip(fit_temperature_scaler(p_raw[tr], y[tr]), 0.70, 1.45))
        out[s:e] = apply_temperature_scaler(p_raw[s:e], T)
    return out


def lambdas_to_ou35(lh: np.ndarray, la: np.ndarray, rho: float = -0.04) -> np.ndarray:
    out = np.zeros(len(lh), dtype=float)
    for i in range(len(lh)):
        mat = build_dixon_coles_matrix(float(np.clip(lh[i], 0.15, 4.8)), float(np.clip(la[i], 0.15, 4.8)), rho=rho, max_goals=9)
        xi, yi = np.indices(mat.shape)
        out[i] = float(mat[(xi + yi) >= 4].sum())
    return out


def score_panel(cals: List[np.ndarray], y: np.ndarray, oy: np.ndarray, on: np.ndarray, min_ag: int, ev_min: float, ev_max: Optional[float], min_p: float, min_o: float, max_o: Optional[float]):
    k = len(cals)
    mat = np.vstack(cals)
    pens = np.mean(mat, axis=0)
    bets = wins = 0
    pnl = peak = dd = 0.0
    fp = [0.0, 0.0, 0.0]
    yb = yw = nb = nw = 0
    yp = np_ = 0.0
    for i in range(900):
        if not (math.isfinite(oy[i]) and math.isfinite(on[i]) and oy[i] > 1.01 and on[i] > 1.01):
            continue
        vy = vn = 0
        for m in range(k):
            py = float(mat[m, i]); pn = 1.0 - py
            ey = py * oy[i] if (oy[i] >= min_o and (max_o is None or oy[i] <= max_o) and py >= min_p) else 0.0
            en = pn * on[i] if (on[i] >= min_o and (max_o is None or on[i] <= max_o) and pn >= min_p) else 0.0
            if ey >= ev_min and ey >= en: vy += 1
            elif en >= ev_min and en > ey: vn += 1
        side = None
        if vy >= min_ag and vy > vn:
            e = float(pens[i]) * oy[i]
            if e >= ev_min and (ev_max is None or e <= ev_max) and float(pens[i]) >= min_p:
                side = "Y"
        elif vn >= min_ag and vn > vy:
            e = (1.0 - float(pens[i])) * on[i]
            if e >= ev_min and (ev_max is None or e <= ev_max) and (1.0 - float(pens[i])) >= min_p:
                side = "N"
        if side == "Y":
            bets += 1; w = int(y[i] == 1); wins += w; pr = (oy[i] - 1.0) if w else -1.0
            pnl += pr; fp[i // 300] += pr; yb += 1; yw += w; yp += pr
        elif side == "N":
            bets += 1; w = int(y[i] == 0); wins += w; pr = (on[i] - 1.0) if w else -1.0
            pnl += pr; fp[i // 300] += pr; nb += 1; nw += w; np_ += pr
        if side is not None:
            peak = max(peak, pnl); dd = max(dd, peak - pnl)
    return {
        "bets": bets, "wins": wins, "sr": round(100 * wins / bets, 1) if bets else 0.0,
        "pnl": round(pnl, 2), "roi": round(100 * pnl / bets, 2) if bets else 0.0,
        "dd": round(dd, 2), "pos_f": sum(1 for x in fp if x > 0), "fp": [round(x, 2) for x in fp],
        "y_str": f"{yb}b/{round(100*yw/yb,1) if yb else 0}%/{yp:+.2f}u",
        "n_str": f"{nb}b/{round(100*nw/nb,1) if nb else 0}%/{np_:+.2f}u",
    }


def main():
    t0 = time.time()
    clean_df, X47, X57, X75, X99 = build_or_load_eredivisie_features(force_rebuild=False)
    n = len(clean_df)
    vs, ve = n - 1200, n - 300
    val_df = clean_df.iloc[vs:ve].reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov25 = ((y_h + y_a) >= 3).astype(int)[vs:ve]
    y_ov35 = ((y_h + y_a) >= 4).astype(int)[vs:ve]
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)[vs:ve]

    o25, u25 = pd.to_numeric(val_df["OU25_Over"], errors="coerce").values, pd.to_numeric(val_df["OU25_Under"], errors="coerce").values
    o35, u35 = pd.to_numeric(val_df["OU35_Over"], errors="coerce").values, pd.to_numeric(val_df["OU35_Under"], errors="coerce").values
    by, bn = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").values, pd.to_numeric(val_df["BTTS_No"], errors="coerce").values

    # 1. High-Conviction O/U 2.5 Check on 900-Val (no low-prob 2.06 traps!)
    preds = np.load(DATA_DIR / "val900_tournament_preds.npz")
    tot_cals = [oof_temp(preds[f"tot__{m}"], y_ov25) for m in ["SVM-X75", "ENet-X57-hl3.5", "LGBPois-X75-hl3.5", "ET-X99-hl3.5"]]
    print("=== 1. HIGH-CONVICTION O/U 2.5 CHECK ON 900-VAL ===")
    for min_p in (0.50, 0.55, 0.58, 0.60, 0.62):
        for ev_max in (None, 1.12, 1.15):
            for max_o in (1.85, 2.00, 2.20):
                r = score_panel(tot_cals, y_ov25, o25, u25, min_ag=3, ev_min=1.03, ev_max=ev_max, min_p=min_p, min_o=1.50, max_o=max_o)
                if r["bets"] >= 40 and r["pos_f"] == 3 and r["roi"] >= 10.0:
                    print(f"  O2.5 p>={min_p:.2f} EV[1.03,{str(ev_max):4s}] o<={max_o:.2f} | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['dd']:4.2f} F={r['fp']} | Ov:{r['y_str']} Un:{r['n_str']}")

    # 2. OVER / UNDER 3.5 GOALS (OU35) ON 900-VAL USING POISSON GBDTs!
    print("\n=== 2. OVER/UNDER 3.5 GOALS (OU35) POISSON ENGINE ON 900-VAL ===")
    ou35_preds = {m: np.zeros(900) for m in ["LGBPois-X75", "XGBPois-X57", "CatPois-X75", "LGBPois-X99"]}
    for k in range(3):
        fs = vs + k * 300
        fe = fs + 300
        ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
        w35 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=3.5)
        tr_dc = clean_df.iloc[max(0, fs - 2200) : fs]
        dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
            tr_dc["HomeTeam"].values, tr_dc["AwayTeam"].values,
            tr_dc["FT_HomeScore"].values, tr_dc["FT_AwayScore"].values, tr_dc["Date_Clean"],
        )
        rho_f = float(dc.rho_)
        # LGB X75
        mh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X75[:fs], y_h[:fs], sample_weight=w35)
        ma = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X75[:fs], y_a[:fs], sample_weight=w35)
        ou35_preds["LGBPois-X75"][k*300:(k+1)*300] = lambdas_to_ou35(mh.predict(X75[fs:fe]), ma.predict(X75[fs:fe]), rho=rho_f)
        # XGB X57
        mh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=42, n_jobs=4).fit(X57[:fs], y_h[:fs], sample_weight=w35)
        ma = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, random_state=43, n_jobs=4).fit(X57[:fs], y_a[:fs], sample_weight=w35)
        ou35_preds["XGBPois-X57"][k*300:(k+1)*300] = lambdas_to_ou35(mh.predict(X57[fs:fe]), ma.predict(X57[fs:fe]), rho=rho_f)
        # Cat X75
        mh = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=42, verbose=0, thread_count=4).fit(X75[:fs], y_h[:fs], sample_weight=w35)
        ma = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=3, l2_leaf_reg=18.0, learning_rate=0.03, random_seed=43, verbose=0, thread_count=4).fit(X75[:fs], y_a[:fs], sample_weight=w35)
        ou35_preds["CatPois-X75"][k*300:(k+1)*300] = lambdas_to_ou35(mh.predict(X75[fs:fe]), ma.predict(X75[fs:fe]), rho=rho_f)
        # LGB X99
        mh = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X99[:fs], y_h[:fs], sample_weight=w35)
        ma = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=2, num_leaves=5, min_child_samples=40, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=18.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X99[:fs], y_a[:fs], sample_weight=w35)
        ou35_preds["LGBPois-X99"][k*300:(k+1)*300] = lambdas_to_ou35(mh.predict(X99[fs:fe]), ma.predict(X99[fs:fe]), rho=rho_f)

    mkt35 = np.array([devig_power_odds([o35[i], u35[i]])[0] if (math.isfinite(o35[i]) and math.isfinite(u35[i]) and o35[i] > 1.01 and u35[i] > 1.01) else np.nan for i in range(900)])
    mk35 = np.isfinite(mkt35)
    cals35 = [oof_temp(ou35_preds[m], y_ov35) for m in ou35_preds]
    ens35 = np.mean(cals35, axis=0)
    print(f"  OU3.5 Market Brier={brier_score_loss(y_ov35[mk35], mkt35[mk35]):.5f} | Ensemble Brier={brier_score_loss(y_ov35[mk35], ens35[mk35]):.5f}")
    for min_ag in (2, 3):
        for ev_min in (1.03, 1.05):
            for ev_max in (None, 1.15, 1.20):
                for min_p in (0.45, 0.50, 0.55):
                    r = score_panel(cals35, y_ov35, o35, u35, min_ag=min_ag, ev_min=ev_min, ev_max=ev_max, min_p=min_p, min_o=1.50, max_o=2.40)
                    if r["bets"] >= 30 and r["pos_f"] >= 2 and r["pnl"] > 5.0:
                        print(f"  OU3.5 {min_ag}/4 p>={min_p:.2f} EV[{ev_min},{str(ev_max):4s}] | {r['bets']:3d}b {r['sr']:4.1f}%SR {r['pnl']:+6.2f}u ({r['roi']:+5.1f}%) DD={r['dd']:4.2f} F={r['fp']} | O3.5:{r['y_str']} U3.5:{r['n_str']}")
    print(f"\n[Done in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
