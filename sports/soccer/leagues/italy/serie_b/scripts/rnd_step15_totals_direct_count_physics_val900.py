"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step15_totals_direct_count_physics_val900.py
========================================================================================
Step 15 (STRICTLY 900-VAL) — Direct Total-Goals Count & Over-Dispersion Physics (O/U 2.5)
========================================================================================
ZERO TEST SNOOPING (Law 1): test_slate_300.csv is NEVER touched!
Applies the same first-principles physics insight that unlocked BTTS to Totals O/U 2.5:
  1. Direct Total-Goals Poisson Regressors (`E[HG + AG]` directly -> Poisson & Negative
     Binomial over-dispersed P(G >= 3)): avoids summing two noisy independent H/A models!
  2. True GLM PoissonRegressor (`sklearn.linear_model.PoissonRegressor`) on X79.
  3. Calibrated RBF-SVM on X79 Totals (never tested on X79 before!).
  4. Benchmarks all new Totals physics models vs Champion v4 Totals models on 900-Val
     and searches for a superior K=5 Totals consensus panel strictly on 900-Val.
========================================================================================
"""

from __future__ import annotations

import itertools
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb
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

from sports.soccer.engine.consensus_engine import (
    apply_temperature_scaler,
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
    safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import compute_3d_market_shocks, devig_power_odds
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_a.scripts.run_serie_a_1x2_augmented_consensus import build_1x2_prematch_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import (
    compute_time_weights,
    eval_single_model_betting,
    lambdas_to_probs,
    load_serie_b_merged,
)
from sports.soccer.leagues.italy.serie_b.scripts.run_serie_b_dual_specialist import (
    UNDER_TEMPO_GUARD_THR,
    compute_rolling_l20_goals,
    fit_dc_anchor_fold,
)


def total_lambda_to_p_over25(lam: np.ndarray, disp_alpha: float = 0.0) -> np.ndarray:
    """
    Converts expected total goals E[G] -> P(G >= 3).
    If disp_alpha == 0: exact Poisson CDF.
    If disp_alpha > 0: Negative Binomial over-dispersed CDF (Var = mu + alpha * mu^2).
    """
    lam = np.clip(np.asarray(lam, dtype=float), 0.30, 6.50)
    if disp_alpha <= 1e-6:
        p = 1.0 - stats.poisson.cdf(2, lam)
    else:
        r = 1.0 / disp_alpha
        prob = r / (r + lam)
        p = 1.0 - stats.nbinom.cdf(2, r, prob)
    return np.clip(p, 1e-4, 1.0 - 1e-4)


def main():
    t0 = time.time()
    print("=" * 128)
    print("⚽ STEP 15 (900-VAL ONLY): DIRECT TOTAL-GOALS COUNT & OVER-DISPERSION PHYSICS FOR TOTALS O/U 2.5")
    print("=" * 128)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)
    X79 = np.hstack([X69, np.nan_to_num(build_1x2_prematch_features(clean_df), nan=0.0, posinf=0.0, neginf=0.0)])
    lg_g20 = compute_rolling_l20_goals(clean_df)

    n = len(clean_df); vs, ts = n - 1200, n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[vs:ts].copy().reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_tot = y_h + y_a
    y_ov = (y_tot >= 3).astype(int)
    y_val_ov = y_ov[vs:ts]

    mkt_ov = np.array([
        devig_power_odds([safe_float(r["OU25_Over"]), safe_float(r["OU25_Under"])])[0]
        if math.isfinite(safe_float(r["OU25_Over"])) and math.isfinite(safe_float(r["OU25_Under"])) and safe_float(r["OU25_Over"]) > 1.01 and safe_float(r["OU25_Under"]) > 1.01
        else np.nan
        for _, r in val_df.iterrows()
    ])
    mk = np.isfinite(mkt_ov)
    bk = brier_score_loss(y_val_ov[mk], mkt_ov[mk])
    lk = log_loss(y_val_ov[mk], np.clip(mkt_ov[mk], 1e-4, 1 - 1e-4))

    model_names = [
        # Current Champion v4 Totals 5 Models
        "XGB-Poisson", "LGB-Poisson", "CatBoost-Poisson", "XGB-Binary", "ExtraTrees",
        # NEW Direct Total-Goals Count & Over-Dispersion Physics Models
        "XGB-DirectTot", "LGB-DirectTot", "CatB-DirectTot", "NB-Disp-XGB", "GLM-Poisson", "SVM-Totals-X79",
    ]
    raw = {m: [] for m in model_names}

    for fs, fe in val_folds:
        X_tr, X_va = X79[:fs], X79[fs:fe]
        w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=3.5)

        # Estimate empirical Serie B over-dispersion alpha strictly on training fold
        mu_tr = float(np.average(y_tot[:fs], weights=w_tr))
        var_tr = float(np.average((y_tot[:fs] - mu_tr) ** 2, weights=w_tr))
        alpha_tr = max(0.0, (var_tr - mu_tr) / (mu_tr ** 2))

        # Current 5 models
        xh = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4)
        xa = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4)
        xh.fit(X_tr, y_h[:fs], sample_weight=w_tr); xa.fit(X_tr, y_a[:fs], sample_weight=w_tr)
        raw["XGB-Poisson"].append(lambdas_to_probs(xh.predict(X_va), xa.predict(X_va), rho=-0.08)["p_over25"])

        lh = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1)
        la = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4, verbose=-1)
        lh.fit(X_tr, y_h[:fs], sample_weight=w_tr); la.fit(X_tr, y_a[:fs], sample_weight=w_tr)
        raw["LGB-Poisson"].append(lambdas_to_probs(lh.predict(X_va), la.predict(X_va), rho=-0.08)["p_over25"])

        ch = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
        ca = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=43, verbose=0, thread_count=4)
        ch.fit(X_tr, y_h[:fs], sample_weight=w_tr); ca.fit(X_tr, y_a[:fs], sample_weight=w_tr)
        raw["CatBoost-Poisson"].append(lambdas_to_probs(ch.predict(X_va), ca.predict(X_va), rho=-0.08)["p_over25"])

        xb = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, eval_metric="logloss", random_state=42, n_jobs=4)
        xb.fit(X_tr, y_ov[:fs], sample_weight=w_tr)
        raw["XGB-Binary"].append(xb.predict_proba(X_va)[:, 1])

        et = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        et.fit(X_tr, y_ov[:fs], sample_weight=w_tr)
        raw["ExtraTrees"].append(et.predict_proba(X_va)[:, 1])

        # NEW Direct Total-Goals Count Physics Models
        xt = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, random_state=42, n_jobs=4)
        xt.fit(X_tr, y_tot[:fs], sample_weight=w_tr)
        lam_xt = xt.predict(X_va)
        raw["XGB-DirectTot"].append(total_lambda_to_p_over25(lam_xt, disp_alpha=0.0))
        raw["NB-Disp-XGB"].append(total_lambda_to_p_over25(lam_xt, disp_alpha=alpha_tr))

        lt = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, random_state=42, n_jobs=4, verbose=-1)
        lt.fit(X_tr, y_tot[:fs], sample_weight=w_tr)
        raw["LGB-DirectTot"].append(total_lambda_to_p_over25(lt.predict(X_va), disp_alpha=0.0))

        ct = CatBoostRegressor(loss_function="Poisson", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=8.0, random_seed=42, verbose=0, thread_count=4)
        ct.fit(X_tr, y_tot[:fs], sample_weight=w_tr)
        raw["CatB-DirectTot"].append(total_lambda_to_p_over25(ct.predict(X_va), disp_alpha=0.0))

        sc = StandardScaler()
        Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)
        glm = PoissonRegressor(alpha=1.5, max_iter=300)
        glm.fit(Xs_tr, y_tot[:fs], sample_weight=w_tr)
        raw["GLM-Poisson"].append(total_lambda_to_p_over25(glm.predict(Xs_va), disp_alpha=0.0))

        svm_s = max(0, fs - 3500)
        svm = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=42), method="sigmoid", cv=3)
        svm.fit(Xs_tr[svm_s:], y_ov[svm_s:fs])
        raw["SVM-Totals-X79"].append(svm.predict_proba(Xs_va)[:, 1])

    cal_pool = {}
    print(f"\n  --- INDIVIDUAL TOTALS MODELS ON 900-VAL (Market Brier={bk:.4f}, LL={lk:.4f}) ---")
    for m in model_names:
        pr = np.concatenate(raw[m])
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_ov), 0.70, 1.45))
        pc = apply_temperature_scaler(pr, t_opt)
        cal_pool[m] = {"p_over25": pc}
        bm = brier_score_loss(y_val_ov[mk], pc[mk])
        lm = log_loss(y_val_ov[mk], np.clip(pc[mk], 1e-4, 1 - 1e-4))
        bt_r = eval_single_model_betting(val_df, {"p_over25": pc}, "totals")
        print(f"  {m:<18} | Brier {bm:.4f} ({(bm-bk)*10000:+5.1f} bps) LL {lm:.4f} | {bt_r['bets']:3d}b SR {bt_r['sr']:5.1f}% | {bt_r['pnl']:+7.2f}u ({bt_r['roi']:+6.1f}%) | DD {bt_r['dd']:5.2f}u")

    # Get alerts for Fav-Flipped + Under-Tempo gate scoring
    d1x_l, dx2_l, dov_l = [], [], []
    for fs, fe in val_folds:
        _, _, d1x, dx2, dov, _ = fit_dc_anchor_fold(clean_df, fs, fe, refit_step=60)
        d1x_l.append(d1x); dx2_l.append(dx2); dov_l.append(dov)
    alerts = [s["shock_alert"] for s in compute_3d_market_shocks(val_df, np.concatenate(d1x_l), np.concatenate(dx2_l), np.concatenate(dov_l), np.full(900, 0.52))]

    print("\n  --- TOP 10 K=5 TOTALS PANELS ON 900-VAL (OPT B: 3+/5 + FavFlip & UnderTempo Gates, Bets >= 140, 3/3 Folds Pos) ---")
    rows = []
    for combo in itertools.combinations(model_names, 5):
        cl = list(combo)
        panel = make_panel_config("T5", cl)
        res = evaluate_panel_across_slate(val_df, panel, cal_pool, active_markets=("totals",))
        p_ens = np.mean([cal_pool[m]["p_over25"] for m in cl], axis=0)
        bps = (brier_score_loss(y_val_ov[mk], p_ens[mk]) - bk) * 10000.0
        evs = res["per_market_evals"]["totals"]

        pnls, wins, bets, fp = [], 0, 0, [0.0, 0.0, 0.0]
        for i in range(900):
            if evs[i]["in_opt_b"] and alerts[i] != "Favorite Flipped":
                if not ("Under 2.5" in evs[i]["pick_tagged"] and lg_g20[vs + i] >= UNDER_TEMPO_GUARD_THR):
                    bets += 1; wins += int(evs[i]["result"] == "WON"); p = float(evs[i]["pnl"])
                    pnls.append(p); fp[i // 300] += p
        if bets < 140 or not all(x > 0 for x in fp):
            continue
        cum = np.cumsum(pnls)
        dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
        net = float(cum[-1])
        calmar = net / max(1.0, dd)
        rows.append((calmar, net / bets * 100.0, net, wins / bets * 100.0, bets, dd, bps, [round(x, 1) for x in fp], " + ".join(cl)))

    rows.sort(reverse=True)
    for calmar, roi, pnl, sr, bets, dd, bps, fp, ms in rows[:10]:
        print(f"  {bps:+5.1f} bps | {bets:3d}b SR {sr:5.1f}% | {pnl:+6.2f}u ({roi:+5.1f}%) | DD {dd:4.2f}u (Calmar {calmar:5.2f}) | Folds {fp} | {ms}")

    print(f"\n  ✅ Step 15 Totals Count Physics Lab complete in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
