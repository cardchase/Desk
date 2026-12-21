"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step14_btts_factorized_physics_val900.py
========================================================================================
Step 14 (STRICTLY 900-VAL) — Factorized BTTS Physics: P(H>=1) * P(A>=1) Joint Modeling
========================================================================================
ZERO TEST SNOOPING (Law 1): test_slate_300.csv is NEVER touched!
Instead of treating BTTS purely as a black-box 0/1 target, builds dedicated factorized
scoring-probability models:
    P(BTTS Yes) = P(Home Scores >= 1) * P(Away Scores >= 1)
across 4 orthogonal paradigms (XGB-Fact, LGB-Fact, Ridge-Fact, SVM-Fact),
benchmarks them against our Champion v3 direct BTTS models on 900-Val, and searches
for a superior BTTS panel on 900-Val (higher SR, higher PnL, lower DD, 3/3 folds pos).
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb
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

from sports.soccer.engine.consensus_engine import (
    apply_temperature_scaler,
    evaluate_panel_across_slate,
    fit_temperature_scaler,
    make_panel_config,
    safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.leagues.italy.serie_b.scripts.rnd_step2_model_tournament import (
    compute_time_weights,
    eval_single_model_betting,
    load_serie_b_merged,
)


def main():
    t0 = time.time()
    print("=" * 124)
    print("🧬 STEP 14 (900-VAL ONLY): FACTORIZED BTTS PHYSICS P(H>=1) * P(A>=1) vs DIRECT BINARY BTTS")
    print("=" * 124)

    clean_df, merged_df = load_serie_b_merged()
    X69 = np.nan_to_num(build_enriched_italy_features(merged_df, league_size=20), nan=0.0, posinf=0.0, neginf=0.0)

    n = len(clean_df); vs, ts = n - 1200, n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[vs:ts].copy().reset_index(drop=True)

    y_h1 = (clean_df["FT_HomeScore"].values >= 1).astype(int)
    y_a1 = (clean_df["FT_AwayScore"].values >= 1).astype(int)
    y_bt = ((clean_df["FT_HomeScore"].values >= 1) & (clean_df["FT_AwayScore"].values >= 1)).astype(int)
    y_val_bt = y_bt[vs:ts]

    mkt_bt = np.array([
        devig_power_odds([safe_float(r["BTTS_Yes"]), safe_float(r["BTTS_No"])])[0]
        if math.isfinite(safe_float(r["BTTS_Yes"])) and math.isfinite(safe_float(r["BTTS_No"])) and safe_float(r["BTTS_Yes"]) > 1.01 and safe_float(r["BTTS_No"]) > 1.01
        else np.nan
        for _, r in val_df.iterrows()
    ])
    mk = np.isfinite(mkt_bt)
    bk = brier_score_loss(y_val_bt[mk], mkt_bt[mk])
    lk = log_loss(y_val_bt[mk], np.clip(mkt_bt[mk], 1e-4, 1 - 1e-4))

    model_names = [
        # Direct Binary Champion Models
        "Calibrated-SVM", "ExtraTrees", "RandomForest", "Ridge-Logit", "CatBoost-Binary",
        # NEW Factorized Physics Models: P(H>=1) * P(A>=1)
        "XGB-Fact-BTTS", "LGB-Fact-BTTS", "Ridge-Fact-BTTS", "SVM-Fact-BTTS", "ET-Fact-BTTS",
    ]
    raw = {m: [] for m in model_names}

    for fs, fe in val_folds:
        X_tr, X_va = X69[:fs], X69[fs:fe]
        w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.0)
        sc = StandardScaler()
        Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)
        svm_s = max(0, fs - 3500)

        # Direct models
        svm = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=42), method="sigmoid", cv=3)
        svm.fit(Xs_tr[svm_s:], y_bt[svm_s:fs])
        raw["Calibrated-SVM"].append(svm.predict_proba(Xs_va)[:, 1])

        et = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        et.fit(X_tr, y_bt[:fs], sample_weight=w_tr)
        raw["ExtraTrees"].append(et.predict_proba(X_va)[:, 1])

        rf = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        rf.fit(X_tr, y_bt[:fs], sample_weight=w_tr)
        raw["RandomForest"].append(rf.predict_proba(X_va)[:, 1])

        rl = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42)
        rl.fit(Xs_tr, y_bt[:fs], sample_weight=w_tr)
        raw["Ridge-Logit"].append(rl.predict_proba(Xs_va)[:, 1])

        cb = CatBoostClassifier(loss_function="Logloss", iterations=260, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
        cb.fit(X_tr, y_bt[:fs], sample_weight=w_tr)
        raw["CatBoost-Binary"].append(cb.predict_proba(X_va)[:, 1])

        # Factorized Physics Models: P(H>=1) * P(A>=1)
        xh = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, eval_metric="logloss", random_state=42, n_jobs=4)
        xa = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, eval_metric="logloss", random_state=43, n_jobs=4)
        xh.fit(X_tr, y_h1[:fs], sample_weight=w_tr); xa.fit(X_tr, y_a1[:fs], sample_weight=w_tr)
        raw["XGB-Fact-BTTS"].append(xh.predict_proba(X_va)[:, 1] * xa.predict_proba(X_va)[:, 1])

        lh = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, random_state=42, n_jobs=4, verbose=-1)
        la = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, random_state=43, n_jobs=4, verbose=-1)
        lh.fit(X_tr, y_h1[:fs], sample_weight=w_tr); la.fit(X_tr, y_a1[:fs], sample_weight=w_tr)
        raw["LGB-Fact-BTTS"].append(lh.predict_proba(X_va)[:, 1] * la.predict_proba(X_va)[:, 1])

        rh = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42)
        ra = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=43)
        rh.fit(Xs_tr, y_h1[:fs], sample_weight=w_tr); ra.fit(Xs_tr, y_a1[:fs], sample_weight=w_tr)
        raw["Ridge-Fact-BTTS"].append(rh.predict_proba(Xs_va)[:, 1] * ra.predict_proba(Xs_va)[:, 1])

        sh = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=42), method="sigmoid", cv=3)
        sa = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=43), method="sigmoid", cv=3)
        sh.fit(Xs_tr[svm_s:], y_h1[svm_s:fs]); sa.fit(Xs_tr[svm_s:], y_a1[svm_s:fs])
        raw["SVM-Fact-BTTS"].append(sh.predict_proba(Xs_va)[:, 1] * sa.predict_proba(Xs_va)[:, 1])

        eh = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
        ea = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=43, n_jobs=4)
        eh.fit(X_tr, y_h1[:fs], sample_weight=w_tr); ea.fit(X_tr, y_a1[:fs], sample_weight=w_tr)
        raw["ET-Fact-BTTS"].append(eh.predict_proba(X_va)[:, 1] * ea.predict_proba(X_va)[:, 1])

    cal_pool = {}
    print(f"\n  --- INDIVIDUAL BTTS MODELS ON 900-VAL (Market Brier={bk:.4f}, LL={lk:.4f}) ---")
    for m in model_names:
        pr = np.concatenate(raw[m])
        t_opt = float(np.clip(fit_temperature_scaler(pr, y_val_bt), 0.70, 1.45))
        pc = apply_temperature_scaler(pr, t_opt)
        cal_pool[m] = {"p_btts_yes": pc}
        bm = brier_score_loss(y_val_bt[mk], pc[mk])
        lm = log_loss(y_val_bt[mk], np.clip(pc[mk], 1e-4, 1 - 1e-4))
        bt_r = eval_single_model_betting(val_df, {"p_btts_yes": pc}, "btts")
        print(f"  {m:<18} | Brier {bm:.4f} ({(bm-bk)*10000:+5.1f} bps) LL {lm:.4f} | {bt_r['bets']:3d}b SR {bt_r['sr']:5.1f}% | {bt_r['pnl']:+7.2f}u ({bt_r['roi']:+6.1f}%) | DD {bt_r['dd']:5.2f}u")

    # Search K=4 and K=5 panels combining Direct + Factorized Physics on 900-Val
    print("\n  --- TOP 10 HYBRID (DIRECT + FACTORIZED) BTTS PANELS ON 900-VAL (Bets >= 100, 3/3 Folds Positive) ---")
    rows = []
    for k in [4, 5]:
        for combo in itertools.combinations(model_names, k):
            cl = list(combo)
            if not any("Fact" in m for m in cl):
                continue
            panel = make_panel_config("H", cl)
            res = evaluate_panel_across_slate(val_df, panel, cal_pool, active_markets=("btts",))
            p_ens = np.mean([cal_pool[m]["p_btts_yes"] for m in cl], axis=0)
            bps = (brier_score_loss(y_val_bt[mk], p_ens[mk]) - bk) * 10000.0
            evs = res["per_market_evals"]["btts"]
            for tk, fl in [("opt_a", "in_opt_a"), ("opt_b", "in_opt_b")]:
                sc = res["scorecards"][tk]["by_market"]["btts"]
                fps = [round(sum(float(e["pnl"]) for e in evs[j*300:(j+1)*300] if e[fl]), 1) for j in range(3)]
                if sc["bets"] >= 100 and all(x > 0 for x in fps):
                    calmar = sc["net_profit"] / max(1.0, sc["max_drawdown"])
                    rows.append((calmar, sc["roi"], sc["net_profit"], sc["strike_rate"], sc["bets"], sc["max_drawdown"], bps, tk.upper(), k, fps, " + ".join(cl)))
    rows.sort(reverse=True)
    for calmar, roi, pnl, sr, bets, dd, bps, tk, k, fps, ms in rows[:10]:
        print(f"  {tk:<5} K={k} | {bps:+5.1f} bps | {bets:3d}b SR {sr:5.1f}% | {pnl:+6.2f}u ({roi:+5.1f}%) | DD {dd:4.2f}u (Calmar {calmar:5.2f}) | Folds {fps} | {ms}")

    print(f"\n  ✅ Step 14 Factorized BTTS Physics Lab complete in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
