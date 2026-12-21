"""
sports/soccer/leagues/japan/j1_league/scripts/j1_step4_feature_and_hp_opt.py
========================================================================================
Japan J1 League — Step 4: Feature Set, Half-Life & Deep Hyperparameter Optimization
========================================================================================
Strictly on 3-Fold Expanding 900-Match Validation (ZERO test_slate_300 peeking):
  Part A: Feature Set (`X47_Clean` vs `X57_1X2` vs `X75_J1_Physics`) x Half-Life
          (`1.2y, 2.0y, 3.0y, 4.5y`) ablation for Totals & BTTS independently.
  Part B: Deep Hyperparameter Grid Search across all winning orthogonal Glossary
          model families (depth, leaves, min_samples_leaf, reg_lambda, reg_alpha, C,
          l1_ratio, hidden layers, etc.) optimizing Brier/Log-Loss (Law 11) + 900-Val ROI/DD.
========================================================================================
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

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
    fit_temperature_scaler,
)
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import (
    REPORTS_DIR,
    build_j1_feature_matrices,
    compute_time_weights,
    lambdas_to_probs,
    load_or_build_j1_clean,
)


def score_val(y_true, p_raw, o_yes, o_no, mkt_p, min_ev=1.05, min_odds=1.50, min_p=0.48):
    t_opt = float(np.clip(fit_temperature_scaler(p_raw, y_true), 0.65, 1.55))
    p_cal = apply_temperature_scaler(p_raw, t_opt)
    mk = np.isfinite(mkt_p)
    bm = float(brier_score_loss(y_true[mk], p_cal[mk]))
    bk = float(brier_score_loss(y_true[mk], mkt_p[mk]))
    lm = float(log_loss(y_true[mk], np.clip(p_cal[mk], 1e-4, 1 - 1e-4)))
    lk = float(log_loss(y_true[mk], np.clip(mkt_p[mk], 1e-4, 1 - 1e-4)))
    bps = (bm - bk) * 10000.0
    beats = (bm < bk) and (lm < lk)

    pnls = np.zeros(len(y_true))
    bets, wins = 0, 0
    for i in range(len(y_true)):
        oy, on = o_yes[i], o_no[i]
        py, pn = p_cal[i], 1.0 - p_cal[i]
        ev_y = py * oy if (math.isfinite(oy) and oy >= min_odds and py >= min_p) else -1.0
        ev_n = pn * on if (math.isfinite(on) and on >= min_odds and pn >= min_p) else -1.0
        if max(ev_y, ev_n) >= min_ev:
            bets += 1
            if ev_y >= ev_n:
                if y_true[i] == 1:
                    wins += 1; pnls[i] = oy - 1.0
                else:
                    pnls[i] = -1.0
            else:
                if y_true[i] == 0:
                    wins += 1; pnls[i] = on - 1.0
                else:
                    pnls[i] = -1.0
    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    f1, f2, f3 = float(pnls[:300].sum()), float(pnls[300:600].sum()), float(pnls[600:].sum())
    net = float(pnls.sum())
    return {
        "brier": round(bm, 5), "bps": round(bps, 1), "ll": round(lm, 5), "law11": beats,
        "t_opt": round(t_opt, 3), "bets": bets, "sr": round(100.0 * wins / bets, 1) if bets else 0.0,
        "pnl": round(net, 2), "roi": round(100.0 * net / bets, 2) if bets else 0.0,
        "dd": round(dd, 2), "folds": [round(f1, 2), round(f2, 2), round(f3, 2)],
        "pos_folds": int(f1 > 0) + int(f2 > 0) + int(f3 > 0),
    }


def main():
    t0 = time.time()
    print("=" * 124)
    print("🇯🇵 JAPAN J1 LEAGUE — STEP 4: FEATURE SET, HALF-LIFE & HYPERPARAMETER OPTIMIZATION (900-VAL ONLY)")
    print("=" * 124)

    clean_df = load_or_build_j1_clean(force_rebuild=False)
    X47, X57, X75 = build_j1_feature_matrices(clean_df)
    feat_sets = {"X47_Clean": X47, "X57_1X2": X57, "X75_J1": X75}

    n = len(clean_df)
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)
    y_val_ov = y_ov[n - 1200 : n - 300]
    y_val_bt = y_bt[n - 1200 : n - 300]

    oo = pd.to_numeric(val_df["OU25_Over"], errors="coerce").to_numpy(dtype=float)
    ou = pd.to_numeric(val_df["OU25_Under"], errors="coerce").to_numpy(dtype=float)
    by = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").to_numpy(dtype=float)
    bn = pd.to_numeric(val_df["BTTS_No"], errors="coerce").to_numpy(dtype=float)
    mkt_ov = np.array([devig_power_odds([oo[i], ou[i]])[0] if (math.isfinite(oo[i]) and math.isfinite(ou[i]) and oo[i] > 1.01 and ou[i] > 1.01) else np.nan for i in range(len(val_df))])
    mkt_bt = np.array([devig_power_odds([by[i], bn[i]])[0] if (math.isfinite(by[i]) and math.isfinite(bn[i]) and by[i] > 1.01 and bn[i] > 1.01) else np.nan for i in range(len(val_df))])

    # ==================================================================================
    # PART A: FEATURE SET (X47 vs X57 vs X75) x HALF-LIFE (1.2, 2.0, 3.0, 4.5) ABLATION
    # ==================================================================================
    print("\n--- PART A: FEATURE SET x HALF-LIFE ABLATION (900-VAL) ---")
    ablation_tot = []
    ablation_bt = []
    for fname, Xm in feat_sets.items():
        for hl in [1.2, 2.0, 3.0, 4.5]:
            p_tot_blend, p_bt_blend = [], []
            for fs, fe in val_folds:
                X_tr, X_va = Xm[:fs], Xm[fs:fe]
                w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=hl)
                sc = StandardScaler(); Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)

                # Fast Totals probe: avg(LGB-Poisson, XGB-Poisson, ElasticNet-Logit)
                lp_h = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, min_child_samples=35, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_h[:fs], sample_weight=w_tr)
                lp_a = lgb.LGBMRegressor(objective="poisson", n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, min_child_samples=35, random_state=43, n_jobs=4, verbose=-1).fit(X_tr, y_a[:fs], sample_weight=w_tr)
                p1 = lambdas_to_probs(lp_h.predict(X_va), lp_a.predict(X_va), rho=-0.06)["p_over25"]
                en = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.35, C=0.03, max_iter=300, random_state=42).fit(Xs_tr, y_ov[:fs], sample_weight=w_tr)
                p2 = en.predict_proba(Xs_va)[:, 1]
                p_tot_blend.append(0.5 * (p1 + p2))

                # Fast BTTS probe: avg(LGB-Binary, HistGBDT, ExtraTrees-Fact-BTTS)
                lb = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, min_child_samples=35, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_bt[:fs], sample_weight=w_tr)
                hg = HistGradientBoostingClassifier(max_iter=160, max_depth=3, learning_rate=0.03, min_samples_leaf=35, l2_regularization=8.0, random_state=42).fit(X_tr, y_bt[:fs], sample_weight=w_tr)
                eth = ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=22, max_features="sqrt", random_state=42, n_jobs=4).fit(X_tr, y_h1[:fs], sample_weight=w_tr)
                eta = ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=22, max_features="sqrt", random_state=43, n_jobs=4).fit(X_tr, y_a1[:fs], sample_weight=w_tr)
                p_bt_blend.append((lb.predict_proba(X_va)[:, 1] + hg.predict_proba(X_va)[:, 1] + eth.predict_proba(X_va)[:, 1] * eta.predict_proba(X_va)[:, 1]) / 3.0)

            rt = score_val(y_val_ov, np.concatenate(p_tot_blend), oo, ou, mkt_ov)
            rb = score_val(y_val_bt, np.concatenate(p_bt_blend), by, bn, mkt_bt)
            ablation_tot.append((fname, hl, rt))
            ablation_bt.append((fname, hl, rb))
            print(f"  {fname:<10} hl={hl:<3.1f} | TOT: {rt['bps']:+5.1f}b {rt['pnl']:+6.2f}u ({rt['roi']:+5.1f}%/{rt['bets']}b) {rt['folds']} | BTTS: {rb['bps']:+5.1f}b {rb['pnl']:+6.2f}u ({rb['roi']:+5.1f}%/{rb['bets']}b) {rb['folds']}")

    best_tot_cfg = min(ablation_tot, key=lambda x: x[2]["bps"])
    best_bt_cfg = min(ablation_bt, key=lambda x: x[2]["bps"])
    print(f"\n  🏆 Best Totals Feature/HL (Brier): {best_tot_cfg[0]} hl={best_tot_cfg[1]} ({best_tot_cfg[2]['bps']:+.1f}b, {best_tot_cfg[2]['pnl']:+.2f}u)")
    print(f"  🏆 Best BTTS   Feature/HL (Brier): {best_bt_cfg[0]} hl={best_bt_cfg[1]} ({best_bt_cfg[2]['bps']:+.1f}b, {best_bt_cfg[2]['pnl']:+.2f}u)")

    # ==================================================================================
    # PART B: DEEP HYPERPARAMETER GRID SEARCH ON WINNING FEATURE/HL FOR EACH MODEL FAMILY
    # ==================================================================================
    print("\n--- PART B1: TOTALS HYPERPARAMETER GRID SEARCH (900-VAL) ---")
    X_tot = feat_sets[best_tot_cfg[0]]
    hl_tot = best_tot_cfg[1]
    hp_tot_results = {}

    def eval_tot_hp(name, fn):
        ps = []
        for fs, fe in val_folds:
            X_tr, X_va = X_tot[:fs], X_tot[fs:fe]
            w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=hl_tot)
            ps.append(fn(X_tr, X_va, y_h[:fs], y_a[:fs], y_ov[:fs], w_tr))
        res = score_val(y_val_ov, np.concatenate(ps), oo, ou, mkt_ov)
        hp_tot_results[name] = res
        l11 = "PASS" if res["law11"] else "no"
        print(f"  {name:<30} | {res['brier']:.5f} ({res['bps']:+5.1f}b) | {l11:>4} | {res['bets']:>3}b {res['sr']:4.1f}% | {res['pnl']:+6.2f}u ({res['roi']:+5.1f}%) | DD {res['dd']:5.2f}u | {res['folds']}")

    # 1. LGB-Poisson grid
    for md, nl, mc, rl, ne in [(2, 4, 50, 15.0, 180), (2, 4, 30, 8.0, 220), (3, 6, 45, 15.0, 180), (3, 8, 25, 4.0, 220)]:
        eval_tot_hp(f"LGB-Pois_d{md}_mc{mc}_l{int(rl)}", lambda Xtr, Xva, yh, ya, yo, w, md=md, nl=nl, mc=mc, rl=rl, ne=ne: lambdas_to_probs(
            lgb.LGBMRegressor(objective="poisson", n_estimators=ne, max_depth=md, num_leaves=nl, min_child_samples=mc, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(Xtr, yh, sample_weight=w).predict(Xva),
            lgb.LGBMRegressor(objective="poisson", n_estimators=ne, max_depth=md, num_leaves=nl, min_child_samples=mc, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(Xtr, ya, sample_weight=w).predict(Xva),
            rho=-0.06)["p_over25"])

    # 2. XGB-Poisson grid
    for md, mcw, rl, ne in [(2, 25, 15.0, 180), (2, 15, 8.0, 220), (3, 25, 15.0, 180), (3, 10, 6.0, 220)]:
        eval_tot_hp(f"XGB-Pois_d{md}_mw{mcw}_l{int(rl)}", lambda Xtr, Xva, yh, ya, yo, w, md=md, mcw=mcw, rl=rl, ne=ne: lambdas_to_probs(
            xgb.XGBRegressor(objective="count:poisson", n_estimators=ne, max_depth=md, min_child_weight=mcw, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=42, n_jobs=4).fit(Xtr, yh, sample_weight=w).predict(Xva),
            xgb.XGBRegressor(objective="count:poisson", n_estimators=ne, max_depth=md, min_child_weight=mcw, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=43, n_jobs=4).fit(Xtr, ya, sample_weight=w).predict(Xva),
            rho=-0.06)["p_over25"])

    # 3. CatBoost-Poisson grid
    for dp, l2, it in [(3, 12.0, 240), (3, 25.0, 220), (4, 15.0, 240)]:
        eval_tot_hp(f"Cat-Pois_d{dp}_l{int(l2)}", lambda Xtr, Xva, yh, ya, yo, w, dp=dp, l2=l2, it=it: lambdas_to_probs(
            CatBoostRegressor(loss_function="Poisson", iterations=it, depth=dp, learning_rate=0.025, l2_leaf_reg=l2, random_seed=42, verbose=0, thread_count=4).fit(Xtr, yh, sample_weight=w).predict(Xva),
            CatBoostRegressor(loss_function="Poisson", iterations=it, depth=dp, learning_rate=0.025, l2_leaf_reg=l2, random_seed=43, verbose=0, thread_count=4).fit(Xtr, ya, sample_weight=w).predict(Xva),
            rho=-0.06)["p_over25"])

    # 4. ElasticNet / Ridge / Lasso Logit grid
    for C, l1r in [(0.008, 0.0), (0.02, 0.0), (0.015, 0.35), (0.03, 0.5), (0.025, 1.0)]:
        lbl = f"GLM_C{C}_l1{int(l1r*100)}"
        def _glm(Xtr, Xva, yh, ya, yo, w, C=C, l1r=l1r):
            sc = StandardScaler(); Xst, Xsv = sc.fit_transform(Xtr), sc.transform(Xva)
            if l1r == 0.0:
                m = LogisticRegression(penalty="l2", C=C, max_iter=350, random_state=42).fit(Xst, yo, sample_weight=w)
            elif l1r == 1.0:
                m = LogisticRegression(penalty="l1", solver="saga", C=C, max_iter=350, random_state=42).fit(Xst, yo, sample_weight=w)
            else:
                m = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=l1r, C=C, max_iter=350, random_state=42).fit(Xst, yo, sample_weight=w)
            return m.predict_proba(Xsv)[:, 1]
        eval_tot_hp(lbl, _glm)

    # 5. Binary Tree / GBDT / MLP grid for Totals
    for md, mc, rl in [(2, 45, 15.0), (3, 40, 12.0)]:
        eval_tot_hp(f"LGB-Bin_d{md}_mc{mc}_l{int(rl)}", lambda Xtr, Xva, yh, ya, yo, w, md=md, mc=mc, rl=rl: lgb.LGBMClassifier(n_estimators=180, max_depth=md, num_leaves=2**md, min_child_samples=mc, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(Xtr, yo, sample_weight=w).predict_proba(Xva)[:, 1])
        eval_tot_hp(f"HistGBDT_d{md}_msl{mc}_l{int(rl)}", lambda Xtr, Xva, yh, ya, yo, w, md=md, mc=mc, rl=rl: HistGradientBoostingClassifier(max_iter=160, max_depth=md, min_samples_leaf=mc, learning_rate=0.025, l2_regularization=rl, random_state=42).fit(Xtr, yo, sample_weight=w).predict_proba(Xva)[:, 1])
    for md, msl in [(5, 30), (6, 40)]:
        eval_tot_hp(f"RF_d{md}_msl{msl}", lambda Xtr, Xva, yh, ya, yo, w, md=md, msl=msl: RandomForestClassifier(n_estimators=300, max_depth=md, min_samples_leaf=msl, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, yo, sample_weight=w).predict_proba(Xva)[:, 1])
    for hl_sz, alp in [((32, 16), 3.0), ((48, 24), 5.0), ((24,), 4.0)]:
        def _mlp(Xtr, Xva, yh, ya, yo, w, hl_sz=hl_sz, alp=alp):
            sc = StandardScaler(); Xst, Xsv = sc.fit_transform(Xtr), sc.transform(Xva)
            return MLPClassifier(hidden_layer_sizes=hl_sz, alpha=alp, max_iter=250, early_stopping=True, random_state=42).fit(Xst, yo).predict_proba(Xsv)[:, 1]
        eval_tot_hp(f"MLP_{hl_sz}_a{alp}", _mlp)

    # ==================================================================================
    # PART B2: BTTS HYPERPARAMETER GRID SEARCH (900-VAL)
    # ==================================================================================
    print("\n--- PART B2: BTTS HYPERPARAMETER GRID SEARCH (900-VAL) ---")
    X_bt = feat_sets[best_bt_cfg[0]]
    hl_bt = best_bt_cfg[1]
    hp_bt_results = {}

    def eval_bt_hp(name, fn):
        ps = []
        for fs, fe in val_folds:
            X_tr, X_va = X_bt[:fs], X_bt[fs:fe]
            w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=hl_bt)
            ps.append(fn(X_tr, X_va, y_h[:fs], y_a[:fs], y_bt[:fs], y_h1[:fs], y_a1[:fs], w_tr))
        res = score_val(y_val_bt, np.concatenate(ps), by, bn, mkt_bt)
        hp_bt_results[name] = res
        l11 = "PASS" if res["law11"] else "no"
        print(f"  {name:<30} | {res['brier']:.5f} ({res['bps']:+5.1f}b) | {l11:>4} | {res['bets']:>3}b {res['sr']:4.1f}% | {res['pnl']:+6.2f}u ({res['roi']:+5.1f}%) | DD {res['dd']:5.2f}u | {res['folds']}")

    # 1. LGB-Binary & HistGBDT grid
    for md, mc, rl in [(2, 45, 15.0), (2, 30, 8.0), (3, 45, 15.0), (3, 30, 8.0)]:
        eval_bt_hp(f"LGB-Bin_d{md}_mc{mc}_l{int(rl)}", lambda Xtr, Xva, yh, ya, ybt, yh1, ya1, w, md=md, mc=mc, rl=rl: lgb.LGBMClassifier(n_estimators=180, max_depth=md, num_leaves=2**md, min_child_samples=mc, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(Xtr, ybt, sample_weight=w).predict_proba(Xva)[:, 1])
        eval_bt_hp(f"HistGBDT_d{md}_msl{mc}_l{int(rl)}", lambda Xtr, Xva, yh, ya, ybt, yh1, ya1, w, md=md, mc=mc, rl=rl: HistGradientBoostingClassifier(max_iter=160, max_depth=md, min_samples_leaf=mc, learning_rate=0.025, l2_regularization=rl, random_state=42).fit(Xtr, ybt, sample_weight=w).predict_proba(Xva)[:, 1])

    # 2. RandomForest & ExtraTrees grid
    for md, msl in [(5, 25), (5, 40), (6, 30), (7, 35)]:
        eval_bt_hp(f"RF_d{md}_msl{msl}", lambda Xtr, Xva, yh, ya, ybt, yh1, ya1, w, md=md, msl=msl: RandomForestClassifier(n_estimators=300, max_depth=md, min_samples_leaf=msl, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, ybt, sample_weight=w).predict_proba(Xva)[:, 1])
        eval_bt_hp(f"ET_d{md}_msl{msl}", lambda Xtr, Xva, yh, ya, ybt, yh1, ya1, w, md=md, msl=msl: ExtraTreesClassifier(n_estimators=300, max_depth=md, min_samples_leaf=msl, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, ybt, sample_weight=w).predict_proba(Xva)[:, 1])

    # 3. Factorized BTTS Physics grid: P(H>=1) * P(A>=1)
    for md, msl in [(5, 25), (6, 30), (7, 40)]:
        eval_bt_hp(f"ET-Fact_d{md}_msl{msl}", lambda Xtr, Xva, yh, ya, ybt, yh1, ya1, w, md=md, msl=msl: (
            ExtraTreesClassifier(n_estimators=300, max_depth=md, min_samples_leaf=msl, max_features="sqrt", random_state=42, n_jobs=4).fit(Xtr, yh1, sample_weight=w).predict_proba(Xva)[:, 1]
            * ExtraTreesClassifier(n_estimators=300, max_depth=md, min_samples_leaf=msl, max_features="sqrt", random_state=43, n_jobs=4).fit(Xtr, ya1, sample_weight=w).predict_proba(Xva)[:, 1]
        ))
    for md, mc, rl in [(2, 45, 15.0), (3, 40, 12.0)]:
        eval_bt_hp(f"LGB-Fact_d{md}_mc{mc}_l{int(rl)}", lambda Xtr, Xva, yh, ya, ybt, yh1, ya1, w, md=md, mc=mc, rl=rl: (
            lgb.LGBMClassifier(n_estimators=180, max_depth=md, num_leaves=2**md, min_child_samples=mc, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(Xtr, yh1, sample_weight=w).predict_proba(Xva)[:, 1]
            * lgb.LGBMClassifier(n_estimators=180, max_depth=md, num_leaves=2**md, min_child_samples=mc, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(Xtr, ya1, sample_weight=w).predict_proba(Xva)[:, 1]
        ))
    for dp, l2 in [(3, 12.0), (4, 15.0)]:
        eval_bt_hp(f"Cat-Fact_d{dp}_l{int(l2)}", lambda Xtr, Xva, yh, ya, ybt, yh1, ya1, w, dp=dp, l2=l2: (
            CatBoostClassifier(iterations=220, depth=dp, learning_rate=0.025, l2_leaf_reg=l2, random_seed=42, verbose=0, thread_count=4).fit(Xtr, yh1, sample_weight=w).predict_proba(Xva)[:, 1]
            * CatBoostClassifier(iterations=220, depth=dp, learning_rate=0.025, l2_leaf_reg=l2, random_seed=43, verbose=0, thread_count=4).fit(Xtr, ya1, sample_weight=w).predict_proba(Xva)[:, 1]
        ))
    for md, mcw, rl in [(2, 25, 15.0), (3, 20, 12.0)]:
        eval_bt_hp(f"XGB-Pois_d{md}_mw{mcw}_l{int(rl)}", lambda Xtr, Xva, yh, ya, ybt, yh1, ya1, w, md=md, mcw=mcw, rl=rl: lambdas_to_probs(
            xgb.XGBRegressor(objective="count:poisson", n_estimators=180, max_depth=md, min_child_weight=mcw, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=42, n_jobs=4).fit(Xtr, yh, sample_weight=w).predict(Xva),
            xgb.XGBRegressor(objective="count:poisson", n_estimators=180, max_depth=md, min_child_weight=mcw, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=rl, reg_alpha=1.0, random_state=43, n_jobs=4).fit(Xtr, ya, sample_weight=w).predict(Xva),
            rho=-0.06)["p_btts_yes"])
    for C in [0.008, 0.02]:
        def _rfact(Xtr, Xva, yh, ya, ybt, yh1, ya1, w, C=C):
            sc = StandardScaler(); Xst, Xsv = sc.fit_transform(Xtr), sc.transform(Xva)
            rh = LogisticRegression(penalty="l2", C=C, max_iter=350, random_state=42).fit(Xst, yh1, sample_weight=w)
            ra = LogisticRegression(penalty="l2", C=C, max_iter=350, random_state=43).fit(Xst, ya1, sample_weight=w)
            return rh.predict_proba(Xsv)[:, 1] * ra.predict_proba(Xsv)[:, 1]
        eval_bt_hp(f"Ridge-Fact_C{C}", _rfact)

    out = {
        "best_tot_cfg": {"features": best_tot_cfg[0], "hl": best_tot_cfg[1], "metrics": best_tot_cfg[2]},
        "best_bt_cfg": {"features": best_bt_cfg[0], "hl": best_bt_cfg[1], "metrics": best_bt_cfg[2]},
        "hp_totals": hp_tot_results,
        "hp_btts": hp_bt_results,
    }
    out_path = REPORTS_DIR / "step4_feature_hp_opt_val900.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n✅ Saved Step 4 Feature/HP Optimization to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
