"""
sports/soccer/leagues/japan/j1_league/scripts/j1_btts_factorized_cross_panel_val900.py
========================================================================================
Japan J1 League — Factorized Cross-Market BTTS Panel Tournament (900-Val ONLY)
========================================================================================
Builds on our Track B breakthrough (`B7_XGB_Fact_Cross`: -9.6 bps Law 11 PASS,
Top40 Yes=77.5%, Top40 No=62.5%, +11.77u / +8.2% ROI on 900-Val).
Tests all 6 Factorized Cross-Market Glossary specialists + B1_StructDC in K4/K5
orthogonal consensus panels strictly on 3-Fold Expanding 900-Val (ZERO test peeking).
========================================================================================
"""
from __future__ import annotations
import itertools, math, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import (
    apply_temperature_scaler, evaluate_panel_across_slate, fit_temperature_scaler,
    make_panel_config, safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import (
    build_j1_feature_matrices, compute_time_weights, load_or_build_j1_clean,
)
from sports.soccer.leagues.japan.j1_league.scripts.j1_btts_deep_optimization_val900 import (
    eval_btts_candidate, solve_structural_btts,
)


def main():
    t0 = time.time()
    clean_df = load_or_build_j1_clean(False)
    _, X57, _ = build_j1_feature_matrices(clean_df)
    n = len(clean_df)
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_bt = ((y_h >= 1) & (y_a >= 1)).astype(int)
    y_h1 = (y_h >= 1).astype(int)
    y_a1 = (y_a >= 1).astype(int)
    y_val_bt = y_bt[n - 1200 : n - 300]

    by = pd.to_numeric(val_df["BTTS_Yes"], errors="coerce").to_numpy(dtype=float)
    bn = pd.to_numeric(val_df["BTTS_No"], errors="coerce").to_numpy(dtype=float)
    mkt_bt = np.array([devig_power_odds([by[i], bn[i]])[0] if (math.isfinite(by[i]) and math.isfinite(bn[i]) and by[i] > 1.01 and bn[i] > 1.01) else np.nan for i in range(len(val_df))])

    oo_all = pd.to_numeric(clean_df["OU25_Over"], errors="coerce").to_numpy(dtype=float)
    ou_all = pd.to_numeric(clean_df["OU25_Under"], errors="coerce").to_numpy(dtype=float)
    mkt_ov_all = np.array([devig_power_odds([oo_all[i], ou_all[i]])[0] if (math.isfinite(oo_all[i]) and math.isfinite(ou_all[i]) and oo_all[i] > 1.01 and ou_all[i] > 1.01) else np.nan for i in range(n)])

    p_sdc_all, lh_all, la_all = solve_structural_btts(clean_df, mkt_ov_all, rho=-0.06)
    mkt_ov_fill = np.where(np.isfinite(mkt_ov_all), mkt_ov_all, 0.496)
    X_cross = np.column_stack([
        X57, p_sdc_all, logit(np.clip(p_sdc_all, 1e-4, 1 - 1e-4)),
        mkt_ov_fill, lh_all, la_all, np.minimum(lh_all, la_all), lh_all * la_all,
    ])

    raw = {"StructDC": [p_sdc_all[fs:fe] for fs, fe in val_folds]}
    for fs, fe in val_folds:
        w30 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=3.0)
        X_tr, X_va = X_cross[:fs], X_cross[fs:fe]
        sc = StandardScaler(); Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)

        # 1. XGB-Fact-Cross
        xh = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=42, n_jobs=4).fit(X_tr, y_h1[:fs], sample_weight=w30)
        xa = xgb.XGBClassifier(n_estimators=180, max_depth=2, min_child_weight=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, eval_metric="logloss", random_state=43, n_jobs=4).fit(X_tr, y_a1[:fs], sample_weight=w30)
        raw.setdefault("XGB-Fact-Cross", []).append(xh.predict_proba(X_va)[:, 1] * xa.predict_proba(X_va)[:, 1])

        # 2. LGB-Fact-Cross
        lh_m = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=4, min_child_samples=45, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_h1[:fs], sample_weight=w30)
        la_m = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=4, min_child_samples=45, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X_tr, y_a1[:fs], sample_weight=w30)
        raw.setdefault("LGB-Fact-Cross", []).append(lh_m.predict_proba(X_va)[:, 1] * la_m.predict_proba(X_va)[:, 1])

        # 3. Cat-Fact-Cross
        ch = CatBoostClassifier(iterations=220, depth=3, learning_rate=0.025, l2_leaf_reg=18.0, random_seed=42, verbose=0, thread_count=4).fit(X_tr, y_h1[:fs], sample_weight=w30)
        ca = CatBoostClassifier(iterations=220, depth=3, learning_rate=0.025, l2_leaf_reg=18.0, random_seed=43, verbose=0, thread_count=4).fit(X_tr, y_a1[:fs], sample_weight=w30)
        raw.setdefault("Cat-Fact-Cross", []).append(ch.predict_proba(X_va)[:, 1] * ca.predict_proba(X_va)[:, 1])

        # 4. ET-Fact-Cross
        eh = ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(X_tr, y_h1[:fs], sample_weight=w30)
        ea = ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(X_tr, y_a1[:fs], sample_weight=w30)
        raw.setdefault("ET-Fact-Cross", []).append(eh.predict_proba(X_va)[:, 1] * ea.predict_proba(X_va)[:, 1])

        # 5. RF-Fact-Cross
        rh = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(X_tr, y_h1[:fs], sample_weight=w30)
        ra = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=43, n_jobs=4).fit(X_tr, y_a1[:fs], sample_weight=w30)
        raw.setdefault("RF-Fact-Cross", []).append(rh.predict_proba(X_va)[:, 1] * ra.predict_proba(X_va)[:, 1])

        # 6. Ridge-Fact-Cross
        glh = LogisticRegression(penalty="l2", C=0.02, max_iter=350, random_state=42).fit(Xs_tr, y_h1[:fs], sample_weight=w30)
        gla = LogisticRegression(penalty="l2", C=0.02, max_iter=350, random_state=43).fit(Xs_tr, y_a1[:fs], sample_weight=w30)
        raw.setdefault("Ridge-Fact-Cross", []).append(glh.predict_proba(Xs_va)[:, 1] * gla.predict_proba(Xs_va)[:, 1])

        # 7. HistGBDT-Fact-Cross
        hh = HistGradientBoostingClassifier(max_iter=150, max_depth=2, min_samples_leaf=45, learning_rate=0.025, l2_regularization=18.0, random_state=42).fit(X_tr, y_h1[:fs], sample_weight=w30)
        ha = HistGradientBoostingClassifier(max_iter=150, max_depth=2, min_samples_leaf=45, learning_rate=0.025, l2_regularization=18.0, random_state=43).fit(X_tr, y_a1[:fs], sample_weight=w30)
        raw.setdefault("Hist-Fact-Cross", []).append(hh.predict_proba(X_va)[:, 1] * ha.predict_proba(X_va)[:, 1])

    print("=== INDIVIDUAL FACTORIZED CROSS-MARKET BTTS SPECIALISTS (900-VAL) ===")
    cal = {}
    for m, arrs in raw.items():
        pr = np.concatenate(arrs)
        res = eval_btts_candidate(m, pr, y_val_bt, by, bn, mkt_bt)
        cal[m] = {"p_btts_yes": apply_temperature_scaler(pr, res["t_opt"])}

    print("\n=== TOP K=4 & K=5 FACTORIZED CROSS-MARKET BTTS CONSENSUS PANELS (900-VAL) ===")
    mk = np.isfinite(mkt_bt)
    bk = float(brier_score_loss(y_val_bt[mk], mkt_bt[mk]))
    lk = float(log_loss(y_val_bt[mk], np.clip(mkt_bt[mk], 1e-4, 1 - 1e-4)))
    names = list(cal.keys())
    cands = []
    for k in [4, 5]:
        for combo in itertools.combinations(names, k):
            p_ens = np.mean([cal[m]["p_btts_yes"] for m in combo], axis=0)
            bm = float(brier_score_loss(y_val_bt[mk], p_ens[mk]))
            lm = float(log_loss(y_val_bt[mk], np.clip(p_ens[mk], 1e-4, 1 - 1e-4)))
            bps = (bm - bk) * 10000.0
            l11 = (bm < bk) and (lm < lk)
            i_y = np.argsort(p_ens[mk])[::-1][:40]; i_n = np.argsort(p_ens[mk])[:40]
            t40y, t40n = 100.0 * float(y_val_bt[mk][i_y].mean()), 100.0 * float((1 - y_val_bt[mk][i_n]).mean())

            panel = make_panel_config(f"K{k}_BT", list(combo))
            evs = evaluate_panel_across_slate(val_df, panel, {m: cal[m] for m in combo}, active_markets=("btts",))["per_market_evals"]["btts"]
            for tf, tl in [("in_opt_a", "Opt A"), ("in_opt_b", "Opt B"), ("in_opt_c", "Opt C")]:
                pnls = np.array([float(e["pnl"]) if e[tf] else 0.0 for e in evs])
                bets = sum(int(e[tf]) for e in evs)
                wins = sum(int(e[tf] and e["result"] == "WON") for e in evs)
                if bets < 25: continue
                cum = np.cumsum(pnls)
                dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
                net = float(pnls.sum())
                f1, f2, f3 = float(pnls[:300].sum()), float(pnls[300:600].sum()), float(pnls[600:].sum())
                cands.append({
                    "k": k, "tl": tl, "bps": round(bps, 1), "l11": l11, "t40y": round(t40y, 1), "t40n": round(t40n, 1),
                    "bets": bets, "sr": round(100*wins/bets, 1), "pnl": round(net, 2), "roi": round(100*net/bets, 2),
                    "dd": round(dd, 2), "calmar": round(net/max(1.0, dd), 2), "folds": [round(f1, 2), round(f2, 2), round(f3, 2)],
                    "pos_f": int(f1>0)+int(f2>0)+int(f3>0), "models": "+".join(combo)
                })
    cands.sort(key=lambda x: (x["l11"], x["pos_f"] == 3, x["calmar"], -x["bps"]), reverse=True)
    for c in cands[:12]:
        print(f"  K{c['k']} {c['tl']:5s} | {c['bps']:+5.1f}b {'L11' if c['l11'] else '   '} | T40 Y={c['t40y']:4.1f}% N={c['t40n']:4.1f}% | {c['bets']:3d}b {c['sr']:4.1f}% | {c['pnl']:+6.2f}u ({c['roi']:+5.1f}%) | DD {c['dd']:5.2f}u | {c['folds']} | {c['models']}")
    print(f"\n✅ Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
