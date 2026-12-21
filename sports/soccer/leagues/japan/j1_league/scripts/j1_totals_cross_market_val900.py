"""
sports/soccer/leagues/japan/j1_league/scripts/j1_totals_cross_market_val900.py
========================================================================================
Japan J1 League — Mirror-Image Cross-Market Totals Optimization (900-Val ONLY)
========================================================================================
Solves exact Dixon-Coles (lh, la) matching pre-match 1X2 AND pre-match BTTS odds
(ZERO OU2.5 odds used!) -> extracts Structural P_struct(Over 2.5 | 1X2, BTTS) +
implied (lh, la, lh+la), then tests all top Glossary models on [X75_J1 + StructDC_BTTS]
strictly on 3-Fold Expanding 900-Val (ZERO test_slate_300 peeking).
========================================================================================
"""
from __future__ import annotations
import itertools, math, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

warnings.filterwarnings("ignore")
WORKSPACE_ROOT = Path("d:/Project/Desk")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.consensus_engine import (
    apply_temperature_scaler, evaluate_panel_across_slate, fit_temperature_scaler,
    make_panel_config, safe_float,
)
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix, devig_power_odds, extract_1x2_from_matrix,
)
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import (
    build_j1_feature_matrices, compute_time_weights, lambdas_to_probs, load_or_build_j1_clean,
)


def solve_structural_totals_from_1x2_btts(clean_df: pd.DataFrame, rho: float = -0.06):
    """Solves (lh, la) jointly matching devigged 1X2 and devigged BTTS (ZERO OU2.5 odds!)."""
    n = len(clean_df)
    p_ov_sdc = np.full(n, 0.496, dtype=float)
    lh_arr = np.full(n, 1.40, dtype=float)
    la_arr = np.full(n, 1.20, dtype=float)
    mkt_bt_arr = np.full(n, 0.515, dtype=float)

    for i, (_, r) in enumerate(clean_df.iterrows()):
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        has_1x2 = all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2))
        has_bt = math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01
        p1, px, p2 = devig_power_odds([o1, ox, o2]) if has_1x2 else (0.43, 0.25, 0.32)
        pbt = float(devig_power_odds([by, bn])[0]) if has_bt else 0.515
        mkt_bt_arr[i] = pbt

        if has_1x2 and has_bt:
            def _loss(xy):
                lh = float(np.clip(xy[0], 0.20, 4.20))
                la = float(np.clip(xy[1], 0.20, 4.20))
                mc = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
                ph, pd_, pa, _, _ = extract_1x2_from_matrix(mc)
                xi, yi = np.indices(mc.shape)
                pb = float(mc[(xi >= 1) & (yi >= 1)].sum())
                return (ph - p1) ** 2 + (pa - p2) ** 2 + 0.5 * (pd_ - px) ** 2 + 2.5 * (pb - pbt) ** 2
            init_tot = float(np.clip(1.6 + 2.0 * pbt, 1.8, 3.8))
            sh = float(np.clip(p1 + 0.5 * px, 0.20, 0.80))
            opt = minimize(_loss, [init_tot * sh, init_tot * (1.0 - sh)], method="Nelder-Mead", options={"maxiter": 70})
            lh = float(np.clip(opt.x[0], 0.20, 4.20))
            la = float(np.clip(opt.x[1], 0.20, 4.20))
        else:
            lh, la = 1.40, 1.20

        mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=9)
        xi, yi = np.indices(mat.shape)
        p_ov_sdc[i] = float(mat[(xi + yi) >= 3].sum())
        lh_arr[i], la_arr[i] = lh, la

    return p_ov_sdc, lh_arr, la_arr, mkt_bt_arr


def eval_tot_cand(name, p_raw, y_ov, oo, ou, mkt_ov):
    t_opt = float(np.clip(fit_temperature_scaler(p_raw, y_ov), 0.65, 1.55))
    p_cal = apply_temperature_scaler(p_raw, t_opt)
    mk = np.isfinite(mkt_ov)
    bm = float(brier_score_loss(y_ov[mk], p_cal[mk]))
    bk = float(brier_score_loss(y_ov[mk], mkt_ov[mk]))
    lm = float(log_loss(y_ov[mk], np.clip(p_cal[mk], 1e-4, 1 - 1e-4)))
    lk = float(log_loss(y_ov[mk], np.clip(mkt_ov[mk], 1e-4, 1 - 1e-4)))
    bps = (bm - bk) * 10000.0
    l11 = (bm < bk) and (lm < lk)
    pm, yt = p_cal[mk], y_ov[mk]
    i_o = np.argsort(pm)[::-1][:40]; i_u = np.argsort(pm)[:40]
    t40_o, t40_u = 100.0 * float(yt[i_o].mean()), 100.0 * float((1 - yt[i_u]).mean())

    pnls = np.zeros(len(y_ov))
    bets = wins = 0
    for i in range(len(y_ov)):
        po, pu = p_cal[i], 1.0 - p_cal[i]
        eo = po * oo[i] if (math.isfinite(oo[i]) and oo[i] >= 1.50 and po >= 0.50) else -1.0
        eu = pu * ou[i] if (math.isfinite(ou[i]) and ou[i] >= 1.50 and pu >= 0.50) else -1.0
        if max(eo, eu) >= 1.05:
            bets += 1
            if eo >= eu:
                if y_ov[i] == 1: wins += 1; pnls[i] = oo[i] - 1.0
                else: pnls[i] = -1.0
            else:
                if y_ov[i] == 0: wins += 1; pnls[i] = ou[i] - 1.0
                else: pnls[i] = -1.0
    cum = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum)) if bets else 0.0
    net = float(pnls.sum())
    f1, f2, f3 = float(pnls[:300].sum()), float(pnls[300:600].sum()), float(pnls[600:].sum())
    print(f"  {name:<26} | {bm:.5f} ({bps:+5.1f}b) {'L11' if l11 else '   '} | T40 O={t40_o:4.1f}% U={t40_u:4.1f}% | [{100*p_cal.min():4.1f}..{100*p_cal.max():4.1f}] | {bets:3d}b {100*wins/max(1,bets):4.1f}% {net:+6.2f}u ({100*net/max(1,bets):+5.1f}%) DD {dd:5.2f}u {[round(f1,1), round(f2,1), round(f3,1)]}")
    return p_cal, t_opt, bps, l11


def main():
    t0 = time.time()
    print("=" * 136)
    print("🇯🇵 JAPAN J1 LEAGUE — CROSS-MARKET (1X2 + BTTS) STRUCTURAL TOTALS OPTIMIZATION (900-VAL ONLY)")
    print("=" * 136)

    clean_df = load_or_build_j1_clean(False)
    _, X57, X75 = build_j1_feature_matrices(clean_df)
    n = len(clean_df)
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : n - 300].copy().reset_index(drop=True)

    y_h = clean_df["FT_HomeScore"].values.astype(float)
    y_a = clean_df["FT_AwayScore"].values.astype(float)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    y_val_ov = y_ov[n - 1200 : n - 300]

    oo = pd.to_numeric(val_df["OU25_Over"], errors="coerce").to_numpy(dtype=float)
    ou = pd.to_numeric(val_df["OU25_Under"], errors="coerce").to_numpy(dtype=float)
    mkt_ov = np.array([devig_power_odds([oo[i], ou[i]])[0] if (math.isfinite(oo[i]) and math.isfinite(ou[i]) and oo[i] > 1.01 and ou[i] > 1.01) else np.nan for i in range(len(val_df))])
    mk = np.isfinite(mkt_ov)
    bk = float(brier_score_loss(y_val_ov[mk], mkt_ov[mk]))
    lk = float(log_loss(y_val_ov[mk], np.clip(mkt_ov[mk], 1e-4, 1 - 1e-4)))
    i_mo = np.argsort(mkt_ov[mk])[::-1][:40]; i_mu = np.argsort(mkt_ov[mk])[:40]
    print(f"  BENCHMARK — Closing OU2.5  | {bk:.5f} ( +0.0b)     | T40 O={100*y_val_ov[mk][i_mo].mean():4.1f}% U={100*(1-y_val_ov[mk][i_mu]).mean():4.1f}% | [{100*mkt_ov[mk].min():4.1f}..{100*mkt_ov[mk].max():4.1f}]")

    p_ov_sdc, lh_b, la_b, mkt_bt = solve_structural_totals_from_1x2_btts(clean_df, rho=-0.06)
    X_cross = np.column_stack([
        X75, p_ov_sdc, logit(np.clip(p_ov_sdc, 1e-4, 1 - 1e-4)),
        mkt_bt, lh_b, la_b, lh_b + la_b, np.abs(lh_b - la_b),
    ])

    raw = {"StructDC(1X2+BTTS)": [p_ov_sdc[fs:fe] for fs, fe in val_folds]}
    for fs, fe in val_folds:
        w20 = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], clean_df.iloc[fs - 1]["Date_Clean"], half_life_years=2.0)
        X_tr, X_va = X_cross[:fs], X_cross[fs:fe]
        sc = StandardScaler(); Xs_tr, Xs_va = sc.fit_transform(X_tr), sc.transform(X_va)

        # 1. LGB-Pois-Cross
        mh = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, min_child_samples=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=4.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_h[:fs], sample_weight=w20)
        ma = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, min_child_samples=25, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=4.0, reg_alpha=1.0, random_state=43, n_jobs=4, verbose=-1).fit(X_tr, y_a[:fs], sample_weight=w20)
        raw.setdefault("LGB-Pois-Cross", []).append(lambdas_to_probs(mh.predict(X_va), ma.predict(X_va), rho=-0.06)["p_over25"])

        # 2. XGB-Pois-Cross
        xh = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=20, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=12.0, reg_alpha=1.0, random_state=42, n_jobs=4).fit(X_tr, y_h[:fs], sample_weight=w20)
        xa = xgb.XGBRegressor(objective="count:poisson", n_estimators=200, max_depth=2, min_child_weight=20, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=12.0, reg_alpha=1.0, random_state=43, n_jobs=4).fit(X_tr, y_a[:fs], sample_weight=w20)
        raw.setdefault("XGB-Pois-Cross", []).append(lambdas_to_probs(xh.predict(X_va), xa.predict(X_va), rho=-0.06)["p_over25"])

        # 3. Cat-Pois-Cross
        ch = CatBoostRegressor(loss_function="Poisson", iterations=240, depth=3, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=42, verbose=0, thread_count=4).fit(X_tr, y_h[:fs], sample_weight=w20)
        ca = CatBoostRegressor(loss_function="Poisson", iterations=240, depth=3, learning_rate=0.025, l2_leaf_reg=15.0, random_seed=43, verbose=0, thread_count=4).fit(X_tr, y_a[:fs], sample_weight=w20)
        raw.setdefault("Cat-Pois-Cross", []).append(lambdas_to_probs(ch.predict(X_va), ca.predict(X_va), rho=-0.06)["p_over25"])

        # 4. HistGBDT-Cross
        hg = HistGradientBoostingClassifier(max_iter=160, max_depth=2, min_samples_leaf=45, learning_rate=0.025, l2_regularization=15.0, random_state=42).fit(X_tr, y_ov[:fs], sample_weight=w20)
        raw.setdefault("HistGBDT-Cross", []).append(hg.predict_proba(X_va)[:, 1])

        # 5. LGB-Bin-Cross
        lb = lgb.LGBMClassifier(n_estimators=180, max_depth=2, num_leaves=4, min_child_samples=45, learning_rate=0.025, subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=1.0, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_ov[:fs], sample_weight=w20)
        raw.setdefault("LGB-Bin-Cross", []).append(lb.predict_proba(X_va)[:, 1])

        # 6. Cat-Bin-Cross
        cb = CatBoostClassifier(iterations=220, depth=3, learning_rate=0.025, l2_leaf_reg=18.0, random_seed=42, verbose=0, thread_count=4).fit(X_tr, y_ov[:fs], sample_weight=w20)
        raw.setdefault("Cat-Bin-Cross", []).append(cb.predict_proba(X_va)[:, 1])

        # 7. ET-Cross & RF-Cross
        et = ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(X_tr, y_ov[:fs], sample_weight=w20)
        raw.setdefault("ET-Cross", []).append(et.predict_proba(X_va)[:, 1])
        rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, max_features="sqrt", random_state=42, n_jobs=4).fit(X_tr, y_ov[:fs], sample_weight=w20)
        raw.setdefault("RF-Cross", []).append(rf.predict_proba(X_va)[:, 1])

        # 8. ElasticNet-Cross
        en = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.35, C=0.02, max_iter=350, random_state=42).fit(Xs_tr, y_ov[:fs], sample_weight=w20)
        raw.setdefault("ElasticNet-Cross", []).append(en.predict_proba(Xs_va)[:, 1])

    print("\n=== INDIVIDUAL CROSS-MARKET TOTALS SPECIALISTS (900-VAL) ===")
    cal = {}
    for m, arrs in raw.items():
        pc, _, _, _ = eval_tot_cand(m, np.concatenate(arrs), y_val_ov, oo, ou, mkt_ov)
        cal[m] = {"p_over25": pc}

    print("\n=== TOP K=4 CROSS-MARKET TOTALS PANELS (900-VAL) ===")
    cands = []
    for combo in itertools.combinations(list(cal.keys()), 4):
        p_ens = np.mean([cal[m]["p_over25"] for m in combo], axis=0)
        bm = float(brier_score_loss(y_val_ov[mk], p_ens[mk]))
        lm = float(log_loss(y_val_ov[mk], np.clip(p_ens[mk], 1e-4, 1 - 1e-4)))
        bps = (bm - bk) * 10000.0
        l11 = (bm < bk) and (lm < lk)
        io = np.argsort(p_ens[mk])[::-1][:40]; iu = np.argsort(p_ens[mk])[:40]
        t40o, t40u = 100.0 * float(y_val_ov[mk][io].mean()), 100.0 * float((1 - y_val_ov[mk][iu]).mean())
        panel = make_panel_config("K4_Tot_C", list(combo))
        evs = evaluate_panel_across_slate(val_df, panel, {m: cal[m] for m in combo}, active_markets=("totals",))["per_market_evals"]["totals"]
        for tf, tl in [("in_opt_a", "Opt A"), ("in_opt_b", "Opt B")]:
            pnls = np.array([float(e["pnl"]) if e[tf] else 0.0 for e in evs])
            bets = sum(int(e[tf]) for e in evs); wins = sum(int(e[tf] and e["result"] == "WON") for e in evs)
            if bets < 30: continue
            cum = np.cumsum(pnls); dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
            net = float(pnls.sum())
            f1, f2, f3 = float(pnls[:300].sum()), float(pnls[300:600].sum()), float(pnls[600:].sum())
            cands.append({
                "tl": tl, "bps": round(bps, 1), "l11": l11, "t40o": round(t40o, 1), "t40u": round(t40u, 1),
                "bets": bets, "sr": round(100*wins/bets, 1), "pnl": round(net, 2), "roi": round(100*net/bets, 2),
                "dd": round(dd, 2), "calmar": round(net/max(1.0, dd), 2), "folds": [round(f1, 1), round(f2, 1), round(f3, 1)],
                "pos_f": int(f1>0)+int(f2>0)+int(f3>0), "models": "+".join(combo)
            })
    cands.sort(key=lambda x: (x["l11"], x["pos_f"] == 3, -x["bps"], x["calmar"]), reverse=True)
    for c in cands[:10]:
        print(f"  K4 {c['tl']:5s} | {c['bps']:+5.1f}b {'L11' if c['l11'] else '   '} | T40 O={c['t40o']:4.1f}% U={c['t40u']:4.1f}% | {c['bets']:3d}b {c['sr']:4.1f}% | {c['pnl']:+6.2f}u ({c['roi']:+5.1f}%) | DD {c['dd']:5.2f}u | {c['folds']} | {c['models']}")
    print(f"\n✅ Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
