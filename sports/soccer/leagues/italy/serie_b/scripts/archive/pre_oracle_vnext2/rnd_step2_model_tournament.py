"""
sports/soccer/leagues/italy/serie_b/scripts/rnd_step2_model_tournament.py
========================================================================================
Step 2 — Italy Serie B Full Model Glossary Tournament (STRICTLY 900-MATCH VALIDATION)
========================================================================================
ZERO TEST SNOOPING (Law 1): test_slate_300.csv (last 300 matches) is NEVER touched!
Benchmarks 14 orthogonal model families across 3 expanding chronological folds
(900 OOS Validation matches) on Totals (O/U 2.5), BTTS (Yes/No), and Double Chance (1X/X2).
========================================================================================
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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
    DEFAULT_MARKET_GATES,
    apply_temperature_scaler,
    fit_temperature_scaler,
    safe_float,
)
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    calculate_dutch_1x2,
    devig_power_odds,
    extract_1x2_from_matrix,
)
from sports.soccer.leagues.italy.run_italy_consensus_pipeline import build_enriched_italy_features
from sports.soccer.scripts.ingest_football_data_uk import merge_fduk_with_historical

FDUK_PARQUET = WORKSPACE_ROOT / "sports/soccer/data/football_data_uk/football_data_uk_master.parquet"
SERIE_B_DIR = WORKSPACE_ROOT / "sports/soccer/leagues/italy/serie_b"
DATA_DIR = SERIE_B_DIR / "data"
REPORTS_DIR = SERIE_B_DIR / "reports"

SERIE_B_FDUK_ALIASES = {
    "Entella": "Virtus Entella",
    "L.R. Vicenza": "Vicenza",
}


def load_serie_b_merged() -> Tuple[pd.DataFrame, pd.DataFrame]:
    clean_df = pd.read_csv(DATA_DIR / "serie_b_clean.csv", low_memory=False)
    clean_df["Date_Clean"] = pd.to_datetime(clean_df["Date_Clean"])
    clean_df = clean_df.sort_values("Date_Clean").reset_index(drop=True)

    fduk = pd.read_parquet(FDUK_PARQUET)
    fduk_i2 = fduk[fduk["Div"] == "I2"].copy()

    # Apply Serie B alias harmonization strictly on a temporary merge copy
    tmp_df = clean_df.copy()
    tmp_df["HomeTeam"] = tmp_df["HomeTeam"].replace(SERIE_B_FDUK_ALIASES)
    tmp_df["AwayTeam"] = tmp_df["AwayTeam"].replace(SERIE_B_FDUK_ALIASES)
    merged_df, stats_m = merge_fduk_with_historical(tmp_df, fduk_i2)
    # Restore canonical team names
    merged_df["HomeTeam"] = clean_df["HomeTeam"].values
    merged_df["AwayTeam"] = clean_df["AwayTeam"].values
    print(f"  [Data] Serie B loaded: {len(clean_df)} rows | FDUK I2 matched: {stats_m['matched_exact'] + stats_m['matched_tol_1d']}/{stats_m['total_hist_rows']}")
    return clean_df, merged_df


def lambdas_to_probs(lh: np.ndarray, la: np.ndarray, rho: float) -> Dict[str, np.ndarray]:
    n = len(lh)
    p_ov, p_bt, p_1x, p_x2 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        mat = build_dixon_coles_matrix(float(np.clip(lh[i], 0.15, 4.5)), float(np.clip(la[i], 0.15, 4.5)), rho=rho, max_goals=8)
        xi, yi = np.indices(mat.shape)
        p_ov[i] = float(np.sum(mat[(xi + yi) >= 3]))
        p_bt[i] = float(np.sum(mat[(xi >= 1) & (yi >= 1)]))
        _, _, _, p1x, px2 = extract_1x2_from_matrix(mat)
        p_1x[i], p_x2[i] = p1x, px2
    return {
        "p_over25": np.clip(p_ov, 1e-4, 1 - 1e-4),
        "p_btts_yes": np.clip(p_bt, 1e-4, 1 - 1e-4),
        "p_1x": np.clip(p_1x, 1e-4, 1 - 1e-4),
        "p_x2": np.clip(p_x2, 1e-4, 1 - 1e-4),
    }


def compute_time_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life_years: float = 2.0) -> np.ndarray:
    age_days = np.maximum(0.0, (ref_date - dates).dt.days.values.astype(float))
    return np.exp(-math.log(2.0) * age_days / (half_life_years * 365.25))


def eval_single_model_betting(df_val: pd.DataFrame, probs: Dict[str, np.ndarray], market: str) -> dict:
    gate = DEFAULT_MARKET_GATES[market]
    pnls, wins, bets = [], 0, 0
    for i in range(len(df_val)):
        r = df_val.iloc[i]
        hg, ag = int(r["FT_HomeScore"]), int(r["FT_AwayScore"])
        if market == "totals":
            o1, o2 = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
            p1, p2 = float(probs["p_over25"][i]), float(1.0 - probs["p_over25"][i])
            y1 = (hg + ag) >= 3
        elif market == "btts":
            o1, o2 = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
            p1, p2 = float(probs["p_btts_yes"][i]), float(1.0 - probs["p_btts_yes"][i])
            y1 = (hg >= 1) and (ag >= 1)
        else:
            o1, o2 = safe_float(r.get("DC_FT_1X")), safe_float(r.get("DC_FT_X2"))
            o_h, o_d, o_a = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
            if not math.isfinite(o1) and math.isfinite(o_h) and math.isfinite(o_d):
                o1, _, _ = calculate_dutch_1x2(o_h, o_d)
            if not math.isfinite(o2) and math.isfinite(o_a) and math.isfinite(o_d):
                o2, _, _ = calculate_dutch_1x2(o_a, o_d)
            p1, p2 = float(probs["p_1x"][i]), float(probs["p_x2"][i])
            y1 = hg >= ag
        if not (math.isfinite(o1) and math.isfinite(o2) and o1 > 1.0 and o2 > 1.0):
            continue
        ev1, ev2 = p1 * o1, p2 * o2
        c1 = (p1 >= gate.prob_floor) and (ev1 >= gate.min_ev_ratio) and (o1 >= gate.min_odds)
        c2 = (p2 >= gate.prob_floor) and (ev2 >= gate.min_ev_ratio) and (o2 >= gate.min_odds)
        if not (c1 or c2):
            continue
        if c1 and (not c2 or ev1 >= ev2):
            won = y1
            odd = o1
        else:
            won = (not y1) if market != "dc" else (ag >= hg)
            odd = o2
        bets += 1
        wins += int(won)
        pnls.append((odd - 1.0) if won else -1.0)
    if bets == 0:
        return {"bets": 0, "sr": 0.0, "pnl": 0.0, "roi": 0.0, "dd": 0.0}
    cum = np.cumsum(pnls)
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum))
    net = float(cum[-1])
    return {
        "bets": bets,
        "sr": round(wins / bets * 100.0, 2),
        "pnl": round(net, 2),
        "roi": round(net / bets * 100.0, 2),
        "dd": round(dd, 2),
    }


def main():
    t0 = time.time()
    print("=" * 116)
    print("🏛️  STEP 2: ITALY SERIE B — FULL 14-MODEL GLOSSARY TOURNAMENT (STRICTLY 900-MATCH EXPANDING VALIDATION)")
    print("=" * 116)

    clean_df, merged_df = load_serie_b_merged()
    X69 = build_enriched_italy_features(merged_df, league_size=20)
    X69 = np.nan_to_num(X69, nan=0.0, posinf=0.0, neginf=0.0)

    n = len(clean_df)
    test_start = n - 300
    val_folds = [(n - 1200, n - 900), (n - 900, n - 600), (n - 600, n - 300)]
    val_df = clean_df.iloc[n - 1200 : test_start].copy().reset_index(drop=True)

    y_all_h = clean_df["FT_HomeScore"].values.astype(float)
    y_all_a = clean_df["FT_AwayScore"].values.astype(float)
    y_all_ov = ((y_all_h + y_all_a) >= 3).astype(int)
    y_all_bt = ((y_all_h >= 1) & (y_all_a >= 1)).astype(int)
    y_all_1x = (y_all_h >= y_all_a).astype(int)
    y_all_x2 = (y_all_a >= y_all_h).astype(int)

    models = [
        "Dixon-Coles MLE",
        "Independent Poisson",
        "XGB-Poisson",
        "XGB-Binary",
        "LGB-Poisson",
        "LGB-Binary",
        "CatBoost-Poisson",
        "CatBoost-Binary",
        "ExtraTrees",
        "RandomForest",
        "ElasticNet",
        "Ridge-Logit",
        "Calibrated-SVM",
        "MLP-Neural",
    ]
    preds = {m: {"p_over25": [], "p_btts_yes": [], "p_1x": [], "p_x2": []} for m in models}

    for fold_idx, (fs, fe) in enumerate(val_folds, 1):
        tf = time.time()
        print(f"\n  [Fold {fold_idx}/3] Train: 0..{fs} | Val: {fs}..{fe} ({clean_df.iloc[fs]['Date_Clean'].date()} -> {clean_df.iloc[fe-1]['Date_Clean'].date()})")
        X_tr, X_va = X69[:fs], X69[fs:fe]
        ref_dt = clean_df.iloc[fs - 1]["Date_Clean"]
        w_tr = compute_time_weights(clean_df.iloc[:fs]["Date_Clean"], ref_dt, half_life_years=2.0)

        # 1. Dixon-Coles MLE (refit every 60 matches inside fold) & 2. Independent Poisson (rho=0)
        dc_lh, dc_la = np.zeros(fe - fs), np.zeros(fe - fs)
        rho_fold = -0.08
        for step_s in range(fs, fe, 60):
            step_e = min(fe, step_s + 60)
            tr_sl = clean_df.iloc[:step_s]
            dc = TimeDecayedDixonColesMLE(xi=0.0018, l2_reg=1.8).fit(
                tr_sl["HomeTeam"].values,
                tr_sl["AwayTeam"].values,
                tr_sl["FT_HomeScore"].values,
                tr_sl["FT_AwayScore"].values,
                tr_sl["Date_Clean"],
            )
            rho_fold = float(dc.rho_)
            for k_i, idx in enumerate(range(step_s, step_e)):
                lh_i, la_i = dc.predict_rates(str(clean_df.iloc[idx]["HomeTeam"]), str(clean_df.iloc[idx]["AwayTeam"]))
                dc_lh[step_s - fs + k_i] = lh_i
                dc_la[step_s - fs + k_i] = la_i
        dc_p = lambdas_to_probs(dc_lh, dc_la, rho=rho_fold)
        ip_p = lambdas_to_probs(dc_lh, dc_la, rho=0.0)
        for k in preds["Dixon-Coles MLE"]:
            preds["Dixon-Coles MLE"][k].append(dc_p[k])
            preds["Independent Poisson"][k].append(ip_p[k])

        # 3. XGB-Poisson
        xp_h = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4)
        xp_a = xgb.XGBRegressor(objective="count:poisson", n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4)
        xp_h.fit(X_tr, y_all_h[:fs], sample_weight=w_tr)
        xp_a.fit(X_tr, y_all_a[:fs], sample_weight=w_tr)
        xp_p = lambdas_to_probs(xp_h.predict(X_va), xp_a.predict(X_va), rho=rho_fold)
        for k in preds["XGB-Poisson"]:
            preds["XGB-Poisson"][k].append(xp_p[k])

        # 4. XGB-Binary
        for key, y_tr in [("p_over25", y_all_ov[:fs]), ("p_btts_yes", y_all_bt[:fs]), ("p_1x", y_all_1x[:fs]), ("p_x2", y_all_x2[:fs])]:
            clf = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, eval_metric="logloss", random_state=42, n_jobs=4)
            clf.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["XGB-Binary"][key].append(clf.predict_proba(X_va)[:, 1])

        # 5. LGB-Poisson
        lp_h = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1)
        lp_a = lgb.LGBMRegressor(objective="poisson", n_estimators=220, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=43, n_jobs=4, verbose=-1)
        lp_h.fit(X_tr, y_all_h[:fs], sample_weight=w_tr)
        lp_a.fit(X_tr, y_all_a[:fs], sample_weight=w_tr)
        lp_p = lambdas_to_probs(lp_h.predict(X_va), lp_a.predict(X_va), rho=rho_fold)
        for k in preds["LGB-Poisson"]:
            preds["LGB-Poisson"][k].append(lp_p[k])

        # 6. LGB-Binary
        for key, y_tr in [("p_over25", y_all_ov[:fs]), ("p_btts_yes", y_all_bt[:fs]), ("p_1x", y_all_1x[:fs]), ("p_x2", y_all_x2[:fs])]:
            clf = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=4.0, random_state=42, n_jobs=4, verbose=-1)
            clf.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["LGB-Binary"][key].append(clf.predict_proba(X_va)[:, 1])

        # 7. CatBoost-Poisson
        cp_h = CatBoostRegressor(loss_function="Poisson", iterations=300, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
        cp_a = CatBoostRegressor(loss_function="Poisson", iterations=300, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=43, verbose=0, thread_count=4)
        cp_h.fit(X_tr, y_all_h[:fs], sample_weight=w_tr)
        cp_a.fit(X_tr, y_all_a[:fs], sample_weight=w_tr)
        cp_p = lambdas_to_probs(cp_h.predict(X_va), cp_a.predict(X_va), rho=rho_fold)
        for k in preds["CatBoost-Poisson"]:
            preds["CatBoost-Poisson"][k].append(cp_p[k])

        # 8. CatBoost-Binary
        for key, y_tr in [("p_over25", y_all_ov[:fs]), ("p_btts_yes", y_all_bt[:fs]), ("p_1x", y_all_1x[:fs]), ("p_x2", y_all_x2[:fs])]:
            clf = CatBoostClassifier(loss_function="Logloss", iterations=280, depth=4, learning_rate=0.03, l2_leaf_reg=6.0, random_seed=42, verbose=0, thread_count=4)
            clf.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["CatBoost-Binary"][key].append(clf.predict_proba(X_va)[:, 1])

        # 9. ExtraTrees & 10. RandomForest
        for key, y_tr in [("p_over25", y_all_ov[:fs]), ("p_btts_yes", y_all_bt[:fs]), ("p_1x", y_all_1x[:fs]), ("p_x2", y_all_x2[:fs])]:
            et = ExtraTreesClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
            et.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["ExtraTrees"][key].append(et.predict_proba(X_va)[:, 1])

            rf = RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=18, max_features="sqrt", random_state=42, n_jobs=4)
            rf.fit(X_tr, y_tr, sample_weight=w_tr)
            preds["RandomForest"][key].append(rf.predict_proba(X_va)[:, 1])

        # Scaled features for Linear / SVM / MLP
        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(X_tr)
        Xs_va = scaler.transform(X_va)

        # 11. ElasticNet, 12. Ridge-Logit, 13. Calibrated-SVM, 14. MLP-Neural
        for key, y_tr in [("p_over25", y_all_ov[:fs]), ("p_btts_yes", y_all_bt[:fs]), ("p_1x", y_all_1x[:fs]), ("p_x2", y_all_x2[:fs])]:
            en = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.35, C=0.08, max_iter=350, random_state=42)
            en.fit(Xs_tr, y_tr, sample_weight=w_tr)
            preds["ElasticNet"][key].append(en.predict_proba(Xs_va)[:, 1])

            rl = LogisticRegression(penalty="l2", C=0.04, max_iter=350, random_state=42)
            rl.fit(Xs_tr, y_tr, sample_weight=w_tr)
            preds["Ridge-Logit"][key].append(rl.predict_proba(Xs_va)[:, 1])

            # Subsample last 3500 rows for RBF-SVM speed
            svm_s = max(0, fs - 3500)
            svm = CalibratedClassifierCV(SVC(C=0.5, kernel="rbf", gamma="scale", random_state=42), method="sigmoid", cv=3)
            svm.fit(Xs_tr[svm_s:], y_tr[svm_s:])
            preds["Calibrated-SVM"][key].append(svm.predict_proba(Xs_va)[:, 1])

            mlp = MLPClassifier(hidden_layer_sizes=(48, 24), alpha=1.2, max_iter=200, early_stopping=True, random_state=42)
            mlp.fit(Xs_tr, y_tr)
            preds["MLP-Neural"][key].append(mlp.predict_proba(Xs_va)[:, 1])

        print(f"    Fold {fold_idx} finished in {time.time()-tf:.1f}s (rho={rho_fold:.3f})")

    # Concatenate 900-Val predictions
    val_preds = {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in preds.items()}

    # Compute Market devigged benchmarks on 900-Val
    y_val_ov = y_all_ov[n - 1200 : test_start]
    y_val_bt = y_all_bt[n - 1200 : test_start]
    y_val_1x = y_all_1x[n - 1200 : test_start]
    y_val_x2 = y_all_x2[n - 1200 : test_start]

    mkt = {"p_over25": [], "p_btts_yes": [], "p_1x": [], "p_x2": []}
    for _, r in val_df.iterrows():
        ov, un = safe_float(r.get("OU25_Over")), safe_float(r.get("OU25_Under"))
        by, bn = safe_float(r.get("BTTS_Yes")), safe_float(r.get("BTTS_No"))
        o1, ox, o2 = safe_float(r.get("FT_HomeOdds")), safe_float(r.get("FT_DrawOdds")), safe_float(r.get("FT_AwayOdds"))
        mkt["p_over25"].append(devig_power_odds([ov, un])[0] if math.isfinite(ov) and math.isfinite(un) and ov > 1.01 and un > 1.01 else np.nan)
        mkt["p_btts_yes"].append(devig_power_odds([by, bn])[0] if math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01 else np.nan)
        if math.isfinite(o1) and math.isfinite(ox) and math.isfinite(o2) and o1 > 1.01 and ox > 1.01 and o2 > 1.01:
            p1, px, p2 = devig_power_odds([o1, ox, o2])
            mkt["p_1x"].append(p1 + px)
            mkt["p_x2"].append(p2 + px)
        else:
            mkt["p_1x"].append(np.nan)
            mkt["p_x2"].append(np.nan)
    mkt = {k: np.array(v) for k, v in mkt.items()}

    # Evaluate every model across Totals, BTTS, DC (raw + temp-scaled)
    rows = []
    targets = [
        ("Totals O/U 2.5", "totals", "p_over25", y_val_ov),
        ("BTTS Yes/No", "btts", "p_btts_yes", y_val_bt),
        ("DC 1X", "dc", "p_1x", y_val_1x),
        ("DC X2", "dc", "p_x2", y_val_x2),
    ]

    for mkt_lbl, mkt_key, pkey, ya in targets:
        mk = np.isfinite(mkt[pkey])
        bk = brier_score_loss(ya[mk], mkt[pkey][mk])
        lk = log_loss(ya[mk], np.clip(mkt[pkey][mk], 1e-4, 1 - 1e-4))
        print(f"\n  ==================== {mkt_lbl} (N={int(mk.sum())} | Market Brier={bk:.4f}, LL={lk:.4f}) ====================")
        print(f"  {'Model':<22} | {'Brier':>7} {'Diff(bps)':>9} | {'LogLoss':>7} {'Law11':>6} | {'T_opt':>5} | {'Bets':>4} {'SR%':>6} {'PnL':>8} {'ROI%':>7} {'DD':>6}")
        print("  " + "-" * 108)
        for m in models:
            p_raw = val_preds[m][pkey]
            t_opt = float(np.clip(fit_temperature_scaler(p_raw, ya), 0.70, 1.35))
            p_cal = apply_temperature_scaler(p_raw, t_opt)
            bm = brier_score_loss(ya[mk], p_cal[mk])
            lm = log_loss(ya[mk], np.clip(p_cal[mk], 1e-4, 1 - 1e-4))
            diff_bps = (bm - bk) * 10000.0
            beats = (bm < bk) and (lm < lk)

            cal_dict = dict(val_preds[m])
            cal_dict[pkey] = p_cal
            if mkt_key in ("totals", "btts"):
                bt_res = eval_single_model_betting(val_df, cal_dict, mkt_key)
            elif pkey == "p_1x":
                # score combined DC once on p_1x row
                t_x2 = float(np.clip(fit_temperature_scaler(val_preds[m]["p_x2"], y_val_x2), 0.70, 1.35))
                cal_dict["p_x2"] = apply_temperature_scaler(val_preds[m]["p_x2"], t_x2)
                bt_res = eval_single_model_betting(val_df, cal_dict, "dc")
            else:
                bt_res = {"bets": 0, "sr": 0.0, "pnl": 0.0, "roi": 0.0, "dd": 0.0}

            print(
                f"  {m:<22} | {bm:7.4f} {diff_bps:+9.1f} | {lm:7.4f} {'PASS' if beats else 'NO':>6} | {t_opt:5.2f} | "
                f"{bt_res['bets']:4d} {bt_res['sr']:5.1f}% {bt_res['pnl']:+8.2f}u {bt_res['roi']:+6.2f}% {bt_res['dd']:5.2f}u"
            )
            rows.append({
                "Market": mkt_lbl, "Model": m, "N": int(mk.sum()),
                "Brier_Mod": round(bm, 5), "Brier_Mkt": round(bk, 5), "Brier_Diff_bps": round(diff_bps, 1),
                "LL_Mod": round(lm, 5), "LL_Mkt": round(lk, 5), "Law11_Pass": beats,
                "T_opt": round(t_opt, 3),
                "Val_Bets": bt_res["bets"], "Val_SR": bt_res["sr"],
                "Val_PnL": bt_res["pnl"], "Val_ROI": bt_res["roi"], "Val_DD": bt_res["dd"],
            })

    out_csv = REPORTS_DIR / "rnd_step2_model_tournament_val900.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n  ✅ Saved 900-Val Model Tournament to {out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
