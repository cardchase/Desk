import math, sys, numpy as np, pandas as pd
sys.path.insert(0, 'd:/Project/Desk')
from sports.soccer.engine.consensus_engine import apply_temperature_scaler, evaluate_panel_across_slate, fit_temperature_scaler, make_panel_config, safe_float
from sports.soccer.engine.scoreline_harmonizer import devig_power_odds
from sports.soccer.leagues.japan.j1_league.scripts.j1_data_and_features import build_j1_feature_matrices, load_or_build_j1_clean
from sports.soccer.leagues.japan.j1_league.scripts.run_j1_league_champion import TOT_MODELS, fit_predict_totals_fold

df = load_or_build_j1_clean(False)
_, X57, X75 = build_j1_feature_matrices(df)
n = len(df)
val_folds = [(n-1200, n-900), (n-900, n-600), (n-600, n-300)]
val_df = df.iloc[n-1200:n-300].copy().reset_index(drop=True)
y_h, y_a = df['FT_HomeScore'].values.astype(float), df['FT_AwayScore'].values.astype(float)
y_ov = ((y_h + y_a) >= 3).astype(int)
y_val_ov = y_ov[n-1200:n-300]

raw = {m: [] for m in TOT_MODELS}
for fs, fe in val_folds:
    vt, _, _ = fit_predict_totals_fold(df, X57, X75, fs, fe, y_h, y_a, y_ov, rho=-0.06)
    for m in TOT_MODELS: raw[m].append(vt[m])

cal = {}
for m in TOT_MODELS:
    pr = np.concatenate(raw[m])
    t = float(np.clip(fit_temperature_scaler(pr, y_val_ov), 0.70, 1.45))
    pc = apply_temperature_scaler(pr, t)
    cal[m] = {'p_over25': pc}
    print(f"  Model {m:<15} T_opt={t:.3f} | raw=[{pr.min():.3f}, {pr.max():.3f}] -> cal=[{pc.min():.3f}, {pc.max():.3f}]")

p_ens = np.mean([cal[m]['p_over25'] for m in TOT_MODELS], axis=0)
mkt_ov = np.array([devig_power_odds([safe_float(r['OU25_Over']), safe_float(r['OU25_Under'])])[0] if (math.isfinite(safe_float(r['OU25_Over'])) and math.isfinite(safe_float(r['OU25_Under'])) and safe_float(r['OU25_Over'])>1.01) else np.nan for _, r in val_df.iterrows()])
mk = np.isfinite(mkt_ov)
pm, pk, yt = p_ens[mk], mkt_ov[mk], y_val_ov[mk]
print(f"\n=== 900-VAL OVER/UNDER 2.5 TAIL CALIBRATION (n={len(yt)}, base={100*yt.mean():.1f}%) ===")
print(f"  Range: Model [{100*pm.min():.1f}%, {100*pm.max():.1f}%] vs Market [{100*pk.min():.1f}%, {100*pk.max():.1f}%]")
for k in [40, 80, 120]:
    im = np.argsort(pm)[::-1][:k]; ik = np.argsort(pk)[::-1][:k]
    iml = np.argsort(pm)[:k]; ikl = np.argsort(pk)[:k]
    print(f"  Top {k:3d} OVER : Model={100*pm[im].mean():.1f}%->Act {100*yt[im].mean():.1f}% | Mkt={100*pk[ik].mean():.1f}%->Act {100*yt[ik].mean():.1f}%")
    print(f"  Top {k:3d} UNDER: Model={100*(1-pm[iml]).mean():.1f}%->Act {100*(1-yt[iml]).mean():.1f}% | Mkt={100*(1-pk[ikl]).mean():.1f}%->Act {100*(1-yt[ikl]).mean():.1f}%")

panel = make_panel_config('K4_Tot_J1', TOT_MODELS)
evs = evaluate_panel_across_slate(val_df, panel, cal, active_markets=('totals',))['per_market_evals']['totals']
ov_p = [e['pnl'] for e in evs if e['in_opt_a'] and 'Over 2.5' in e['pick_tagged']]
un_p = [e['pnl'] for e in evs if e['in_opt_a'] and 'Under 2.5' in e['pick_tagged']]
print("\n=== 900-VAL OPT A BETTING SPLIT: OVER vs UNDER ===")
print(f"  OVER 2.5  bets: n={len(ov_p):3d} | Wins={sum(x>0 for x in ov_p):2d} ({100*sum(x>0 for x in ov_p)/max(1,len(ov_p)):.1f}%) | PnL={sum(ov_p):+.2f}u ({100*sum(ov_p)/max(1,len(ov_p)):+.2f}% ROI)")
print(f"  UNDER 2.5 bets: n={len(un_p):3d} | Wins={sum(x>0 for x in un_p):2d} ({100*sum(x>0 for x in un_p)/max(1,len(un_p)):.1f}%) | PnL={sum(un_p):+.2f}u ({100*sum(un_p)/max(1,len(un_p)):+.2f}% ROI)")
