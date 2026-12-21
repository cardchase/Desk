"""
test_scoreline_improvements.py
Evaluates multiple mathematical methodologies for fixing the 1-1 collapse
and optimizing Over/Under 2.5 and BTTS strike rates across EPL, UEL, UECL, and UCL.
"""

import openpyxl
import pandas as pd
import numpy as np
from scipy.stats import poisson, nbinom
from sklearn.metrics import brier_score_loss

workbooks = {
    'EPL': 'sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx',
    'UEL': 'sports/soccer/leagues/europe/europa_league/reports/europa_league_season_audit_300_matches.xlsx',
    'UECL': 'sports/soccer/leagues/europe/conference_league/reports/conference_league_season_audit_300_matches.xlsx',
    'UCL': 'sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx'
}

print("=" * 80)
print("PART 1: SCORELINE 1-1 COLLAPSE & PREDICTION ACCURACY AUDIT")
print("=" * 80)

def frank_copula(u, v, theta=-1.20):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def gumbel_copula(u, v, delta=1.35):
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    t = (-np.log(u_c))**delta + (-np.log(v_c))**delta
    return np.exp(-t**(1.0 / delta))

for name, path in workbooks.items():
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb['Scoreline Matrix & Totals']
    
    rows = []
    for r in range(2, 302):
        act = str(ws.cell(r, 5).value).strip()
        lh = float(ws.cell(r, 6).value)
        la = float(ws.cell(r, 7).value)
        raw_mode = str(ws.cell(r, 8).value).strip()
        p_over = float(ws.cell(r, 10).value) / 100.0
        p_under = float(ws.cell(r, 11).value) / 100.0
        p_btts = float(ws.cell(r, 12).value) / 100.0
        rows.append({
            'actual': act, 'lh': lh, 'la': la, 'raw_mode': raw_mode,
            'p_over': p_over, 'p_under': p_under, 'p_btts': p_btts
        })
    wb.close()
    df = pd.DataFrame(rows)
    df['act_h'] = df['actual'].apply(lambda s: int(s.split('-')[0]))
    df['act_a'] = df['actual'].apply(lambda s: int(s.split('-')[1]))
    df['act_tot'] = df['act_h'] + df['act_a']
    
    # 1. Raw Mode Stats
    raw_hits = (df['actual'] == df['raw_mode']).sum()
    raw_11 = (df['raw_mode'] == '1-1').sum()
    raw_h = df['raw_mode'].apply(lambda s: int(s.split('-')[0]))
    raw_a = df['raw_mode'].apply(lambda s: int(s.split('-')[1]))
    raw_mae = np.mean(np.abs(df['act_h'] - raw_h) + np.abs(df['act_a'] - raw_a))
    
    # 2. Method A: Bayes Minimum Expected Absolute Error (Median of discrete distribution)
    # 3. Method B: Negative Binomial Overdispersion Mode (Strategy 1)
    # 4. Method C: Asymmetric Gumbel/Frank Mixture Copula (Strategy 2)
    # 5. Method D: 2D Harmonized IPFP Matrix Mode (Strategy 3 & 5)
    
    modes_nb = []
    modes_asym = []
    modes_ipfp = []
    modes_bayes = []
    
    for i in range(len(df)):
        lh = df.loc[i, 'lh']
        la = df.loc[i, 'la']
        t_ou = df.loc[i, 'p_over']
        t_btts = df.loc[i, 'p_btts']
        
        # Bayes Expected Round
        modes_bayes.append(f"{int(round(lh))}-{int(round(la))}")
        
        # NB2 Matrix (alpha = 0.12)
        alpha = 0.12
        r_h, p_h = 1.0/alpha, (1.0/alpha)/(1.0/alpha + lh)
        r_a, p_a = 1.0/alpha, (1.0/alpha)/(1.0/alpha + la)
        mat_nb = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                mat_nb[x, y] = nbinom.pmf(x, r_h, p_h) * nbinom.pmf(y, r_a, p_a)
        mat_nb /= mat_nb.sum()
        nb_idx = np.unravel_index(np.argmax(mat_nb), mat_nb.shape)
        modes_nb.append(f"{nb_idx[0]}-{nb_idx[1]}")
        
        # Asymmetric Gumbel Mixture Matrix (70% Frank, 30% Gumbel)
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat_asym = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                c_f = frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0)
                c_g = gumbel_copula(u1, v1) - gumbel_copula(u1, v0) - gumbel_copula(u0, v1) + gumbel_copula(u0, v0)
                mat_asym[x, y] = max(0.0, 0.70 * c_f + 0.30 * c_g)
        mat_asym /= mat_asym.sum()
        asym_idx = np.unravel_index(np.argmax(mat_asym), mat_asym.shape)
        modes_asym.append(f"{asym_idx[0]}-{asym_idx[1]}")
        
        # 2D Harmonized IPFP Matrix
        mat_ipfp = mat_asym.copy()
        x_idx, y_idx = np.indices((8, 8))
        over_m = (x_idx + y_idx) > 2.5
        interior_m = (x_idx >= 1) & (y_idx >= 1)
        for _ in range(5):
            if mat_ipfp[over_m].sum() > 0: mat_ipfp[over_m] *= (t_ou / mat_ipfp[over_m].sum())
            if mat_ipfp[~over_m].sum() > 0: mat_ipfp[~over_m] *= ((1.0 - t_ou) / mat_ipfp[~over_m].sum())
            mat_ipfp /= mat_ipfp.sum()
            if mat_ipfp[interior_m].sum() > 0: mat_ipfp[interior_m] *= (t_btts / mat_ipfp[interior_m].sum())
            if mat_ipfp[~interior_m].sum() > 0: mat_ipfp[~interior_m] *= ((1.0 - t_btts) / mat_ipfp[~interior_m].sum())
            mat_ipfp /= mat_ipfp.sum()
        ipfp_idx = np.unravel_index(np.argmax(mat_ipfp), mat_ipfp.shape)
        modes_ipfp.append(f"{ipfp_idx[0]}-{ipfp_idx[1]}")

    df['mode_bayes'] = modes_bayes
    df['mode_nb'] = modes_nb
    df['mode_asym'] = modes_asym
    df['mode_ipfp'] = modes_ipfp

    def calc_metrics(col_name):
        h = df[col_name].apply(lambda s: int(s.split('-')[0]))
        a = df[col_name].apply(lambda s: int(s.split('-')[1]))
        hits = (df['actual'] == df[col_name]).sum()
        cnt_11 = (df[col_name] == '1-1').sum()
        mae = np.mean(np.abs(df['act_h'] - h) + np.abs(df['act_a'] - a))
        top3 = df[col_name].value_counts().head(3).to_dict()
        return hits, cnt_11, mae, top3

    print(f"\n🏆 --- {name} SCORELINE PARADIGM COMPARISON (300 Fixtures) ---")
    print(f"{'Method / Architecture':<32} | {'Exact Hits':<11} | {'1-1 Freq %':<11} | {'MAE Goals':<10} | {'Top 3 Predicted Modes'}")
    print("-" * 95)
    
    for m_label, col in [
        ("Current Raw Frank Mode", "raw_mode"),
        ("Negative Binomial Overdisp (S1)", "mode_nb"),
        ("Asymmetric Gumbel Copula (S2)", "mode_asym"),
        ("2D IPFP Harmonized Mode (S5)", "mode_ipfp"),
        ("Bayes Risk Bivariate Expectation", "mode_bayes"),
    ]:
        hits, c11, mae, t3 = calc_metrics(col)
        t3_str = ", ".join([f"{k}: {v}" for k, v in t3.items()])
        print(f"{m_label:<32} | {hits:2d}/300 ({hits/300*100:4.1f}%) | {c11:3d} ({c11/300*100:4.1f}%) | {mae:6.2f}     | {t3_str}")
