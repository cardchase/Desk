import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom
import openpyxl

# Define Frank Copula
def frank_copula(u, v, theta=-0.80):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

# Masks for 8x8 matrix
x_idx, y_idx = np.indices((8, 8))
over_mask = (x_idx + y_idx) > 2.5
under_mask = ~over_mask
interior_mask = (x_idx >= 1) & (y_idx >= 1)
boundary_mask = ~interior_mask

def analyze_league(league_name, excel_path, lambda_home_col='Exp xG H', lambda_away_col='Exp xG A', theta=-0.80, tau=0.92):
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    ws = wb['Scoreline Matrix & Totals']
    
    rows = []
    for r in range(2, ws.max_row + 1):
        vals = [ws.cell(r, c).value for c in range(1, 13)]
        if vals[0] is not None:
            rows.append(vals)
            
    headers = [ws.cell(1, c).value for c in range(1, 13)]
    df = pd.DataFrame(rows, columns=headers)
    
    # Parse actual scores
    actual_scores = []
    act_h_list = []
    act_a_list = []
    for s in df['Actual Score']:
        parts = str(s).split('-')
        h, a = int(parts[0]), int(parts[1])
        actual_scores.append(f"{h}-{a}")
        act_h_list.append(h)
        act_a_list.append(a)
        
    df['HG'] = act_h_list
    df['AG'] = act_a_list
    df['Act_Total'] = df['HG'] + df['AG']
    df['Act_1X2'] = np.where(df['HG'] > df['AG'], 'H', np.where(df['HG'] == df['AG'], 'D', 'A'))
    
    # 4 Matrices to compare:
    # 1. Independent Poisson
    # 2. Baseline Frank Copula
    # 3. Clean Sheet Decayed Copula
    # 4. Harmonized 2D IPFP Matrix (from Sheet 3)
    
    models = {
        '1. Independent Poisson': {'scores': [], 'probs': [], 'true_probs': [], 'mats': []},
        '2. Baseline Copula': {'scores': [], 'probs': [], 'true_probs': [], 'mats': []},
        '3. Clean Sheet Decay': {'scores': [], 'probs': [], 'true_probs': [], 'mats': []},
        '4. Harmonized IPFP (Institutional)': {'scores': [], 'probs': [], 'true_probs': [], 'mats': []}
    }
    
    # Read sheet 3 harmonized most likely score directly
    s3_top_scores = df['Most Likely Score'].tolist()
    s3_top_probs = (df['Score Prob %'] / 100.0).tolist()
    s3_over = (df['Over 2.5 Prob %'] / 100.0).tolist()
    s3_btts = (df['BTTS Yes Prob %'] / 100.0).tolist()
    
    for i in range(len(df)):
        lh = float(df.loc[i, 'Exp xG H'])
        la = float(df.loc[i, 'Exp xG A'])
        act_h = df.loc[i, 'HG']
        act_a = df.loc[i, 'AG']
        
        # 1. Independent Poisson
        mat_pois = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                mat_pois[x, y] = poisson.pmf(x, lh) * poisson.pmf(y, la)
        mat_pois /= mat_pois.sum()
        
        # 2. Baseline Copula
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat_cop = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat_cop[x, y] = max(0.0, frank_copula(u1, v1, theta) - frank_copula(u1, v0, theta) - frank_copula(u0, v1, theta) + frank_copula(u0, v0, theta))
        mat_cop /= mat_cop.sum()
        
        # 3. Clean Sheet Decay
        mat_decay = mat_cop.copy()
        mat_decay[0, :] *= tau
        mat_decay[:, 0] *= tau
        mat_decay /= mat_decay.sum()
        
        # 4. Harmonized IPFP
        mat_ipfp = mat_cop.copy()
        t_ou = s3_over[i]
        t_btts = s3_btts[i]
        for _ in range(5):
            if mat_ipfp[over_mask].sum() > 0: mat_ipfp[over_mask] *= (t_ou / mat_ipfp[over_mask].sum())
            if mat_ipfp[~over_mask].sum() > 0: mat_ipfp[~over_mask] *= ((1.0 - t_ou) / mat_ipfp[~over_mask].sum())
            mat_ipfp /= mat_ipfp.sum()
            if mat_ipfp[interior_mask].sum() > 0: mat_ipfp[interior_mask] *= (t_btts / mat_ipfp[interior_mask].sum())
            if mat_ipfp[boundary_mask].sum() > 0: mat_ipfp[boundary_mask] *= ((1.0 - t_btts) / mat_ipfp[boundary_mask].sum())
            mat_ipfp /= mat_ipfp.sum()
            
        mats = [mat_pois, mat_cop, mat_decay, mat_ipfp]
        names = ['1. Independent Poisson', '2. Baseline Copula', '3. Clean Sheet Decay', '4. Harmonized IPFP (Institutional)']
        
        for name, m in zip(names, mats):
            max_idx = np.unravel_index(np.argmax(m), m.shape)
            top_score = f"{max_idx[0]}-{max_idx[1]}"
            top_prob = float(m[max_idx])
            true_prob = float(m[act_h, act_a]) if act_h < 8 and act_a < 8 else 1e-6
            models[name]['scores'].append(top_score)
            models[name]['probs'].append(top_prob)
            models[name]['true_probs'].append(true_prob)
            
    print(f"\n==========================================================================================")
    print(f"📊 LEAGUE INVESTIGATION: {league_name.upper()} (300 Matches)")
    print(f"==========================================================================================")
    
    summary_data = []
    
    for name, data in models.items():
        preds = data['scores']
        pred_h = [int(s.split('-')[0]) for s in preds]
        pred_a = [int(s.split('-')[1]) for s in preds]
        pred_tot = [h + a for h, a in zip(pred_h, pred_a)]
        pred_1x2 = ['H' if h > a else ('D' if h == a else 'A') for h, a in zip(pred_h, pred_a)]
        
        exact_hits = sum(1 for p, a in zip(preds, actual_scores) if p == a)
        exact_hit_rate = (exact_hits / len(df)) * 100.0
        
        # Distance metrics
        l1_dist = np.mean([abs(ph - ah) + abs(pa - aa) for ph, pa, ah, aa in zip(pred_h, pred_a, df['HG'], df['AG'])])
        l2_dist = np.mean([np.sqrt((ph - ah)**2 + (pa - aa)**2) for ph, pa, ah, aa in zip(pred_h, pred_a, df['HG'], df['AG'])])
        tot_err = np.mean([abs(pt - at) for pt, at in zip(pred_tot, df['Act_Total'])])
        mse_goals = np.mean([(ph - ah)**2 + (pa - aa)**2 for ph, pa, ah, aa in zip(pred_h, pred_a, df['HG'], df['AG'])])
        
        # 1X2 directional accuracy
        dir_acc = (sum(1 for p, a in zip(pred_1x2, df['Act_1X2']) if p == a) / len(df)) * 100.0
        
        # Calibration / True score mass
        avg_true_prob = np.mean(data['true_probs']) * 100.0
        log_loss = -np.mean(np.log(np.clip(data['true_probs'], 1e-6, 1.0)))
        
        # Diversity of predictions
        unique_preds = len(set(preds))
        top_score_counts = pd.Series(preds).value_counts().to_dict()
        top_3_scores = ", ".join([f"{k}: {v}" for k, v in list(top_score_counts.items())[:3]])
        
        summary_data.append({
            'Model Stage': name,
            'Exact Hits': f"{exact_hits}/{len(df)} ({exact_hit_rate:.2f}%)",
            'L1 Goal Dist': round(l1_dist, 3),
            'L2 Goal Dist': round(l2_dist, 3),
            'Tot Goal Err': round(tot_err, 3),
            '1X2 Direction %': f"{dir_acc:.2f}%",
            'Avg True Score Prob %': f"{avg_true_prob:.2f}%",
            'Cross-Entropy (NLL)': round(log_loss, 3),
            'Unique Scorelines': unique_preds,
            'Top Predicted Scorelines': top_3_scores
        })
        
    df_res = pd.DataFrame(summary_data)
    print(df_res.to_string(index=False))
    
    # Analyze shifts: How many changed between stages?
    p_pois = models['1. Independent Poisson']['scores']
    p_cop = models['2. Baseline Copula']['scores']
    p_decay = models['3. Clean Sheet Decay']['scores']
    p_ipfp = models['4. Harmonized IPFP (Institutional)']['scores']
    
    shift_pois_cop = sum(1 for a, b in zip(p_pois, p_cop) if a != b)
    shift_cop_decay = sum(1 for a, b in zip(p_cop, p_decay) if a != b)
    shift_decay_ipfp = sum(1 for a, b in zip(p_decay, p_ipfp) if a != b)
    shift_total = sum(1 for a, b in zip(p_pois, p_ipfp) if a != b)
    
    print(f"\n--- MATCH-BY-MATCH SCORELINE SHIFT ANALYSIS ---")
    print(f"Shift Count: Independent Poisson -> Baseline Copula: {shift_pois_cop}/300 matches ({shift_pois_cop/3:.1f}%)")
    print(f"Shift Count: Baseline Copula -> Clean Sheet Decay: {shift_cop_decay}/300 matches ({shift_cop_decay/3:.1f}%)")
    print(f"Shift Count: Clean Sheet Decay -> Harmonized IPFP: {shift_decay_ipfp}/300 matches ({shift_decay_ipfp/3:.1f}%)")
    print(f"Total Shift Count: Poisson Baseline -> Final Institutional Matrix: {shift_total}/300 matches ({shift_total/3:.1f}%)")
    
    # Detail matches where score changed
    print(f"\nSample of Specific Match Shifts (First 8 shifts between Baseline & Final):")
    shifts_seen = 0
    for i in range(len(df)):
        if p_cop[i] != p_ipfp[i]:
            shifts_seen += 1
            act = actual_scores[i]
            d_cop = abs(int(p_cop[i].split('-')[0]) - df.loc[i, 'HG']) + abs(int(p_cop[i].split('-')[1]) - df.loc[i, 'AG'])
            d_new = abs(int(p_ipfp[i].split('-')[0]) - df.loc[i, 'HG']) + abs(int(p_ipfp[i].split('-')[1]) - df.loc[i, 'AG'])
            closer = "✅ CLOSER to Actual" if d_new < d_cop else ("❌ FURTHER" if d_new > d_cop else "⚖️ EQUAL DISTANCE")
            print(f"  Match #{df.loc[i, 'Match #']} ({df.loc[i, 'Home Team']} vs {df.loc[i, 'Away Team']}): Actual {act} | Baseline Copula: {p_cop[i]} (dist {d_cop}) -> Harmonized IPFP: {p_ipfp[i]} (dist {d_new}) | {closer}")
            if shifts_seen >= 8:
                break
                
    return df_res

print("Starting deep investigation across EPL and UCL...")
epl_res = analyze_league(
    league_name="English Premier League",
    excel_path="sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx",
    theta=-0.80,
    tau=0.92
)

ucl_res = analyze_league(
    league_name="UEFA Champions League",
    excel_path="sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx",
    theta=-0.75,
    tau=0.88
)
