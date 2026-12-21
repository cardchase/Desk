import numpy as np
import pandas as pd
from scipy.stats import poisson
import openpyxl

def frank_copula(u, v, theta=-0.80):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

x_idx, y_idx = np.indices((8, 8))
over_mask = (x_idx + y_idx) > 2.5
under_mask = ~over_mask
interior_mask = (x_idx >= 1) & (y_idx >= 1)
boundary_mask = ~interior_mask

def run_investigation_epl():
    excel_path = "sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx"
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    ws1 = wb['Executive Overview']
    ws3 = wb['Scoreline Matrix & Totals']
    
    rows1 = [[ws1.cell(r, c).value for c in range(1, 27)] for r in range(2, ws1.max_row + 1) if ws1.cell(r, 1).value is not None]
    headers1 = [ws1.cell(1, c).value for c in range(1, 27)]
    df1 = pd.DataFrame(rows1, columns=headers1)
    
    rows3 = [[ws3.cell(r, c).value for c in range(1, 13)] for r in range(2, ws3.max_row + 1) if ws3.cell(r, 1).value is not None]
    headers3 = [ws3.cell(1, c).value for c in range(1, 13)]
    df3 = pd.DataFrame(rows3, columns=headers3)
    
    # Actual match results
    results_1x2 = []
    for s in df1['Actual Score']:
        parts = str(s).split('-')
        h, a = int(parts[0]), int(parts[1])
        results_1x2.append('1X' if h >= a else '2')
        
    df1['Act_1X2'] = results_1x2
    df1['Act_X2'] = [('X2' if int(str(s).split('-')[1]) >= int(str(s).split('-')[0]) else '1') for s in df1['Actual Score']]
    
    # Let's compare:
    # 1. Baseline Option A & Option B (Current Quad Copula)
    # 2. Option A & B using Clean Sheet Decayed Matrix
    # 3. Option A & B using Harmonized IPFP Matrix
    # 4. Consensus-Filtered Option A (Option A bet must align with Most Likely Scoreline)
    
    # We re-compute matrices
    theta = -0.80
    tau = 0.92
    
    p_1x_base = df1['Prob 1X'].astype(float).values
    p_x2_base = df1['Prob X2'].astype(float).values
    odds_1x = df1['Odds 1X'].astype(float).values
    odds_x2 = df1['Odds X2'].astype(float).values
    
    p_1x_decay = []
    p_x2_decay = []
    p_1x_ipfp = []
    p_x2_ipfp = []
    top_scores = df3['Most Likely Score'].tolist()
    
    for i in range(len(df1)):
        lh = float(df1.loc[i, 'Exp xG H'])
        la = float(df1.loc[i, 'Exp xG A'])
        
        # Base copula
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat_cop = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat_cop[x, y] = max(0.0, frank_copula(u1, v1, theta) - frank_copula(u1, v0, theta) - frank_copula(u0, v1, theta) + frank_copula(u0, v0, theta))
        mat_cop /= mat_cop.sum()
        
        # Decay
        mat_dec = mat_cop.copy()
        mat_dec[0, :] *= tau; mat_dec[:, 0] *= tau; mat_dec /= mat_dec.sum()
        p_1x_d = float(np.sum(np.tril(mat_dec, 0))) # x >= y
        p_x2_d = float(np.sum(np.triu(mat_dec, 0))) # y >= x
        p_1x_decay.append(p_1x_d)
        p_x2_decay.append(p_x2_d)
        
        # IPFP
        mat_ipfp = mat_cop.copy()
        t_ou = float(df3.loc[i, 'Over 2.5 Prob %']) / 100.0
        t_btts = float(df3.loc[i, 'BTTS Yes Prob %']) / 100.0
        for _ in range(5):
            if mat_ipfp[over_mask].sum() > 0: mat_ipfp[over_mask] *= (t_ou / mat_ipfp[over_mask].sum())
            if mat_ipfp[~over_mask].sum() > 0: mat_ipfp[~over_mask] *= ((1.0 - t_ou) / mat_ipfp[~over_mask].sum())
            mat_ipfp /= mat_ipfp.sum()
            if mat_ipfp[interior_mask].sum() > 0: mat_ipfp[interior_mask] *= (t_btts / mat_ipfp[interior_mask].sum())
            if mat_ipfp[boundary_mask].sum() > 0: mat_ipfp[boundary_mask] *= ((1.0 - t_btts) / mat_ipfp[boundary_mask].sum())
            mat_ipfp /= mat_ipfp.sum()
            
        p_1x_i = float(np.sum(np.tril(mat_ipfp, 0)))
        p_x2_i = float(np.sum(np.triu(mat_ipfp, 0)))
        p_1x_ipfp.append(p_1x_i)
        p_x2_ipfp.append(p_x2_i)

    def evaluate_policy(p1x_arr, px2_arr, filter_scoreline=False, min_ev_a=0.12, min_prob_a=0.55, min_odds_a=1.60,
                        min_ev_b=0.08, min_prob_b=0.50, min_odds_b=1.50):
        optA_bets, optA_wins, optA_pnl = 0, 0, 0.0
        optB_bets, optB_wins, optB_pnl = 0, 0, 0.0
        tiered_stake, tiered_pnl = 0.0, 0.0
        
        for i in range(len(df1)):
            p1x = p1x_arr[i]
            px2 = px2_arr[i]
            o1x = odds_1x[i]
            ox2 = odds_x2[i]
            act_1x = (df1.loc[i, 'Act_1X2'] == '1X')
            act_x2 = (df1.loc[i, 'Act_X2'] == 'X2')
            top_s = top_scores[i]
            th, ta = int(top_s.split('-')[0]), int(top_s.split('-')[1])
            
            # Option A Selection
            pick_a = "PASS"; odd_a = 0.0; won_a = False
            if pd.notnull(ox2) and ox2 >= min_odds_a and px2 >= min_prob_a and (px2 * ox2 - 1.0) >= min_ev_a:
                if not filter_scoreline or ta >= th:
                    pick_a = "DC X2"; odd_a = ox2; won_a = act_x2
            elif pd.notnull(o1x) and o1x >= min_odds_a and p1x >= min_prob_a and (p1x * o1x - 1.0) >= min_ev_a:
                if not filter_scoreline or th >= ta:
                    pick_a = "DC 1X"; odd_a = o1x; won_a = act_1x
                    
            if pick_a != "PASS":
                optA_bets += 1
                if won_a:
                    optA_wins += 1
                    optA_pnl += (odd_a - 1.0)
                else:
                    optA_pnl -= 1.0
                    
            # Option B Selection
            pick_b = "PASS"; odd_b = 0.0; won_b = False
            if pd.notnull(ox2) and ox2 >= min_odds_b and px2 >= min_prob_b and (px2 * ox2 - 1.0) >= min_ev_b:
                if not filter_scoreline or ta >= th:
                    pick_b = "DC X2"; odd_b = ox2; won_b = act_x2
            elif pd.notnull(o1x) and o1x >= min_odds_b and p1x >= min_prob_b and (p1x * o1x - 1.0) >= min_ev_b:
                if not filter_scoreline or th >= ta:
                    pick_b = "DC 1X"; odd_b = o1x; won_b = act_1x
                    
            if pick_b != "PASS":
                optB_bets += 1
                if won_b:
                    optB_wins += 1
                    optB_pnl += (odd_b - 1.0)
                else:
                    optB_pnl -= 1.0
                    
            # Tiered Staking
            is_overlap = (pick_a != "PASS" and pick_b != "PASS")
            is_b_only = (pick_a == "PASS" and pick_b != "PASS")
            if is_overlap:
                stake = 2.0
                won = won_a
                odd = odd_a
                tiered_stake += stake
                tiered_pnl += (stake * (odd - 1.0)) if won else (-stake)
            elif is_b_only:
                stake = 1.0
                won = won_b
                odd = odd_b
                tiered_stake += stake
                tiered_pnl += (stake * (odd - 1.0)) if won else (-stake)
                
        return {
            'OptA Bets': optA_bets, 'OptA WinRate': f"{optA_wins/optA_bets*100:.1f}%" if optA_bets else '0%',
            'OptA PnL': round(optA_pnl, 2), 'OptA ROI': f"{optA_pnl/optA_bets*100:.2f}%" if optA_bets else '0%',
            'OptB Bets': optB_bets, 'OptB WinRate': f"{optB_wins/optB_bets*100:.1f}%" if optB_bets else '0%',
            'OptB PnL': round(optB_pnl, 2), 'OptB ROI': f"{optB_pnl/optB_bets*100:.2f}%" if optB_bets else '0%',
            'Tiered Staked': tiered_stake, 'Tiered PnL': round(tiered_pnl, 2),
            'Tiered ROI': f"{tiered_pnl/tiered_stake*100:.2f}%" if tiered_stake else '0%'
        }

    policies = {
        '1. Baseline Quad Copula (Institutional)': evaluate_policy(p_1x_base, p_x2_base, filter_scoreline=False),
        '2. Clean Sheet Decayed Matrix Probabilities': evaluate_policy(p_1x_decay, p_x2_decay, filter_scoreline=False),
        '3. Harmonized IPFP Matrix Probabilities': evaluate_policy(p_1x_ipfp, p_x2_ipfp, filter_scoreline=False),
        '4. Scoreline-Consensus Filtered (Requires Mode Alignment)': evaluate_policy(p_1x_base, p_x2_base, filter_scoreline=True),
        '5. IPFP + Scoreline Alignment Combined': evaluate_policy(p_1x_ipfp, p_x2_ipfp, filter_scoreline=True)
    }
    
    print("\n==========================================================================================")
    print("🎯 ENGLISH PREMIER LEAGUE: IMPACT OF HARMONIZATION & SCORELINE ON OPTION A & B")
    print("==========================================================================================")
    df_pols = pd.DataFrame(policies).T
    print(df_pols[['OptA Bets', 'OptA WinRate', 'OptA PnL', 'OptA ROI', 'OptB Bets', 'OptB WinRate', 'OptB PnL', 'OptB ROI', 'Tiered Staked', 'Tiered PnL', 'Tiered ROI']].to_string())
    return df_pols

def run_investigation_ucl():
    excel_path = "sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx"
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    ws1 = wb['Executive Overview']
    ws3 = wb['Scoreline Matrix & Totals']
    
    rows1 = [[ws1.cell(r, c).value for c in range(1, 25)] for r in range(2, ws1.max_row + 1) if ws1.cell(r, 1).value is not None]
    headers1 = [ws1.cell(1, c).value for c in range(1, 25)]
    df1 = pd.DataFrame(rows1, columns=headers1)
    
    rows3 = [[ws3.cell(r, c).value for c in range(1, 13)] for r in range(2, ws3.max_row + 1) if ws3.cell(r, 1).value is not None]
    headers3 = [ws3.cell(1, c).value for c in range(1, 13)]
    df3 = pd.DataFrame(rows3, columns=headers3)
    
    # Actual match results
    results_1x2 = []
    for s in df1['Actual Score']:
        parts = str(s).split('-')
        h, a = int(parts[0]), int(parts[1])
        results_1x2.append('1X' if h >= a else '2')
        
    df1['Act_1X2'] = results_1x2
    df1['Act_X2'] = [('X2' if int(str(s).split('-')[1]) >= int(str(s).split('-')[0]) else '1') for s in df1['Actual Score']]
    
    theta = -0.75
    tau = 0.88
    
    p_1x_base = df1['P(DC 1X)'].astype(float).values
    p_x2_base = df1['P(DC X2)'].astype(float).values
    odds_1x = df1['Odds 1X'].astype(float).values
    odds_x2 = df1['Odds X2'].astype(float).values
    
    p_1x_decay = []
    p_x2_decay = []
    p_1x_ipfp = []
    p_x2_ipfp = []
    top_scores = df3['Most Likely Score'].tolist()
    
    for i in range(len(df1)):
        lh = float(df1.loc[i, 'Exp xG (H)'])
        la = float(df1.loc[i, 'Exp xG (A)'])
        
        fx = [poisson.cdf(k, lh) for k in range(9)]
        fy = [poisson.cdf(k, la) for k in range(9)]
        mat_cop = np.zeros((8, 8))
        for x in range(8):
            for y in range(8):
                u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
                v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
                mat_cop[x, y] = max(0.0, frank_copula(u1, v1, theta) - frank_copula(u1, v0, theta) - frank_copula(u0, v1, theta) + frank_copula(u0, v0, theta))
        mat_cop /= mat_cop.sum()
        
        # Decay
        mat_dec = mat_cop.copy()
        mat_dec[0, :] *= tau; mat_dec[:, 0] *= tau; mat_dec /= mat_dec.sum()
        p_1x_d = float(np.sum(np.tril(mat_dec, 0)))
        p_x2_d = float(np.sum(np.triu(mat_dec, 0)))
        p_1x_decay.append(p_1x_d)
        p_x2_decay.append(p_x2_d)
        
        # IPFP
        mat_ipfp = mat_cop.copy()
        t_ou = float(df3.loc[i, 'Over 2.5 Prob %']) / 100.0
        t_btts = float(df3.loc[i, 'BTTS Yes Prob %']) / 100.0
        for _ in range(5):
            if mat_ipfp[over_mask].sum() > 0: mat_ipfp[over_mask] *= (t_ou / mat_ipfp[over_mask].sum())
            if mat_ipfp[~over_mask].sum() > 0: mat_ipfp[~over_mask] *= ((1.0 - t_ou) / mat_ipfp[~over_mask].sum())
            mat_ipfp /= mat_ipfp.sum()
            if mat_ipfp[interior_mask].sum() > 0: mat_ipfp[interior_mask] *= (t_btts / mat_ipfp[interior_mask].sum())
            if mat_ipfp[boundary_mask].sum() > 0: mat_ipfp[boundary_mask] *= ((1.0 - t_btts) / mat_ipfp[boundary_mask].sum())
            mat_ipfp /= mat_ipfp.sum()
            
        p_1x_i = float(np.sum(np.tril(mat_ipfp, 0)))
        p_x2_i = float(np.sum(np.triu(mat_ipfp, 0)))
        p_1x_ipfp.append(p_1x_i)
        p_x2_ipfp.append(p_x2_i)

    def evaluate_policy_ucl(p1x_arr, px2_arr, filter_scoreline=False, min_ev_a=0.12, min_prob_a=0.55, min_odds_a=1.60,
                            min_ev_b=0.08, min_prob_b=0.50, min_odds_b=1.50):
        optA_bets, optA_wins, optA_pnl = 0, 0, 0.0
        optB_bets, optB_wins, optB_pnl = 0, 0, 0.0
        tiered_stake, tiered_pnl = 0.0, 0.0
        
        for i in range(len(df1)):
            p1x = p1x_arr[i]
            px2 = px2_arr[i]
            o1x = odds_1x[i]
            ox2 = odds_x2[i]
            act_1x = (df1.loc[i, 'Act_1X2'] == '1X')
            act_x2 = (df1.loc[i, 'Act_X2'] == 'X2')
            top_s = top_scores[i]
            th, ta = int(top_s.split('-')[0]), int(top_s.split('-')[1])
            
            pick_a = "PASS"; odd_a = 0.0; won_a = False
            if pd.notnull(ox2) and ox2 >= min_odds_a and px2 >= min_prob_a and (px2 * ox2 - 1.0) >= min_ev_a:
                if not filter_scoreline or ta >= th:
                    pick_a = "DC X2"; odd_a = ox2; won_a = act_x2
            elif pd.notnull(o1x) and o1x >= min_odds_a and p1x >= min_prob_a and (p1x * o1x - 1.0) >= min_ev_a:
                if not filter_scoreline or th >= ta:
                    pick_a = "DC 1X"; odd_a = o1x; won_a = act_1x
                    
            if pick_a != "PASS":
                optA_bets += 1
                if won_a:
                    optA_wins += 1
                    optA_pnl += (odd_a - 1.0)
                else:
                    optA_pnl -= 1.0
                    
            pick_b = "PASS"; odd_b = 0.0; won_b = False
            if pd.notnull(ox2) and ox2 >= min_odds_b and px2 >= min_prob_b and (px2 * ox2 - 1.0) >= min_ev_b:
                if not filter_scoreline or ta >= th:
                    pick_b = "DC X2"; odd_b = ox2; won_b = act_x2
            elif pd.notnull(o1x) and o1x >= min_odds_b and p1x >= min_prob_b and (p1x * o1x - 1.0) >= min_ev_b:
                if not filter_scoreline or th >= ta:
                    pick_b = "DC 1X"; odd_b = o1x; won_b = act_1x
                    
            if pick_b != "PASS":
                optB_bets += 1
                if won_b:
                    optB_wins += 1
                    optB_pnl += (odd_b - 1.0)
                else:
                    optB_pnl -= 1.0
                    
            is_overlap = (pick_a != "PASS" and pick_b != "PASS")
            is_b_only = (pick_a == "PASS" and pick_b != "PASS")
            if is_overlap:
                stake = 2.0
                won = won_a
                odd = odd_a
                tiered_stake += stake
                tiered_pnl += (stake * (odd - 1.0)) if won else (-stake)
            elif is_b_only:
                stake = 1.0
                won = won_b
                odd = odd_b
                tiered_stake += stake
                tiered_pnl += (stake * (odd - 1.0)) if won else (-stake)
                
        return {
            'OptA Bets': optA_bets, 'OptA WinRate': f"{optA_wins/optA_bets*100:.1f}%" if optA_bets else '0%',
            'OptA PnL': round(optA_pnl, 2), 'OptA ROI': f"{optA_pnl/optA_bets*100:.2f}%" if optA_bets else '0%',
            'OptB Bets': optB_bets, 'OptB WinRate': f"{optB_wins/optB_bets*100:.1f}%" if optB_bets else '0%',
            'OptB PnL': round(optB_pnl, 2), 'OptB ROI': f"{optB_pnl/optB_bets*100:.2f}%" if optB_bets else '0%',
            'Tiered Staked': tiered_stake, 'Tiered PnL': round(tiered_pnl, 2),
            'Tiered ROI': f"{tiered_pnl/tiered_stake*100:.2f}%" if tiered_stake else '0%'
        }

    policies_ucl = {
        '1. Baseline Quad Copula (Institutional)': evaluate_policy_ucl(p_1x_base, p_x2_base, filter_scoreline=False),
        '2. Clean Sheet Decayed Matrix Probabilities': evaluate_policy_ucl(p_1x_decay, p_x2_decay, filter_scoreline=False),
        '3. Harmonized IPFP Matrix Probabilities': evaluate_policy_ucl(p_1x_ipfp, p_x2_ipfp, filter_scoreline=False),
        '4. Scoreline-Consensus Filtered (Requires Mode Alignment)': evaluate_policy_ucl(p_1x_base, p_x2_base, filter_scoreline=True),
        '5. IPFP + Scoreline Alignment Combined': evaluate_policy_ucl(p_1x_ipfp, p_x2_ipfp, filter_scoreline=True)
    }
    
    print("\n==========================================================================================")
    print("🎯 UEFA CHAMPIONS LEAGUE: IMPACT OF HARMONIZATION & SCORELINE ON OPTION A & B")
    print("==========================================================================================")
    df_pols_ucl = pd.DataFrame(policies_ucl).T
    print(df_pols_ucl[['OptA Bets', 'OptA WinRate', 'OptA PnL', 'OptA ROI', 'OptB Bets', 'OptB WinRate', 'OptB PnL', 'OptB ROI', 'Tiered Staked', 'Tiered PnL', 'Tiered ROI']].to_string())
    return df_pols_ucl

if __name__ == '__main__':
    run_investigation_epl()
    run_investigation_ucl()
