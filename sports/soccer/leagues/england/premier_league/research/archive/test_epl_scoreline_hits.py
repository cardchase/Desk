import numpy as np
import pandas as pd
from scipy.stats import poisson

df_test = pd.read_csv('sports/soccer/leagues/england/premier_league/data/test_slate_300.csv')
df_break = pd.read_csv('sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv')

df_test['HG'] = df_test['FT_HomeScore'].astype(int)
df_test['AG'] = df_test['FT_AwayScore'].astype(int)

lh_arr = df_break['ExpGoals_Home'].values
la_arr = df_break['ExpGoals_Away'].values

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

base_hits = 0
harm_hits = 0

for i in range(len(df_test)):
    lh, la = lh_arr[i], la_arr[i]
    fx = [poisson.cdf(k, lh) for k in range(9)]
    fy = [poisson.cdf(k, la) for k in range(9)]
    mat = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            mat[x, y] = max(0.0, frank_copula(u1, v1) - frank_copula(u1, v0) - frank_copula(u0, v1) + frank_copula(u0, v0))
    mat /= mat.sum()
    
    act = f"{df_test.loc[i, 'HG']}-{df_test.loc[i, 'AG']}"
    
    max_idx = np.unravel_index(np.argmax(mat), mat.shape)
    if f"{max_idx[0]}-{max_idx[1]}" == act:
        base_hits += 1
        
    # Apply clean sheet decay tau=0.92
    mat_decay = mat.copy()
    mat_decay[0, :] *= 0.92
    mat_decay[:, 0] *= 0.92
    mat_decay /= mat_decay.sum()
    
    max_h = np.unravel_index(np.argmax(mat_decay), mat_decay.shape)
    if f"{max_h[0]}-{max_h[1]}" == act:
        harm_hits += 1

print(f"Baseline Top Score Hits: {base_hits}/300 ({base_hits/300*100:.2f}%)")
print(f"Clean Sheet Decayed Top Score Hits: {harm_hits}/300 ({harm_hits/300*100:.2f}%)")
