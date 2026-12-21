"""
test_scoreline_variability.py
"""
import pandas as pd
import numpy as np
from scipy.stats import poisson

df_b = pd.read_csv("sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv")

def frank_copula(u, v, theta=-0.80):
    if abs(theta) < 1e-5: return u * v
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return np.clip(- (1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0)

def dixon_coles_matrix(lh, la, rho=-0.11, max_goals=8):
    mat = np.zeros((max_goals, max_goals))
    for x in range(max_goals):
        for y in range(max_goals):
            p = poisson.pmf(x, lh) * poisson.pmf(y, la)
            tau = 1.0
            if x == 0 and y == 0: tau = 1.0 - lh * la * rho
            elif x == 0 and y == 1: tau = 1.0 + lh * rho
            elif x == 1 and y == 0: tau = 1.0 + la * rho
            elif x == 1 and y == 1: tau = 1.0 - rho
            mat[x, y] = max(0.0, p * tau)
    return mat / mat.sum()

# Test various methods:
methods = {
    'Current Audit (Frank theta=-1.20)': [],
    'Pure Independent Poisson': [],
    'Dixon-Coles (rho=-0.11)': [],
    'Copula theta=-0.75 + Clean Sheet Decay tau=0.88': [],
    'Copula theta=-0.50 + Clean Sheet Decay tau=0.85': []
}

for i in range(len(df_b)):
    lh = float(df_b.loc[i, 'ExpGoals_Home'])
    la = float(df_b.loc[i, 'ExpGoals_Away'])
    
    # Current audit
    fx = [poisson.cdf(k, lh) for k in range(9)]
    fy = [poisson.cdf(k, la) for k in range(9)]
    m_curr = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            m_curr[x, y] = max(0.0, frank_copula(u1, v1, -1.20) - frank_copula(u1, v0, -1.20) - frank_copula(u0, v1, -1.20) + frank_copula(u0, v0, -1.20))
    m_curr /= m_curr.sum()
    methods['Current Audit (Frank theta=-1.20)'].append(f"{np.unravel_index(np.argmax(m_curr), (8, 8))[0]}-{np.unravel_index(np.argmax(m_curr), (8, 8))[1]}")
    
    # Pure Poisson
    m_pois = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            m_pois[x, y] = poisson.pmf(x, lh) * poisson.pmf(y, la)
    m_pois /= m_pois.sum()
    methods['Pure Independent Poisson'].append(f"{np.unravel_index(np.argmax(m_pois), (8, 8))[0]}-{np.unravel_index(np.argmax(m_pois), (8, 8))[1]}")
    
    # Dixon-Coles
    m_dc = dixon_coles_matrix(lh, la, rho=-0.11)
    methods['Dixon-Coles (rho=-0.11)'].append(f"{np.unravel_index(np.argmax(m_dc), (8, 8))[0]}-{np.unravel_index(np.argmax(m_dc), (8, 8))[1]}")
    
    # Copula + Decay 1
    m_dec1 = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            m_dec1[x, y] = max(0.0, frank_copula(u1, v1, -0.75) - frank_copula(u1, v0, -0.75) - frank_copula(u0, v1, -0.75) + frank_copula(u0, v0, -0.75))
    m_dec1[0, :] *= 0.88; m_dec1[:, 0] *= 0.88; m_dec1 /= m_dec1.sum()
    methods['Copula theta=-0.75 + Clean Sheet Decay tau=0.88'].append(f"{np.unravel_index(np.argmax(m_dec1), (8, 8))[0]}-{np.unravel_index(np.argmax(m_dec1), (8, 8))[1]}")
    
    # Copula + Decay 2
    m_dec2 = np.zeros((8, 8))
    for x in range(8):
        for y in range(8):
            u1, u0 = fx[x], (fx[x-1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y-1] if y > 0 else 0.0)
            m_dec2[x, y] = max(0.0, frank_copula(u1, v1, -0.50) - frank_copula(u1, v0, -0.50) - frank_copula(u0, v1, -0.50) + frank_copula(u0, v0, -0.50))
    m_dec2[0, :] *= 0.85; m_dec2[:, 0] *= 0.85; m_dec2 /= m_dec2.sum()
    methods['Copula theta=-0.50 + Clean Sheet Decay tau=0.85'].append(f"{np.unravel_index(np.argmax(m_dec2), (8, 8))[0]}-{np.unravel_index(np.argmax(m_dec2), (8, 8))[1]}")

for name, s_list in methods.items():
    s = pd.Series(s_list)
    print("=" * 70)
    print(f"METHOD: {name}")
    print(s.value_counts().head(8).to_string())
