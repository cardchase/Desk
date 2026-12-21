import pandas as pd

df = pd.read_excel('sports/soccer/research/global_competitions_integrity_and_quant_viability_framework.xlsx', sheet_name='Master Global Catalog Audit')

print("--- ENGLAND ---")
eng = df[df['Country'] == 'England']
for idx, r in eng.iterrows():
    print(f"{r['Competition Name']:<35} | {r['Category']:<28} | Integ:{r['Integrity Score (1-10)']} Liq:{r['Liquidity Score (1-10)']} QV:{r['Quant Viability (1-10)']} Tot:{r['Overall Score']} | {r['Action Recommendation']}")

print("\n--- AUSTRALIA ---")
aus = df[df['Country'] == 'Australia']
for idx, r in aus.iterrows():
    print(f"{r['Competition Name']:<35} | {r['Category']:<28} | Integ:{r['Integrity Score (1-10)']} Liq:{r['Liquidity Score (1-10)']} QV:{r['Quant Viability (1-10)']} Tot:{r['Overall Score']} | {r['Action Recommendation']}")
