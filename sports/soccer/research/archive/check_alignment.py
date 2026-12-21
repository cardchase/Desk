import pandas as pd
import openpyxl

df_q = pd.read_csv('sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv')
wb = openpyxl.load_workbook('sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx', data_only=True)
ws = wb['Executive Overview']

mismatches = []
for i in range(len(df_q)):
    row_excel = [ws.cell(row=i+2, column=c).value for c in range(1, 19)]
    d_xl = str(row_excel[1]).strip()
    m_xl = str(row_excel[2]).strip()
    score_xl = str(row_excel[15]).strip()
    
    d_q = str(df_q.loc[i, 'Date']).strip()
    m_q = f"{df_q.loc[i, 'HomeTeam']} vs {df_q.loc[i, 'AwayTeam']}".strip()
    score_q = str(df_q.loc[i, 'Score_FT']).strip()
    
    if m_xl != m_q or score_xl != score_q:
        mismatches.append((i, m_xl, m_q, score_xl, score_q))

print(f"Total matches checked: {len(df_q)}")
print(f"Total mismatches: {len(mismatches)}")
if mismatches:
    print("First 3 mismatches:", mismatches[:3])
else:
    print("ALL 300 MATCHES ALIGNED 100% PERFECTLY!")
