"""
inspect_dossier_data.py
"""
import openpyxl
import pandas as pd

dossier_xl = "sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx"
df_exec = pd.read_excel(dossier_xl, sheet_name="Executive Overview")

print("Executive Overview shape:", df_exec.shape)
print("Columns:", list(df_exec.columns))
print("\nFirst 3 rows:")
print(df_exec.head(3).to_string())

# Also check how Option C is structured
print("\nOption C unique values / sample:")
print(df_exec['Option C (Maximizer)'].head(10).to_string())
