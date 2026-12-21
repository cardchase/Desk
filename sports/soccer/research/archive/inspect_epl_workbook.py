"""
inspect_epl_workbook.py
"""
import openpyxl
import pandas as pd
from pathlib import Path

epl_xl = Path("sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx")
print("Workbook exists:", epl_xl.exists())

wb = openpyxl.load_workbook(epl_xl, data_only=True)
print("Sheet names:", wb.sheetnames)

for sheetname in wb.sheetnames:
    ws = wb[sheetname]
    print(f"\n--- SHEET: {sheetname} ---")
    print(f"Max Row: {ws.max_row}, Max Col: {ws.max_column}")
    # Print first 5 rows and columns
    rows = list(ws.iter_rows(values_only=True, max_row=10, max_col=15))
    for r in rows[:6]:
        print([str(c)[:25] if c is not None else '' for c in r])

# Let's inspect Sheet 3 'Scoreline Matrix & Totals'
if "Scoreline Matrix & Totals" in wb.sheetnames:
    df_s3 = pd.read_excel(epl_xl, sheet_name="Scoreline Matrix & Totals")
    print("\nColumns in Sheet 3:", list(df_s3.columns))
    print(df_s3.head(10).to_string())
    if 'Most Likely Score' in df_s3.columns:
        print("\nDistribution of 'Most Likely Score':")
        print(df_s3['Most Likely Score'].value_counts())
    if 'Date' in df_s3.columns:
        print("\nSample Dates in Sheet 3:")
        print(df_s3['Date'].head(15).tolist())
        # Check if any end with '202'
        garbled_dates = df_s3[df_s3['Date'].astype(str).str.contains(r'202$', regex=True)]
        print(f"Dates ending in '202': {len(garbled_dates)}")
        if len(garbled_dates) > 0:
            print(garbled_dates[['Date']].head(5))
