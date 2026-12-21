import openpyxl

wb = openpyxl.load_workbook("sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx", data_only=True)
ws = wb["Dixon-Coles Heatmaps"]
print("Total rows:", ws.max_row, "Total cols:", ws.max_column)

for r in range(1, 15):
    row_vals = [ws.cell(row=r, column=c).value for c in range(1, 18)]
    print(f"Row {r:2d}:", [v for v in row_vals if v is not None])
