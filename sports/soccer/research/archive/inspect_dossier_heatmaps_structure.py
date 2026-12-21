"""
inspect_dossier_heatmaps_structure.py
"""
import openpyxl

wb = openpyxl.load_workbook("sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx", data_only=True)
ws = wb['Dixon-Coles Heatmaps']

print(f"Max row: {ws.max_row}, Max col: {ws.max_column}")
# Print first 2 match blocks (about 30 rows)
for r in range(1, 35):
    row_vals = [ws.cell(r, c).value for c in range(1, 18)]
    # filter out trailing Nones
    while row_vals and row_vals[-1] is None:
        row_vals.pop()
    if row_vals:
        print(f"Row {r:2d}: {row_vals}")
