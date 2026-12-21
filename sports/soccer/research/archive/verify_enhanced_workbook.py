"""
verify_enhanced_workbook.py
"""
import openpyxl

wb = openpyxl.load_workbook("sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx", data_only=True)
print("Worksheet Names:", wb.sheetnames)

ws1 = wb['Executive Master Dossier']
print(f"\n--- Sheet 1: {ws1.title} --- (Rows: {ws1.max_row}, Cols: {ws1.max_column})")
for r in range(1, 6):
    row_vals = [ws1.cell(r, c).value for c in range(1, 24)]
    print(f"Row {r}: {row_vals[:12]}")

ws2 = wb['Dixon-Coles Heatmaps']
print(f"\n--- Sheet 2: {ws2.title} --- (Rows: {ws2.max_row}, Cols: {ws2.max_column})")
# Check rows 3 to 10
for r in range(1, 12):
    row_vals = [ws2.cell(r, c).value for c in range(1, 18)]
    while row_vals and row_vals[-1] is None:
        row_vals.pop()
    print(f"Row {r:2d}: {row_vals}")

# Check cell styles in ws2 (heatmap gradient)
print("\nSample cell fills in Dixon-Coles Heatmaps:")
for r in range(4, 10):
    for c in range(2, 8):
        cell = ws2.cell(r, c)
        fill_color = cell.fill.start_color.rgb if cell.fill else None
        font_color = cell.font.color.rgb if cell.font and cell.font.color else None
        print(f"Cell ({r},{c}) = {cell.value} | Fill: {fill_color} | Font: {font_color}")
    break # just row 4

ws4 = wb['Executive Scorecard']
print(f"\n--- Sheet 4: {ws4.title} ---")
for r in range(1, ws4.max_row + 1):
    print([ws4.cell(r, c).value for c in range(1, ws4.max_column + 1)])
